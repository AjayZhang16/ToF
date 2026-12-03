"""L4 stand-in: Cartesian pose -> joint command via damped least-squares IK.

The ROS2 project solves this with OCS2 (SLQ-based MPC over a full dynamics
model).  That stack is not portable without ROS, so this module provides the
same *interface semantics* — "give me an end-effector pose, get joint angles" —
using MuJoCo's analytic Jacobian and a damped least-squares (Levenberg-
Marquardt) update.

Trade-off, stated plainly:
  * IK gives a kinematically valid target, not a dynamics-optimal trajectory.
  * No self-collision or velocity constraints; the caller clamps limits and
    the MJCF `position` servo produces the actual smooth motion.
  * Deterministic and fast (sub-millisecond per solve for a 7-DoF chain),
    which is enough to validate the whole pipeline in MuJoCo.

`pose_command` returns the joint target directly, so the L3 interpolator
turns it into a smooth joint ramp - that is the "Pose in, trajectory out"
behaviour of `PoseBasedReferenceManager`.
"""
from __future__ import annotations

from typing import Optional, Sequence

import mujoco
import numpy as np

from .params import LEFT_ARM, RIGHT_ARM
from .robot import RobotModel


def _rotation_error(r_current: np.ndarray, r_target: np.ndarray) -> np.ndarray:
    """Axis-angle-ish rotation error (world frame), small-angle valid."""
    e = np.cross(r_current[:, 0], r_target[:, 0])
    e += np.cross(r_current[:, 1], r_target[:, 1])
    e += np.cross(r_current[:, 2], r_target[:, 2])
    return 0.5 * e


def quat_to_matrix(quat_wxyz: Sequence[float]) -> np.ndarray:
    w, x, y, z = [float(v) for v in quat_wxyz]
    n = np.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class Kinematics:
    """Damped least-squares IK for one arm of the MuJoCo model."""

    def __init__(self, robot: RobotModel, *, damping: float = 0.06,
                 max_iters: int = 120, tol: float = 1e-4,
                 rot_tol: float = 1e-3, step_limit: float = 0.15,
                 nullspace_posture: float = 0.02) -> None:
        self.robot = robot
        self.model = robot.model
        self.data = robot.data

        self.damping = damping
        self.max_iters = max_iters
        self.tol = tol
        self.rot_tol = rot_tol
        self.step_limit = step_limit
        self.nullspace_posture = nullspace_posture

        self._ee_body = {
            "left": robot.body_id("left_tcp"),
            "right": robot.body_id("right_tcp"),
        }
        self._dofs = {
            "left": self._dof_indices(LEFT_ARM),
            "right": self._dof_indices(RIGHT_ARM),
        }

    # ----------------------------------------------------------------- setup
    def _dof_indices(self, joint_names: Sequence[str]) -> np.ndarray:
        return np.array(
            [self.robot.joints[n].dof_adr for n in joint_names], dtype=int
        )

    def joint_slice(self, side: str) -> slice:
        return slice(6, 13) if side == "left" else slice(13, 20)

    # ------------------------------------------------------------- queries
    def ee_pose(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        self.robot.forward()
        bid = self._ee_body[side]
        return (self.data.xpos[bid].copy(),
                self.data.xmat[bid].reshape(3, 3).copy())

    def ee_position(self, side: str) -> np.ndarray:
        return self.ee_pose(side)[0]

    # ------------------------------------------------------------------ IK
    def solve(self, side: str,
              target_pos: Sequence[float],
              target_rot: Optional[Sequence[Sequence[float]]] = None,
              q_seed: Optional[Sequence[float]] = None,
              rest_pos: Optional[Sequence[float]] = None,
              use_orientation: bool = True) -> tuple[np.ndarray, dict]:
        """Solve for the arm joints of `side`.

        Returns (q_arm, info) where `info` carries the residual error and
        iteration count so callers can decide whether to reject the result.
        """
        if side not in ("left", "right"):
            raise ValueError(side)

        jslice = self.joint_slice(side)
        dofs = self._dofs[side]
        n_arm = len(dofs)

        # Seed the solver from the current command so repeated calls stay
        # continuous, mirroring the "start from last sent position" behaviour.
        q_full = self.robot.positions()
        if q_seed is not None:
            seed = np.asarray(q_seed, dtype=float)
            if seed.size == n_arm:
                q_full[jslice] = seed
            elif seed.size == q_full.size:
                q_full = seed.copy()
        arm = q_full[jslice].copy()

        tgt_p = np.asarray(target_pos, dtype=float).reshape(3)
        tgt_r = (np.eye(3) if target_rot is None
                 else np.asarray(target_rot, dtype=float).reshape(3, 3))
        rest_arm = None
        if rest_pos is not None:
            r = np.asarray(rest_pos, dtype=float)
            rest_arm = r[jslice] if r.size == q_full.size else r

        # Work on a scratch copy of qpos so we never disturb the live sim.
        qpos_saved = self.data.qpos.copy()
        bid = self._ee_body[side]
        jacp = np.zeros((3, self.model.nv))
        jacr = np.zeros((3, self.model.nv))

        pos_err = np.inf
        rot_err = np.inf
        it = 0
        best_arm = arm.copy()
        best_err = np.inf

        # Joint limits for the arm slice, used every iteration.
        names = self.robot.joint_names[jslice]
        lo = np.array([self.robot.joints[n].lower for n in names])
        hi = np.array([self.robot.joints[n].upper for n in names])

        try:
            for it in range(1, self.max_iters + 1):
                q_full[jslice] = arm
                for name, value in zip(self.robot.joint_names, q_full):
                    self.data.qpos[self.robot.joints[name].qpos_adr] = value
                # mj_jacBody needs kinematics + comPos to be up to date.
                mujoco.mj_kinematics(self.model, self.data)
                mujoco.mj_comPos(self.model, self.data)

                cur_p = self.data.xpos[bid].copy()
                cur_r = self.data.xmat[bid].reshape(3, 3).copy()

                e_p = tgt_p - cur_p
                pos_err = float(np.linalg.norm(e_p))
                if use_orientation:
                    e_r = _rotation_error(cur_r, tgt_r)
                    rot_err = float(np.linalg.norm(e_r))
                else:
                    e_r = np.zeros(3)
                    rot_err = 0.0

                # Track the best iterate so a partially converged solve can
                # still return something better than the seed.
                cost = pos_err + (rot_err if use_orientation else 0.0)
                if cost < best_err:
                    best_err = cost
                    best_arm = arm.copy()

                if pos_err < self.tol and rot_err < self.rot_tol:
                    break

                mujoco.mj_jacBody(self.model, self.data, jacp, jacr, bid)
                if use_orientation:
                    J = np.vstack([jacp[:, dofs], jacr[:, dofs]])
                    err = np.concatenate([e_p, e_r])
                else:
                    J = jacp[:, dofs]
                    err = e_p

                # Damped least squares: dq = J^T (J J^T + lambda^2 I)^-1 e
                JJt = J @ J.T
                lam2 = self.damping ** 2
                dq = J.T @ np.linalg.solve(JJt + lam2 * np.eye(JJt.shape[0]), err)

                # Null-space pull toward the rest posture.
                if rest_arm is not None and self.nullspace_posture > 0.0:
                    N = np.eye(n_arm) - np.linalg.pinv(J) @ J
                    dq += N @ (self.nullspace_posture * (rest_arm - arm))

                step = float(np.max(np.abs(dq)))
                if step > self.step_limit:
                    dq *= self.step_limit / step

                arm = np.clip(arm + dq, lo, hi)
        finally:
            self.data.qpos[:] = qpos_saved
            self.robot.forward()

        converged = pos_err < self.tol and (
            rot_err < self.rot_tol if use_orientation else True
        )
        if not converged and best_err < pos_err:
            # Report the best iterate we actually found.
            arm = best_arm
            pos_err = best_err

        info = {
            "pos_err": pos_err,
            "rot_err": rot_err,
            "iters": it,
            "converged": converged,
            "side": side,
        }
        return arm, info

    # ------------------------------------------------------ helper utilities
    def pose_from_position(self, side: str,
                           target_pos: Sequence[float]) -> tuple[np.ndarray, dict]:
        """Position-only IK (orientation left free, seeded from current)."""
        return self.solve(side, target_pos, target_rot=None, use_orientation=False)

    def relative_pose(self, side: str,
                      delta_xyz: Sequence[float] = (0.0, 0.0, 0.0),
                      delta_rpy: Sequence[float] = (0.0, 0.0, 0.0)) -> tuple[np.ndarray, np.ndarray]:
        """Target pose = current pose nudged by a world-frame offset."""
        p, R = self.ee_pose(side)
        tgt_p = p + np.asarray(delta_xyz, dtype=float)
        if np.any(np.asarray(delta_rpy, dtype=float)):
            r, pi, ya = [float(v) for v in delta_rpy]
            cr, sr = np.cos(r), np.sin(r)
            cp, sp = np.cos(pi), np.sin(pi)
            cy, sy = np.cos(ya), np.sin(ya)
            Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
            Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
            Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
            tgt_R = Rz @ Ry @ Rx @ R
        else:
            tgt_R = R
        return tgt_p, tgt_R
