"""Top-level arm controller: FSM + interpolation + IK, driven by mj_step.

This is the replacement for `Ocs2ArmController` + `CtrlComponent`. It owns:

  * the FSM (HOLD / HOME / MOVEJ / POSE)
  * the joint-space interpolator (L3)
  * the Cartesian -> joint resolver (L4 stand-in, damped-least-squares IK)
  * the command/state channel (L2, via RobotModel)

Typical use:

    ctrl = ArmController(model, data)
    ctrl.fsm.command(1)              # request HOME
    ctrl.set_ee_pose("left", [0.5, 0.35, 1.4])   # Cartesian target
    while True:
        ctrl.step(dt)                # writes d.ctrl, advances physics
"""
from __future__ import annotations

import time
from typing import Optional, Sequence

import mujoco
import numpy as np

from .fsm import ArmFSM, FSMStateName
from .kinematics import Kinematics
from .params import ControlParams
from .robot import RobotModel


class ArmController:
    """Simulation-side arm controller (no ROS, no ros2_control)."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData,
                 params: Optional[ControlParams] = None) -> None:
        self.model = model
        self.data = data
        self.params = params or ControlParams()

        self.robot = RobotModel(model, data)
        self.kin = Kinematics(
            self.robot,
            damping=self.params.ik_damping,
            max_iters=self.params.ik_max_iters,
            tol=self.params.ik_tol,
            rot_tol=self.params.ik_rot_tol,
            step_limit=self.params.ik_step_limit,
            nullspace_posture=self.params.ik_nullspace_posture,
        )
        self.fsm = ArmFSM(self.robot, self.params)

        # Bookkeeping so a repeated pose command is only solved once.
        self._last_pose_cmd: dict[str, Optional[tuple]] = {"left": None, "right": None}
        self._ik_info: dict[str, Optional[dict]] = {"left": None, "right": None}
        self._pose_hold: dict[str, Optional[np.ndarray]] = {"left": None, "right": None}

        self.time = 0.0
        self._last_log = 0.0

    # ---------------------------------------------------------------- config
    def set_params(self, **kwargs) -> None:
        for key, value in kwargs.items():
            if not hasattr(self.params, key):
                raise AttributeError(f"unknown ControlParams field: {key}")
            setattr(self.params, key, value)

    # ---------------------------------------------------------------- target
    def set_ee_pose(self, side: str,
                    position: Sequence[float],
                    rotation: Optional[Sequence[Sequence[float]]] = None,
                    *, use_orientation: Optional[bool] = None,
                    duration: Optional[float] = None,
                    rest_pos: Optional[Sequence[float]] = None) -> dict:
        """Cartesian target for one arm. Solves IK, then starts a joint ramp.

        Mirrors the ROS2 `left_target` / `right_target` Pose topic: one shot in,
        an internally interpolated trajectory out.
        """
        jslice = self.kin.joint_slice(side)
        # Seed from the current command (not the goal) so re-targeting blends.
        seed = self.fsm.last_sent[jslice]
        if use_orientation is None:
            use_orientation = rotation is not None

        q_arm, info = self.kin.solve(
            side, position, rotation, q_seed=seed,
            rest_pos=rest_pos if rest_pos is not None else self.params.rest_pos,
            use_orientation=bool(use_orientation),
        )
        info["requested_position"] = list(map(float, position))
        self._ik_info[side] = info

        # Accept a near-miss when the solver stalls in a singular zone;
        # dropping the command entirely makes the arm stop while the target
        # keeps moving (visible as large tracking spikes on a circle).
        accepted = info["converged"] or (
            self.params.ik_accept_partial
            and info["pos_err"] <= self.params.ik_accept_tol
            and info["rot_err"] <= 10 * self.params.ik_accept_tol
        )
        info["accepted"] = accepted
        if not accepted:
            # Keep the old command; report the residual for the caller.
            return info

        full = self.fsm.last_sent.copy()
        full[jslice] = q_arm
        self.fsm.set_pose_target(full, duration=duration)
        self._last_pose_cmd[side] = (
            tuple(np.asarray(position, dtype=float).ravel()),
            None if rotation is None else tuple(np.asarray(rotation, dtype=float).ravel()),
        )
        self._pose_hold[side] = q_arm.copy()
        return info

    def set_ee_delta(self, side: str,
                     delta_xyz: Sequence[float] = (0.0, 0.0, 0.0),
                     delta_rpy: Sequence[float] = (0.0, 0.0, 0.0),
                     **kwargs) -> dict:
        """Nudge the current pose by a world-frame offset (RViz-marker style)."""
        p, R = self.kin.ee_pose(side)
        tgt_p, tgt_R = self.kin.relative_pose(side, delta_xyz, delta_rpy)
        return self.set_ee_pose(side, tgt_p, tgt_R, **kwargs)

    def set_joint_target(self, target: Sequence[float],
                         duration: Optional[float] = None) -> None:
        """Direct joint-space target (the `/target_joint_position` topic)."""
        self.fsm.movej(target, duration=duration)

    def home(self, index: int = 0) -> None:
        self.fsm.home(index)

    def hold(self) -> None:
        self.fsm.hold()

    def command(self, code: int) -> str:
        return self.fsm.command(code)

    # ----------------------------------------------------------------- state
    @property
    def state(self) -> FSMStateName:
        return self.fsm.state

    @property
    def ik_info(self) -> dict:
        return dict(self._ik_info)

    def ee_pose(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        return self.kin.ee_pose(side)

    def joint_positions(self) -> np.ndarray:
        return self.robot.positions()

    def joint_command(self) -> np.ndarray:
        return self.fsm.last_sent.copy()

    # ------------------------------------------------------------- main loop
    def update(self, dt: float) -> np.ndarray:
        """Compute and write one command tick (no physics step)."""
        cmd = self.fsm.update(dt)
        self.robot.set_positions(cmd)
        self.robot.hold_hands()
        if self.params.gravity_compensation:
            self.robot.apply_gravity_compensation()
        self.time += dt
        return cmd

    def step(self, dt: Optional[float] = None) -> np.ndarray:
        """One full control tick: compute command, then advance physics."""
        dt = float(self.model.opt.timestep) if dt is None else float(dt)
        cmd = self.update(dt)
        mujoco.mj_step(self.model, self.data)
        return cmd

    def run_for(self, seconds: float,
                dt: Optional[float] = None,
                realtime: bool = False) -> None:
        dt = float(self.model.opt.timestep) if dt is None else float(dt)
        n = max(1, int(round(seconds / dt)))
        t0 = time.time()
        for k in range(n):
            self.step(dt)
            if realtime:
                target = t0 + (k + 1) * dt
                delay = target - time.time()
                if delay > 0:
                    time.sleep(delay)

    def wait_until_settled(self, timeout: float = 10.0,
                           dt: Optional[float] = None,
                           tol: float = 1e-3) -> bool:
        """Step until the active trajectory completes or `timeout` expires."""
        dt = float(self.model.opt.timestep) if dt is None else float(dt)
        deadline = time.time() + timeout
        while not self.fsm.is_settled():
            self.step(dt)
            if time.time() > deadline:
                return False
        # let the servo settle against the final target
        for _ in range(int(0.3 / dt)):
            self.step(dt)
        return True
