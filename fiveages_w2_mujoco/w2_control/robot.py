"""L2: command <-> state channel.

Wraps a MuJoCo model/data pair and exposes the same view the ROS2
`ros2_control` interfaces provided:

  * read joint position / velocity   (state interfaces)
  * write joint position target      (command interfaces)
  * joint limit clamp                (JointLimitsManager)

This is the replacement for `hardware_interface::LoanedCommandInterface`
plus `topic_based_ros2_control`. MuJoCo's `<position>` actuators are the
"servo" layer, so writing `ctrl` is all that is needed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import mujoco
import numpy as np

from .params import CONTROL_JOINTS, LEFT_ARM, RIGHT_ARM


@dataclass
class JointSpec:
    name: str
    qpos_adr: int
    dof_adr: int
    actuator_id: int
    lower: float
    upper: float


class RobotModel:
    """Thin, joint-name addressed view over MjModel / MjData."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData,
                 joint_names: Optional[Sequence[str]] = None) -> None:
        self.model = model
        self.data = data
        self.joint_names: List[str] = list(joint_names or CONTROL_JOINTS)
        self.joints: Dict[str, JointSpec] = {}
        self._hand_actuators: Dict[str, List[int]] = {"left": [], "right": []}

        missing = []
        for name in self.joint_names:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                missing.append(name)
                continue
            aid = self._actuator_for_joint(jid)
            lo, hi = model.jnt_range[jid]
            self.joints[name] = JointSpec(
                name=name,
                qpos_adr=int(model.jnt_qposadr[jid]),
                dof_adr=int(model.jnt_dofadr[jid]),
                actuator_id=aid,
                lower=float(lo),
                upper=float(hi),
            )
        if missing:
            raise RuntimeError(
                f"joints missing from MJCF: {missing[:5]}"
                + ("..." if len(missing) > 5 else "")
            )

        # Hand actuators are collected separately so they can stay open.
        for i in range(model.nu):
            aname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, i)
            if not aname:
                continue
            if aname.startswith("left_hand"):
                self._hand_actuators["left"].append(i)
            elif aname.startswith("right_hand"):
                self._hand_actuators["right"].append(i)

        self._home_ctrl = np.array(
            [self.joints[n].actuator_id for n in self.joint_names], dtype=int
        )

    # ---------------------------------------------------------------- lookup
    def _actuator_for_joint(self, jid: int) -> int:
        for aid in range(self.model.nu):
            if int(self.model.actuator_trnid[aid, 0]) == jid:
                return aid
        raise RuntimeError(
            f"no actuator drives joint {mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_JOINT, jid)}"
        )

    @property
    def n_joints(self) -> int:
        return len(self.joint_names)

    # ------------------------------------------------------------- L2 state
    def positions(self) -> np.ndarray:
        """Current joint angles in CONTROL_JOINTS order."""
        return np.array(
            [self.data.qpos[self.joints[n].qpos_adr] for n in self.joint_names],
            dtype=float,
        )

    def velocities(self) -> np.ndarray:
        return np.array(
            [self.data.qvel[self.joints[n].dof_adr] for n in self.joint_names],
            dtype=float,
        )

    def limits(self) -> tuple[np.ndarray, np.ndarray]:
        lo = np.array([self.joints[n].lower for n in self.joint_names])
        hi = np.array([self.joints[n].upper for n in self.joint_names])
        return lo, hi

    def clamp(self, q: Sequence[float]) -> np.ndarray:
        lo, hi = self.limits()
        return np.clip(np.asarray(q, dtype=float), lo, hi)

    # ----------------------------------------------------------- L2 command
    def set_positions(self, q: Sequence[float]) -> None:
        """Write a joint position command (clamped) to the position actuators."""
        qc = self.clamp(q)
        for i, name in enumerate(self.joint_names):
            self.data.ctrl[self.joints[name].actuator_id] = qc[i]

    def hold_hands(self, left: float = 0.0, right: float = 0.0) -> None:
        """Keep the dexterous hands open (they are not part of the FSM)."""
        for aid in self._hand_actuators["left"]:
            self.data.ctrl[aid] = left
        for aid in self._hand_actuators["right"]:
            self.data.ctrl[aid] = right

    # ------------------------------------------------------------ kinematics
    def body_id(self, name: str) -> int:
        bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid < 0:
            raise RuntimeError(f"body {name!r} not found")
        return bid

    def body_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """(position, rotation matrix) of a body in world frame."""
        bid = self.body_id(name)
        return self.data.xpos[bid].copy(), self.data.xmat[bid].reshape(3, 3).copy()

    def body_pose_of_body(self, bid: int) -> tuple[np.ndarray, np.ndarray]:
        return self.data.xpos[bid].copy(), self.data.xmat[bid].reshape(3, 3).copy()

    # ------------------------------------------------------- gravity (optional)
    def gravity_torque(self) -> np.ndarray:
        """Bias forces (gravity + Coriolis) for the controlled joints.

        `qfrc_bias` is only valid right after a position/velocity update, so call
        this immediately before using the value.
        """
        return np.array(
            [self.data.qfrc_bias[self.joints[n].dof_adr] for n in self.joint_names]
        )

    def apply_gravity_compensation(self) -> None:
        """Feed the gravity/Coriolis bias forward through `qfrc_applied`.

        A real robot's servo loop closes this with model-based feed-forward;
        MuJoCo's `<position>` actuator alone leaves a steady-state droop of
        tau_gravity / kp (several tenths of a radian on a heavy arm). Adding the
        bias to `qfrc_applied` removes it without touching the MJCF.
        """
        mujoco.mj_forward(self.model, self.data)
        self.data.qfrc_applied[:] = 0.0
        for name in self.joint_names:
            dof = self.joints[name].dof_adr
            self.data.qfrc_applied[dof] = self.data.qfrc_bias[dof]

    # ----------------------------------------------------------------- utils
    def arm_slice(self, side: str) -> slice:
        if side == "left":
            return slice(6, 13) if self.joint_names == CONTROL_JOINTS else slice(0, 7)
        if side == "right":
            return slice(13, 20) if self.joint_names == CONTROL_JOINTS else slice(0, 7)
        raise ValueError(side)

    def step(self, n: int = 1) -> None:
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)

    def forward(self) -> None:
        mujoco.mj_forward(self.model, self.data)
