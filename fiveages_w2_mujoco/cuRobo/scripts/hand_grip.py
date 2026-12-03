"""Simple right-hand open / close for MuJoCo fiveages_w2 (kinematic qpos)."""

from __future__ import annotations

from typing import Sequence

import mujoco
import numpy as np

# Order matches fiveages_w2.xml position actuators.
RIGHT_HAND_JOINTS: tuple[str, ...] = (
    "right_hand_thumb_joint3",
    "right_hand_thumb_joint2",
    "right_hand_thumb_joint1",
    "right_hand_thumb_mcp",
    "right_hand_thumb_ip",
    "right_hand_index_joint",
    "right_hand_index_pip",
    "right_hand_index_dip",
    "right_hand_middle_joint",
    "right_hand_middle_pip",
    "right_hand_middle_dip",
    "right_hand_ring_joint",
    "right_hand_ring_pip",
    "right_hand_ring_dip",
    "right_hand_pinky_joint",
    "right_hand_pinky_pip",
    "right_hand_pinky_dip",
)

# Fractions of each joint's upper limit for a firm grasp (0=open, 1=full range).
# Thumb: oppose + curl; fingers: MCP/PIP/DIP curl.
_CLOSE_FRAC: dict[str, float] = {
    "right_hand_thumb_joint3": 0.55,
    "right_hand_thumb_joint2": 0.70,
    "right_hand_thumb_joint1": 0.90,
    "right_hand_thumb_mcp": 0.85,
    "right_hand_thumb_ip": 0.80,
    "right_hand_index_joint": 0.75,
    "right_hand_index_pip": 0.80,
    "right_hand_index_dip": 0.70,
    "right_hand_middle_joint": 0.75,
    "right_hand_middle_pip": 0.80,
    "right_hand_middle_dip": 0.70,
    "right_hand_ring_joint": 0.75,
    "right_hand_ring_pip": 0.80,
    "right_hand_ring_dip": 0.70,
    "right_hand_pinky_joint": 0.70,
    "right_hand_pinky_pip": 0.75,
    "right_hand_pinky_dip": 0.65,
}


class RightHandGrip:
    """Kinematic open/close for the right hand (writes qpos each apply)."""

    def __init__(
        self,
        model: mujoco.MjModel,
        joint_names: Sequence[str] = RIGHT_HAND_JOINTS,
    ) -> None:
        self.qadr: list[int] = []
        self.lo: list[float] = []
        self.hi: list[float] = []
        self.names: list[str] = []
        for name in joint_names:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise KeyError(f"joint not found: {name}")
            self.names.append(name)
            self.qadr.append(int(model.jnt_qposadr[jid]))
            lo, hi = model.jnt_range[jid]
            self.lo.append(float(lo))
            self.hi.append(float(hi))
        self._amount = 0.0  # 0=open, 1=closed
        self._target = np.zeros(len(self.names), dtype=np.float64)
        self.set_amount(0.0)

    @property
    def amount(self) -> float:
        return float(self._amount)

    def set_amount(self, amount: float) -> None:
        """amount in [0, 1]: 0 open, 1 full close pose."""
        a = float(np.clip(amount, 0.0, 1.0))
        self._amount = a
        for i, name in enumerate(self.names):
            frac = float(_CLOSE_FRAC.get(name, 0.75)) * a
            self._target[i] = self.lo[i] + frac * (self.hi[i] - self.lo[i])

    def open(self) -> None:
        self.set_amount(0.0)

    def close(self, amount: float = 1.0) -> None:
        self.set_amount(amount)

    def apply(self, data: mujoco.MjData) -> None:
        for adr, q in zip(self.qadr, self._target):
            data.qpos[adr] = q
