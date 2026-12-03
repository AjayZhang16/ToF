"""MuJoCo physics driver: freeze robot pose, simulate cup, optional latch."""

from __future__ import annotations

from typing import Sequence

import mujoco
import numpy as np

from hand_grip import RIGHT_HAND_JOINTS, RightHandGrip


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def _rot_apply(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = np.array([0.0, v[0], v[1], v[2]], dtype=np.float64)
    return _quat_mul(_quat_mul(q, qv), _quat_conj(q))[1:]


class MujocoPhysicsDriver:
    """Keep the robot at commanded joint angles; only the cup integrates physics.

    Body / left arm / head / etc. are pinned to the pose captured at init
    (the kinematic pose before mj_step was enabled). Right arm + fingers track
    MPC / grip commands. Cup freejoint is stepped by MuJoCo (and may latch).
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        hand: RightHandGrip,
        arm_joints: Sequence[str],
        *,
        hand_body: str = "right_hand_hand_base",
        cup_body: str = "cup",
        latch_dist: float = 0.14,
        latch_grip: float = 0.40,
        release_grip: float = 0.20,
        hand_kp: float = 200.0,
        hold_kp: float = 5000.0,
    ) -> None:
        self.model = model
        self.hand = hand
        self.latch_dist = float(latch_dist)
        self.latch_grip = float(latch_grip)
        self.release_grip = float(release_grip)
        self.latched = False
        self._rel_pos = np.zeros(3, dtype=np.float64)
        self._rel_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        self.arm_act: list[int] = []
        self.arm_qadr: list[int] = []
        self.arm_dofadr: list[int] = []
        for name in arm_joints:
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if aid < 0 or jid < 0:
                raise KeyError(f"arm actuator/joint missing: {name}")
            self.arm_act.append(int(aid))
            self.arm_qadr.append(int(model.jnt_qposadr[jid]))
            self.arm_dofadr.append(int(model.jnt_dofadr[jid]))

        self.hand_act: list[int] = []
        self.hand_qadr: list[int] = []
        self.hand_dofadr: list[int] = []
        for name in RIGHT_HAND_JOINTS:
            aid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, name)
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if aid < 0 or jid < 0:
                raise KeyError(f"hand actuator/joint missing: {name}")
            self.hand_act.append(int(aid))
            self.hand_qadr.append(int(model.jnt_qposadr[jid]))
            self.hand_dofadr.append(int(model.jnt_dofadr[jid]))
            model.actuator_gainprm[aid, 0] = float(hand_kp)

        # Hold joints = everything actuated except right arm + right hand
        self.hold_act: list[int] = []
        self.hold_qadr: list[int] = []
        self.hold_dofadr: list[int] = []
        cmd = set(self.arm_act + self.hand_act)
        for aid in range(model.nu):
            if aid in cmd:
                continue
            jid = int(model.actuator_trnid[aid, 0])
            if jid < 0:
                continue
            self.hold_act.append(int(aid))
            self.hold_qadr.append(int(model.jnt_qposadr[jid]))
            self.hold_dofadr.append(int(model.jnt_dofadr[jid]))
            model.actuator_gainprm[aid, 0] = float(hold_kp)

        # Fixed hold angles (set via capture_hold_pose)
        self.hold_q = np.zeros(len(self.hold_qadr), dtype=np.float64)

        self.hand_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, hand_body)
        self.cup_bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, cup_body)
        self.cup_jnt = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "cup_free")
        if self.hand_bid < 0:
            raise KeyError(f"body not found: {hand_body}")
        self.has_cup = self.cup_bid >= 0 and self.cup_jnt >= 0
        self.cup_qadr = int(model.jnt_qposadr[self.cup_jnt]) if self.has_cup else -1
        self.cup_dofadr = int(model.jnt_dofadr[self.cup_jnt]) if self.has_cup else -1
        # 用掌心+指尖最近点判定，避免只看 hand_base 过远抓不上
        prox_names = (
            hand_body,
            "right_hand_thumb_distal",
            "right_hand_index_distal",
            "right_hand_middle_distal",
            "right_hand_ring_distal",
            "right_hand_pinky_distal",
            "right_tcp",
        )
        self.prox_bids = [
            int(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n))
            for n in prox_names
            if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) >= 0
        ]
        # freejoint qpos: pos(3) + quat(4); filled by capture_cup_pose / after settle
        # 默认横放轴沿 +Y（绕 X -90°）；实际以 capture_cup_pose 落稳后为准
        s2 = float(np.sqrt(0.5))
        self._cup_home = np.array(
            [0.50, -0.55, 1.050, s2, -s2, 0.0, 0.0], dtype=np.float64
        )

    def _min_hand_cup_dist(self, data: mujoco.MjData) -> float:
        p_c = data.xpos[self.cup_bid]
        best = float("inf")
        for bid in self.prox_bids:
            d = float(np.linalg.norm(data.xpos[bid] - p_c))
            if d < best:
                best = d
        return best


    def capture_cup_pose(self, data: mujoco.MjData) -> None:
        """Remember current cup freejoint pose as the reset target."""
        if not self.has_cup:
            return
        adr = self.cup_qadr
        self._cup_home = np.asarray(data.qpos[adr : adr + 7], dtype=np.float64).copy()

    def reset_cup(self, data: mujoco.MjData) -> None:
        """Put cup back to home pose, clear latch and velocities."""
        if not self.has_cup:
            return
        self.latched = False
        adr = self.cup_qadr
        data.qpos[adr : adr + 7] = self._cup_home
        data.qvel[self.cup_dofadr : self.cup_dofadr + 6] = 0.0
        mujoco.mj_forward(self.model, data)

    def capture_hold_pose(self, data: mujoco.MjData) -> None:
        """Snapshot current angles as the frozen pose for non-arm/hand joints."""
        for i, adr in enumerate(self.hold_qadr):
            self.hold_q[i] = float(data.qpos[adr])
        for aid, q in zip(self.hold_act, self.hold_q):
            data.ctrl[aid] = float(q)

    def apply_targets(self, data: mujoco.MjData, q_arm: np.ndarray) -> None:
        q_arm = np.asarray(q_arm, dtype=np.float64).reshape(-1)
        for aid, q in zip(self.arm_act, q_arm):
            data.ctrl[aid] = float(q)
        for aid, q in zip(self.hand_act, self.hand._target):
            data.ctrl[aid] = float(q)
        for aid, q in zip(self.hold_act, self.hold_q):
            data.ctrl[aid] = float(q)

    def _pin_robot(self, data: mujoco.MjData, q_arm: np.ndarray) -> None:
        """Hard-set robot joints so gravity cannot collapse the posture."""
        q_arm = np.asarray(q_arm, dtype=np.float64).reshape(-1)
        for adr, q in zip(self.hold_qadr, self.hold_q):
            data.qpos[adr] = float(q)
        for dof in self.hold_dofadr:
            data.qvel[dof] = 0.0

        for adr, q in zip(self.arm_qadr, q_arm):
            data.qpos[adr] = float(q)
        for dof in self.arm_dofadr:
            data.qvel[dof] = 0.0

        for adr, q in zip(self.hand_qadr, self.hand._target):
            data.qpos[adr] = float(q)
        for dof in self.hand_dofadr:
            data.qvel[dof] = 0.0

    def read_arm_q(self, data: mujoco.MjData) -> np.ndarray:
        return np.array([data.qpos[a] for a in self.arm_qadr], dtype=np.float32)

    def step(
        self,
        data: mujoco.MjData,
        q_arm: np.ndarray,
        n_steps: int = 1,
        *,
        latch: bool = True,
    ) -> None:
        q_arm = np.asarray(q_arm, dtype=np.float64).reshape(-1)
        self.apply_targets(data, q_arm)
        n = max(1, int(n_steps))
        for _ in range(n):
            # Pin before step so contacts see the commanded robot pose
            self._pin_robot(data, q_arm)
            mujoco.mj_forward(self.model, data)
            mujoco.mj_step(self.model, data)
            # Pin again after step (PD alone is not enough vs gravity/contact)
            self._pin_robot(data, q_arm)
            if latch and self.has_cup:
                self._update_cup_latch(data)
            else:
                mujoco.mj_forward(self.model, data)

    def _update_cup_latch(self, data: mujoco.MjData) -> None:
        grip = float(self.hand.amount)
        if grip < self.release_grip:
            self.latched = False
            mujoco.mj_forward(self.model, data)
            return

        p_h = data.xpos[self.hand_bid].astype(np.float64)
        q_h = data.xquat[self.hand_bid].astype(np.float64)
        p_c = data.xpos[self.cup_bid].astype(np.float64)
        q_c = data.xquat[self.cup_bid].astype(np.float64)

        if not self.latched:
            if grip < self.latch_grip:
                mujoco.mj_forward(self.model, data)
                return
            if self._min_hand_cup_dist(data) > self.latch_dist:
                mujoco.mj_forward(self.model, data)
                return
            q_h_inv = _quat_conj(q_h)
            self._rel_pos = _rot_apply(q_h_inv, p_c - p_h)
            self._rel_quat = _quat_mul(q_h_inv, q_c)
            self.latched = True

        p_w = p_h + _rot_apply(q_h, self._rel_pos)
        q_w = _quat_mul(q_h, self._rel_quat)
        adr = self.cup_qadr
        data.qpos[adr : adr + 3] = p_w
        data.qpos[adr + 3 : adr + 7] = q_w
        data.qvel[self.cup_dofadr : self.cup_dofadr + 6] = 0.0
        mujoco.mj_forward(self.model, data)
