"""场景4：自写零空间避障控制器。

控制律::

    ẋ_task = Kp * (p_hold - p_now)                 # 固定姿态时追加基座系角速度
    q̇_task = J⁺ @ ẋ_task                           # 位置 3 行 / 位姿 6 行
    q̇_avoid = Σ J_sphereᵀ @ v_push                  # 次任务：球–障碍推斥
    q̇ = q̇_task + (I - J⁺ J) @ q̇_avoid               # 零空间投影
    q ← q + q̇ * dt
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

ARM_JOINTS = [f"right_joint{i}" for i in range(1, 8)]
TCP_BODY = "right_tcp"


class NullspaceAlgorithm(Protocol):
    def reset(self, q: np.ndarray, tcp_pos_b: np.ndarray, tcp_quat_b: np.ndarray) -> None: ...

    def update_scene(self, scene_cuboids: list) -> None: ...

    def step(
        self,
        q_meas: np.ndarray,
        tcp_pos_b: np.ndarray,
        tcp_quat_b: np.ndarray,
        *,
        scene_cuboids: list | None = None,
    ) -> np.ndarray: ...


def _quat_wxyz_to_R(q: np.ndarray) -> np.ndarray:
    w, x, y, z = [float(v) for v in np.asarray(q, dtype=np.float64).reshape(4)]
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _point_obb_distance_normal(
    p: np.ndarray, center: np.ndarray, half: np.ndarray, R: np.ndarray
) -> tuple[float, np.ndarray]:
    """点到 OBB 的有符号距离与外法向（与 p/center 同坐标系）。

    外侧 dist>0，内侧 dist<0；normal 指向「离开盒子」一侧。
    """
    pl = R.T @ (p - center)
    half = np.asarray(half, dtype=np.float64).reshape(3)
    closest_local = np.clip(pl, -half, half)
    delta = pl - closest_local
    dist_out = float(np.linalg.norm(delta))
    if dist_out > 1e-9:
        n_local = delta / dist_out
        dist = dist_out
    else:
        # 在表面或内部：取离表面最近的轴向
        q = np.abs(pl) - half
        i = int(np.argmax(q))  # 内部时 q 全负，argmax=最浅穿透轴
        dist = float(q[i])
        n_local = np.zeros(3, dtype=np.float64)
        n_local[i] = 1.0 if pl[i] >= 0.0 else -1.0
    n = R @ n_local
    n_norm = float(np.linalg.norm(n))
    if n_norm > 1e-12:
        n = n / n_norm
    return dist, n


def _cuboid_skip(c) -> bool:
    name = str(getattr(c, "name", ""))
    if name == "floor":
        return True
    dims = [float(x) for x in list(c.dims)[:3]]
    if name.startswith("slot_") and max(dims) <= 0.002:
        return True
    return False


@dataclass
class CustomNullspaceAlgorithm:
    """固定 TCP 位置或完整位姿 + 零空间避障（球–cuboid 推斥）。"""

    dt: float = 0.03
    activation: float = 0.08
    kp_pos: float = 4.0
    damp: float = 1e-3
    # 每拍关节增量上限（放宽后躲障更跟得上）
    max_dq: float = 0.22
    # 推斥基础增益 [m/s]：再乘距离平滑权重
    avoid_gain: float = 4.5
    # 次任务关节速度范数上限
    max_qdot_avoid: float = 3.5
    # 穿透（clearance<0）时额外增益倍数
    penetrate_boost: float = 1.5
    fix_orientation: bool = False
    kp_rot: float = 4.0

    hold_pos_b: np.ndarray | None = field(default=None, init=False)
    hold_quat_b: np.ndarray | None = field(default=None, init=False)
    _step_i: int = field(default=0, init=False)
    _detail: str = field(default="stub", init=False)
    _scene: list = field(default_factory=list, init=False)

    _model: Any = field(default=None, init=False, repr=False)
    _data: Any = field(default=None, init=False, repr=False)
    _tcp_bid: int = field(default=-1, init=False)
    _dof_cols: list[int] = field(default_factory=list, init=False)
    _qadrs: list[int] = field(default_factory=list, init=False)
    _limits: list[tuple[float, float]] = field(default_factory=list, init=False)
    # (body_id, center_local, radius)
    _spheres: list[tuple[int, np.ndarray, float]] = field(
        default_factory=list, init=False, repr=False
    )
    _R_wb: np.ndarray = field(
        default_factory=lambda: np.eye(3, dtype=np.float64), init=False
    )
    _p_wb: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64), init=False
    )
    _last_J: np.ndarray | None = field(default=None, init=False, repr=False)
    _last_err: float = field(default=0.0, init=False)
    _last_min_clear: float = field(default=1e9, init=False)
    _last_n_push: int = field(default=0, init=False)

    def bind_mujoco(self, model, data) -> None:
        """注入 MuJoCo，解析右臂关节与碰撞球。"""
        import mujoco

        self._model = model
        self._data = data
        self._tcp_bid = int(
            mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, TCP_BODY)
        )
        cols: list[int] = []
        qadrs: list[int] = []
        limits: list[tuple[float, float]] = []
        for name in ARM_JOINTS:
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            if jid < 0:
                raise RuntimeError(f"找不到关节 {name}")
            cols.append(int(model.jnt_dofadr[jid]))
            qadrs.append(int(model.jnt_qposadr[jid]))
            lo, hi = map(float, model.jnt_range[jid])
            if lo >= hi:
                lo, hi = -float(np.pi), float(np.pi)
            limits.append((lo, hi))
        self._dof_cols = cols
        self._qadrs = qadrs
        self._limits = limits
        try:
            from obstacles import load_arm_collision_spheres
            from robot import RIGHT_ARM_YML

            self._spheres = list(load_arm_collision_spheres(model, RIGHT_ARM_YML))
        except Exception as exc:  # noqa: BLE001
            self._spheres = []
            print(f"[nullspace_custom] 加载碰撞球失败: {exc}")

    def set_base_pose(self, R_wb: np.ndarray, p_wb: np.ndarray) -> None:
        self._R_wb = np.asarray(R_wb, dtype=np.float64).reshape(3, 3).copy()
        self._p_wb = np.asarray(p_wb, dtype=np.float64).reshape(3).copy()

    def reset(
        self, q: np.ndarray, tcp_pos_b: np.ndarray, tcp_quat_b: np.ndarray
    ) -> None:
        del q
        self.hold_pos_b = np.asarray(tcp_pos_b, dtype=np.float64).reshape(3).copy()
        self.hold_quat_b = np.asarray(tcp_quat_b, dtype=np.float64).reshape(4).copy()
        self._step_i = 0
        self._last_err = 0.0
        self._last_min_clear = 1e9
        self._last_n_push = 0
        self._detail = (
            f"ready spheres={len(self._spheres)} act={self.activation*100:.0f}cm"
        )

    def update_scene(self, scene_cuboids: list) -> None:
        self._scene = list(scene_cuboids)

    def _sync_q_to_data(self, q: np.ndarray) -> None:
        import mujoco

        assert self._model is not None and self._data is not None
        for i, qadr in enumerate(self._qadrs):
            self._data.qpos[qadr] = float(q[i])
        mujoco.mj_forward(self._model, self._data)

    def _position_jacobian_base(self, body_id: int, point_world: np.ndarray) -> np.ndarray:
        """点 point_world 对右臂 7 关节的位置雅可比，行在基座系。"""
        import mujoco

        assert self._model is not None and self._data is not None
        jacp = np.zeros((3, self._model.nv), dtype=np.float64)
        mujoco.mj_jac(
            self._model,
            self._data,
            jacp,
            None,
            np.asarray(point_world, dtype=np.float64).reshape(3),
            int(body_id),
        )
        J_w = jacp[:, self._dof_cols]
        return np.asarray(self._R_wb.T @ J_w, dtype=np.float64)

    def _tcp_jacobian_base(self) -> np.ndarray:
        import mujoco

        assert self._model is not None and self._data is not None
        jacp = np.zeros((3, self._model.nv), dtype=np.float64)
        jacr = np.zeros_like(jacp) if self.fix_orientation else None
        mujoco.mj_jacBody(self._model, self._data, jacp, jacr, self._tcp_bid)
        J = self._R_wb.T @ jacp[:, self._dof_cols]
        if jacr is not None:
            J = np.vstack((J, self._R_wb.T @ jacr[:, self._dof_cols]))
        return J

    def _orientation_error_base(self, tcp_quat_b: np.ndarray) -> np.ndarray:
        import mujoco

        assert self.hold_quat_b is not None
        current = np.asarray(tcp_quat_b, dtype=np.float64).reshape(4)
        # mju_subQuat 给出当前 TCP 局部系的最短旋转向量，转到与角雅可比相同的基座系。
        local = np.empty(3, dtype=np.float64)
        mujoco.mju_subQuat(local, self.hold_quat_b, current)
        return _quat_wxyz_to_R(current) @ local

    @staticmethod
    def _damped_pinv(J: np.ndarray, damp: float) -> np.ndarray:
        eye = np.eye(J.shape[0], dtype=np.float64)
        return J.T @ np.linalg.solve(J @ J.T + float(damp) * eye, eye)

    def _clip_q(self, q: np.ndarray) -> np.ndarray:
        out = np.asarray(q, dtype=np.float32).reshape(-1).copy()
        for i, (lo, hi) in enumerate(self._limits):
            out[i] = float(np.clip(out[i], lo, hi))
        return out

    def _compute_q_dot_avoid(self) -> np.ndarray:
        """第二步：球–障碍推斥 → 关节空间 q̇_avoid（投影前）。"""
        assert self._model is not None and self._data is not None
        q_dot = np.zeros(7, dtype=np.float64)
        if not self._spheres or not self._scene:
            self._last_min_clear = 1e9
            self._last_n_push = 0
            return q_dot

        act = float(self.activation)
        gain = float(self.avoid_gain)
        min_clear = 1e9
        n_push = 0
        data = self._data

        for bid, center_l, radius in self._spheres:
            R_body = data.xmat[bid].reshape(3, 3)
            p_w = data.xpos[bid] + R_body @ np.asarray(center_l, dtype=np.float64)
            p_b = self._R_wb.T @ (p_w - self._p_wb)
            J_s = self._position_jacobian_base(int(bid), p_w)  # (3, 7)

            for cub in self._scene:
                if _cuboid_skip(cub):
                    continue
                pose = [float(x) for x in list(cub.pose)[:7]]
                dims = np.asarray(list(cub.dims)[:3], dtype=np.float64)
                if dims.min() <= 0:
                    continue
                center = np.asarray(pose[:3], dtype=np.float64)
                R_box = _quat_wxyz_to_R(pose[3:7])
                half = 0.5 * dims
                dist, n_hat = _point_obb_distance_normal(p_b, center, half, R_box)
                clearance = float(dist - float(radius))
                if clearance < min_clear:
                    min_clear = clearance
                if clearance >= act:
                    continue
                # 距离平滑衰减：边界≈0，贴上/穿透→1（smoothstep，近处更快）
                u = float(
                    np.clip((act - clearance) / max(act, 1e-6), 0.0, 1.0)
                )
                w = u * u * (3.0 - 2.0 * u)  # smoothstep
                # 再平方一次：更靠近时加速更明显
                w = w * w
                mag = gain * w
                if clearance < 0.0:
                    mag *= 1.0 + float(self.penetrate_boost) * min(
                        (-clearance) / max(act, 1e-6), 2.0
                    )
                v_push = mag * n_hat  # 基座系笛卡尔速度
                q_dot += J_s.T @ v_push
                n_push += 1

        self._last_min_clear = min_clear
        self._last_n_push = n_push
        nrm = float(np.linalg.norm(q_dot))
        lim = float(self.max_qdot_avoid)
        if nrm > lim and nrm > 1e-12:
            q_dot *= lim / nrm
        return q_dot

    def step(
        self,
        q_meas: np.ndarray,
        tcp_pos_b: np.ndarray,
        tcp_quat_b: np.ndarray,
        *,
        scene_cuboids: list | None = None,
    ) -> np.ndarray:
        if scene_cuboids is not None:
            self.update_scene(scene_cuboids)
        self._step_i += 1

        q = np.asarray(q_meas, dtype=np.float64).reshape(-1).copy()
        p_now = np.asarray(tcp_pos_b, dtype=np.float64).reshape(3)
        n_obs = len(self._scene)

        if self._model is None or self._data is None or self.hold_pos_b is None:
            self._detail = "未 bind_mujoco / 无 hold"
            return q.astype(np.float32)

        self._sync_q_to_data(q)

        # --- 主任务：始终固定 XYZ，可选固定启动时的姿态 ---
        err = self.hold_pos_b - p_now
        self._last_err = float(np.linalg.norm(err))
        x_dot = float(self.kp_pos) * err
        rot_detail = ""
        if self.fix_orientation:
            rot_err = self._orientation_error_base(tcp_quat_b)
            x_dot = np.concatenate((x_dot, self.kp_rot * rot_err))
            rot_detail = f"rot_err={np.degrees(np.linalg.norm(rot_err)):.3f}°  "
        J = self._tcp_jacobian_base()
        self._last_J = J
        J_pinv = self._damped_pinv(J, float(self.damp))
        q_dot_task = J_pinv @ x_dot

        # --- 次任务：避障 + 零空间投影 ---
        q_dot_avoid = self._compute_q_dot_avoid()
        # 固定姿态时只对主任务纠偏使用阻尼，避免阻尼让推斥速度泄漏到位姿任务。
        projection_pinv = np.linalg.pinv(J) if self.fix_orientation else J_pinv
        N = np.eye(7, dtype=np.float64) - projection_pinv @ J
        q_dot = q_dot_task + N @ q_dot_avoid

        dq = q_dot * float(self.dt)
        n_dq = float(np.linalg.norm(dq))
        if n_dq > float(self.max_dq) and n_dq > 1e-12:
            dq *= float(self.max_dq) / n_dq

        q_new = self._clip_q(q + dq)
        clear_mm = (
            self._last_min_clear * 1000.0
            if self._last_min_clear < 1e8
            else float("nan")
        )
        self._detail = (
            f"err={self._last_err*1000:.1f}mm  {rot_detail}"
            f"clear={clear_mm:.0f}mm  push={self._last_n_push}  "
            f"|dq|={float(np.linalg.norm(dq)):.4f}  obs={n_obs}"
        )
        return q_new.astype(np.float32)

    @property
    def detail(self) -> str:
        return self._detail


@dataclass
class NullspaceCustomController:
    """启停 + hold 缓存；每拍把「当前测量 TCP」交给算法。"""

    algorithm: Any | None = None
    active: bool = field(default=False, init=False)
    hold_tcp_pos_b: np.ndarray | None = field(default=None, init=False)
    hold_tcp_quat_b: np.ndarray | None = field(default=None, init=False)
    _step_i: int = field(default=0, init=False)
    _detail: str = field(default="", init=False)

    def start(
        self,
        q: np.ndarray,
        tcp_pos_b: np.ndarray,
        tcp_quat_b: np.ndarray,
        scene_cuboids: list | None = None,
    ) -> tuple[bool, str]:
        q = np.asarray(q, dtype=np.float32).reshape(-1)
        self.hold_tcp_pos_b = np.asarray(tcp_pos_b, dtype=np.float64).reshape(3).copy()
        self.hold_tcp_quat_b = np.asarray(tcp_quat_b, dtype=np.float64).reshape(4).copy()
        self.active = True
        self._step_i = 0
        if self.algorithm is not None:
            self.algorithm.reset(q, self.hold_tcp_pos_b, self.hold_tcp_quat_b)
            if scene_cuboids is not None:
                self.algorithm.update_scene(scene_cuboids)
            self._detail = "自定义零空间避障"
        else:
            self._detail = "algorithm=None（关节保持）"
        return True, self._detail

    def stop(self) -> None:
        self.active = False
        self._detail = "stopped"

    def update_scene(self, scene_cuboids: list) -> None:
        if self.algorithm is not None:
            self.algorithm.update_scene(scene_cuboids)

    def step(
        self,
        q_meas: np.ndarray,
        tcp_pos_b: np.ndarray,
        tcp_quat_b: np.ndarray,
        *,
        scene_cuboids: list | None = None,
    ) -> tuple[np.ndarray, str]:
        q_meas = np.asarray(q_meas, dtype=np.float32).reshape(-1)
        if not self.active:
            return q_meas.copy(), "idle"
        self._step_i += 1
        if self.algorithm is not None:
            q_cmd = np.asarray(
                self.algorithm.step(
                    q_meas,
                    tcp_pos_b,
                    tcp_quat_b,
                    scene_cuboids=scene_cuboids,
                ),
                dtype=np.float32,
            ).reshape(-1)
            self._detail = str(
                getattr(self.algorithm, "detail", None) or f"algo step={self._step_i}"
            )
            return q_cmd, self._detail
        return q_meas.copy(), f"stub hold step={self._step_i}"
