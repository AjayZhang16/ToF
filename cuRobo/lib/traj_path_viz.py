"""Viser 上显示规划关节轨迹对应的 TCP 世界系折线。"""

from __future__ import annotations

from typing import Sequence

import mujoco
import numpy as np


def remaining_tcp_path_world(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    q_traj: np.ndarray,
    arm_joints: Sequence[str],
    tcp_body: str = "right_tcp",
    *,
    q_meas: np.ndarray | None = None,
    start_index: int = 0,
    prepend_tcp: bool = True,
    max_pts: int = 80,
) -> np.ndarray:
    """剩余关节轨迹 → TCP 世界折线；可选把当前 TCP 钉在起点。

    用 q_meas（或 start_index）对齐进度，实现「轨迹起点跟随末端」。
    """
    q_traj = np.asarray(q_traj, dtype=np.float64)
    if q_traj.ndim != 2 or len(q_traj) == 0:
        return np.zeros((0, 3), dtype=np.float64)

    i0 = max(0, min(int(start_index), len(q_traj) - 1))
    rem = q_traj[i0:]
    if q_meas is not None and len(rem) > 0:
        q = np.asarray(q_meas, dtype=np.float64).reshape(1, -1)
        if q.shape[1] == rem.shape[1]:
            i0 = i0 + int(np.argmin(np.linalg.norm(rem - q, axis=1)))
            rem = q_traj[i0:]
    if len(rem) == 0:
        return np.zeros((0, 3), dtype=np.float64)

    stride = max(1, len(rem) // max(1, int(max_pts)))
    pts = joint_traj_to_tcp_world(
        model,
        data,
        rem,
        arm_joints,
        tcp_body,
        stride=stride,
        max_pts=int(max_pts),
    )
    if not prepend_tcp:
        return pts

    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, tcp_body)
    if tcp_id < 0:
        return pts
    p_tcp = np.asarray(data.xpos[tcp_id], dtype=np.float64).reshape(1, 3)
    if len(pts) == 0:
        return p_tcp
    # 丢掉与当前 TCP 几乎重合的首点，避免双点堆叠
    if np.linalg.norm(pts[0] - p_tcp[0]) < 0.008:
        pts = pts[1:]
    if len(pts) == 0:
        return p_tcp
    return np.vstack([p_tcp, pts])


def joint_traj_to_tcp_world(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    q_traj: np.ndarray,
    arm_joints: Sequence[str],
    tcp_body: str = "right_tcp",
    *,
    stride: int = 1,
    max_pts: int = 80,
) -> np.ndarray:
    """对关节轨迹做 MuJoCo FK，返回 TCP 世界坐标 (N,3)。不永久改动 data。"""
    q_traj = np.asarray(q_traj, dtype=np.float64)
    if q_traj.ndim != 2 or len(q_traj) == 0:
        return np.zeros((0, 3), dtype=np.float64)

    tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, tcp_body)
    if tcp_id < 0:
        return np.zeros((0, 3), dtype=np.float64)

    qadrs: list[int] = []
    for name in arm_joints:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if jid < 0:
            return np.zeros((0, 3), dtype=np.float64)
        qadrs.append(int(model.jnt_qposadr[jid]))

    stride = max(1, int(stride))
    idx = np.arange(0, len(q_traj), stride, dtype=np.int64)
    if len(idx) > int(max_pts):
        idx = np.linspace(0, len(q_traj) - 1, int(max_pts)).astype(np.int64)
    if int(idx[-1]) != len(q_traj) - 1:
        idx = np.append(idx, len(q_traj) - 1)

    qpos_bak = np.asarray(data.qpos, dtype=np.float64).copy()
    qvel_bak = np.asarray(data.qvel, dtype=np.float64).copy()
    pts = np.empty((len(idx), 3), dtype=np.float64)
    try:
        for i, t in enumerate(idx):
            q = q_traj[int(t)]
            for adr, qi in zip(qadrs, q):
                data.qpos[adr] = float(qi)
            mujoco.mj_forward(model, data)
            pts[i] = np.asarray(data.xpos[tcp_id], dtype=np.float64)
    finally:
        data.qpos[:] = qpos_bak
        data.qvel[:] = qvel_bak
        mujoco.mj_forward(model, data)
    return pts


def _interp_along_polyline(pts: np.ndarray, s: float, cum: np.ndarray) -> np.ndarray:
    """弧长 s 处的点（cum 为累计弧长，cum[0]=0）。"""
    if s <= 0.0:
        return pts[0].copy()
    total = float(cum[-1])
    if s >= total:
        return pts[-1].copy()
    i = int(np.searchsorted(cum, s, side="right") - 1)
    i = max(0, min(i, len(pts) - 2))
    seg = float(cum[i + 1] - cum[i])
    t = 0.0 if seg <= 1e-12 else (s - float(cum[i])) / seg
    return (1.0 - t) * pts[i] + t * pts[i + 1]


def path_to_dotted_segments(
    pts_w: np.ndarray,
    *,
    dot_len: float = 0.006,
    gap_near: float = 0.018,
    gap_far: float = 0.12,
    gap_power: float = 1.25,
) -> np.ndarray:
    """折线 → 点线段 (N,2,3)；短划近似圆点，近密远疏。"""
    pts = np.asarray(pts_w, dtype=np.float64).reshape(-1, 3)
    if len(pts) < 2:
        return np.zeros((0, 2, 3), dtype=np.float32)

    diffs = np.diff(pts, axis=0)
    seg_lens = np.linalg.norm(diffs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = float(cum[-1])
    if total < 1e-6:
        return np.zeros((0, 2, 3), dtype=np.float32)

    dash = max(1e-4, float(dot_len))
    g0 = max(0.0, float(gap_near))
    g1 = max(g0, float(gap_far))
    pwr = max(0.1, float(gap_power))

    segs: list[np.ndarray] = []
    s = 0.0
    guard = 0
    max_seg = max(8, int(total / max(dash * 0.25, 1e-4)) + 4)
    while s < total - 1e-9 and guard < max_seg:
        guard += 1
        u = min(1.0, s / total)
        gap = g0 + (g1 - g0) * (u**pwr)
        s1 = min(total, s + dash)
        if s1 - s >= 1e-4:
            a = _interp_along_polyline(pts, s, cum)
            b = _interp_along_polyline(pts, s1, cum)
            segs.append(np.stack([a, b], axis=0))
        s = s1 + gap
        if gap <= 1e-9 and dash <= 1e-9:
            break

    if not segs:
        return np.zeros((0, 2, 3), dtype=np.float32)
    return np.stack(segs, axis=0).astype(np.float32)


class TrajectoryPathViz:
    """规划 TCP 路径：红色点线；近密远疏。"""

    def __init__(
        self,
        server,
        *,
        name: str = "/plan/tcp_path",
        color=(255, 48, 48),
        line_width: float = 5.0,
        dash_len: float = 0.006,
        gap_near: float = 0.018,
        gap_far: float = 0.12,
    ) -> None:
        self._server = server
        self._name = name
        self._color = tuple(int(c) for c in color)
        self._line_width = float(line_width)
        self._dash_len = float(dash_len)
        self._gap_near = float(gap_near)
        self._gap_far = float(gap_far)
        self._handle = None
        self.visible = True
        self._pts = np.zeros((0, 3), dtype=np.float64)

    def clear(self) -> None:
        self._pts = np.zeros((0, 3), dtype=np.float64)
        if self._handle is not None:
            try:
                self._handle.visible = False
            except Exception:  # noqa: BLE001
                pass

    def set_visible(self, visible: bool) -> None:
        self.visible = bool(visible)
        if self._handle is not None:
            try:
                self._handle.visible = self.visible and len(self._pts) >= 2
            except Exception:  # noqa: BLE001
                pass

    def _segments(self, pts: np.ndarray) -> np.ndarray:
        return path_to_dotted_segments(
            pts,
            dot_len=self._dash_len,
            gap_near=self._gap_near,
            gap_far=self._gap_far,
        )

    def _create(self, segs: np.ndarray):
        return self._server.scene.add_line_segments(
            self._name,
            points=segs,
            colors=np.asarray(self._color, dtype=np.uint8),
            thickness=self._line_width,
            thickness_units="screen",
        )

    def set_path(self, pts_w: np.ndarray) -> None:
        pts = np.asarray(pts_w, dtype=np.float64).reshape(-1, 3)
        if len(pts) < 2:
            self.clear()
            return
        self._pts = pts
        segs = self._segments(pts)
        if len(segs) == 0:
            self.clear()
            return
        show = self.visible
        if self._handle is None:
            self._handle = self._create(segs)
        else:
            try:
                self._handle.points = segs
            except Exception:  # noqa: BLE001
                try:
                    self._handle.visible = False
                except Exception:  # noqa: BLE001
                    pass
                self._handle = self._create(segs)
        try:
            self._handle.visible = show
        except Exception:  # noqa: BLE001
            pass
