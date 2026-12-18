"""Viser gizmo ↔ MuJoCo freejoint for table scene obstacles."""

from __future__ import annotations

from typing import Sequence

import mujoco
import numpy as np


TABLE_OBS_BODIES: tuple[str, ...] = (
    "table_obs_left",
    "table_obs_blue",
)

# 粉墙默认位姿；场景3 小蓝方块也放这里
TABLE_OBS_PINK_POSE: tuple[tuple[float, ...], tuple[float, ...]] = (
    (0.561, -0.416, 1.259),
    (0.70710678, -0.70710678, 0.0, 0.0),
)
TABLE_OBS_BLUE_HOME = TABLE_OBS_PINK_POSE
TABLE_OBS_PARK_POSE: tuple[tuple[float, ...], tuple[float, ...]] = (
    (10.0, 10.0, 1.2),
    (1.0, 0.0, 0.0, 0.0),
)

# 完整场景预设：障碍 + 可选手臂起点 / 目标
# 场景1：起点 TCP world=(0.636,-0.025,1.392)；目标 world=(0.426,-0.632,1.167)
# 桌/杯/粉障/目标相对最初位姿沿世界 +X（粉障红轴）共平移 0.05m
TABLE_SCENE_PRESETS: dict[str, dict] = {
    "场景1": {
        "obstacles": {
            # 合并障碍（粉墙+加长蓝块）body 位姿 = 原粉色
            "table_obs_left": TABLE_OBS_PINK_POSE,
            # 场景1 不用小蓝方：停远处（set_active 也会再钉一次）
            "table_obs_blue": TABLE_OBS_PARK_POSE,
        },
        # IK：TCP world=(0.636,-0.025,1.392)
        "arm_q": (
            -0.3154,
            -1.3075,
            -0.0395,
            -1.2763,
            -0.0051,
            0.8907,
            -0.3238,
        ),
        "tcp_world": (0.636, -0.025, 1.392),
        "tcp_quat_wxyz": (0.4668, 0.4668, 0.5311, 0.5311),
        # 规划目标（点击场景后移动 /goal/tcp gizmo）
        "goal_world": (0.426, -0.632, 1.167),
        "goal_quat_wxyz": (0.4668, 0.4668, 0.5311, 0.5311),
        # 水杯相对桌心略向 −Y（不随桌子旋转）
        "cup_world": (0.55, -0.61, 1.130),
        "cup_quat_wxyz": (0.70710678, -0.70710678, 0.0, 0.0),
    },
}

# 兼容：仅障碍字典
TABLE_OBS_SCENES: dict[str, dict[str, tuple[tuple[float, ...], tuple[float, ...]]]] = {
    name: dict(cfg["obstacles"]) for name, cfg in TABLE_SCENE_PRESETS.items()
}


def mat_to_wxyz(xmat) -> np.ndarray:
    m = np.asarray(xmat, dtype=np.float64).reshape(3, 3)
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = 0.5 / np.sqrt(tr + 1.0)
        return np.array(
            [0.25 / s, (m[2, 1] - m[1, 2]) * s, (m[0, 2] - m[2, 0]) * s, (m[1, 0] - m[0, 1]) * s],
            dtype=np.float64,
        )
    if m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        return np.array(
            [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s],
            dtype=np.float64,
        )
    if m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        return np.array(
            [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s],
            dtype=np.float64,
        )
    s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
    return np.array(
        [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s],
        dtype=np.float64,
    )


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = (float(v) for v in q1)
    w2, x2, y2, z2 = (float(v) for v in q2)
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _quat_rotate_wxyz(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    v = np.asarray(v, dtype=np.float64).reshape(3)
    qv = np.array([0.0, v[0], v[1], v[2]], dtype=np.float64)
    q_conj = np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)
    return _quat_mul_wxyz(_quat_mul_wxyz(q, qv), q_conj)[1:]


def _normalize_quat(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64).reshape(4)
    n = float(np.linalg.norm(q))
    if n < 1e-8:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


class TableObstacleGizmos:
    """Drag table_obs_* boxes in Viser; pin freejoint pose each apply()."""

    def __init__(
        self,
        server,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        body_names: Sequence[str] = TABLE_OBS_BODIES,
        *,
        scale: float = 0.18,
    ) -> None:
        self.model = model
        self.items: list[dict] = []
        for name in body_names:
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_free")
            if bid < 0 or jid < 0:
                continue
            geoms: list[dict] = []
            for i in range(model.ngeom):
                if int(model.geom_bodyid[i]) != int(bid):
                    continue
                if int(model.geom_type[i]) != int(mujoco.mjtGeom.mjGEOM_BOX):
                    continue
                half = np.asarray(model.geom_size[i], dtype=np.float64).copy()
                rgba = np.asarray(model.geom_rgba[i], dtype=np.float64).copy()
                gpos = np.asarray(model.geom_pos[i], dtype=np.float64).copy()
                gquat = _normalize_quat(model.geom_quat[i])
                geoms.append(
                    {
                        "gid": int(i),
                        "half": half,
                        "rgba": rgba,
                        "pos": gpos,
                        "quat": gquat,
                    }
                )
            if not geoms:
                continue
            pos = np.asarray(data.xpos[bid], dtype=np.float64).copy()
            wxyz = mat_to_wxyz(data.xmat[bid])
            ctrl = server.scene.add_transform_controls(
                f"/table_obs_ctrl/{name}",
                scale=float(scale),
                depth_test=True,
                position=tuple(pos.tolist()),
                wxyz=tuple(wxyz.tolist()),
            )
            meshes = []
            for gi, g in enumerate(geoms):
                color = (
                    int(g["rgba"][0] * 255),
                    int(g["rgba"][1] * 255),
                    int(g["rgba"][2] * 255),
                )
                wp, wq = _body_geom_world(pos, wxyz, g["pos"], g["quat"])
                mesh = server.scene.add_box(
                    f"/table_obs_mesh/{name}_{gi}",
                    dimensions=(
                        float(2 * g["half"][0]),
                        float(2 * g["half"][1]),
                        float(2 * g["half"][2]),
                    ),
                    color=color,
                    opacity=0.65,
                    position=tuple(wp.tolist()),
                    wxyz=tuple(wq.tolist()),
                )
                meshes.append(mesh)
            self.items.append(
                {
                    "name": name,
                    "bid": int(bid),
                    "gid": int(geoms[0]["gid"]),
                    "qadr": int(model.jnt_qposadr[jid]),
                    "dofadr": int(model.jnt_dofadr[jid]),
                    "half": geoms[0]["half"],
                    "rgba": geoms[0]["rgba"],
                    "geoms": geoms,
                    "ctrl": ctrl,
                    "meshes": meshes,
                    # 兼容旧单 mesh 字段
                    "mesh": meshes[0],
                }
            )

    @property
    def enabled(self) -> bool:
        return len(self.items) > 0

    def set_visible(self, visible: bool) -> None:
        for it in self.items:
            it["ctrl"].visible = bool(visible)
            for mesh in it["meshes"]:
                mesh.visible = bool(visible)

    def set_item_visible(self, name: str, visible: bool) -> None:
        for it in self.items:
            if it["name"] != name:
                continue
            it["ctrl"].visible = bool(visible)
            for mesh in it["meshes"]:
                mesh.visible = bool(visible)

    def print_poses(self, data: mujoco.MjData, *, prefix: str = "桌面障碍") -> None:
        """打印各障碍世界系位置 / 姿态 / 尺寸。"""
        print(f"{prefix} × {len(self.items)}:")
        for it in self.items:
            bid = int(it["bid"])
            if "ctrl" in it:
                pos = np.asarray(it["ctrl"].position, dtype=np.float64).reshape(3)
                quat = np.asarray(it["ctrl"].wxyz, dtype=np.float64).reshape(4)
            else:
                pos = np.asarray(data.xpos[bid], dtype=np.float64)
                quat = mat_to_wxyz(data.xmat[bid])
            ngeom = len(it.get("geoms") or ())
            print(
                f"  {it['name']}: pos=({pos[0]:.3f},{pos[1]:.3f},{pos[2]:.3f}) "
                f"quat_wxyz=({quat[0]:.3f},{quat[1]:.3f},{quat[2]:.3f},{quat[3]:.3f}) "
                f"geoms={ngeom}"
            )
            for gi, g in enumerate(it.get("geoms") or ()):
                dims = 2.0 * g["half"]
                print(
                    f"    [{gi}] half_local=({g['half'][0]:.3f},{g['half'][1]:.3f},{g['half'][2]:.3f}) "
                    f"dims=({dims[0]:.3f},{dims[1]:.3f},{dims[2]:.3f})"
                )

    def set_poses(
        self,
        poses: dict[str, tuple[tuple[float, ...], tuple[float, ...]]],
        data: mujoco.MjData | None = None,
    ) -> int:
        """按预设写入 gizmo +（若给 data）直接写 freejoint qpos 进 MuJoCo。

        注意：不能只改 ctrl 再 apply 回读——Viser 属性有时尚未反射，会把旧位姿写回。
        """
        n = 0
        by_name = {it["name"]: it for it in self.items}
        for name, (pos, quat) in poses.items():
            it = by_name.get(name)
            if it is None:
                continue
            p = np.asarray(pos, dtype=np.float64).reshape(3)
            q = _normalize_quat(quat)
            it["ctrl"].position = tuple(float(x) for x in p.tolist())
            it["ctrl"].wxyz = tuple(float(x) for x in q.tolist())
            _sync_meshes(it, p, q)
            if data is not None:
                adr = int(it["qadr"])
                data.qpos[adr : adr + 3] = p
                data.qpos[adr + 3 : adr + 7] = q
                dof = int(it["dofadr"])
                data.qvel[dof : dof + 6] = 0.0
            n += 1
        if data is not None and n > 0:
            mujoco.mj_forward(self.model, data)
        return n

    def load_scene(self, scene_name: str, data: mujoco.MjData | None = None) -> int:
        """加载预设中的障碍位姿；完整配置见 TABLE_SCENE_PRESETS。"""
        cfg = TABLE_SCENE_PRESETS.get(scene_name) or {}
        poses = cfg.get("obstacles") or TABLE_OBS_SCENES.get(scene_name)
        if not poses:
            return 0
        return self.set_poses(poses, data)

    def apply(self, data: mujoco.MjData) -> None:
        for it in self.items:
            pos = np.asarray(it["ctrl"].position, dtype=np.float64).reshape(3)
            quat = _normalize_quat(it["ctrl"].wxyz)
            adr = int(it["qadr"])
            data.qpos[adr : adr + 3] = pos
            data.qpos[adr + 3 : adr + 7] = quat
            dof = int(it["dofadr"])
            data.qvel[dof : dof + 6] = 0.0
            _sync_meshes(it, pos, quat)

    def cuboids_world(self, data: mujoco.MjData) -> list[dict]:
        """World-frame cuboid dicts for viz (center, dims, quat_wxyz)."""
        out = []
        for it in self.items:
            bid = int(it["bid"])
            body_pos = np.asarray(data.xpos[bid], dtype=np.float64)
            body_quat = mat_to_wxyz(data.xmat[bid])
            for gi, g in enumerate(it.get("geoms") or ()):
                wp, wq = _body_geom_world(body_pos, body_quat, g["pos"], g["quat"])
                out.append(
                    {
                        "name": f"{it['name']}_{gi}",
                        "center": wp.copy(),
                        "dims": np.asarray(2.0 * g["half"], dtype=np.float64).copy(),
                        "quat_wxyz": wq.copy(),
                    }
                )
        return out

    def cuboids_base(self, data: mujoco.MjData, R_wb: np.ndarray, p_wb: np.ndarray):
        """cuRobo Cuboid list in robot base frame."""
        from curobo.scene import Cuboid

        R_bw = np.asarray(R_wb, dtype=np.float64).reshape(3, 3).T
        p_wb = np.asarray(p_wb, dtype=np.float64).reshape(3)
        out = []
        for it in self.items:
            bid = int(it["bid"])
            body_pos = np.asarray(data.xpos[bid], dtype=np.float64)
            R_body = np.asarray(data.xmat[bid], dtype=np.float64).reshape(3, 3)
            body_quat = mat_to_wxyz(R_body)
            for gi, g in enumerate(it.get("geoms") or ()):
                wp, wq = _body_geom_world(body_pos, body_quat, g["pos"], g["quat"])
                p_b = R_bw @ (wp - p_wb)
                R_w = _quat_to_rotmat(wq)
                R_b = R_bw @ R_w
                q_b = _rotmat_to_wxyz(R_b)
                half = g["half"]
                dims = [float(2 * half[0]), float(2 * half[1]), float(2 * half[2])]
                pose = [
                    float(p_b[0]),
                    float(p_b[1]),
                    float(p_b[2]),
                    float(q_b[0]),
                    float(q_b[1]),
                    float(q_b[2]),
                    float(q_b[3]),
                ]
                out.append(Cuboid(name=f"{it['name']}_{gi}", dims=dims, pose=pose))
        return out


def _body_geom_world(
    body_pos: np.ndarray,
    body_quat: np.ndarray,
    geom_pos: np.ndarray,
    geom_quat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    wp = np.asarray(body_pos, dtype=np.float64) + _quat_rotate_wxyz(body_quat, geom_pos)
    wq = _normalize_quat(_quat_mul_wxyz(body_quat, geom_quat))
    return wp, wq


def _sync_meshes(it: dict, body_pos: np.ndarray, body_quat: np.ndarray) -> None:
    for mesh, g in zip(it.get("meshes") or (), it.get("geoms") or ()):
        wp, wq = _body_geom_world(body_pos, body_quat, g["pos"], g["quat"])
        mesh.position = tuple(float(x) for x in wp.tolist())
        mesh.wxyz = tuple(float(x) for x in wq.tolist())


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = (float(v) for v in _normalize_quat(q))
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _rotmat_to_wxyz(m: np.ndarray) -> np.ndarray:
    return mat_to_wxyz(m)
