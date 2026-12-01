"""MuJoCo → Viser 轻量机器人代理与配色工具（供 apps 共用）。"""

from __future__ import annotations

import numpy as np


def mat_to_wxyz(mat9: np.ndarray) -> np.ndarray:
    """MuJoCo 3x3 / 9-vector 旋转矩阵 → wxyz。"""
    import mujoco

    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, np.asarray(mat9, dtype=np.float64).reshape(9))
    return quat


def color_by_distance(dists: np.ndarray) -> np.ndarray:
    """距离上色 → uint8 [N,3]。"""
    colors = np.zeros((len(dists), 3), dtype=np.uint8)
    for i, d in enumerate(dists):
        if d < 0.3:
            colors[i] = (255, 51, 51)
        elif d < 0.6:
            colors[i] = (255, 153, 26)
        elif d < 1.0:
            colors[i] = (255, 255, 51)
        elif d < 2.0:
            colors[i] = (51, 230, 77)
        elif d < 3.0:
            colors[i] = (51, 204, 255)
        else:
            colors[i] = (77, 102, 255)
    return colors


def _rgba_u8(rgba: np.ndarray) -> tuple[int, int, int]:
    return (
        int(np.clip(rgba[0] * 255, 0, 255)),
        int(np.clip(rgba[1] * 255, 0, 255)),
        int(np.clip(rgba[2] * 255, 0, 255)),
    )


class MujocoRobotProxy:
    """用 MuJoCo 碰撞组基础几何在 Viser 里画机器人（网页不用重 mesh）。"""

    def __init__(self, server, model, geom_group: int = 3):
        import mujoco

        self.handles: list[tuple[int, object]] = []
        self.model = model
        scene = server.scene

        for i in range(model.ngeom):
            if int(model.geom_group[i]) != geom_group:
                continue
            gtype = int(model.geom_type[i])
            rgba = model.geom_rgba[i]
            color = _rgba_u8(rgba)
            size = model.geom_size[i]
            name = f"/robot/geom_{i}"
            handle = None

            if gtype == mujoco.mjtGeom.mjGEOM_BOX:
                dims = (float(2 * size[0]), float(2 * size[1]), float(2 * size[2]))
                handle = scene.add_box(
                    name, color=color, dimensions=dims, opacity=0.55
                )
            elif gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
                handle = scene.add_icosphere(
                    name, radius=float(size[0]), color=color, opacity=0.55
                )
            elif gtype in (
                mujoco.mjtGeom.mjGEOM_CYLINDER,
                mujoco.mjtGeom.mjGEOM_CAPSULE,
            ):
                radius = float(size[0])
                height = float(
                    2 * size[1]
                    + (2 * size[0] if gtype == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0)
                )
                handle = scene.add_cylinder(
                    name,
                    radius=radius,
                    height=max(height, 1e-3),
                    color=color,
                    opacity=0.55,
                )
            else:
                r = float(model.geom_rbound[i])
                if r > 1e-4:
                    handle = scene.add_icosphere(
                        name, radius=r, color=(180, 180, 200), opacity=0.15
                    )

            if handle is not None:
                self.handles.append((i, handle))

        print(
            f"Viser 机器人代理几何: {len(self.handles)} 个（collision group={geom_group}）"
        )

    def sync(self, data) -> None:
        for i, handle in self.handles:
            handle.position = np.asarray(data.geom_xpos[i], dtype=np.float64)
            handle.wxyz = mat_to_wxyz(data.geom_xmat[i])
