"""Viser gizmo ↔ MuJoCo freejoint for table scene obstacles."""

from __future__ import annotations

from typing import Sequence

import mujoco
import numpy as np


TABLE_OBS_BODIES: tuple[str, ...] = ("table_obs_left", "table_obs_right")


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
            # box geom for size / color
            gid = -1
            half = np.array([0.045, 0.040, 0.070], dtype=np.float64)
            rgba = np.array([0.8, 0.4, 0.3, 1.0], dtype=np.float64)
            for i in range(model.ngeom):
                if int(model.geom_bodyid[i]) != int(bid):
                    continue
                if int(model.geom_type[i]) != int(mujoco.mjtGeom.mjGEOM_BOX):
                    continue
                gid = int(i)
                half = np.asarray(model.geom_size[i], dtype=np.float64).copy()
                rgba = np.asarray(model.geom_rgba[i], dtype=np.float64).copy()
                break
            pos = np.asarray(data.xpos[bid], dtype=np.float64).copy()
            wxyz = mat_to_wxyz(data.xmat[bid])
            color = (
                int(rgba[0] * 255),
                int(rgba[1] * 255),
                int(rgba[2] * 255),
            )
            # gizmo / mesh 平级世界坐标，每帧用同一 pose，避免父子变换叠两次
            ctrl = server.scene.add_transform_controls(
                f"/table_obs_ctrl/{name}",
                scale=float(scale),
                depth_test=True,
                position=tuple(pos.tolist()),
                wxyz=tuple(wxyz.tolist()),
            )
            mesh = server.scene.add_box(
                f"/table_obs_mesh/{name}",
                dimensions=(float(2 * half[0]), float(2 * half[1]), float(2 * half[2])),
                color=color,
                opacity=0.65,
                position=tuple(pos.tolist()),
                wxyz=tuple(wxyz.tolist()),
            )
            self.items.append(
                {
                    "name": name,
                    "bid": int(bid),
                    "gid": gid,
                    "qadr": int(model.jnt_qposadr[jid]),
                    "dofadr": int(model.jnt_dofadr[jid]),
                    "half": half,
                    "rgba": rgba,
                    "ctrl": ctrl,
                    "mesh": mesh,
                }
            )

    @property
    def enabled(self) -> bool:
        return len(self.items) > 0

    def set_visible(self, visible: bool) -> None:
        for it in self.items:
            it["ctrl"].visible = bool(visible)
            it["mesh"].visible = bool(visible)

    def apply(self, data: mujoco.MjData) -> None:
        for it in self.items:
            pos = np.asarray(it["ctrl"].position, dtype=np.float64).reshape(3)
            quat = np.asarray(it["ctrl"].wxyz, dtype=np.float64).reshape(4)
            n = float(np.linalg.norm(quat))
            if n < 1e-8:
                quat = np.array([1.0, 0.0, 0.0, 0.0])
            else:
                quat = quat / n
            adr = int(it["qadr"])
            data.qpos[adr : adr + 3] = pos
            data.qpos[adr + 3 : adr + 7] = quat
            dof = int(it["dofadr"])
            data.qvel[dof : dof + 6] = 0.0
            it["mesh"].position = tuple(pos.tolist())
            it["mesh"].wxyz = tuple(quat.tolist())

    def cuboids_world(self, data: mujoco.MjData) -> list[dict]:
        """World-frame cuboid dicts for viz (center, dims, quat_wxyz)."""
        out = []
        for it in self.items:
            bid = int(it["bid"])
            half = it["half"]
            out.append(
                {
                    "name": it["name"],
                    "center": np.asarray(data.xpos[bid], dtype=np.float64).copy(),
                    "dims": np.asarray(2.0 * half, dtype=np.float64).copy(),
                    "quat_wxyz": mat_to_wxyz(data.xmat[bid]),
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
            p_w = np.asarray(data.xpos[bid], dtype=np.float64)
            q_w = mat_to_wxyz(data.xmat[bid])
            p_b = R_bw @ (p_w - p_wb)
            # rotate quat: q_b = conj(q_wb) ⊗ q_w ; approximate with R only for dims axis-aligned in world
            # Prefer full quat: build from R_b = R_bw @ R_w
            R_w = np.asarray(data.xmat[bid], dtype=np.float64).reshape(3, 3)
            R_b = R_bw @ R_w
            q_b = _rotmat_to_wxyz(R_b)
            half = it["half"]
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
            out.append(Cuboid(name=it["name"], dims=dims, pose=pose))
        return out


def _rotmat_to_wxyz(m: np.ndarray) -> np.ndarray:
    return mat_to_wxyz(m)
