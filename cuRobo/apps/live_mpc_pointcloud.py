#!/usr/bin/env python3
"""拖目标 → 确认 → MPC 闭环跟踪（边感知边避障）。

交互：
  1. 拖 /goal/tcp 设目标（臂暂不动）
  2. 点「确认：开始 MPC」→ 先 MotionPlanner 全局规划检查可达，再 MPC
  3. 接近目标 / 单步过剧 → 软重启（零速 + graph_seed）
  4. ToF 点 → 滤机器人表面 → DBSCAN → Cuboid
  5. 「停止 MPC」结束跟踪

用法::

    source /home/guangyun/curobo/.venv/bin/activate
    cd ~/Desktop/fiveages_w2_mujoco
    python cuRobo/apps/live_mpc_pointcloud.py --obstacles
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

CUROBO_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CUROBO_DIR.parent
APPS_DIR = Path(__file__).resolve().parent
LIB_DIR = CUROBO_DIR / "lib"
sys.path.insert(0, str(CUROBO_DIR))
sys.path.insert(0, str(LIB_DIR))
sys.path.insert(0, str(APPS_DIR))
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "sensors" / "test"))
sys.path.insert(0, str(REPO_ROOT / "sensors"))

from robot import RIGHT_ARM_YML  # noqa: E402
from live_mujoco_viser import (  # noqa: E402
    MujocoRobotProxy,
    color_by_distance,
    mat_to_wxyz,
)
from live_tof import (  # noqa: E402
    CUTOFF_M,
    collect_processed_hits,
    discover_tof_prefixes,
    load_model,
    open_tof_pipeline,
    sample_rangefinders,
    step_tof_frames,
)

DEFAULT_XML = REPO_ROOT / "models" / "scene.xml"
RIGHT_JOINTS = [f"right_joint{i}" for i in range(1, 8)]
ARM_YML = RIGHT_ARM_YML
ARM_JOINTS = RIGHT_JOINTS
TCP_BODY = "right_tcp"
BASE_BODY = "right_base_link"


class TofObstacleCuboidViz:
    """显示聚类后的障碍 Cuboid（世界系），与规划用的障碍一致。"""

    def __init__(self, server):
        self.server = server
        self.handles: list = []
        self.visible = False

    def set_visible(self, visible: bool) -> None:
        self.visible = bool(visible)
        if not self.visible:
            for h in self.handles:
                h.visible = False

    def sync(self, cuboids_w: list[dict]) -> None:
        """cuboids_w: [{dims, position}, ...]，position 为世界系中心。"""
        if not self.visible:
            return
        n = len(cuboids_w)
        while len(self.handles) < n:
            i = len(self.handles)
            self.handles.append(
                self.server.scene.add_box(
                    f"/tof/obstacle_cuboids/{i}",
                    dimensions=(0.05, 0.05, 0.05),
                    color=(255, 140, 40),
                    opacity=0.3,
                )
            )
        for i, h in enumerate(self.handles):
            if i < n:
                c = cuboids_w[i]
                dims = c["dims"]
                p = c["position"]
                h.dimensions = (float(dims[0]), float(dims[1]), float(dims[2]))
                h.position = (float(p[0]), float(p[1]), float(p[2]))
                h.visible = True
            else:
                h.visible = False


class MujocoSceneObstacleViz:
    """把 --obstacles 注入的 MuJoCo 方块（tof_obs_*）画到 Viser。"""

    def __init__(self, server, model):
        import mujoco

        self.handles: list[tuple[int, object]] = []
        self.visible = True
        body_id = mujoco.mj_name2id(
            model, mujoco.mjtObj.mjOBJ_BODY, "tof_obstacles"
        )
        for i in range(model.ngeom):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
            if not (
                name.startswith("tof_obs_")
                or (body_id >= 0 and int(model.geom_bodyid[i]) == body_id)
            ):
                continue
            if int(model.geom_type[i]) != int(mujoco.mjtGeom.mjGEOM_BOX):
                continue
            size = model.geom_size[i]
            dims = (float(2 * size[0]), float(2 * size[1]), float(2 * size[2]))
            rgba = model.geom_rgba[i]
            color = (
                int(rgba[0] * 255),
                int(rgba[1] * 255),
                int(rgba[2] * 255),
            )
            handle = server.scene.add_box(
                f"/mujoco/obstacles/{name or i}",
                dimensions=dims,
                color=color,
                opacity=0.55,
            )
            self.handles.append((i, handle))
        print(f"MuJoCo 场景障碍: {len(self.handles)} 个方块（Viser 可切换）")

    def set_visible(self, visible: bool) -> None:
        self.visible = bool(visible)
        for _gid, h in self.handles:
            h.visible = self.visible

    def sync(self, data) -> None:
        if not self.visible or not self.handles:
            return
        for gid, handle in self.handles:
            handle.position = tuple(
                np.asarray(data.geom_xpos[gid], dtype=np.float64).tolist()
            )
            handle.wxyz = tuple(mat_to_wxyz(data.geom_xmat[gid]).tolist())


def load_arm_collision_spheres(
    model, yml_path: Path = ARM_YML
) -> list[tuple[int, np.ndarray, float]]:
    """从 yaml 读 collision_spheres → [(body_id, center_link, radius), ...]。"""
    import mujoco
    import yaml

    with open(yml_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    spheres_cfg = cfg["robot_cfg"]["kinematics"]["collision_spheres"]
    buffer = float(
        cfg["robot_cfg"]["kinematics"].get("collision_sphere_buffer", 0.0) or 0.0
    )
    entries: list[tuple[int, np.ndarray, float]] = []
    for link_name, spheres in spheres_cfg.items():
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, link_name)
        if bid < 0:
            print(
                f"警告: yaml 连杆 {link_name} 不在 MuJoCo 模型中，跳过",
                file=sys.stderr,
            )
            continue
        for s in spheres:
            center = np.asarray(s["center"], dtype=np.float64)
            radius = float(s["radius"]) + buffer
            entries.append((int(bid), center, radius))
    return entries


def load_mujoco_collision_geom_ids(
    model, *, geom_group: int = 3
) -> list[int]:
    """MuJoCo collision 组里的 box/sphere/cylinder/capsule（含机身+臂）。"""
    import mujoco

    allowed = {
        int(mujoco.mjtGeom.mjGEOM_BOX),
        int(mujoco.mjtGeom.mjGEOM_SPHERE),
        int(mujoco.mjtGeom.mjGEOM_CYLINDER),
        int(mujoco.mjtGeom.mjGEOM_CAPSULE),
    }
    out: list[int] = []
    for i in range(model.ngeom):
        if int(model.geom_group[i]) != int(geom_group):
            continue
        if int(model.geom_type[i]) not in allowed:
            continue
        out.append(int(i))
    return out


def filter_points_on_robot(
    pts_w: np.ndarray,
    dists: np.ndarray,
    model,
    data,
    spheres: list[tuple[int, np.ndarray, float]],
    *,
    geom_ids: list[int] | None = None,
    margin: float = 0.03,
) -> tuple[np.ndarray, np.ndarray, int]:
    """丢掉打在机器人表面的 ToF 点：手臂规划球 + MuJoCo 全身 collision（+margin）。

    Returns:
        (pts_kept, dists_kept, n_removed)
    """
    import mujoco

    if len(pts_w) == 0:
        return pts_w, dists, 0
    pts = pts_w.astype(np.float64)
    on_robot = np.zeros(len(pts), dtype=bool)
    m = float(margin)

    if spheres:
        centers = np.empty((len(spheres), 3), dtype=np.float64)
        radii = np.empty(len(spheres), dtype=np.float64)
        for i, (bid, c_link, r) in enumerate(spheres):
            R = data.xmat[bid].reshape(3, 3)
            p = data.xpos[bid]
            centers[i] = R @ c_link + p
            radii[i] = float(r) + m
        d = np.linalg.norm(pts[:, None, :] - centers[None, :, :], axis=-1)
        on_robot |= (d < radii[None, :]).any(axis=1)

    # MuJoCo 碰撞体：覆盖底盘 / 躯干等 yaml 没有的部分
    for gid in geom_ids or ():
        if bool(on_robot.all()):
            break
        gtype = int(model.geom_type[gid])
        size = np.asarray(model.geom_size[gid], dtype=np.float64)
        center = np.asarray(data.geom_xpos[gid], dtype=np.float64)
        R = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
        local = (pts - center) @ R  # 世界 → geom 局部

        if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            half = size + m
            hit = (
                (np.abs(local[:, 0]) <= half[0])
                & (np.abs(local[:, 1]) <= half[1])
                & (np.abs(local[:, 2]) <= half[2])
            )
        elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            hit = np.linalg.norm(local, axis=1) <= (size[0] + m)
        elif gtype in (
            int(mujoco.mjtGeom.mjGEOM_CYLINDER),
            int(mujoco.mjtGeom.mjGEOM_CAPSULE),
        ):
            # MuJoCo：size[0]=半径，size[1]=半高；capsule 两端再加球冠
            rad = size[0] + m
            half_h = size[1] + m
            if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                half_h = size[1] + size[0] + m
            rho = np.linalg.norm(local[:, :2], axis=1)
            hit = (rho <= rad) & (np.abs(local[:, 2]) <= half_h)
        else:
            continue
        on_robot |= hit

    n_removed = int(on_robot.sum())
    if n_removed == 0:
        return pts_w, dists, 0
    keep = ~on_robot
    return pts_w[keep], dists[keep], n_removed


class ArmCollisionSphereViz:
    """从 cuRobo yaml 的 collision_spheres 画手臂规划球；仅用 MuJoCo FK，不碰 CUDA。"""

    def __init__(
        self,
        server,
        model,
        yml_path: Path = ARM_YML,
        spheres: list[tuple[int, np.ndarray, float]] | None = None,
    ):
        sphere_list = (
            spheres
            if spheres is not None
            else load_arm_collision_spheres(model, yml_path)
        )
        self.entries: list[tuple[int, np.ndarray, float, object]] = []
        for idx, (bid, center, radius) in enumerate(sphere_list):
            handle = server.scene.add_icosphere(
                f"/curobo/arm_spheres/{idx}",
                radius=radius,
                color=(40, 200, 255),
                opacity=0.35,
            )
            handle.visible = False
            self.entries.append((int(bid), center, float(radius), handle))
        self.visible = False
        print(f"手臂规划球: {len(self.entries)} 个（MuJoCo FK，可网页切换）")

    def set_visible(self, visible: bool) -> None:
        self.visible = bool(visible)
        for _bid, _c, _r, h in self.entries:
            h.visible = self.visible

    def sync(self, data) -> None:
        if not self.visible:
            return
        for bid, center, _radius, handle in self.entries:
            R = data.xmat[bid].reshape(3, 3)
            p = data.xpos[bid]
            pw = R @ center + p
            handle.position = (float(pw[0]), float(pw[1]), float(pw[2]))


def collect_hits_world(model, data, prefixes, frames, cutoff: float):
    """世界系命中点。距离来自 VL53L5CX 后处理，无效 zone 已去掉。"""
    pts, dists, _ids = collect_processed_hits(
        model, data, prefixes, frames, cutoff=cutoff
    )
    return pts, dists


def world_to_base(points_w, R_wb, p_wb):
    if len(points_w) == 0:
        return points_w
    return ((points_w - p_wb.reshape(1, 3)) @ R_wb).astype(np.float32)


def dbscan_labels(pts: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
    """简易 DBSCAN，返回标签（-1=噪声）。依赖 scipy.cKDTree。"""
    n = len(pts)
    if n == 0:
        return np.zeros(0, dtype=np.int32)
    from scipy.spatial import cKDTree

    tree = cKDTree(pts.astype(np.float64))
    neighbors = tree.query_ball_point(pts.astype(np.float64), float(eps))
    labels = np.full(n, -1, dtype=np.int32)
    visited = np.zeros(n, dtype=bool)
    cluster_id = 0
    for i in range(n):
        if visited[i]:
            continue
        visited[i] = True
        neigh = neighbors[i]
        if len(neigh) < min_samples:
            continue
        labels[i] = cluster_id
        seed = list(neigh)
        in_seed = set(seed)
        j = 0
        while j < len(seed):
            q = seed[j]
            if not visited[q]:
                visited[q] = True
                neigh_q = neighbors[q]
                if len(neigh_q) >= min_samples:
                    for x in neigh_q:
                        if x not in in_seed:
                            in_seed.add(x)
                            seed.append(x)
            if labels[q] < 0:
                labels[q] = cluster_id
            j += 1
        cluster_id += 1
    return labels


def filter_near_points(
    pts_b: np.ndarray,
    dists: np.ndarray,
    max_range: float,
) -> tuple[np.ndarray, np.ndarray]:
    """丢掉测距超过 max_range 的点（默认 0.4 m）。"""
    if len(pts_b) == 0:
        return pts_b, dists
    keep = dists <= float(max_range)
    return pts_b[keep], dists[keep]


def cluster_points_to_cuboids(
    pts_b: np.ndarray,
    *,
    eps: float = 0.06,
    min_samples: int = 3,
    pad: float = 0.025,
    max_cuboids: int = 48,
    include_noise: bool = True,
):
    """DBSCAN 聚类后，每簇用基坐标系 AABB 做成一个 Cuboid。

    噪声点（未成簇）可选各自做成小立方体。返回 (cuboids, n_points_used)。
    """
    from curobo.scene import Cuboid

    if len(pts_b) == 0:
        return [], 0

    labels = dbscan_labels(pts_b, eps=eps, min_samples=min_samples)
    cuboids = []
    min_edge = max(2.0 * float(pad), 0.02)

    def _aabb_cuboid(name: str, cluster_pts: np.ndarray):
        mn = cluster_pts.min(axis=0)
        mx = cluster_pts.max(axis=0)
        center = 0.5 * (mn + mx)
        dims = np.maximum((mx - mn) + 2.0 * float(pad), min_edge)
        return Cuboid(
            name=name,
            dims=[float(dims[0]), float(dims[1]), float(dims[2])],
            pose=[
                float(center[0]),
                float(center[1]),
                float(center[2]),
                1.0,
                0.0,
                0.0,
                0.0,
            ],
        )

    uniq = sorted(int(x) for x in np.unique(labels) if int(x) >= 0)
    for cid in uniq:
        if len(cuboids) >= max_cuboids:
            break
        cluster_pts = pts_b[labels == cid]
        cuboids.append(_aabb_cuboid(f"tof_c{cid}", cluster_pts))

    if include_noise and len(cuboids) < max_cuboids:
        noise = pts_b[labels < 0]
        for i, p in enumerate(noise):
            if len(cuboids) >= max_cuboids:
                break
            cuboids.append(
                _aabb_cuboid(
                    f"tof_n{i}",
                    np.asarray(p, dtype=np.float64).reshape(1, 3),
                )
            )

    return cuboids, int(len(pts_b))


def cuboids_base_to_world_viz(
    cuboids, R_wb: np.ndarray, p_wb: np.ndarray
) -> list[dict]:
    """把基座系 Cuboid 中心变到世界系，供 Viser 画盒子。"""
    out = []
    for c in cuboids:
        pb = np.asarray(c.pose[:3], dtype=np.float64)
        pw = R_wb @ pb + p_wb
        out.append({"dims": list(c.dims), "position": pw})
    return out


def write_arm_q(model, data, q):
    import mujoco

    for i, name in enumerate(ARM_JOINTS):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        data.qpos[int(model.jnt_qposadr[jid])] = float(q[i])


def quat_mul(q1, q2):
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


def quat_conj(q):
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def pose_base_from_world(p_w, q_w, R_wb, p_wb, q_wb):
    return (R_wb.T @ (p_w - p_wb)).astype(np.float64), quat_mul(quat_conj(q_wb), q_w)


def mujoco_tcp_world(model, data):
    """用 MuJoCo right_tcp body，避免主循环打 CUDA FK。"""
    import mujoco

    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, TCP_BODY)
    p = data.xpos[bid].copy().astype(np.float64)
    q = data.xquat[bid].copy().astype(np.float64)
    return p, q


def make_js(position, joint_names, velocity=None, acceleration=None):
    """与官方 reactive_control._make_joint_state 一致。"""
    import torch
    from curobo.types import JointState

    js = JointState.from_position(position, joint_names=joint_names)
    js.velocity = torch.zeros_like(position) if velocity is None else velocity
    js.acceleration = (
        torch.zeros_like(position) if acceleration is None else acceleration
    )
    return js


def goal_from_tcp(planner, pos_b, quat_b):
    import torch
    from curobo.types import GoalToolPose, Pose

    link = planner.tool_frames[0]
    device = planner.default_joint_state.position.device
    pos = torch.as_tensor(pos_b, dtype=torch.float32, device=device).reshape(1, 3)
    quat = torch.as_tensor(quat_b, dtype=torch.float32, device=device).reshape(1, 4)
    quat = quat / torch.clamp(torch.linalg.norm(quat, dim=-1, keepdim=True), min=1e-8)
    return GoalToolPose.from_poses(
        {link: Pose(position=pos, quaternion=quat)},
        ordered_tool_frames=planner.tool_frames,
        num_goalset=1,
    )


def build_obs_cuboids(
    pts_b: np.ndarray,
    dists: np.ndarray,
    *,
    max_range: float,
    eps: float,
    min_samples: int,
    pad: float,
    max_cuboids: int,
    no_tof: bool,
):
    if no_tof or len(pts_b) == 0:
        return [], 0
    pts_f, _ = filter_near_points(pts_b, dists, max_range)
    return cluster_points_to_cuboids(
        pts_f,
        eps=eps,
        min_samples=min_samples,
        pad=pad,
        max_cuboids=max_cuboids,
    )


def pad_scene_cuboids(floor, obs_cuboids: list, max_cuboids: int) -> list:
    """固定障碍槽位数，减轻 CUDA graph 因数量变化失效。"""
    from curobo.scene import Cuboid

    out = [floor] + list(obs_cuboids)
    i = 0
    while len(out) < max_cuboids + 1:
        out.append(
            Cuboid(
                name=f"pad_{i}",
                dims=[0.001, 0.001, 0.001],
                pose=[10.0, 10.0, 10.0, 1.0, 0.0, 0.0, 0.0],
            )
        )
        i += 1
    return out[: max_cuboids + 1]


def parse_args():
    p = argparse.ArgumentParser(description="拖目标→确认→MPC 跟踪")
    p.add_argument("--xml", type=Path, default=DEFAULT_XML)
    p.add_argument("--obstacles", action="store_true")
    p.add_argument(
        "--sphere-radius",
        type=float,
        default=0.025,
        help="聚类 Cuboid 外扩垫量（米）",
    )
    p.add_argument("--sensor-hz", type=float, default=15.0)
    p.add_argument(
        "--mpc-hz",
        type=float,
        default=50.0,
        help="已弃用；墙钟节拍现由 --opt-dt（伺服一步）决定",
    )
    p.add_argument(
        "--exec-steps",
        type=int,
        default=1,
        help="已固定为走一步算一步；保留参数兼容旧命令行（实际始终只执行 1 步）",
    )
    p.add_argument("--cutoff", type=float, default=CUTOFF_M)
    p.add_argument("--min-range", type=float, default=0.08)
    p.add_argument(
        "--max-obstacle-range",
        type=float,
        default=0.40,
        help="ToF 测距超过该值的点不参与障碍（默认 0.4 m）",
    )
    p.add_argument(
        "--cluster-eps",
        type=float,
        default=0.06,
        help="DBSCAN 邻域半径（米）",
    )
    p.add_argument("--cluster-min-samples", type=int, default=3)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--duration", type=float, default=0.0)
    p.add_argument("--max-spheres", type=int, default=512, help="参与聚类的最大点数")
    p.add_argument("--max-cuboids", type=int, default=48)
    p.add_argument("--no-tof-collision", action="store_true")
    p.add_argument(
        "--robot-filter-margin",
        type=float,
        default=0.03,
        help="过滤打在机器人表面的 ToF 点：规划球/碰撞体外扩（米，含机身）",
    )
    p.add_argument(
        "--no-robot-filter",
        action="store_true",
        help="禁用「忽略机器人表面 ToF 点」过滤",
    )
    p.add_argument(
        "--no-body-filter",
        action="store_true",
        help="自滤时不用 MuJoCo 全身 collision（只滤左臂规划球）",
    )
    p.add_argument("--no-cuda-graph", action="store_true")
    p.add_argument(
        "--live-goal",
        action="store_true",
        help="MPC 运行中跟随 gizmo（默认锁定确认时的目标）",
    )
    p.add_argument(
        "--reach-tol",
        type=float,
        default=0.02,
        help="TCP 距目标小于该值（米）则自动停止 MPC",
    )
    p.add_argument(
        "--skip-reach-check",
        action="store_true",
        help="跳过启动前 MotionPlanner 全局可达性检查",
    )
    p.add_argument(
        "--reach-max-attempts",
        type=int,
        default=2,
        help="全局规划可达性检查的 max_attempts",
    )
    p.add_argument(
        "--reach-trajopt",
        action="store_true",
        help="可达性检查也跑 TrajOpt（更慢更严；默认仅 IK+RRT）",
    )
    p.add_argument(
        "--opt-dt",
        type=float,
        default=0.025,
        help="MPC optimization_dt（官方 demo 约 0.025～0.03）",
    )
    p.add_argument(
        "--exec-dt",
        type=float,
        default=0.025,
        help="墙钟控制节拍；建议与 opt-dt 一致（伺服一步=opt-dt）",
    )
    p.add_argument(
        "--step-scale",
        type=float,
        default=1.0,
        help="已弃用（一步一算不再放大位移）；保留兼容旧命令行",
    )
    p.add_argument(
        "--scale-far",
        type=float,
        default=0.25,
        help="已弃用；保留兼容旧命令行",
    )
    p.add_argument(
        "--min-exec-dq",
        type=float,
        default=0.0,
        help="已弃用；保留兼容旧命令行",
    )
    p.add_argument(
        "--pose-weight-factor",
        type=float,
        default=0.5,
        help="non_terminal_tool_pose_weight_factor：中间步跟目标位姿的力度（0=默认怂，0.5~1 更积极）",
    )
    p.add_argument(
        "--max-vel",
        type=float,
        default=1.5,
        help="已弃用（官方环由 JointTargetServo 限幅）；保留兼容旧命令行",
    )
    p.add_argument(
        "--max-exec-dq",
        type=float,
        default=0.08,
        help="已弃用；剧烈步进改由 --soft-dq 触发软重启",
    )
    p.add_argument(
        "--soft-near-m",
        type=float,
        default=0.08,
        help="TCP 距目标小于该值（米）时软重启一次（零速+graph_seed）",
    )
    p.add_argument(
        "--soft-dq",
        type=float,
        default=0.05,
        help="单步规划/执行关节位移（L2 rad）超过该值则软重启，跳过本步",
    )
    p.add_argument(
        "--soft-cooldown-s",
        type=float,
        default=0.8,
        help="两次软重启最小间隔（墙钟秒）",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()

    try:
        import mujoco
        import torch
        import viser
        from curobo.scene import Cuboid, Scene
    except ImportError as exc:
        print(
            f"缺少依赖: {exc}\n请: source /home/guangyun/curobo/.venv/bin/activate",
            file=sys.stderr,
        )
        return 1

    if not torch.cuda.is_available():
        print("需要 CUDA。", file=sys.stderr)
        return 1

    model = load_model(args.xml.expanduser().resolve(), obstacles=args.obstacles)
    data = mujoco.MjData(model)
    prefixes = discover_tof_prefixes(model)
    if not prefixes:
        print("无 ToF", file=sys.stderr)
        return 1
    print(f"ToF × {len(prefixes)}")
    arm_spheres = load_arm_collision_spheres(model, ARM_YML)
    body_geom_ids = (
        []
        if args.no_body_filter
        else load_mujoco_collision_geom_ids(model, geom_group=3)
    )
    print(
        f"自滤: 臂球={len(arm_spheres)}  机身geom={len(body_geom_ids)}  "
        f"margin={args.robot_filter_margin:g}m  "
        f"filter={'off' if args.no_robot_filter else 'on'}"
    )

    # 默认关节：先用全零，真正规划时再用 yaml default
    q_hold = np.zeros(7, np.float32)
    # 稍张开一点，避免奇异；规划器加载后再覆盖
    q_hold[1] = -0.5
    q_hold[3] = -1.2
    write_arm_q(model, data, q_hold)
    mujoco.mj_forward(model, data)
    tof_readers, tof_sims = open_tof_pipeline(
        model, prefixes, seed=0, frame_hz=float(args.sensor_hz)
    )
    sensor_period = 1.0 / max(float(args.sensor_hz), 1e-3)
    sample_rangefinders(model, data)
    tof_frames = step_tof_frames(tof_readers, tof_sims, data, sensor_period)

    # —— 先起 Viser，再懒加载 MotionPlanner（避免启动时 CUDA 把交互拖死）——
    server = viser.ViserServer(host=args.host, port=int(args.port))
    server.scene.add_grid("/ground", width=2.0, height=2.0)
    robot_proxy = MujocoRobotProxy(server, model, geom_group=3)
    for _gid, handle in robot_proxy.handles:
        if hasattr(handle, "opacity"):
            handle.opacity = 0.4
    robot_proxy.sync(data)

    p_tcp_w, q_tcp_w = mujoco_tcp_world(model, data)
    # 初始目标稍微偏一点，方便看见 gizmo
    p_goal_w = p_tcp_w + np.array([0.05, 0.05, 0.0])

    # 关键：disable_rotations=True，避免旋转环 pointercancel 把相机锁死
    # （viser/drei PivotControls 的已知坑）
    goal_ctrl = server.scene.add_transform_controls(
        "/goal/tcp",
        scale=0.25,
        disable_rotations=False,
        disable_sliders=False,
        depth_test=True,
        position=tuple(p_goal_w.tolist()),
        wxyz=tuple(q_tcp_w.tolist()),
    )
    tcp_frame = server.scene.add_frame(
        "/tcp/current", axes_length=0.08, axes_radius=0.004
    )
    tcp_frame.position = tuple(p_tcp_w.tolist())
    tcp_frame.wxyz = tuple(q_tcp_w.tolist())

    @server.on_client_connect
    def _on_connect(client) -> None:
        client.camera.position = (
            float(p_tcp_w[0] + 1.4),
            float(p_tcp_w[1] - 1.4),
            float(p_tcp_w[2] + 0.5),
        )
        client.camera.look_at = (
            float(p_tcp_w[0]),
            float(p_tcp_w[1]),
            float(p_tcp_w[2]),
        )

    status = server.gui.add_markdown(
        "**状态**：拖平移轴设目标 →「开始 MPC」闭环跟踪<br/>"
        "转视角：空白处拖动；卡死点「恢复视角」"
    )
    show_gizmo = server.gui.add_checkbox("显示目标 gizmo", initial_value=True)
    show_robot_spheres = server.gui.add_checkbox(
        "显示手臂规划球", initial_value=False
    )
    show_tof_cuboids = server.gui.add_checkbox(
        "显示 ToF 障碍 Cuboid", initial_value=False
    )
    show_mj_obstacles = server.gui.add_checkbox(
        "显示 MuJoCo 场景障碍", initial_value=bool(args.obstacles)
    )
    mj_obstacle_viz = (
        MujocoSceneObstacleViz(server, model) if args.obstacles else None
    )
    if mj_obstacle_viz is not None:
        mj_obstacle_viz.set_visible(bool(show_mj_obstacles.value))
        mj_obstacle_viz.sync(data)
    else:
        show_mj_obstacles.disabled = True
    recover_btn = server.gui.add_button("恢复视角（隐藏再显示 gizmo）")
    confirm_btn = server.gui.add_button("确认：开始 MPC")
    stop_btn = server.gui.add_button("停止 MPC")
    goal_readout = server.gui.add_markdown(
        f"目标世界系: ({p_goal_w[0]:.3f}, {p_goal_w[1]:.3f}, {p_goal_w[2]:.3f})"
    )

    want_mpc = {"start": False, "stop": False}
    mpc_active = False
    gizmo_pose = {
        "position": p_goal_w.copy(),
        "wxyz": q_tcp_w.copy(),
    }
    robot_sphere_overlay: dict = {"obj": None}
    tof_cuboid_viz = TofObstacleCuboidViz(server)
    cached_pts_w = np.zeros((0, 3), np.float32)
    cached_pts_b = np.zeros((0, 3), np.float32)
    cached_dists = np.zeros((0,), np.float32)
    cached_obs_cuboids_w: list[dict] = []

    def _rebuild_obs_cuboids_world(R_wb_now, p_wb_now) -> None:
        nonlocal cached_obs_cuboids_w
        if args.no_tof_collision or len(cached_pts_b) == 0:
            cached_obs_cuboids_w = []
            return
        cuboids_b, _ = build_obs_cuboids(
            cached_pts_b,
            cached_dists,
            max_range=float(args.max_obstacle_range),
            eps=float(args.cluster_eps),
            min_samples=int(args.cluster_min_samples),
            pad=float(args.sphere_radius),
            max_cuboids=int(args.max_cuboids),
            no_tof=bool(args.no_tof_collision),
        )
        cached_obs_cuboids_w = cuboids_base_to_world_viz(
            cuboids_b, R_wb_now, p_wb_now
        )

    @show_gizmo.on_update
    def _on_show(_evt) -> None:
        goal_ctrl.visible = bool(show_gizmo.value)

    @show_robot_spheres.on_update
    def _on_robot_spheres(_evt) -> None:
        on = bool(show_robot_spheres.value)
        if on and robot_sphere_overlay["obj"] is None:
            try:
                robot_sphere_overlay["obj"] = ArmCollisionSphereViz(
                    server, model, ARM_YML, spheres=arm_spheres
                )
            except Exception as exc:  # noqa: BLE001
                print(f"无法加载手臂规划球: {exc}", file=sys.stderr)
                show_robot_spheres.value = False
                status.content = f"**状态**：手臂规划球加载失败：{exc}"
                return
        overlay = robot_sphere_overlay["obj"]
        if overlay is not None:
            overlay.set_visible(on)
            if on:
                overlay.sync(data)

    @show_tof_cuboids.on_update
    def _on_tof_cuboids(_evt) -> None:
        tof_cuboid_viz.set_visible(bool(show_tof_cuboids.value))
        if tof_cuboid_viz.visible:
            tof_cuboid_viz.sync(cached_obs_cuboids_w)

    @show_mj_obstacles.on_update
    def _on_mj_obstacles(_evt) -> None:
        if mj_obstacle_viz is None:
            return
        mj_obstacle_viz.set_visible(bool(show_mj_obstacles.value))
        if mj_obstacle_viz.visible:
            mj_obstacle_viz.sync(data)

    @recover_btn.on_click
    def _on_recover(_evt) -> None:
        # 卸掉 PivotControls，解除可能卡住的 camera.disable
        goal_ctrl.visible = False
        show_gizmo.value = False
        time.sleep(0.05)
        goal_ctrl.position = tuple(gizmo_pose["position"].tolist())
        goal_ctrl.wxyz = tuple(gizmo_pose["wxyz"].tolist())
        goal_ctrl.visible = True
        show_gizmo.value = True
        status.content = "**状态**：已尝试恢复视角，请在空白处拖动转相机"

    @confirm_btn.on_click
    def _on_confirm(_evt) -> None:
        want_mpc["start"] = True

    @stop_btn.on_click
    def _on_stop(_evt) -> None:
        want_mpc["stop"] = True

    @goal_ctrl.on_update
    def _on_gizmo(event) -> None:
        if event.phase not in ("update", "end"):
            return
        gizmo_pose["position"] = np.asarray(event.target.position, dtype=np.float64)
        gizmo_pose["wxyz"] = np.asarray(event.target.wxyz, dtype=np.float64)
        p = gizmo_pose["position"]
        if event.phase == "end":
            goal_readout.content = (
                f"目标世界系: ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})"
            )

    print(f"Viser: http://localhost:{server.get_port()}")
    print("拖目标 → 开始 MPC；卡死点「恢复视角」。")
    print(
        f"参数: 官方MPC环  opt_dt={args.opt_dt:g}s exec_dt={args.exec_dt:g}s "
        f"pose_weight_factor={args.pose_weight_factor:g} reach_tol={args.reach_tol:g}m "
        f"cuda_graph={not args.no_cuda_graph}\n"
        f"  软重启: near<{args.soft_near_m:g}m  "
        f"dq>{args.soft_dq:g}rad  cooldown={args.soft_cooldown_s:g}s\n"
        f"  可达检查: {'off' if args.skip_reach_check else 'on'}  "
        f"attempts={args.reach_max_attempts}  trajopt={bool(args.reach_trajopt)}"
    )

    mpc = None
    global_planner = None
    servo = None
    current_js = None
    joint_names: list[str] = list(ARM_JOINTS)
    floor = Cuboid(
        name="floor",
        dims=[1.2, 1.2, 0.04],
        pose=[0.35, 0.0, -0.25, 1.0, 0.0, 0.0, 0.0],
    )
    device = torch.device("cuda:0")
    locked_goal = {
        "position": gizmo_pose["position"].copy(),
        "wxyz": gizmo_pose["wxyz"].copy(),
    }
    _scene_model_floor = {
        "cuboid": {
            "floor": {
                "dims": [1.2, 1.2, 0.04],
                "pose": [0.35, 0.0, -0.25, 1.0, 0.0, 0.0, 0.0],
            }
        }
    }
    _collision_cache = {
        "cuboid": int(args.max_cuboids) + 8,
        "obb": int(args.max_cuboids) + 8,
    }

    def _obs_scene_cuboids() -> tuple[list, int, int]:
        obs, n_pts = build_obs_cuboids(
            cached_pts_b,
            cached_dists,
            max_range=float(args.max_obstacle_range),
            eps=float(args.cluster_eps),
            min_samples=int(args.cluster_min_samples),
            pad=float(args.sphere_radius),
            max_cuboids=int(args.max_cuboids),
            no_tof=bool(args.no_tof_collision),
        )
        return pad_scene_cuboids(floor, obs, int(args.max_cuboids)), len(obs), n_pts

    def _load_scene_into(checker) -> tuple[int, int]:
        scene_cuboids, n_cub, n_pts = _obs_scene_cuboids()
        checker.clear_cache()
        checker.load_collision_model(Scene(cuboid=scene_cuboids))
        return n_cub, n_pts

    def _ensure_global_planner():
        nonlocal global_planner
        if global_planner is not None or args.skip_reach_check:
            return
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        from curobo.types import DeviceCfg

        status.content = "**状态**：首次加载全局规划器（较慢）…"
        print("加载 MotionPlanner（启动前可达性检查）…")
        cfg = MotionPlannerCfg.create(
            robot=str(ARM_YML),
            scene_model=dict(_scene_model_floor),
            collision_cache=dict(_collision_cache),
            device_cfg=DeviceCfg(device=device, dtype=torch.float32),
            use_cuda_graph=not args.no_cuda_graph,
            self_collision_check=True,
            graph_planner_algorithm="rrt",
            enable_trajopt=bool(args.reach_trajopt),
        )
        global_planner = MotionPlanner(cfg)
        assert list(global_planner.tool_frames) == [TCP_BODY], global_planner.tool_frames
        try:
            global_planner.warmup(enable_graph=True, num_warmup_iterations=3)
        except Exception as exc:  # noqa: BLE001
            print(f"MotionPlanner.warmup 跳过: {exc}")
        print(
            f"MotionPlanner ready  trajopt={bool(args.reach_trajopt)}  "
            f"max_attempts={int(args.reach_max_attempts)}"
        )

    def _check_goal_reachable(pos_b, quat_b, q_np) -> tuple[bool, str, float]:
        """全局规划探测目标是否可达。返回 (ok, detail, ms)。"""
        if args.skip_reach_check:
            return True, "skipped", 0.0
        _ensure_global_planner()
        assert global_planner is not None
        n_cub, n_pts = _load_scene_into(global_planner.scene_collision_checker)
        if getattr(global_planner, "graph_planner", None) is not None:
            try:
                global_planner.graph_planner.reset_buffer()
            except Exception:  # noqa: BLE001
                pass
        start_js = make_js(
            torch.tensor(
                np.asarray(q_np, dtype=np.float32).reshape(-1),
                device=device,
                dtype=torch.float32,
            ).view(1, -1),
            list(global_planner.joint_names),
        )
        goal = goal_from_tcp(global_planner, pos_b, quat_b)
        t0p = time.time()
        result = global_planner.plan_pose(
            goal,
            start_js,
            max_attempts=int(args.reach_max_attempts),
            enable_graph_attempt=0,
            finetune_attempts=1 if args.reach_trajopt else 0,
            outer_iterations=2 if args.reach_trajopt else 1,
        )
        ms = (time.time() - t0p) * 1000.0
        ok = bool(
            result is not None
            and result.success is not None
            and bool(result.success.any())
        )
        src = getattr(result, "trajectory_source", None) if result is not None else None
        detail = (
            f"ok src={src} cuboids={n_cub} pts={n_pts}"
            if ok
            else f"FAIL cuboids={n_cub} pts={n_pts} src={src}"
        )
        return ok, detail, ms

    def _ensure_mpc():
        nonlocal mpc, servo, current_js, joint_names, q_hold
        if mpc is not None:
            return
        from curobo.model_predictive_control import (
            ModelPredictiveControl,
            ModelPredictiveControlCfg,
        )
        from curobo.servo import JointTargetServo
        from curobo.types import DeviceCfg

        status.content = "**状态**：首次加载 MPC（较慢）…"
        print("加载 ModelPredictiveControl（官方 reactive_control 风格）…")
        common_kw = dict(
            robot=str(ARM_YML),
            scene_model=dict(_scene_model_floor),
            collision_cache=dict(_collision_cache),
            device_cfg=DeviceCfg(device=device, dtype=torch.float32),
            use_cuda_graph=not args.no_cuda_graph,
            self_collision_check=True,
            optimization_dt=float(args.opt_dt),
            interpolation_steps=4,
            num_seeds=1,
            non_terminal_tool_pose_weight_factor=float(args.pose_weight_factor),
        )
        try:
            cfg = ModelPredictiveControlCfg.create(**common_kw, use_graph_seed=True)
            graph_seed = True
        except Exception as exc:  # noqa: BLE001
            print(f"use_graph_seed 不可用，回退: {exc}")
            cfg = ModelPredictiveControlCfg.create(**common_kw, use_graph_seed=False)
            graph_seed = False
        mpc = ModelPredictiveControl(cfg)
        joint_names = list(mpc.joint_names)
        assert list(mpc.tool_frames) == [TCP_BODY], mpc.tool_frames
        servo = JointTargetServo(
            joint_limits=mpc.kinematics.get_joint_limits(),
            servo_dt_s=float(args.opt_dt),
            kp=8.0,
            kd=0.1,
        )
        # 用当前 MuJoCo 姿态初始化（勿弹到 retract）
        q_hold = np.asarray(q_hold, dtype=np.float32).reshape(-1).copy()
        if q_hold.shape[0] != len(joint_names):
            q_def = (
                mpc.default_joint_state.position.detach()
                .cpu()
                .numpy()
                .astype(np.float32)
                .reshape(-1)
            )
            q_hold = q_def.copy()
            write_arm_q(model, data, q_hold)
            mujoco.mj_forward(model, data)
        current_js = make_js(
            torch.tensor(q_hold, device=device, dtype=torch.float32).view(1, -1),
            joint_names,
        )
        servo.reset(current_js)
        # 勿显式传 tool_frames：cuRobo 用 `not in` 检查有误
        mpc.setup(current_js)
        if graph_seed and hasattr(mpc, "warmup_graph_seed"):
            try:
                mpc.warmup_graph_seed()
            except Exception as exc:  # noqa: BLE001
                print(f"warmup_graph_seed 跳过: {exc}")
        if hasattr(mpc, "enable_tool_pose_tracking"):
            mpc.enable_tool_pose_tracking()
        print(
            f"MPC ready  joints={joint_names}\n"
            f"  mode=official(末帧+JointTargetServo)  opt_dt={args.opt_dt:g}s  "
            f"graph_seed={graph_seed}  pose_weight_factor={args.pose_weight_factor:g}"
        )

    def _load_scene_from_cache() -> tuple[int, int]:
        assert mpc is not None
        return _load_scene_into(mpc.scene_collision_checker)

    def _set_goal_from_pose(pos_b, quat_b, *, use_graph_seed: bool) -> bool:
        """官方：目标变化时 graph_seed；否则 run_ik=False 只更新笛卡尔位姿。"""
        assert mpc is not None and current_js is not None
        goal = goal_from_tcp(mpc, pos_b, quat_b)
        if use_graph_seed and hasattr(mpc, "update_goal_tool_poses_with_graph_seed"):
            try:
                ok = bool(
                    mpc.update_goal_tool_poses_with_graph_seed(
                        goal, current_state=current_js
                    )
                )
                if ok:
                    return True
                print("graph_seed 未成功，改用 update_goal_tool_poses(run_ik=False)")
            except Exception as exc:  # noqa: BLE001
                print(f"graph_seed 异常，回退: {exc}")
        return bool(mpc.update_goal_tool_poses(goal, run_ik=False))

    sensor_period = 1.0 / max(args.sensor_hz, 1e-3)
    # 官方：伺服一步 = optimization_dt；墙钟节拍对齐 opt-dt
    exec_dt = float(args.opt_dt)
    if abs(float(args.exec_dt) - exec_dt) > 1e-6:
        print(f"提示: exec_dt 已对齐官方伺服为 opt_dt={exec_dt:g}s")
    viz_period = 1.0 / 30.0
    t0 = time.time()
    next_sensor = next_viz = next_exec = t0
    pc_handle = None
    last_mpc_ms = 0.0
    last_n_cuboids = 0
    goal_locked = {"ok": False}
    mpc_cycle = {"n": 0}
    soft_state = {
        "last_t": -1e9,
        # 远离后重新 armed，进入 near 区触发一次
        "near_armed": True,
    }

    def _soft_restart(reason: str) -> float:
        """零速 + servo.reset + graph_seed（模拟手动停开）。返回 graph_seed 耗时 ms。"""
        nonlocal current_js, q_hold
        assert mpc is not None and servo is not None
        q_now = np.asarray(q_hold, dtype=np.float32).reshape(-1)
        current_js = make_js(
            torch.tensor(q_now, device=device, dtype=torch.float32).view(1, -1),
            joint_names,
        )
        servo.reset(current_js)
        pos_b, quat_b = pose_base_from_world(
            locked_goal["position"],
            locked_goal["wxyz"],
            R_wb,
            p_wb,
            q_wb,
        )
        t0g = time.time()
        ok = _set_goal_from_pose(pos_b, quat_b, use_graph_seed=True)
        goal_locked["ok"] = bool(ok)
        soft_state["last_t"] = time.time()
        goal_ms = (time.time() - t0g) * 1000.0
        print(
            f"  ↺ 软重启 [{reason}]  graph_seed={'ok' if ok else 'fail'}  "
            f"{goal_ms:.1f}ms  |v|→0"
        )
        return goal_ms

    def _soft_ready() -> bool:
        return (time.time() - float(soft_state["last_t"])) >= float(
            args.soft_cooldown_s
        )

    def _mpc_step(*, set_goal: bool) -> tuple[int, int, bool]:
        """官方环：更新障碍 →（可选）设目标 → optimize → 取末帧 → JointTargetServo.step。"""
        nonlocal last_mpc_ms, last_n_cuboids, q_hold, current_js
        assert mpc is not None and servo is not None and current_js is not None
        t_all = time.time()
        t0s = time.time()
        n_cub, n_pts = _load_scene_from_cache()
        scene_ms = (time.time() - t0s) * 1000.0
        last_n_cuboids = n_cub

        ok = goal_locked["ok"]
        goal_ms = 0.0
        do_goal = bool(set_goal) or bool(args.live_goal)
        soft_tag = ""
        if do_goal:
            goal_src = gizmo_pose if (args.live_goal and not set_goal) else locked_goal
            pos_b, quat_b = pose_base_from_world(
                goal_src["position"],
                goal_src["wxyz"],
                R_wb,
                p_wb,
                q_wb,
            )
            t0g = time.time()
            ok = _set_goal_from_pose(pos_b, quat_b, use_graph_seed=bool(set_goal))
            goal_ms = (time.time() - t0g) * 1000.0
            if set_goal:
                goal_locked["ok"] = bool(ok)
                soft_state["near_armed"] = True
                soft_state["last_t"] = time.time()

        q_before = (
            current_js.position.detach().cpu().numpy().reshape(-1).astype(np.float64)
        )
        t_step = time.time()
        result = mpc.optimize_action_sequence(current_js)
        last_mpc_ms = (time.time() - t_step) * 1000.0
        seq = getattr(result, "action_sequence", None)
        exec_dq = 0.0
        n_frames = 0
        skipped_step = False
        if seq is not None and getattr(seq, "position", None) is not None:
            pos = seq.position
            if pos.ndim >= 2 and pos.shape[1] > 0:
                n_frames = int(pos.shape[1])
                q_last = (
                    pos[:, -1, :]
                    .detach()
                    .cpu()
                    .numpy()
                    .reshape(-1)
                    .astype(np.float64)
                )
                planned_dq = float(np.linalg.norm(q_last - q_before))
                # 剧烈步进：跳过本步，零速重播种
                if (
                    planned_dq > float(args.soft_dq)
                    and _soft_ready()
                    and not set_goal
                ):
                    goal_ms += _soft_restart(f"violent dq={planned_dq:.4f}")
                    soft_tag = " soft=violent"
                    skipped_step = True
                else:
                    vel_t = (
                        seq.velocity[:, -1, :]
                        if getattr(seq, "velocity", None) is not None
                        else None
                    )
                    acc_t = (
                        seq.acceleration[:, -1, :]
                        if getattr(seq, "acceleration", None) is not None
                        else None
                    )
                    target_state = make_js(
                        pos[:, -1, :].clone(),
                        joint_names,
                        velocity=vel_t,
                        acceleration=acc_t,
                    )
                    servo.set_target(target_state)
                    current_js = servo.step(current_js)
                    if current_js.velocity is not None:
                        current_js.velocity = current_js.velocity.clamp(-1, 1)

                    q_hold = (
                        current_js.position.detach()
                        .cpu()
                        .numpy()
                        .reshape(-1)
                        .astype(np.float32)
                    )
                    exec_dq = float(
                        np.linalg.norm(q_hold.astype(np.float64) - q_before)
                    )

        write_arm_q(model, data, q_hold)
        mujoco.mj_forward(model, data)
        p_tcp_now, _ = mujoco_tcp_world(model, data)
        tcp_err = float(np.linalg.norm(p_tcp_now - locked_goal["position"]))
        vel_n = 0.0
        if current_js.velocity is not None:
            vel_n = float(
                torch.linalg.norm(current_js.velocity.reshape(-1)).detach().cpu()
            )

        soft_near = float(args.soft_near_m)
        # 离开近区后重新武装
        if tcp_err > soft_near * 1.25:
            soft_state["near_armed"] = True
        # 接近目标：进入 near 区软重启一次（模拟手动停开）
        if (
            not skipped_step
            and not set_goal
            and soft_state["near_armed"]
            and tcp_err < soft_near
            and tcp_err >= float(args.reach_tol)
            and _soft_ready()
        ):
            goal_ms += _soft_restart(f"near err={tcp_err*1000:.0f}mm")
            soft_state["near_armed"] = False
            soft_tag = " soft=near"
            # 软重启后重测速度（应为 0）
            vel_n = 0.0
            if current_js.velocity is not None:
                vel_n = float(
                    torch.linalg.norm(current_js.velocity.reshape(-1)).detach().cpu()
                )

        total_ms = (time.time() - t_all) * 1000.0
        mpc_cycle["n"] += 1
        print(
            f"MPC#{mpc_cycle['n']:04d}  "
            f"opt={last_mpc_ms:.1f}ms scene={scene_ms:.1f}ms goal={goal_ms:.1f}ms "
            f"total={total_ms:.1f}ms | "
            f"[servo] exec_dq={exec_dq:.4f}rad frames={n_frames} |v|={vel_n:.4f} "
            f"goal={'set' if do_goal else 'lock'}{soft_tag} | "
            f"tcp_err={tcp_err*1000:.1f}mm cuboids={n_cub} pts={n_pts}"
            + (" ⚠plan≈0" if exec_dq < 1e-4 and not skipped_step else "")
        )
        return n_cub, n_pts, bool(ok)

    try:
        while True:
            now = time.time()
            if args.duration > 0 and (now - t0) >= args.duration:
                break

            write_arm_q(model, data, q_hold)
            mujoco.mj_forward(model, data)

            base_id = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, BASE_BODY
            )
            R_wb = data.xmat[base_id].reshape(3, 3).copy()
            p_wb = data.xpos[base_id].copy()
            q_wb = data.xquat[base_id].copy().astype(np.float64)

            if now >= next_sensor:
                next_sensor = now + sensor_period
                sample_rangefinders(model, data)
                tof_frames = step_tof_frames(
                    tof_readers, tof_sims, data, sensor_period
                )
                pts_w, dists = collect_hits_world(
                    model, data, prefixes, tof_frames, cutoff=float(args.cutoff)
                )
                if not args.no_robot_filter and len(pts_w) and (
                    arm_spheres or body_geom_ids
                ):
                    pts_w, dists, _n_self = filter_points_on_robot(
                        pts_w,
                        dists,
                        model,
                        data,
                        arm_spheres,
                        geom_ids=body_geom_ids,
                        margin=float(args.robot_filter_margin),
                    )
                pts_b = world_to_base(pts_w, R_wb, p_wb)
                if len(pts_b):
                    keep = np.linalg.norm(pts_b, axis=1) >= float(args.min_range)
                    pts_w, pts_b, dists = pts_w[keep], pts_b[keep], dists[keep]
                if len(pts_b) > args.max_spheres:
                    pts_w = pts_w[: args.max_spheres]
                    pts_b = pts_b[: args.max_spheres]
                    dists = dists[: args.max_spheres]
                cached_pts_w, cached_pts_b, cached_dists = pts_w, pts_b, dists
                _rebuild_obs_cuboids_world(R_wb, p_wb)

            if want_mpc["stop"]:
                want_mpc["stop"] = False
                if mpc_active:
                    mpc_active = False
                    goal_locked["ok"] = False
                    status.content = "**状态**：已停止 MPC。可再设目标后开始。"
                    print("\nMPC 已停止。")
                    if bool(show_gizmo.value):
                        goal_ctrl.visible = True

            if want_mpc["start"]:
                want_mpc["start"] = False
                try:
                    locked_goal["position"] = gizmo_pose["position"].copy()
                    locked_goal["wxyz"] = gizmo_pose["wxyz"].copy()
                    pos_b, quat_b = pose_base_from_world(
                        locked_goal["position"],
                        locked_goal["wxyz"],
                        R_wb,
                        p_wb,
                        q_wb,
                    )
                    # 先用全局规划检查可达（当前关节 → 目标）
                    status.content = "**状态**：全局规划检查目标可达性…"
                    print("\n—— 全局规划可达性检查 ——")
                    reachable, detail, reach_ms = _check_goal_reachable(
                        pos_b, quat_b, q_hold
                    )
                    print(f"可达性: {detail}  ({reach_ms:.0f} ms)")
                    if not reachable:
                        mpc_active = False
                        goal_locked["ok"] = False
                        status.content = (
                            f"**状态**：目标不可达（全局规划失败）  "
                            f"{detail}  {reach_ms:.0f}ms"
                        )
                        print("目标不可达，取消 MPC。")
                        if bool(show_gizmo.value):
                            goal_ctrl.visible = True
                        continue

                    _ensure_mpc()
                    assert mpc is not None and servo is not None
                    # 关节名可能在加载 MPC 后更新
                    current_js = make_js(
                        torch.tensor(
                            q_hold, device=device, dtype=torch.float32
                        ).view(1, -1),
                        joint_names,
                    )
                    servo.reset(current_js)
                    goal_locked["ok"] = False
                    soft_state["near_armed"] = True
                    soft_state["last_t"] = -1e9
                    print("—— MPC 开始（官方末帧+JointTargetServo）——")
                    n_cub, n_pts, ok = _mpc_step(set_goal=True)
                    mpc_active = True
                    goal_ctrl.visible = False
                    next_exec = time.time() + exec_dt
                    status.content = (
                        f"**状态**：MPC 运行中  cuboids={n_cub}  "
                        f"opt={last_mpc_ms:.0f}ms  reach={reach_ms:.0f}ms"
                        + ("" if ok else "（位姿跟踪）")
                    )
                except Exception as exc:  # noqa: BLE001
                    mpc_active = False
                    goal_locked["ok"] = False
                    status.content = f"**状态**：MPC 启动失败：{exc}"
                    print(f"\nMPC 启动异常: {exc}")

            # 官方：每拍 optimize → 末帧 → servo.step → 写回 MuJoCo
            if mpc_active and now >= next_exec:
                try:
                    n_cub, n_pts, _ok = _mpc_step(set_goal=False)
                    next_exec = now + exec_dt
                    p_tcp_now, _ = mujoco_tcp_world(model, data)
                    err = float(
                        np.linalg.norm(p_tcp_now - locked_goal["position"])
                    )
                    status.content = (
                        f"**状态**：MPC  cuboids={last_n_cuboids}  "
                        f"opt={last_mpc_ms:.0f} ms  err={err*1000:.0f} mm"
                    )
                    if err < float(args.reach_tol) and not args.live_goal:
                        mpc_active = False
                        goal_locked["ok"] = False
                        status.content = (
                            f"**状态**：已到达目标（err={err*1000:.0f} mm）。"
                        )
                        print(f"\nMPC 到达目标  err={err*1000:.1f} mm")
                        if bool(show_gizmo.value):
                            goal_ctrl.visible = True
                except Exception as exc:  # noqa: BLE001
                    mpc_active = False
                    goal_locked["ok"] = False
                    status.content = f"**状态**：MPC 异常：{exc}"
                    print(f"\nMPC 异常: {exc}")
                    if bool(show_gizmo.value):
                        goal_ctrl.visible = True

            if now >= next_viz:
                next_viz = now + viz_period
                robot_proxy.sync(data)
                p_tcp_w, q_tcp_w = mujoco_tcp_world(model, data)
                tcp_frame.position = tuple(p_tcp_w.tolist())
                tcp_frame.wxyz = tuple(q_tcp_w.tolist())

                overlay = robot_sphere_overlay["obj"]
                if overlay is not None and bool(show_robot_spheres.value):
                    overlay.sync(data)
                if bool(show_tof_cuboids.value):
                    tof_cuboid_viz.sync(cached_obs_cuboids_w)
                if mj_obstacle_viz is not None and bool(show_mj_obstacles.value):
                    mj_obstacle_viz.sync(data)

                if (
                    not mpc_active
                    and bool(show_gizmo.value)
                    and not goal_ctrl.visible
                ):
                    goal_ctrl.visible = True

                if len(cached_pts_w) > 0:
                    colors = color_by_distance(cached_dists)
                    if pc_handle is None:
                        pc_handle = server.scene.add_point_cloud(
                            "/tof/world_points",
                            points=cached_pts_w,
                            colors=colors,
                            point_size=0.012,
                            point_shape="circle",
                        )
                    else:
                        pc_handle.points = cached_pts_w
                        pc_handle.colors = colors
                        pc_handle.visible = True
                elif pc_handle is not None:
                    pc_handle.visible = False

            time.sleep(0.001)
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        server.stop()
    print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
