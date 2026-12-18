"""ToF 点云 → 自滤 → DBSCAN Cuboid（供 MotionPlanner 场景更新）。"""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LIB_DIR = Path(__file__).resolve().parent
CUROBO_DIR = LIB_DIR.parent
REPO_ROOT = CUROBO_DIR.parent
sys.path.insert(0, str(CUROBO_DIR))
sys.path.insert(0, str(LIB_DIR))
sys.path.insert(0, str(REPO_ROOT / "sensors" / "test"))
sys.path.insert(0, str(REPO_ROOT / "sensors"))

from robot import RIGHT_ARM_YML  # noqa: E402


def world_to_base(points_w, R_wb, p_wb):
    """世界系行向量 → 基座系。等价于 R_wb.T @ (p - p_wb)。"""
    if len(points_w) == 0:
        return points_w
    return ((points_w - p_wb.reshape(1, 3)) @ R_wb).astype(np.float32)


def rotmat_to_wxyz(R: np.ndarray) -> np.ndarray:
    """3×3 旋转矩阵 → 四元数 (w, x, y, z)。"""
    R = np.asarray(R, dtype=np.float64).reshape(3, 3)
    t = float(np.trace(R))
    if t > 0.0:
        s = 0.5 / np.sqrt(t + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-12 else np.array([1.0, 0.0, 0.0, 0.0])


def cuboids_world_to_base(cuboids_w, R_wb, p_wb):
    """世界系轴对齐 Cuboid → 基座系（带姿态），供 cuRobo 使用。

    right_base_link 相对世界有约 90° 旋转；若只平移中心、姿态保持单位四元数，
    障碍在 Viser/规划里会看起来转了 90°、尺寸轴错位。
    """
    from curobo.scene import Cuboid

    R_wb = np.asarray(R_wb, dtype=np.float64).reshape(3, 3)
    p_wb = np.asarray(p_wb, dtype=np.float64).reshape(3)
    R_bw = R_wb.T
    q_bw = rotmat_to_wxyz(R_bw)
    out = []
    for c in cuboids_w:
        cw = np.asarray(c.pose[:3], dtype=np.float64)
        cb = R_bw @ (cw - p_wb)
        out.append(
            Cuboid(
                name=c.name,
                dims=[float(x) for x in c.dims],
                pose=[
                    float(cb[0]),
                    float(cb[1]),
                    float(cb[2]),
                    float(q_bw[0]),
                    float(q_bw[1]),
                    float(q_bw[2]),
                    float(q_bw[3]),
                ],
            )
        )
    return out


def dbscan_labels(pts: np.ndarray, eps: float, min_samples: int) -> np.ndarray:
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


def filter_near_points(pts_b, dists, max_range: float):
    if len(pts_b) == 0:
        return pts_b, dists
    keep = dists <= float(max_range)
    return pts_b[keep], dists[keep]


def _percentile_aabb(
    cluster_pts: np.ndarray,
    *,
    pad: float,
    min_edge: float,
    q_low: float = 5.0,
    q_high: float = 95.0,
) -> tuple[np.ndarray, np.ndarray]:
    """分位数 AABB，抑制离群点把盒子撑大。返回 (center, dims)。"""
    pts = np.asarray(cluster_pts, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 1:
        center = pts[0].copy()
        dims = np.full(3, float(min_edge), dtype=np.float64)
        return center, dims
    lo = np.percentile(pts, float(q_low), axis=0)
    hi = np.percentile(pts, float(q_high), axis=0)
    center = 0.5 * (lo + hi)
    dims = np.maximum((hi - lo) + 2.0 * float(pad), float(min_edge))
    return center, dims


def cluster_points_to_cuboids(
    pts_b: np.ndarray,
    *,
    eps: float = 0.06,
    min_samples: int = 3,
    pad: float = 0.01,
    max_cuboids: int = 48,
    include_noise: bool = False,
    max_dim: float = 0.30,
    percentile_low: float = 5.0,
    percentile_high: float = 95.0,
):
    """DBSCAN 聚类后做轴对齐盒。默认不用噪声点方块，AABB 用分位数。"""
    from curobo.scene import Cuboid

    if len(pts_b) == 0:
        return [], 0
    labels = dbscan_labels(pts_b, eps=eps, min_samples=min_samples)
    cuboids = []
    min_edge = max(2.0 * float(pad), 0.015)
    dim_cap = float(max_dim) if max_dim and max_dim > 0 else None

    def _aabb(name: str, cluster_pts: np.ndarray):
        center, dims = _percentile_aabb(
            cluster_pts,
            pad=pad,
            min_edge=min_edge,
            q_low=percentile_low,
            q_high=percentile_high,
        )
        if dim_cap is not None:
            dims = np.minimum(dims, dim_cap)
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

    for cid in sorted(set(int(x) for x in labels if x >= 0)):
        cuboids.append(_aabb(f"tof_c{cid}", pts_b[labels == cid]))
        if len(cuboids) >= max_cuboids:
            break
    if include_noise:
        noise = pts_b[labels < 0]
        for i, p in enumerate(noise):
            if len(cuboids) >= max_cuboids:
                break
            cuboids.append(
                Cuboid(
                    name=f"tof_n{i}",
                    dims=[min_edge, min_edge, min_edge],
                    pose=[float(p[0]), float(p[1]), float(p[2]), 1.0, 0.0, 0.0, 0.0],
                )
            )
    return cuboids, len(pts_b)


def _greedy_merge_voxels(
    occupied: set[tuple[int, int, int]],
) -> list[tuple[tuple[int, int, int], tuple[int, int, int]]]:
    """把占用体素贪心合并成轴对齐矩形块。返回 [(imin,imax) 各为 (ix,iy,iz)]。"""
    unused = set(occupied)
    boxes: list[tuple[tuple[int, int, int], tuple[int, int, int]]] = []
    while unused:
        ix, iy, iz = min(unused)
        # 沿 +X 拉长
        x1 = ix
        while (x1 + 1, iy, iz) in unused:
            x1 += 1
        # 沿 +Y 扩展整条 X 带
        y1 = iy
        while True:
            row = {(x, y1 + 1, iz) for x in range(ix, x1 + 1)}
            if not row.issubset(unused):
                break
            y1 += 1
        # 沿 +Z 扩展整块 XY 板
        z1 = iz
        while True:
            slab = {(x, y, z1 + 1) for x in range(ix, x1 + 1) for y in range(iy, y1 + 1)}
            if not slab.issubset(unused):
                break
            z1 += 1
        block = {(x, y, z) for x in range(ix, x1 + 1) for y in range(iy, y1 + 1) for z in range(iz, z1 + 1)}
        unused -= block
        boxes.append(((ix, iy, iz), (x1, y1, z1)))
    return boxes


class VoxelObstacleMap:
    """体素占用图：跨帧衰减 + 命中累加，再贪心合并为小 Cuboid。

    比「整簇一个大 AABB」精细，比逐点方块更稳、数量更可控。
    """

    def __init__(
        self,
        *,
        voxel_size: float = 0.035,
        hit_gain: float = 1.0,
        decay: float = 0.65,
        confirm_score: float = 1.6,
        keep_score: float = 0.8,
        min_points: int = 1,
        pad: float = 0.004,
        max_voxels: int = 256,
        max_cuboids: int = 96,
        merge: bool = True,
    ) -> None:
        self.voxel_size = float(voxel_size)
        self.hit_gain = float(hit_gain)
        self.decay = float(decay)
        self.confirm_score = float(confirm_score)
        self.keep_score = float(keep_score)
        self.min_points = max(1, int(min_points))
        self.pad = float(pad)
        self.max_voxels = max(1, int(max_voxels))
        self.max_cuboids = max(1, int(max_cuboids))
        self.merge = bool(merge)
        self._scores: dict[tuple[int, int, int], float] = {}

    def reset(self) -> None:
        self._scores.clear()

    def _ijk(self, pts: np.ndarray) -> np.ndarray:
        vs = self.voxel_size
        return np.floor(np.asarray(pts, dtype=np.float64) / vs).astype(np.int32)

    def update(self, pts_w: np.ndarray) -> list:
        """写入本帧点云，返回世界系 Cuboid 列表。"""
        from curobo.scene import Cuboid

        # 衰减
        dead = []
        for k, s in self._scores.items():
            s2 = s * self.decay
            if s2 < self.keep_score * 0.25:
                dead.append(k)
            else:
                self._scores[k] = s2
        for k in dead:
            del self._scores[k]

        pts = np.asarray(pts_w, dtype=np.float64).reshape(-1, 3)
        if len(pts):
            ijk = self._ijk(pts)
            # 统计每体素点数
            uniq, counts = np.unique(ijk, axis=0, return_counts=True)
            for (ix, iy, iz), cnt in zip(uniq, counts):
                if int(cnt) < self.min_points:
                    continue
                key = (int(ix), int(iy), int(iz))
                self._scores[key] = self._scores.get(key, 0.0) + self.hit_gain

        # 裁剪过多体素：保留分数最高的
        if len(self._scores) > self.max_voxels:
            ranked = sorted(self._scores.items(), key=lambda kv: kv[1], reverse=True)
            self._scores = dict(ranked[: self.max_voxels])

        occupied = {k for k, s in self._scores.items() if s >= self.confirm_score}
        if not occupied:
            return []

        vs = self.voxel_size
        pad = self.pad
        if self.merge:
            boxes = _greedy_merge_voxels(occupied)
        else:
            boxes = [(ijk, ijk) for ijk in sorted(occupied)]

        # 盒子多时优先保留体积较大的（更可能是真障碍主体）
        if len(boxes) > self.max_cuboids:
            def _vol(b):
                a, c = b
                return (c[0] - a[0] + 1) * (c[1] - a[1] + 1) * (c[2] - a[2] + 1)

            boxes = sorted(boxes, key=_vol, reverse=True)[: self.max_cuboids]

        cuboids = []
        for i, ((x0, y0, z0), (x1, y1, z1)) in enumerate(boxes):
            mn = np.array([x0, y0, z0], dtype=np.float64) * vs
            mx = (np.array([x1, y1, z1], dtype=np.float64) + 1.0) * vs
            center = 0.5 * (mn + mx)
            dims = (mx - mn) + 2.0 * pad
            cuboids.append(
                Cuboid(
                    name=f"tof_v{i}",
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
            )
        return cuboids


@dataclass
class _ObsTrack:
    track_id: int
    center: np.ndarray  # (3,)
    dims: np.ndarray  # (3,)
    hits: int = 0
    misses: int = 0
    confirmed: bool = False


class ObstacleTracker:
    """跨帧关联 + EMA 平滑 + 出现/消失消抖，抑制 ToF Cuboid 抖动与胀大。"""

    def __init__(
        self,
        *,
        match_dist: float = 0.12,
        alpha_center: float = 0.35,
        alpha_dims_grow: float = 0.20,
        alpha_dims_shrink: float = 0.45,
        confirm_frames: int = 3,
        lose_frames: int = 5,
        max_tracks: int = 48,
        max_dim: float = 0.30,
    ) -> None:
        self.match_dist = float(match_dist)
        self.alpha_center = float(alpha_center)
        self.alpha_dims_grow = float(alpha_dims_grow)
        self.alpha_dims_shrink = float(alpha_dims_shrink)
        self.confirm_frames = max(1, int(confirm_frames))
        self.lose_frames = max(1, int(lose_frames))
        self.max_tracks = max(1, int(max_tracks))
        self.max_dim = float(max_dim) if max_dim and max_dim > 0 else None
        self._tracks: list[_ObsTrack] = []
        self._next_id = 0

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 0

    def update(self, detections: list) -> list:
        """输入当帧世界系 Cuboid 列表，返回消抖后的稳定 Cuboid（仅 confirmed）。"""
        from curobo.scene import Cuboid

        det_centers = []
        det_dims = []
        for c in detections:
            det_centers.append(np.asarray(c.pose[:3], dtype=np.float64))
            det_dims.append(np.asarray(c.dims, dtype=np.float64))
        n_det = len(det_centers)
        n_trk = len(self._tracks)
        matched_det = set()
        matched_trk = set()

        # 贪心按距离匹配
        pairs: list[tuple[float, int, int]] = []
        for ti, tr in enumerate(self._tracks):
            for di in range(n_det):
                d = float(np.linalg.norm(tr.center - det_centers[di]))
                if d <= self.match_dist:
                    pairs.append((d, ti, di))
        pairs.sort(key=lambda x: x[0])
        for _d, ti, di in pairs:
            if ti in matched_trk or di in matched_det:
                continue
            matched_trk.add(ti)
            matched_det.add(di)
            tr = self._tracks[ti]
            c_new = det_centers[di]
            d_new = det_dims[di]
            tr.center = (1.0 - self.alpha_center) * tr.center + self.alpha_center * c_new
            # 胀慢缩快，避免偶然离群把盒子撑住不缩
            grow = d_new > tr.dims
            alpha = np.where(grow, self.alpha_dims_grow, self.alpha_dims_shrink)
            tr.dims = (1.0 - alpha) * tr.dims + alpha * d_new
            if self.max_dim is not None:
                tr.dims = np.minimum(tr.dims, self.max_dim)
            tr.hits += 1
            tr.misses = 0
            if tr.hits >= self.confirm_frames:
                tr.confirmed = True

        # 未匹配 track：miss++
        survivors: list[_ObsTrack] = []
        for ti, tr in enumerate(self._tracks):
            if ti in matched_trk:
                survivors.append(tr)
                continue
            tr.misses += 1
            if tr.misses < self.lose_frames:
                survivors.append(tr)
        self._tracks = survivors

        # 新检测 → 新 track
        for di in range(n_det):
            if di in matched_det:
                continue
            if len(self._tracks) >= self.max_tracks:
                break
            dims = det_dims[di].copy()
            if self.max_dim is not None:
                dims = np.minimum(dims, self.max_dim)
            self._tracks.append(
                _ObsTrack(
                    track_id=self._next_id,
                    center=det_centers[di].copy(),
                    dims=dims,
                    hits=1,
                    misses=0,
                    confirmed=self.confirm_frames <= 1,
                )
            )
            self._next_id += 1

        out = []
        for tr in self._tracks:
            if not tr.confirmed:
                continue
            out.append(
                Cuboid(
                    name=f"tof_t{tr.track_id}",
                    dims=[float(tr.dims[0]), float(tr.dims[1]), float(tr.dims[2])],
                    pose=[
                        float(tr.center[0]),
                        float(tr.center[1]),
                        float(tr.center[2]),
                        1.0,
                        0.0,
                        0.0,
                        0.0,
                    ],
                )
            )
        return out


# 固定槽位：便于碰撞 checker 增量改 pose/dims/enable，避免每帧 clear+全量 load。
_SCENE_PAD_DIMS = [0.001, 0.001, 0.001]
_SCENE_PAD_POSE = [10.0, 10.0, 10.0, 1.0, 0.0, 0.0, 0.0]


def pad_scene_cuboids(floor, obs_cuboids: list, max_cuboids: int) -> list:
    """floor + slot_0..slot_{N-1}；多余槽放到远处并保持同名，供增量灌场景。"""
    from curobo.scene import Cuboid

    n = max(0, int(max_cuboids))
    out = [floor]
    obs = list(obs_cuboids)[:n]
    for i in range(n):
        if i < len(obs):
            c = obs[i]
            dims = [float(x) for x in list(c.dims)[:3]]
            pose = [float(x) for x in list(c.pose)[:7]]
            if len(pose) < 7:
                pose = list(_SCENE_PAD_POSE)
            out.append(Cuboid(name=f"slot_{i}", dims=dims, pose=pose))
        else:
            out.append(
                Cuboid(
                    name=f"slot_{i}",
                    dims=list(_SCENE_PAD_DIMS),
                    pose=list(_SCENE_PAD_POSE),
                )
            )
    return out


def _cuboid_is_inactive_slot(name: str, dims, pose) -> bool:
    if not str(name).startswith("slot_"):
        return False
    d = [float(x) for x in list(dims)[:3]]
    return max(d) <= 0.002


def apply_cuboids_to_checker(checker, scene_cuboids: list) -> str:
    """把 cuboid 列表同步到单个 scene_collision_checker。

    首次（或缺槽位）走一次 load_collision_model；之后只 update pose/dims/enable。
    返回 \"full\" 或 \"incr\"。
    """
    from curobo.scene import Scene
    from curobo.types import DeviceCfg, Pose

    if checker is None:
        return "skip"

    cuboids = list(scene_cuboids)
    expected = {c.name for c in cuboids}
    try:
        existing = set(checker.get_obstacle_names(0) or [])
        seeded = expected.issubset(existing) and len(expected) > 0
    except Exception:  # noqa: BLE001
        seeded = False

    if not seeded:
        # load_from_scene_cfg 内部会 clear 再 add；不要再额外 clear_cache。
        checker.load_collision_model(Scene(cuboid=cuboids))
        for c in cuboids:
            if str(c.name) == "floor":
                continue
            try:
                checker.enable_obstacle(
                    c.name,
                    enable=not _cuboid_is_inactive_slot(c.name, c.dims, c.pose),
                )
            except Exception:  # noqa: BLE001
                pass
        return "full"

    data = getattr(checker, "data", None)
    dcfg = getattr(data, "device_cfg", None) or DeviceCfg()
    cuboid_store = getattr(data, "cuboids", None)
    import torch

    for c in cuboids:
        name = str(c.name)
        if name == "floor":
            continue
        pose_list = [float(x) for x in list(c.pose)[:7]]
        if len(pose_list) < 7:
            pose_list = list(_SCENE_PAD_POSE)
        dims = [float(x) for x in list(c.dims)[:3]]
        active = not _cuboid_is_inactive_slot(name, dims, pose_list)
        try:
            if active:
                pose = Pose.from_list(pose_list, device_cfg=dcfg)
                checker.update_obstacle_pose(name, pose)
                if cuboid_store is not None:
                    cuboid_store.update_dims(
                        name,
                        torch.as_tensor(dims, device=dcfg.device, dtype=torch.float32),
                    )
            checker.enable_obstacle(name, enable=active)
        except Exception:  # noqa: BLE001
            checker.load_collision_model(Scene(cuboid=cuboids))
            return "full"
    return "incr"


def load_arm_collision_spheres(model, yml_path: Path = RIGHT_ARM_YML):
    import mujoco
    import yaml

    with open(yml_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    spheres_cfg = cfg["robot_cfg"]["kinematics"]["collision_spheres"]
    buffer = float(
        cfg["robot_cfg"]["kinematics"].get("collision_sphere_buffer", 0.0) or 0.0
    )
    entries = []
    for link_name, spheres in spheres_cfg.items():
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, link_name)
        if bid < 0:
            continue
        for s in spheres:
            entries.append(
                (
                    int(bid),
                    np.asarray(s["center"], dtype=np.float64),
                    float(s["radius"]) + buffer,
                )
            )
    return entries


def load_mujoco_collision_geom_ids(model, *, geom_group: int = 3) -> list[int]:
    import mujoco

    allowed = {
        int(mujoco.mjtGeom.mjGEOM_BOX),
        int(mujoco.mjtGeom.mjGEOM_SPHERE),
        int(mujoco.mjtGeom.mjGEOM_CYLINDER),
        int(mujoco.mjtGeom.mjGEOM_CAPSULE),
    }
    out = []
    for i in range(model.ngeom):
        if int(model.geom_group[i]) != int(geom_group):
            continue
        if int(model.geom_type[i]) in allowed:
            out.append(int(i))
    return out


# ToF 常打在掌/指附近；规划球是开掌包络，仍用 body 邻域滤假障碍
HAND_NEAR_BODIES: tuple[str, ...] = (
    "right_tcp",
    "right_hand_hand_base",
    "right_hand_flange",
    "right_hand_thumb_distal",
    "right_hand_index_distal",
    "right_hand_middle_distal",
    "right_hand_ring_distal",
    "right_hand_pinky_distal",
)

# 抓取目标：杯子上的 ToF 点/体素不当作障碍，否则手够不近
CUP_NEAR_BODIES: tuple[str, ...] = ("cup",)

# 规划场景里当作固定/准静态障碍的机身（右臂靠 yml 自碰球，这里不重复）
# 只留底盘/腰腹 + 左臂远端；近肩胸口与左臂近端会永久穿右臂基座球
BODY_SCENE_PREFIXES: tuple[str, ...] = (
    "chassis_",
    "body_",
    "left_",
)

# 近肩 / 贴右臂基座：不得进场景，否则 start_collision_cost 恒 > 0
BODY_SCENE_EXCLUDE_BODIES: frozenset[str] = frozenset(
    {
        "body_link4",
        "left_base_link",
        "left_link1",
        "left_link2",
    }
)

# 左臂只保留更远端（前臂及以后）；近端与右肩同侧安装座重叠
BODY_SCENE_LEFT_ALLOW_PREFIXES: tuple[str, ...] = (
    "left_link3",
    "left_link4",
    "left_link5",
    "left_link6",
    "left_link7",
    "left_tcp",
    "left_hand_",
)

# 基座系下：geom 外包球若侵入该半径，视为贴肩，再滤掉
BODY_SCENE_NEAR_BASE_SKIP_M: float = 0.14


def mujoco_body_scene_cuboids_base(
    model,
    data,
    R_wb,
    p_wb,
    *,
    geom_group: int = 3,
    inflate: float = 0.01,
    body_prefixes: tuple[str, ...] | list[str] = BODY_SCENE_PREFIXES,
    exclude_bodies: frozenset[str] | set[str] | tuple[str, ...] | list[str] = (
        BODY_SCENE_EXCLUDE_BODIES
    ),
    left_allow_prefixes: tuple[str, ...] | list[str] = BODY_SCENE_LEFT_ALLOW_PREFIXES,
    near_base_skip_m: float = BODY_SCENE_NEAR_BASE_SKIP_M,
) -> list:
    """把机身/左臂等碰撞 primitive 收成基座系 Cuboid，供右臂规划避让。

    右臂自碰仍由 cuRobo yml 球处理；这里补上规划器原先看不到的肚子与左臂远端。
    刻意排除 body_link4 / 左臂近端，避免与右臂肩部球永久穿模。
    """
    import mujoco
    from curobo.scene import Cuboid

    R_wb = np.asarray(R_wb, dtype=np.float64).reshape(3, 3)
    p_wb = np.asarray(p_wb, dtype=np.float64).reshape(3)
    R_bw = R_wb.T
    pad = float(inflate)
    prefixes = tuple(body_prefixes)
    excluded = {str(x) for x in exclude_bodies}
    left_allow = tuple(left_allow_prefixes)
    near_r = float(near_base_skip_m)
    out: list = []

    for i in range(model.ngeom):
        if int(model.geom_group[i]) != int(geom_group):
            continue
        bid = int(model.geom_bodyid[i])
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
        if not bname or not any(bname.startswith(p) for p in prefixes):
            continue
        if bname in excluded:
            continue
        if bname.startswith("left_") and not any(
            bname.startswith(p) for p in left_allow
        ):
            continue
        gtype = int(model.geom_type[i])
        size = np.asarray(model.geom_size[i], dtype=np.float64)
        if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            dims = [
                float(2.0 * size[0] + 2.0 * pad),
                float(2.0 * size[1] + 2.0 * pad),
                float(2.0 * size[2] + 2.0 * pad),
            ]
        elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            r = float(size[0] + pad)
            dims = [2.0 * r, 2.0 * r, 2.0 * r]
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
            r = float(size[0] + pad)
            hh = float(size[1] + pad)
            dims = [2.0 * r, 2.0 * r, 2.0 * hh]
        elif gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            r = float(size[0] + pad)
            hl = float(size[1] + pad)
            dims = [2.0 * r, 2.0 * r, 2.0 * (hl + r)]
        else:
            continue

        pw = np.asarray(data.geom_xpos[i], dtype=np.float64)
        Rw = np.asarray(data.geom_xmat[i], dtype=np.float64).reshape(3, 3)
        pb = R_bw @ (pw - p_wb)
        # 外包球侵入右臂基座邻域 → 贴肩，丢掉
        half_diag = 0.5 * float(np.linalg.norm(dims))
        if float(np.linalg.norm(pb)) - half_diag < near_r:
            continue
        Rb = R_bw @ Rw
        qb = rotmat_to_wxyz(Rb)
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or f"g{i}"
        out.append(
            Cuboid(
                name=f"robotbody_{bname}_{gname}",
                dims=dims,
                pose=[
                    float(pb[0]),
                    float(pb[1]),
                    float(pb[2]),
                    float(qb[0]),
                    float(qb[1]),
                    float(qb[2]),
                    float(qb[3]),
                ],
            )
        )
    return out


def resolve_body_ids(model, names: tuple[str, ...] | list[str]) -> list[int]:
    import mujoco

    out: list[int] = []
    for name in names:
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if bid >= 0:
            out.append(int(bid))
    return out


def filter_points_near_bodies(
    pts_w: np.ndarray,
    dists: np.ndarray,
    data,
    body_ids: list[int] | tuple[int, ...],
    radius: float,
):
    """丢掉落在给定 body 邻域球内的点（用于忽略手部附近假障碍）。"""
    if len(pts_w) == 0 or not body_ids or float(radius) <= 0.0:
        return pts_w, dists, 0
    pts = pts_w.astype(np.float64)
    r = float(radius)
    near = np.zeros(len(pts), dtype=bool)
    for bid in body_ids:
        c = np.asarray(data.xpos[int(bid)], dtype=np.float64)
        near |= np.linalg.norm(pts - c, axis=1) <= r
    n_removed = int(near.sum())
    if n_removed == 0:
        return pts_w, dists, 0
    keep = ~near
    return pts_w[keep], dists[keep], n_removed


def filter_cuboids_near_bodies(
    cuboids_w: list,
    data,
    body_ids: list[int] | tuple[int, ...],
    radius: float,
    *,
    max_drop_dim: float | None = None,
) -> list:
    """丢掉中心落在手部邻域内的 ToF Cuboid（体素残留也会被清掉）。

    ``max_drop_dim`` 若给定，只丢掉最大边长不超过该值的小块，避免把手边的
    粉墙 / 蓝障整块从场景里删掉。
    """
    if not cuboids_w or not body_ids or float(radius) <= 0.0:
        return cuboids_w
    centers = []
    for bid in body_ids:
        centers.append(np.asarray(data.xpos[int(bid)], dtype=np.float64))
    centers_a = np.stack(centers, axis=0)
    r = float(radius)
    kept = []
    for c in cuboids_w:
        pose = getattr(c, "pose", None)
        if pose is None:
            kept.append(c)
            continue
        dims = getattr(c, "dims", None)
        if max_drop_dim is not None and dims is not None:
            if max(float(x) for x in list(dims)[:3]) > float(max_drop_dim):
                kept.append(c)
                continue
        p = np.asarray(pose[:3], dtype=np.float64)
        if float(np.linalg.norm(centers_a - p, axis=1).min()) <= r:
            continue
        kept.append(c)
    return kept


def filter_points_on_robot(
    pts_w: np.ndarray,
    dists: np.ndarray,
    model,
    data,
    spheres,
    *,
    geom_ids=None,
    margin: float = 0.03,
):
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
            centers[i] = R @ c_link + data.xpos[bid]
            radii[i] = float(r) + m
        d = np.linalg.norm(pts[:, None, :] - centers[None, :, :], axis=-1)
        on_robot |= (d < radii[None, :]).any(axis=1)
    for gid in geom_ids or ():
        if bool(on_robot.all()):
            break
        gtype = int(model.geom_type[gid])
        size = np.asarray(model.geom_size[gid], dtype=np.float64)
        center = np.asarray(data.geom_xpos[gid], dtype=np.float64)
        R = np.asarray(data.geom_xmat[gid], dtype=np.float64).reshape(3, 3)
        local = (pts - center) @ R
        if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
            half = size + m
            hit = (
                (np.abs(local[:, 0]) <= half[0])
                & (np.abs(local[:, 1]) <= half[1])
                & (np.abs(local[:, 2]) <= half[2])
            )
        elif gtype == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            hit = np.linalg.norm(local, axis=1) <= (size[0] + m)
        else:
            rad = size[0] + m
            half_h = size[1] + m
            if gtype == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
                half_h = size[1] + size[0] + m
            rho = np.linalg.norm(local[:, :2], axis=1)
            hit = (rho <= rad) & (np.abs(local[:, 2]) <= half_h)
        on_robot |= hit
    n_removed = int(on_robot.sum())
    if n_removed == 0:
        return pts_w, dists, 0
    keep = ~on_robot
    return pts_w[keep], dists[keep], n_removed


def cuboids_world_viz(cuboids_w) -> list[dict]:
    """世界系轴对齐 Cuboid → Viser 用字典（identity 姿态）。"""
    out = []
    for c in cuboids_w:
        out.append(
            {
                "dims": [float(x) for x in c.dims],
                "position": np.asarray(c.pose[:3], dtype=np.float64).copy(),
                "wxyz": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
            }
        )
    return out


def cuboids_base_to_world_viz(cuboids_b, R_wb, p_wb):
    """基座系 Cuboid → 世界系可视化（中心 + 基座姿态）。

    若 Cuboid 已带非单位姿态（由 cuboids_world_to_base 生成），会再左乘 R_wb。
    """
    R_wb = np.asarray(R_wb, dtype=np.float64).reshape(3, 3)
    p_wb = np.asarray(p_wb, dtype=np.float64).reshape(3)
    q_wb = rotmat_to_wxyz(R_wb)
    out = []
    for c in cuboids_b:
        pb = np.asarray(c.pose[:3], dtype=np.float64)
        pw = R_wb @ pb + p_wb
        pose_q = np.asarray(c.pose[3:7], dtype=np.float64)
        # pose_q 为基座系姿态；世界系 = q_wb ⊗ pose_q
        wxyz = _quat_mul(q_wb, pose_q)
        out.append(
            {
                "dims": [float(x) for x in c.dims],
                "position": pw,
                "wxyz": wxyz,
            }
        )
    return out


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = [float(v) for v in q1]
    w2, x2, y2, z2 = [float(v) for v in q2]
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )
