#!/usr/bin/env python3
"""手动拖右臂 + ToF 点云/障碍实时刷新（无 MotionPlanner / 无 MPC）。

交互：
  - GUI 关节滑条直接写 qpos
  - 拖 /drag/tcp → MuJoCo 雅可比位置 IK（可选）
  - ToF 点云 + Cuboid 按 sensor-hz 更新

用法::

    source /home/guangyun/curobo/.venv/bin/activate
    cd ~/Desktop/fiveages_w2_mujoco
    python cuRobo/apps/live_drag_obstacles/main.py --obstacles
"""
from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
APPS_DIR = HERE.parent
CUROBO_DIR = APPS_DIR.parent
REPO_ROOT = CUROBO_DIR.parent
LIB_DIR = CUROBO_DIR / "lib"
REPLAN_DIR = APPS_DIR / "live_motion_replan"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPLAN_DIR))
sys.path.insert(0, str(LIB_DIR))
sys.path.insert(0, str(APPS_DIR))
sys.path.insert(0, str(CUROBO_DIR))
sys.path.insert(0, str(REPO_ROOT / "sensors" / "test"))
sys.path.insert(0, str(REPO_ROOT / "sensors"))

from live_mujoco_viser import MujocoRobotProxy, color_by_distance, mat_to_wxyz  # noqa: E402
from live_tof import (  # noqa: E402
    CUTOFF_M,
    collect_processed_hits,
    discover_tof_prefixes,
    load_model,
    open_tof_pipeline,
    sample_rangefinders,
    step_tof_frames,
)
from robot import RIGHT_ARM_YML  # noqa: E402

from obstacles import (  # noqa: E402
    ObstacleTracker,
    VoxelObstacleMap,
    cluster_points_to_cuboids,
    cuboids_world_viz,
    filter_points_on_robot,
    load_arm_collision_spheres,
    load_mujoco_collision_geom_ids,
)

DEFAULT_XML = REPO_ROOT / "models" / "scene.xml"
ARM_YML = RIGHT_ARM_YML
ARM_JOINTS = [f"right_joint{i}" for i in range(1, 8)]
TCP_BODY = "right_tcp"
BASE_BODY = "right_base_link"


class TofCuboidViz:
    def __init__(self, server):
        self.server = server
        self.handles = []
        self.visible = True
        self._lock = threading.Lock()

    def _make_box(self, index: int):
        return self.server.scene.add_box(
            f"/tof/obstacle_cuboids/{index}",
            dimensions=(0.05, 0.05, 0.05),
            color=(255, 140, 40),
            opacity=0.35,
        )

    @staticmethod
    def _is_removed(handle) -> bool:
        impl = getattr(handle, "_impl", None)
        return bool(impl is not None and getattr(impl, "removed", False))

    def set_visible(self, visible: bool) -> None:
        with self._lock:
            self.visible = bool(visible)
            if not self.visible:
                for h in self.handles:
                    try:
                        h.visible = False
                    except RuntimeError:
                        pass

    def sync(self, cuboids_w: list[dict]) -> None:
        with self._lock:
            if not self.visible:
                return
            n = len(cuboids_w)
            while len(self.handles) < n:
                self.handles.append(self._make_box(len(self.handles)))
            for i in range(n):
                c = cuboids_w[i]
                h = self.handles[i]
                if self._is_removed(h):
                    h = self._make_box(i)
                    self.handles[i] = h
                try:
                    h.dimensions = tuple(float(x) for x in c["dims"])
                    h.position = tuple(float(x) for x in c["position"])
                    wxyz = c.get("wxyz")
                    if wxyz is not None:
                        h.wxyz = tuple(float(x) for x in wxyz)
                    h.visible = True
                except RuntimeError:
                    self.handles[i] = self._make_box(i)
            for i in range(n, len(self.handles)):
                try:
                    if not self._is_removed(self.handles[i]):
                        self.handles[i].visible = False
                except RuntimeError:
                    pass


class MujocoSceneObstacleViz:
    def __init__(self, server, model):
        import mujoco

        self.handles = []
        self.visible = True
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tof_obstacles")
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
            rgba = model.geom_rgba[i]
            h = server.scene.add_box(
                f"/mujoco/obstacles/{name or i}",
                dimensions=(float(2 * size[0]), float(2 * size[1]), float(2 * size[2])),
                color=(int(rgba[0] * 255), int(rgba[1] * 255), int(rgba[2] * 255)),
                opacity=0.55,
            )
            self.handles.append((i, h))

    def set_visible(self, visible: bool) -> None:
        self.visible = bool(visible)
        for _, h in self.handles:
            h.visible = self.visible

    def sync(self, data) -> None:
        if not self.visible:
            return
        for gid, h in self.handles:
            h.position = tuple(np.asarray(data.geom_xpos[gid], dtype=np.float64).tolist())
            h.wxyz = tuple(mat_to_wxyz(data.geom_xmat[gid]).tolist())


def write_arm_q(model, data, q):
    import mujoco

    for i, name in enumerate(ARM_JOINTS):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        data.qpos[int(model.jnt_qposadr[jid])] = float(q[i])


def read_arm_q(model, data) -> np.ndarray:
    import mujoco

    q = np.zeros(len(ARM_JOINTS), dtype=np.float32)
    for i, name in enumerate(ARM_JOINTS):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        q[i] = float(data.qpos[int(model.jnt_qposadr[jid])])
    return q


def mujoco_tcp_world(model, data):
    import mujoco

    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, TCP_BODY)
    return (
        data.xpos[bid].copy().astype(np.float64),
        data.xquat[bid].copy().astype(np.float64),
    )


def arm_dof_indices(model) -> tuple[list[int], list[tuple[float, float]], list[int]]:
    """返回 (nv 列索引, 关节限位, qposadr)。"""
    import mujoco

    cols: list[int] = []
    limits: list[tuple[float, float]] = []
    qadrs: list[int] = []
    for name in ARM_JOINTS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        cols.append(int(model.jnt_dofadr[jid]))
        qadrs.append(int(model.jnt_qposadr[jid]))
        lo, hi = map(float, model.jnt_range[jid])
        if lo >= hi:
            lo, hi = -np.pi, np.pi
        limits.append((lo, hi))
    return cols, limits, qadrs


def jacobian_ik_to_tcp(
    model,
    data,
    target_pos_w: np.ndarray,
    *,
    dof_cols: list[int],
    limits: list[tuple[float, float]],
    qadrs: list[int],
    iters: int = 12,
    step: float = 0.45,
    damp: float = 1e-3,
) -> np.ndarray:
    """纯位置雅可比 IK，无碰撞/无规划。返回更新后的 7 轴 q。"""
    import mujoco

    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, TCP_BODY)
    target = np.asarray(target_pos_w, dtype=np.float64).reshape(3)
    jacp = np.zeros((3, model.nv), dtype=np.float64)
    eye = np.eye(3, dtype=np.float64)

    for _ in range(max(1, int(iters))):
        mujoco.mj_forward(model, data)
        err = target - data.xpos[bid]
        if float(np.linalg.norm(err)) < 1e-4:
            break
        mujoco.mj_jacBody(model, data, jacp, None, bid)
        J = jacp[:, dof_cols]
        A = J @ J.T + damp * eye
        dq = J.T @ np.linalg.solve(A, err * float(step))
        for i, qadr in enumerate(qadrs):
            lo, hi = limits[i]
            data.qpos[qadr] = float(np.clip(data.qpos[qadr] + dq[i], lo, hi))
    mujoco.mj_forward(model, data)
    return read_arm_q(model, data)


def parse_args():
    p = argparse.ArgumentParser(description="拖右臂 + ToF 点云/障碍（无规划）")
    p.add_argument("--xml", type=Path, default=DEFAULT_XML)
    p.add_argument("--obstacles", action="store_true")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8082)
    p.add_argument("--duration", type=float, default=0.0)
    p.add_argument("--sensor-hz", type=float, default=15.0)
    p.add_argument("--viz-hz", type=float, default=30.0)
    p.add_argument("--ik-iters", type=int, default=12)
    p.add_argument("--ik-step", type=float, default=0.45)
    p.add_argument("--no-tcp-ik", action="store_true", help="禁用 TCP gizmo IK")
    p.add_argument("--cutoff", type=float, default=CUTOFF_M)
    p.add_argument("--min-range", type=float, default=0.08)
    p.add_argument("--max-obstacle-range", type=float, default=0.40)
    p.add_argument("--obs-repr", choices=("voxel", "cluster"), default="voxel")
    p.add_argument("--voxel-size", type=float, default=0.035)
    p.add_argument("--voxel-decay", type=float, default=0.65)
    p.add_argument("--voxel-confirm-score", type=float, default=1.6)
    p.add_argument("--voxel-min-points", type=int, default=1)
    p.add_argument("--no-voxel-merge", action="store_true")
    p.add_argument("--cluster-eps", type=float, default=0.035)
    p.add_argument("--cluster-min-samples", type=int, default=3)
    p.add_argument("--max-spheres", type=int, default=512)
    p.add_argument("--max-cuboids", type=int, default=96)
    p.add_argument("--max-obs-dim", type=float, default=0.25)
    p.add_argument("--include-noise-cuboids", action="store_true")
    p.add_argument("--obs-match-dist", type=float, default=0.08)
    p.add_argument("--obs-alpha-center", type=float, default=0.35)
    p.add_argument("--obs-confirm-frames", type=int, default=3)
    p.add_argument("--obs-lose-frames", type=int, default=5)
    p.add_argument("--no-obs-filter", action="store_true")
    p.add_argument("--robot-filter-margin", type=float, default=0.03)
    p.add_argument("--no-robot-filter", action="store_true")
    p.add_argument("--no-body-filter", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        import mujoco
        import viser
    except ImportError as exc:
        print(
            f"缺少依赖: {exc}\n请: source /home/guangyun/curobo/.venv/bin/activate",
            file=sys.stderr,
        )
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
        [] if args.no_body_filter else load_mujoco_collision_geom_ids(model, geom_group=3)
    )
    dof_cols, joint_limits, qadrs = arm_dof_indices(model)

    q_hold = np.zeros(7, np.float32)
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

    server = viser.ViserServer(host=args.host, port=int(args.port))
    server.scene.add_grid("/ground", width=2.0, height=2.0)
    robot_proxy = MujocoRobotProxy(server, model, geom_group=3)
    for _, h in robot_proxy.handles:
        if hasattr(h, "opacity"):
            h.opacity = 0.4
    robot_proxy.sync(data)

    p_tcp_w, q_tcp_w = mujoco_tcp_world(model, data)
    tcp_frame = server.scene.add_frame(
        "/tcp/current", axes_length=0.08, axes_radius=0.004
    )
    tcp_frame.position = tuple(p_tcp_w.tolist())
    tcp_frame.wxyz = tuple(q_tcp_w.tolist())

    drag_ctrl = server.scene.add_transform_controls(
        "/drag/tcp",
        scale=0.28,
        depth_test=True,
        position=tuple(p_tcp_w.tolist()),
        wxyz=tuple(q_tcp_w.tolist()),
    )

    @server.on_client_connect
    def _on_connect(client) -> None:
        client.camera.position = (
            float(p_tcp_w[0] + 1.4),
            float(p_tcp_w[1] - 1.4),
            float(p_tcp_w[2] + 0.5),
        )
        client.camera.look_at = tuple(float(x) for x in p_tcp_w)

    status = server.gui.add_markdown(
        "**状态**：拖关节滑条或 `/drag/tcp`；点云/障碍自动刷新"
    )
    show_pc = server.gui.add_checkbox("显示 ToF 点云", initial_value=True)
    show_tof_cuboids = server.gui.add_checkbox("显示 ToF Cuboid", initial_value=True)
    show_mj_obstacles = server.gui.add_checkbox(
        "显示 MuJoCo 场景障碍", initial_value=bool(args.obstacles)
    )
    show_drag = server.gui.add_checkbox("显示 TCP 拖动手柄", initial_value=True)
    reset_btn = server.gui.add_button("复位右臂")

    sliders = {}
    with server.gui.add_folder("Right arm joints"):
        for i, name in enumerate(ARM_JOINTS):
            lo, hi = joint_limits[i]
            sliders[name] = server.gui.add_slider(
                name,
                min=lo,
                max=hi,
                step=0.01,
                initial_value=float(q_hold[i]),
            )

    tof_viz = TofCuboidViz(server)
    tof_viz.set_visible(True)
    mj_viz = MujocoSceneObstacleViz(server, model) if args.obstacles else None
    if mj_viz is not None:
        mj_viz.set_visible(bool(show_mj_obstacles.value))

    @show_tof_cuboids.on_update
    def _(_e=None):
        tof_viz.set_visible(bool(show_tof_cuboids.value))

    @show_mj_obstacles.on_update
    def _(_e=None):
        if mj_viz is not None:
            mj_viz.set_visible(bool(show_mj_obstacles.value))

    @show_drag.on_update
    def _(_e=None):
        drag_ctrl.visible = bool(show_drag.value)

    obs_tracker = ObstacleTracker(
        match_dist=float(args.obs_match_dist),
        alpha_center=float(args.obs_alpha_center),
        confirm_frames=int(args.obs_confirm_frames),
        lose_frames=int(args.obs_lose_frames),
        max_tracks=int(args.max_cuboids),
        max_dim=float(args.max_obs_dim),
    )
    voxel_map = VoxelObstacleMap(
        voxel_size=float(args.voxel_size),
        decay=float(args.voxel_decay),
        confirm_score=float(args.voxel_confirm_score),
        min_points=int(args.voxel_min_points),
        pad=0.006,
        max_voxels=max(64, int(args.max_cuboids) * 3),
        max_cuboids=int(args.max_cuboids),
        merge=not bool(args.no_voxel_merge),
    )

    cached_pts_w = np.zeros((0, 3), np.float32)
    cached_dists = np.zeros((0,), np.float32)
    cached_obs_w: list[dict] = []
    pc_handle = None
    sync_lock = {"from_ik": False, "gizmo_dirty": False, "gizmo_pos": p_tcp_w.copy()}

    @drag_ctrl.on_update
    def _on_drag(event) -> None:
        if args.no_tcp_ik or sync_lock["from_ik"]:
            return
        sync_lock["gizmo_pos"] = np.asarray(event.target.position, dtype=np.float64)
        sync_lock["gizmo_dirty"] = True

    @reset_btn.on_click
    def _(_e=None):
        nonlocal q_hold
        q_hold = np.zeros(7, np.float32)
        q_hold[1] = -0.5
        q_hold[3] = -1.2
        for i, name in enumerate(ARM_JOINTS):
            sliders[name].value = float(q_hold[i])
        status.content = "**状态**：已复位"

    def _build_obs():
        """世界系点云 → 世界系 Cuboid 可视化（与 hybrid 管线一致）。"""
        nonlocal cached_obs_w
        if len(cached_pts_w) == 0 or len(cached_dists) != len(cached_pts_w):
            if args.obs_repr == "voxel":
                cuboids_w = voxel_map.update(np.zeros((0, 3), np.float32))
            else:
                cuboids_w = [] if args.no_obs_filter else obs_tracker.update([])
            cached_obs_w = cuboids_world_viz(cuboids_w)
            return cached_obs_w, 0
        keep = (cached_dists >= float(args.min_range)) & (
            cached_dists <= float(args.max_obstacle_range)
        )
        pts_w_f = cached_pts_w[keep]
        n_pts = int(len(pts_w_f))
        if args.obs_repr == "voxel":
            cuboids_w = voxel_map.update(pts_w_f)
        else:
            if n_pts == 0:
                cuboids_w = [] if args.no_obs_filter else obs_tracker.update([])
            else:
                raw_w, n_pts = cluster_points_to_cuboids(
                    pts_w_f,
                    eps=float(args.cluster_eps),
                    min_samples=int(args.cluster_min_samples),
                    pad=0.006,
                    max_cuboids=int(args.max_cuboids),
                    include_noise=bool(args.include_noise_cuboids),
                    max_dim=float(args.max_obs_dim),
                )
                cuboids_w = raw_w if args.no_obs_filter else obs_tracker.update(raw_w)
        cached_obs_w = cuboids_world_viz(cuboids_w)
        return cached_obs_w, n_pts
    print(f"Viser: http://localhost:{server.get_port()}")
    print(
        f"拖臂模式: sensor={args.sensor_hz:g}Hz  tcp_ik={not args.no_tcp_ik}  "
        f"obs={args.obs_repr}"
    )

    viz_period = 1.0 / max(float(args.viz_hz), 1e-3)
    t0 = time.time()
    next_sensor = next_viz = t0

    try:
        while True:
            now = time.time()
            if args.duration > 0 and (now - t0) >= args.duration:
                break

            # 1) TCP gizmo → IK
            if sync_lock["gizmo_dirty"] and not args.no_tcp_ik:
                sync_lock["gizmo_dirty"] = False
                write_arm_q(model, data, q_hold)
                mujoco.mj_forward(model, data)
                q_hold = jacobian_ik_to_tcp(
                    model,
                    data,
                    sync_lock["gizmo_pos"],
                    dof_cols=dof_cols,
                    limits=joint_limits,
                    qadrs=qadrs,
                    iters=int(args.ik_iters),
                    step=float(args.ik_step),
                )
                sync_lock["from_ik"] = True
                for i, name in enumerate(ARM_JOINTS):
                    sliders[name].value = float(q_hold[i])
                sync_lock["from_ik"] = False
                p_now, q_now = mujoco_tcp_world(model, data)
                err = float(np.linalg.norm(p_now - sync_lock["gizmo_pos"]))
                status.content = f"**状态**：TCP IK  err={err*1000:.0f}mm"

            # 2) 滑条 → 关节
            if not sync_lock["from_ik"]:
                for i, name in enumerate(ARM_JOINTS):
                    lo, hi = joint_limits[i]
                    q_hold[i] = float(np.clip(sliders[name].value, lo, hi))

            write_arm_q(model, data, q_hold)
            mujoco.mj_forward(model, data)
            base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, BASE_BODY)
            R_wb = data.xmat[base_id].reshape(3, 3).copy()
            p_wb = data.xpos[base_id].copy()

            # 滑条驱动时，把手柄跟到真实 TCP（避免手柄脱节）
            if not sync_lock["gizmo_dirty"]:
                p_tcp_w, q_tcp_w = mujoco_tcp_world(model, data)
                sync_lock["from_ik"] = True
                drag_ctrl.position = tuple(p_tcp_w.tolist())
                drag_ctrl.wxyz = tuple(q_tcp_w.tolist())
                sync_lock["from_ik"] = False

            if now >= next_sensor:
                next_sensor = now + sensor_period
                sample_rangefinders(model, data)
                tof_frames = step_tof_frames(
                    tof_readers, tof_sims, data, sensor_period
                )
                pts_w, dists, _ids = collect_processed_hits(
                    model, data, prefixes, tof_frames, cutoff=float(args.cutoff)
                )
                if not args.no_robot_filter and len(pts_w) and (
                    arm_spheres or body_geom_ids
                ):
                    pts_w, dists, _ = filter_points_on_robot(
                        pts_w,
                        dists,
                        model,
                        data,
                        arm_spheres,
                        geom_ids=body_geom_ids,
                        margin=float(args.robot_filter_margin),
                    )
                if len(pts_w) and len(dists) == len(pts_w):
                    keep = dists >= float(args.min_range)
                    pts_w, dists = pts_w[keep], dists[keep]
                if len(pts_w) > int(args.max_spheres):
                    pts_w = pts_w[: int(args.max_spheres)]
                    dists = dists[: int(args.max_spheres)]
                cached_pts_w, cached_dists = pts_w, dists
                cuboids_w, n_pts = _build_obs()
                status.content = (
                    f"**状态**：拖臂中  pts={n_pts}  cuboids={len(cuboids_w)}  "
                    f"sensor={args.sensor_hz:g}Hz"
                )

            if now >= next_viz:
                next_viz = now + viz_period
                robot_proxy.sync(data)
                p_tcp_w, q_tcp_w = mujoco_tcp_world(model, data)
                tcp_frame.position = tuple(p_tcp_w.tolist())
                tcp_frame.wxyz = tuple(q_tcp_w.tolist())
                if mj_viz is not None and bool(show_mj_obstacles.value):
                    mj_viz.sync(data)
                if bool(show_tof_cuboids.value):
                    tof_viz.sync(cached_obs_w)
                if bool(show_pc.value) and len(cached_pts_w) > 0:
                    colors = color_by_distance(cached_dists)
                    if pc_handle is None:
                        pc_handle = server.scene.add_point_cloud(
                            "/tof/points",
                            points=cached_pts_w,
                            colors=colors,
                            point_size=0.008,
                        )
                    else:
                        pc_handle.points = cached_pts_w
                        pc_handle.colors = colors
                elif pc_handle is not None:
                    pc_handle.points = np.zeros((0, 3), np.float32)

            time.sleep(0.001)
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
