#!/usr/bin/env python3
"""MotionPlanner 全轨迹执行 + 实时障碍更新 + 受阻减速重规划。

思路：
  1. MotionPlanner.plan_pose 生成完整插值轨迹
  2. curobo.scene 周期性用 ToF Cuboid 更新障碍
  3. 执行剩余轨迹时检查碰撞；若挡住 → 受控减速 → 以实际关节状态重规划到同一目标

用法::

    source /home/guangyun/curobo/.venv/bin/activate
    cd ~/Desktop/fiveages_w2_mujoco
    python cuRobo/apps/live_motion_replan/main.py --scene obstacles
    python cuRobo/apps/live_motion_replan/main.py --scene table
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
APPS_DIR = HERE.parent
CUROBO_DIR = APPS_DIR.parent
REPO_ROOT = CUROBO_DIR.parent
LIB_DIR = CUROBO_DIR / "lib"
sys.path.insert(0, str(HERE))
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
    resolve_scene_mode,
    sample_rangefinders,
    step_tof_frames,
)
from robot import RIGHT_ARM_YML  # noqa: E402
from hand_grip import RightHandGrip  # noqa: E402
from mujoco_physics import MujocoPhysicsDriver, apply_left_arm_hang  # noqa: E402
from table_obs_gizmo import (  # noqa: E402
    TABLE_OBS_BODIES,
    TABLE_SCENE_PRESETS,
    TableObstacleGizmos,
)
from traj_path_viz import TrajectoryPathViz, joint_traj_to_tcp_world  # noqa: E402

from obstacles import (  # noqa: E402
    ObstacleTracker,
    VoxelObstacleMap,
    cluster_points_to_cuboids,
    cuboids_world_to_base,
    cuboids_world_viz,
    CUP_NEAR_BODIES,
    HAND_NEAR_BODIES,
    filter_cuboids_near_bodies,
    filter_points_near_bodies,
    filter_points_on_robot,
    load_arm_collision_spheres,
    load_mujoco_collision_geom_ids,
    pad_scene_cuboids,
    resolve_body_ids,
    world_to_base,
)
from planner_exec import JointTrajectory, ReplanController, controlled_stop  # noqa: E402

DEFAULT_XML = REPO_ROOT / "models" / "scene.xml"
ARM_YML = RIGHT_ARM_YML
ARM_JOINTS = [f"right_joint{i}" for i in range(1, 8)]
ARM_HOME = np.array([0.0, -0.5, 0.0, -1.2, 0.0, 0.0, 0.0], dtype=np.float32)
TCP_BODY = "right_tcp"
BASE_BODY = "right_base_link"


class TofCuboidViz:
    """ToF Cuboid 可视化。GUI 回调与主循环会并发 sync，需加锁并容错 removed handle。"""

    def __init__(self, server):
        import threading

        self.server = server
        self.handles = []
        self.visible = False
        self._lock = threading.Lock()

    def _make_box(self, index: int):
        return self.server.scene.add_box(
            f"/tof/obstacle_cuboids/{index}",
            dimensions=(0.05, 0.05, 0.05),
            color=(255, 140, 40),
            opacity=0.3,
        )

    @staticmethod
    def _is_removed(handle) -> bool:
        impl = getattr(handle, "_impl", None)
        return bool(impl is not None and getattr(impl, "removed", False))

    def _handle_at(self, index: int):
        while len(self.handles) <= index:
            self.handles.append(self._make_box(len(self.handles)))
        h = self.handles[index]
        if self._is_removed(h):
            h = self._make_box(index)
            self.handles[index] = h
        return h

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
            for i in range(n):
                c = cuboids_w[i]
                for _ in range(2):
                    h = self._handle_at(i)
                    try:
                        h.dimensions = tuple(float(x) for x in c["dims"])
                        h.position = tuple(float(x) for x in c["position"])
                        wxyz = c.get("wxyz")
                        if wxyz is not None:
                            h.wxyz = tuple(float(x) for x in wxyz)
                        h.visible = True
                        break
                    except RuntimeError:
                        # 同名节点被并发替换后 handle 失效，强制重建再试
                        self.handles[i] = self._make_box(i)
            for i in range(n, len(self.handles)):
                try:
                    if not self._is_removed(self.handles[i]):
                        self.handles[i].visible = False
                except RuntimeError:
                    pass


class MujocoSceneObstacleViz:
    """Viser 叠加：ToF 方块 / 桌子水杯（可拖动桌面障碍用 gizmo，此处跳过）。"""

    def __init__(self, server, model):
        import mujoco

        self.handles = []
        self.visible = True
        body_ids = set()
        for bname in (
            "tof_obstacles",
            "tof_obstacles_mid",
            "tof_obstacles_far",
            "grasp_table",
            "cup",
            *TABLE_OBS_BODIES,
        ):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid >= 0:
                body_ids.add(int(bid))

        for i in range(model.ngeom):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
            on_body = int(model.geom_bodyid[i]) in body_ids
            by_name = name.startswith(("tof_obs_", "table_", "cup_"))
            if not (on_body or by_name):
                continue
            if name.startswith("table_obs_") and name.endswith("_geom"):
                continue
            gtype = int(model.geom_type[i])
            size = model.geom_size[i]
            rgba = model.geom_rgba[i]
            color = (int(rgba[0] * 255), int(rgba[1] * 255), int(rgba[2] * 255))
            path = f"/mujoco/scene/{name or i}"
            if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                h = server.scene.add_box(
                    path,
                    dimensions=(float(2 * size[0]), float(2 * size[1]), float(2 * size[2])),
                    color=color,
                    opacity=0.55,
                )
            elif gtype == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
                h = server.scene.add_cylinder(
                    path,
                    radius=float(size[0]),
                    height=float(2.0 * size[1]),
                    color=color,
                    opacity=0.75,
                )
            else:
                continue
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


def clamp_arm_q(model, q, *, margin: float = 1e-3) -> np.ndarray:
    import mujoco

    out = np.asarray(q, dtype=np.float32).reshape(-1).copy()
    for i, name in enumerate(ARM_JOINTS):
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        lo, hi = model.jnt_range[jid]
        out[i] = float(np.clip(out[i], float(lo) + margin, float(hi) - margin))
    return out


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
    import mujoco

    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, TCP_BODY)
    return (
        data.xpos[bid].copy().astype(np.float64),
        data.xquat[bid].copy().astype(np.float64),
    )


def parse_args():
    p = argparse.ArgumentParser(description="MotionPlanner 轨迹执行 + 受阻重规划")
    p.add_argument("--xml", type=Path, default=DEFAULT_XML)
    p.add_argument(
        "--scene",
        choices=("none", "obstacles", "table"),
        default=None,
        help="附加场景：none / obstacles / table（右手前桌子+水杯）",
    )
    p.add_argument(
        "--obstacles",
        action="store_true",
        help="等价于 --scene obstacles（兼容旧参数）",
    )
    p.add_argument(
        "--physics",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="启用 MuJoCo mj_step（默认：table 场景开）",
    )
    p.add_argument("--phys-substeps", type=int, default=10)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--duration", type=float, default=0.0)
    p.add_argument("--sensor-hz", type=float, default=15.0)
    p.add_argument("--exec-dt", type=float, default=0.02, help="轨迹回放节拍（秒）")
    p.add_argument("--check-every", type=int, default=3, help="每 N 步检查剩余轨迹碰撞")
    p.add_argument("--check-stride", type=int, default=4)
    p.add_argument(
        "--check-max-pts",
        type=int,
        default=48,
        help="剩余轨迹碰撞检查固定路点数 H（不足 pad 末点）",
    )
    p.add_argument(
        "--plan-collision-activation",
        type=float,
        default=0.03,
        help="规划器碰撞激活距离（米）：越早推开障碍，默认 3cm",
    )
    p.add_argument(
        "--check-collision-activation",
        type=float,
        default=0.01,
        help="执行中剩余轨迹碰撞检查激活距离（米），默认 1cm",
    )
    p.add_argument("--max-replans", type=int, default=8)
    p.add_argument("--reach-tol", type=float, default=0.01, help="到达判定 TCP 误差（米）")
    p.add_argument("--plan-attempts", type=int, default=4)
    p.add_argument("--no-trajopt", action="store_true", help="规划时关闭 TrajOpt（更快）")
    p.add_argument("--no-cuda-graph", action="store_true")
    p.add_argument(
        "--no-mujoco-viewer",
        action="store_true",
        help="不打开 MuJoCo 原生窗口（仍用 Viser）",
    )
    p.add_argument("--cutoff", type=float, default=CUTOFF_M)
    p.add_argument("--min-range", type=float, default=0.08)
    p.add_argument("--max-obstacle-range", type=float, default=0.40)
    p.add_argument(
        "--obs-repr",
        choices=("voxel", "cluster"),
        default="voxel",
        help="障碍表示：voxel=体素小块（更精细），cluster=DBSCAN大AABB",
    )
    p.add_argument("--voxel-size", type=float, default=0.035, help="体素边长（米）")
    p.add_argument("--voxel-decay", type=float, default=0.65)
    p.add_argument("--voxel-confirm-score", type=float, default=1.6)
    p.add_argument("--voxel-min-points", type=int, default=1)
    p.add_argument("--no-voxel-merge", action="store_true", help="不做体素矩形合并")
    p.add_argument("--cluster-eps", type=float, default=0.035)
    p.add_argument("--cluster-min-samples", type=int, default=3)
    p.add_argument(
        "--sphere-radius",
        type=float,
        default=0.006,
        help="AABB/体素外扩 pad（米）",
    )
    p.add_argument("--max-spheres", type=int, default=512)
    p.add_argument("--max-cuboids", type=int, default=96)
    p.add_argument("--max-obs-dim", type=float, default=0.25, help="cluster 模式单轴最大边长")
    p.add_argument("--include-noise-cuboids", action="store_true")
    p.add_argument("--obs-match-dist", type=float, default=0.08)
    p.add_argument("--obs-alpha-center", type=float, default=0.35)
    p.add_argument("--obs-confirm-frames", type=int, default=3)
    p.add_argument("--obs-lose-frames", type=int, default=5)
    p.add_argument("--no-obs-filter", action="store_true", help="cluster 模式关闭跨帧消抖")
    p.add_argument("--no-tof-collision", action="store_true")
    p.add_argument("--robot-filter-margin", type=float, default=0.03)
    p.add_argument(
        "--hand-filter-radius",
        type=float,
        default=0.15,
        help="忽略手/TCP 附近 ToF 点与 cuboid 的半径（米）；0 关闭",
    )
    p.add_argument(
        "--cup-filter-radius",
        type=float,
        default=0.12,
        help="忽略杯子附近 ToF 点与 cuboid（米）；0 关闭。抓取时不当作障碍",
    )
    p.add_argument("--no-robot-filter", action="store_true")
    p.add_argument("--no-body-filter", action="store_true")
    p.add_argument("--stop-steps", type=int, default=16, help="受控减速步数")
    p.add_argument("--stop-decay", type=float, default=0.72)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        import mujoco
        import torch
        import viser
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        from curobo.scene import Cuboid
        from curobo.types import DeviceCfg
    except ImportError as exc:
        print(
            f"缺少依赖: {exc}\n请: source /home/guangyun/curobo/.venv/bin/activate",
            file=sys.stderr,
        )
        return 1
    if not torch.cuda.is_available():
        print("需要 CUDA。", file=sys.stderr)
        return 1

    scene_mode = resolve_scene_mode(scene=args.scene, obstacles=args.obstacles)
    use_physics = (
        bool(args.physics)
        if args.physics is not None
        else (scene_mode == "table")
    )
    model = load_model(args.xml.expanduser().resolve(), scene=scene_mode)
    data = mujoco.MjData(model)
    prefixes = discover_tof_prefixes(model)
    if not prefixes:
        print("无 ToF", file=sys.stderr)
        return 1
    print(
        f"场景: {scene_mode}  |  物理: {'ON' if use_physics else 'OFF'}  |  "
        f"ToF × {len(prefixes)}"
    )

    arm_spheres = load_arm_collision_spheres(model, ARM_YML)
    body_geom_ids = (
        [] if args.no_body_filter else load_mujoco_collision_geom_ids(model, geom_group=3)
    )
    hand_body_ids = resolve_body_ids(model, HAND_NEAR_BODIES)
    cup_body_ids = resolve_body_ids(model, CUP_NEAR_BODIES)
    print(
        f"自滤: 臂球={len(arm_spheres)} 机身geom={len(body_geom_ids)} "
        f"margin={args.robot_filter_margin:g}m  "
        f"手邻域={len(hand_body_ids)}×{args.hand_filter_radius:g}m  "
        f"杯邻域={len(cup_body_ids)}×{args.cup_filter_radius:g}m"
    )

    q_hold = clamp_arm_q(model, ARM_HOME)
    v_hold = np.zeros(7, np.float32)
    hand = RightHandGrip(model)
    physics: MujocoPhysicsDriver | None = None
    write_arm_q(model, data, q_hold)
    apply_left_arm_hang(model, data)  # 左臂下垂，随后被 physics hold 钉住
    hand.apply(data)
    mujoco.mj_forward(model, data)
    if use_physics:
        physics = MujocoPhysicsDriver(model, hand, ARM_JOINTS)
        physics.capture_hold_pose(data)
        physics.step(data, q_hold, n_steps=400, latch=False)
        physics.capture_cup_pose(data)
        print(
            f"物理已接入: mj_step  substeps={int(args.phys_substeps)}  "
            f"cup={'yes' if physics.has_cup else 'no'}"
        )

    tof_readers, tof_sims = open_tof_pipeline(
        model, prefixes, seed=0, frame_hz=float(args.sensor_hz)
    )
    sensor_period = 1.0 / max(float(args.sensor_hz), 1e-3)
    sample_rangefinders(model, data)
    tof_frames = step_tof_frames(tof_readers, tof_sims, data, sensor_period)

    mj_view = None
    if not args.no_mujoco_viewer:
        try:
            import mujoco.viewer as mj_viewer

            mj_view = mj_viewer.launch_passive(model, data)
            mj_view.opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
            mj_view.opt.geomgroup[4] = 0
            mj_view.opt.sitegroup[4] = 0
            print("MuJoCo viewer 已同步（关窗口或 Ctrl+C 退出）")
        except Exception as exc:  # noqa: BLE001
            print(f"MuJoCo viewer 未启动: {exc}", file=sys.stderr)
            mj_view = None

    server = viser.ViserServer(host=args.host, port=int(args.port))
    server.scene.add_grid("/ground", width=2.0, height=2.0)
    robot_proxy = MujocoRobotProxy(server, model, geom_group=3)
    for _, h in robot_proxy.handles:
        if hasattr(h, "opacity"):
            h.opacity = 0.4
    robot_proxy.sync(data)

    p_tcp_w, q_tcp_w = mujoco_tcp_world(model, data)
    p_goal_w = p_tcp_w + np.array([0.05, -0.05, 0.0])
    goal_ctrl = server.scene.add_transform_controls(
        "/goal/tcp",
        scale=0.25,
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
        client.camera.look_at = tuple(float(x) for x in p_tcp_w)

    status = server.gui.add_markdown(
        "**状态**：拖目标 →「开始规划执行」；挡住则减速重规划"
    )
    show_gizmo = server.gui.add_checkbox("显示目标 gizmo", initial_value=True)
    show_tof_points = server.gui.add_checkbox("显示 ToF 点云", initial_value=False)
    show_tof_cuboids = server.gui.add_checkbox("显示 ToF Cuboid", initial_value=False)
    show_plan_path = server.gui.add_checkbox("显示规划轨迹", initial_value=True)
    show_mj_obstacles = server.gui.add_checkbox(
        "显示 MuJoCo 场景物体",
        initial_value=scene_mode in ("obstacles", "table"),
    )
    show_table_obs_gizmo = server.gui.add_checkbox(
        "显示桌面障碍 gizmo（可拖动）",
        initial_value=(scene_mode == "table"),
    )
    with server.gui.add_folder("障碍场景预设"):
        scene_preset_btns = {
            name: server.gui.add_button(name) for name in TABLE_SCENE_PRESETS
        }
        if scene_mode != "table":
            for _b in scene_preset_btns.values():
                _b.disabled = True
    recover_btn = server.gui.add_button("恢复视角")
    start_btn = server.gui.add_button("确认：开始规划执行")
    stop_btn = server.gui.add_button("停止")
    reset_arm_btn = server.gui.add_button("重置右臂")
    with server.gui.add_folder("右手抓取"):
        grip_slider = server.gui.add_slider(
            "开合 (0开→1闭)", min=0.0, max=1.0, step=0.05, initial_value=0.0
        )
        open_btn = server.gui.add_button("松开")
        close_btn = server.gui.add_button("抓紧")
        reset_cup_btn = server.gui.add_button("重置杯子位置")
        grip_status = server.gui.add_markdown(
            "**物理**：ON（靠近后抓紧闩锁）"
            if use_physics
            else "**物理**：OFF"
        )
        if not use_physics:
            reset_cup_btn.disabled = True
    goal_readout = server.gui.add_markdown(
        f"目标: ({p_goal_w[0]:.3f}, {p_goal_w[1]:.3f}, {p_goal_w[2]:.3f})"
    )

    want = {
        "start": False,
        "stop": False,
        "reset_arm": False,
        "reset_cup": False,
        "scene": None,
    }
    active = False
    gizmo_pose = {"position": p_goal_w.copy(), "wxyz": q_tcp_w.copy()}
    locked_goal = {"position": p_goal_w.copy(), "wxyz": q_tcp_w.copy()}
    traj: JointTrajectory | None = None
    replan_count = 0
    ctrl: ReplanController | None = None
    device = torch.device("cuda:0")
    floor = Cuboid(
        name="floor",
        dims=[1.2, 1.2, 0.04],
        pose=[0.35, 0.0, -0.25, 1.0, 0.0, 0.0, 0.0],
    )

    cached_pts_w = np.zeros((0, 3), np.float32)
    cached_pts_b = np.zeros((0, 3), np.float32)
    cached_dists = np.zeros((0,), np.float32)
    cached_obs_w: list[dict] = []
    tof_viz = TofCuboidViz(server)
    plan_path_viz = TrajectoryPathViz(server)
    plan_path_viz.set_visible(bool(show_plan_path.value))
    mj_viz = (
        MujocoSceneObstacleViz(server, model)
        if scene_mode in ("obstacles", "table")
        else None
    )
    if mj_viz is not None:
        mj_viz.set_visible(bool(show_mj_obstacles.value))
        mj_viz.sync(data)
    else:
        show_mj_obstacles.disabled = True

    table_obs_gizmo: TableObstacleGizmos | None = None
    if scene_mode == "table":
        table_obs_gizmo = TableObstacleGizmos(server, model, data)
        if table_obs_gizmo.enabled:
            table_obs_gizmo.set_visible(bool(show_table_obs_gizmo.value))
            table_obs_gizmo.apply(data)
            mujoco.mj_forward(model, data)
            table_obs_gizmo.print_poses(data, prefix="桌面可拖动障碍")
        else:
            show_table_obs_gizmo.disabled = True
            table_obs_gizmo = None
    else:
        show_table_obs_gizmo.disabled = True
    pc_handle = None

    @show_gizmo.on_update
    def _on_gizmo(_e):
        goal_ctrl.visible = bool(show_gizmo.value)

    @show_table_obs_gizmo.on_update
    def _on_table_obs_gizmo(_e):
        if table_obs_gizmo is not None:
            table_obs_gizmo.set_visible(bool(show_table_obs_gizmo.value))

    def _make_scene_loader(scene_name: str):
        def _on_load(_e):
            want["scene"] = scene_name

        return _on_load

    for _sname, _btn in scene_preset_btns.items():
        _btn.on_click(_make_scene_loader(_sname))

    @show_plan_path.on_update
    def _on_plan_path(_e):
        plan_path_viz.set_visible(bool(show_plan_path.value))

    @show_tof_cuboids.on_update
    def _on_tof(_e):
        tof_viz.set_visible(bool(show_tof_cuboids.value))
        if tof_viz.visible:
            tof_viz.sync(cached_obs_w)

    @show_mj_obstacles.on_update
    def _on_mj(_e):
        if mj_viz is None:
            return
        mj_viz.set_visible(bool(show_mj_obstacles.value))
        if mj_viz.visible:
            mj_viz.sync(data)

    @recover_btn.on_click
    def _on_recover(_e):
        goal_ctrl.visible = False
        show_gizmo.value = False
        time.sleep(0.05)
        goal_ctrl.position = tuple(gizmo_pose["position"].tolist())
        goal_ctrl.wxyz = tuple(gizmo_pose["wxyz"].tolist())
        show_gizmo.value = True
        goal_ctrl.visible = True

    @start_btn.on_click
    def _on_start(_e):
        want["start"] = True

    @stop_btn.on_click
    def _on_stop(_e):
        want["stop"] = True

    @reset_arm_btn.on_click
    def _on_reset_arm(_e):
        want["reset_arm"] = True

    @open_btn.on_click
    def _on_open(_e):
        hand.open()
        grip_slider.value = 0.0

    @close_btn.on_click
    def _on_close(_e):
        hand.close(1.0)
        grip_slider.value = 1.0

    @reset_cup_btn.on_click
    def _on_reset_cup(_e):
        # 勿在 Viser 回调线程里 mj_forward/改 data（会与主循环抢 MuJoCo → segfault）
        want["reset_cup"] = True

    @grip_slider.on_update
    def _on_grip(_e):
        hand.set_amount(float(grip_slider.value))

    @goal_ctrl.on_update
    def _on_goal(_e):
        gizmo_pose["position"] = np.asarray(goal_ctrl.position, dtype=np.float64)
        gizmo_pose["wxyz"] = np.asarray(goal_ctrl.wxyz, dtype=np.float64)
        p = gizmo_pose["position"]
        goal_readout.content = f"目标: ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})"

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
        pad=float(args.sphere_radius),
        max_voxels=max(64, int(args.max_cuboids) * 3),
        max_cuboids=int(args.max_cuboids),
        merge=not bool(args.no_voxel_merge),
    )
    print(
        f"障碍表示: {args.obs_repr}"
        + (
            f"  voxel={args.voxel_size:g}m merge={not args.no_voxel_merge}"
            if args.obs_repr == "voxel"
            else f"  eps={args.cluster_eps:g}"
        )
    )

    def _build_obs(R_wb, p_wb):
        """点云 → 精细障碍（默认体素）→ 基座系 Cuboid + 世界系可视化。"""
        empty = len(cached_pts_w) == 0 or args.no_tof_collision
        if empty or len(cached_dists) != len(cached_pts_w):
            pts_w_f = np.zeros((0, 3), np.float32)
            n_pts = 0
        else:
            keep = cached_dists <= float(args.max_obstacle_range)
            pts_w_f = cached_pts_w[keep]
            n_pts = int(len(pts_w_f))

        if args.obs_repr == "voxel":
            cuboids_w = [] if args.no_tof_collision else voxel_map.update(pts_w_f)
        else:
            if args.no_tof_collision or n_pts == 0:
                cuboids_w = (
                    [] if args.no_obs_filter else obs_tracker.update([])
                )
            else:
                raw_w, n_pts = cluster_points_to_cuboids(
                    pts_w_f,
                    eps=float(args.cluster_eps),
                    min_samples=int(args.cluster_min_samples),
                    pad=float(args.sphere_radius),
                    max_cuboids=int(args.max_cuboids),
                    include_noise=bool(args.include_noise_cuboids),
                    max_dim=float(args.max_obs_dim),
                )
                cuboids_w = raw_w if args.no_obs_filter else obs_tracker.update(raw_w)

        if (
            cuboids_w
            and hand_body_ids
            and float(args.hand_filter_radius) > 0.0
        ):
            cuboids_w = filter_cuboids_near_bodies(
                cuboids_w,
                data,
                hand_body_ids,
                float(args.hand_filter_radius),
            )
        if (
            cuboids_w
            and cup_body_ids
            and float(args.cup_filter_radius) > 0.0
        ):
            cuboids_w = filter_cuboids_near_bodies(
                cuboids_w,
                data,
                cup_body_ids,
                float(args.cup_filter_radius),
            )

        cuboids_b = cuboids_world_to_base(cuboids_w, R_wb, p_wb)
        viz = cuboids_world_viz(cuboids_w)
        return cuboids_b, viz, n_pts

    def _ensure_planner() -> ReplanController:
        nonlocal ctrl
        if ctrl is not None:
            return ctrl
        status.content = "**状态**：加载 MotionPlanner…"
        print("加载 MotionPlanner…")
        cfg = MotionPlannerCfg.create(
            robot=str(ARM_YML),
            scene_model={
                "cuboid": {
                    "floor": {
                        "dims": [1.2, 1.2, 0.04],
                        "pose": [0.35, 0.0, -0.25, 1.0, 0.0, 0.0, 0.0],
                    }
                }
            },
            collision_cache={
                "cuboid": int(args.max_cuboids) + 8,
                "obb": int(args.max_cuboids) + 8,
            },
            device_cfg=DeviceCfg(device=device, dtype=torch.float32),
            use_cuda_graph=not args.no_cuda_graph,
            self_collision_check=True,
            graph_planner_algorithm="rrt",
            enable_trajopt=not args.no_trajopt,
            optimizer_collision_activation_distance=float(
                args.plan_collision_activation
            ),
        )
        planner = MotionPlanner(cfg)
        assert list(planner.tool_frames) == [TCP_BODY], planner.tool_frames
        try:
            planner.warmup(enable_graph=True, num_warmup_iterations=3)
        except Exception as exc:  # noqa: BLE001
            print(f"warmup 跳过: {exc}")
        ctrl = ReplanController(
            planner=planner,
            joint_names=list(planner.joint_names),
            device=device,
            floor=floor,
            max_cuboids=int(args.max_cuboids),
            check_stride=int(args.check_stride),
            check_max_pts=int(args.check_max_pts),
            collision_activation=float(args.check_collision_activation),
        )
        print(
            f"碰撞裕度: 规划激活={float(args.plan_collision_activation)*100:.1f}cm  "
            f"执行检查={float(args.check_collision_activation)*100:.1f}cm  "
            f"sphere_buffer=+8mm"
        )
        try:
            # 固定 H 碰撞核预热，避免执行中首次 compiled 卡顿
            scene0 = pad_scene_cuboids(floor, [], int(args.max_cuboids))
            ctrl.update_scene(scene0)
            ctrl.warmup_collision_check(q_hold)
            print(
                f"碰撞检查已预热  H={ctrl.check_max_pts} stride={ctrl.check_stride}"
            )
        except Exception as exc:  # noqa: BLE001
            print(f"碰撞预热跳过: {exc}")
        print(f"MotionPlanner ready  joints={ctrl.joint_names}")
        return ctrl

    def _sync_scene(c: ReplanController, R_wb, p_wb):
        nonlocal cached_obs_w
        # 桌面 gizmo 障碍不进规划：只靠 ToF 点云（MuJoCo 里仍有实体）
        obs, viz, n_pts = _build_obs(R_wb, p_wb)
        scene = pad_scene_cuboids(floor, obs, int(args.max_cuboids))
        c.update_scene(scene)
        cached_obs_w = viz
        return len(obs), n_pts

    def _plan_from_here(c: ReplanController, R_wb, p_wb, q_wb) -> bool:
        nonlocal traj, q_hold, v_hold
        g_w = locked_goal["position"]
        pos_b, quat_b = pose_base_from_world(
            locked_goal["position"], locked_goal["wxyz"], R_wb, p_wb, q_wb
        )
        n_cub, n_pts = _sync_scene(c, R_wb, p_wb)
        print(
            f"目标 world=({g_w[0]:.3f},{g_w[1]:.3f},{g_w[2]:.3f})  "
            f"base=({pos_b[0]:.3f},{pos_b[1]:.3f},{pos_b[2]:.3f})  "
            f"cuboids={n_cub} pts={n_pts}"
        )
        if cached_obs_w:
            for i, cbox in enumerate(cached_obs_w[:8]):
                p = cbox["position"]
                d = cbox["dims"]
                print(
                    f"  obs[{i}] center=({p[0]:.3f},{p[1]:.3f},{p[2]:.3f}) "
                    f"dims=({d[0]:.3f},{d[1]:.3f},{d[2]:.3f})"
                )
        new_traj, detail, ms = c.plan(
            q_hold,
            pos_b,
            quat_b,
            max_attempts=int(args.plan_attempts),
            enable_trajopt=not args.no_trajopt,
        )
        print(f"规划: {detail}  {ms:.0f}ms  cuboids={n_cub} pts={n_pts}")
        if new_traj is None:
            plan_path_viz.clear()
            status.content = f"**状态**：规划失败 — {detail}"
            return False
        traj = new_traj
        v_hold[:] = 0.0
        try:
            pts = joint_traj_to_tcp_world(
                model,
                data,
                traj.position,
                ARM_JOINTS,
                TCP_BODY,
                stride=max(1, len(traj.position) // 64),
                max_pts=80,
            )
            plan_path_viz.set_path(pts)
        except Exception as exc:  # noqa: BLE001
            print(f"规划轨迹可视化跳过: {exc}")
        status.content = (
            f"**状态**：执行中 T={len(traj.position)} src={traj.source}  "
            f"replan={replan_count}"
        )
        return True

    print(f"Viser: http://localhost:{server.get_port()}")
    print(
        f"参数: scene={scene_mode} exec_dt={args.exec_dt:g}s check_every={args.check_every} "
        f"max_replans={args.max_replans} trajopt={not args.no_trajopt}"
    )
    if use_physics:
        print(
            "抓取：靠近杯子后点「抓紧」闩锁；手-杯已排除接触；「松开」释放"
        )

    exec_dt = float(args.exec_dt)
    phys_substeps = max(1, int(args.phys_substeps))
    viz_period = 1.0 / 30.0
    t0 = time.time()
    next_sensor = next_viz = next_exec = next_phys = t0
    step_i = 0

    def _apply_state(n_steps: int | None = None) -> None:
        if table_obs_gizmo is not None:
            table_obs_gizmo.apply(data)
        if physics is not None:
            physics.step(
                data,
                q_hold,
                n_steps=phys_substeps if n_steps is None else int(n_steps),
                latch=True,
            )
        else:
            write_arm_q(model, data, q_hold)
            apply_left_arm_hang(model, data)
            hand.apply(data)
            mujoco.mj_forward(model, data)
        if table_obs_gizmo is not None:
            table_obs_gizmo.apply(data)
            mujoco.mj_forward(model, data)

    try:
        while True:
            now = time.time()
            if args.duration > 0 and (now - t0) >= args.duration:
                break

            if physics is not None:
                if now >= next_phys:
                    next_phys = now + model.opt.timestep * phys_substeps
                    _apply_state()
            else:
                _apply_state()
            base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, BASE_BODY)
            R_wb = data.xmat[base_id].reshape(3, 3).copy()
            p_wb = data.xpos[base_id].copy()
            q_wb = data.xquat[base_id].copy().astype(np.float64)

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
                if (
                    len(pts_w)
                    and hand_body_ids
                    and float(args.hand_filter_radius) > 0.0
                ):
                    pts_w, dists, _ = filter_points_near_bodies(
                        pts_w,
                        dists,
                        data,
                        hand_body_ids,
                        float(args.hand_filter_radius),
                    )
                if (
                    len(pts_w)
                    and cup_body_ids
                    and float(args.cup_filter_radius) > 0.0
                ):
                    pts_w, dists, _ = filter_points_near_bodies(
                        pts_w,
                        dists,
                        data,
                        cup_body_ids,
                        float(args.cup_filter_radius),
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
                _obs_b, cached_obs_w, _ = _build_obs(R_wb, p_wb)

            if want["stop"]:
                want["stop"] = False
                if active:
                    active = False
                    traj = None
                    print("\n已停止。")
                    status.content = "**状态**：已停止。可再设目标后开始。"
                    if bool(show_gizmo.value):
                        goal_ctrl.visible = True

            if want["scene"]:
                scene_name = str(want["scene"])
                want["scene"] = None
                if active:
                    active = False
                    traj = None
                    print(f"\n已停止（加载预设「{scene_name}」）。")
                cfg = TABLE_SCENE_PRESETS.get(scene_name) or {}
                if table_obs_gizmo is not None and cfg.get("obstacles"):
                    n = table_obs_gizmo.load_scene(scene_name, data)
                    print(f"已加载障碍预设「{scene_name}」（{n} 块）")
                    table_obs_gizmo.print_poses(
                        data, prefix=f"桌面障碍[{scene_name}]"
                    )
                cup_w = cfg.get("cup_world")
                if physics is not None and physics.has_cup and cup_w is not None:
                    cup_q = cfg.get("cup_quat_wxyz")
                    physics.place_cup(data, cup_w, cup_q)
                    print(
                        f"水杯 → world=({cup_w[0]:.3f},{cup_w[1]:.3f},{cup_w[2]:.3f})"
                    )
                arm_q = cfg.get("arm_q")
                if arm_q is not None:
                    q_hold = clamp_arm_q(
                        model, np.asarray(arm_q, dtype=np.float32)
                    )
                    v_hold = np.zeros(7, np.float32)
                    hand.open()
                    grip_slider.value = 0.0
                    if physics is not None and physics.has_cup and physics.latched:
                        physics.latched = False
                    _apply_state(n_steps=20)
                    print(
                        "手臂起点 q=["
                        + ",".join(f"{x:.3f}" for x in q_hold.tolist())
                        + "]"
                    )
                # 目标 gizmo：优先 goal_world，否则 tcp_world / 当前 TCP
                goal_w = cfg.get("goal_world")
                goal_q = cfg.get("goal_quat_wxyz")
                if goal_w is None:
                    goal_w = cfg.get("tcp_world")
                    goal_q = cfg.get("tcp_quat_wxyz") if goal_q is None else goal_q
                if goal_w is not None:
                    p_goal = np.asarray(goal_w, dtype=np.float64)
                    if goal_q is not None:
                        q_goal = np.asarray(goal_q, dtype=np.float64)
                    else:
                        q_goal = mujoco_tcp_world(model, data)[1]
                    gizmo_pose["position"] = p_goal.copy()
                    gizmo_pose["wxyz"] = q_goal.copy()
                    goal_ctrl.position = tuple(p_goal.tolist())
                    goal_ctrl.wxyz = tuple(q_goal.tolist())
                    if bool(show_gizmo.value):
                        goal_ctrl.visible = True
                    goal_readout.content = (
                        f"目标: ({p_goal[0]:.3f}, {p_goal[1]:.3f}, {p_goal[2]:.3f})"
                    )
                    status.content = (
                        f"**状态**：已加载「{scene_name}」（障碍+手臂+目标）"
                    )
                    print(
                        f"目标 gizmo → world=({p_goal[0]:.3f},{p_goal[1]:.3f},{p_goal[2]:.3f})"
                    )

            if want["reset_cup"]:
                want["reset_cup"] = False
                if physics is not None and physics.has_cup:
                    hand.open()
                    grip_slider.value = 0.0
                    physics.reset_cup(data)
                    print("杯子已重置到桌面初始位置。")

            if want["reset_arm"]:
                want["reset_arm"] = False
                if active:
                    active = False
                    traj = None
                    print("\n已停止（重置右臂）。")
                q_hold = clamp_arm_q(model, ARM_HOME)
                v_hold = np.zeros(7, np.float32)
                hand.open()
                grip_slider.value = 0.0
                if physics is not None and physics.has_cup and physics.latched:
                    physics.latched = False
                _apply_state(n_steps=20)
                p_tcp_w, q_tcp_w = mujoco_tcp_world(model, data)
                gizmo_pose["position"] = p_tcp_w + np.array([0.05, -0.05, 0.0])
                gizmo_pose["wxyz"] = q_tcp_w.copy()
                goal_ctrl.position = tuple(gizmo_pose["position"].tolist())
                goal_ctrl.wxyz = tuple(q_tcp_w.tolist())
                if bool(show_gizmo.value):
                    goal_ctrl.visible = True
                p = gizmo_pose["position"]
                goal_readout.content = f"目标: ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})"
                status.content = "**状态**：右臂已重置到 home（限位内）"
                print(
                    "右臂已重置: "
                    + ",".join(f"{x:.3f}" for x in q_hold.tolist())
                )

            if want["start"]:
                want["start"] = False
                try:
                    q_hold = clamp_arm_q(model, q_hold)
                    c = _ensure_planner()
                    locked_goal["position"] = gizmo_pose["position"].copy()
                    locked_goal["wxyz"] = gizmo_pose["wxyz"].copy()
                    replan_count = 0
                    step_i = 0
                    print("\n—— 开始：全轨迹规划 ——")
                    if table_obs_gizmo is not None:
                        table_obs_gizmo.print_poses(data)
                    if _plan_from_here(c, R_wb, p_wb, q_wb):
                        active = True
                        goal_ctrl.visible = False
                        next_exec = time.time()
                    else:
                        active = False
                except Exception as exc:  # noqa: BLE001
                    active = False
                    status.content = f"**状态**：启动失败：{exc}"
                    print(f"启动异常: {exc}")

            if active and traj is not None and now >= next_exec:
                next_exec = now + exec_dt
                c = _ensure_planner()
                assert c is not None

                # 周期性刷新障碍并检查剩余轨迹
                if step_i % max(1, int(args.check_every)) == 0:
                    _sync_scene(c, R_wb, p_wb)
                    blocked, cost = c.remaining_collides(traj)
                    if blocked:
                        print(
                            f"⚠ 剩余轨迹碰撞 cost={cost:.4f}  "
                            f"idx={traj.index}/{len(traj.position)} → 减速重规划"
                        )
                        status.content = "**状态**：路径受阻，受控减速…"
                        # 估计速度：上一拍位移 / dt
                        q_prev = q_hold.copy()
                        if traj.index > 0:
                            v_est = (
                                traj.position[min(traj.index, len(traj.position) - 1)]
                                - (
                                    traj.position[traj.index - 1]
                                    if traj.index > 0
                                    else q_hold
                                )
                            ) / max(traj.dt, 1e-3)
                        else:
                            v_est = v_hold
                        if float(np.linalg.norm(v_est)) < 1e-3:
                            v_est = v_hold

                        def _write(q):
                            nonlocal q_hold
                            q_hold = np.asarray(q, dtype=np.float32).reshape(-1)
                            _apply_state()

                        q_hold, v_hold = controlled_stop(
                            q_hold,
                            v_est,
                            write_fn=_write,
                            steps=int(args.stop_steps),
                            dt=exec_dt,
                            decay=float(args.stop_decay),
                        )
                        replan_count += 1
                        if replan_count > int(args.max_replans):
                            active = False
                            traj = None
                            status.content = (
                                f"**状态**：重规划超过 {args.max_replans} 次，已停止"
                            )
                            print("重规划次数用尽。")
                            if bool(show_gizmo.value):
                                goal_ctrl.visible = True
                            continue
                        print(f"—— 重规划 #{replan_count}（目标不变）——")
                        if not _plan_from_here(c, R_wb, p_wb, q_wb):
                            active = False
                            traj = None
                            if bool(show_gizmo.value):
                                goal_ctrl.visible = True
                        step_i = 0
                        continue

                q_cmd = traj.advance()
                if q_cmd is None:
                    active = False
                    traj = None
                    p_now, _ = mujoco_tcp_world(model, data)
                    err = float(np.linalg.norm(p_now - locked_goal["position"]))
                    status.content = f"**状态**：轨迹播完  err={err*1000:.0f}mm"
                    print(f"\n轨迹播完  err={err*1000:.1f}mm")
                    if bool(show_gizmo.value):
                        goal_ctrl.visible = True
                    continue

                # 用差分估计速度（供减速）
                q_cmd = clamp_arm_q(model, q_cmd)
                v_hold = (q_cmd.astype(np.float32) - q_hold) / max(exec_dt, 1e-6)
                q_hold = q_cmd.astype(np.float32).copy()
                _apply_state()
                step_i += 1

                p_now, _ = mujoco_tcp_world(model, data)
                err = float(np.linalg.norm(p_now - locked_goal["position"]))
                if err < float(args.reach_tol):
                    active = False
                    traj = None
                    v_hold[:] = 0.0
                    status.content = f"**状态**：已到达（err={err*1000:.0f}mm）"
                    print(f"\n到达目标  err={err*1000:.1f}mm  replans={replan_count}")
                    if bool(show_gizmo.value):
                        goal_ctrl.visible = True
                elif step_i % 10 == 0 and traj is not None:
                    status.content = (
                        f"**状态**：执行 {traj.index}/{len(traj.position)}  "
                        f"err={err*1000:.0f}mm  replan={replan_count}"
                    )

            if mj_view is not None and not mj_view.is_running():
                print("\nMuJoCo viewer 已关闭，退出。")
                break

            if now >= next_viz:
                next_viz = now + viz_period
                if physics is not None:
                    grip_status.content = (
                        f"**物理**：ON  "
                        f"{'已抓住杯子' if physics.latched else '未抓住'}  "
                        f"grip={hand.amount:.2f}"
                    )
                if mj_view is not None:
                    mj_view.sync()
                robot_proxy.sync(data)
                p_tcp_w, q_tcp_w = mujoco_tcp_world(model, data)
                tcp_frame.position = tuple(p_tcp_w.tolist())
                tcp_frame.wxyz = tuple(q_tcp_w.tolist())
                if bool(show_tof_cuboids.value):
                    tof_viz.sync(cached_obs_w)
                if mj_viz is not None and bool(show_mj_obstacles.value):
                    mj_viz.sync(data)
                if not active and bool(show_gizmo.value) and not goal_ctrl.visible:
                    goal_ctrl.visible = True
                if bool(show_tof_points.value) and len(cached_pts_w) > 0:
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
        if mj_view is not None:
            try:
                mj_view.close()
            except Exception:  # noqa: BLE001
                pass
        try:
            server.stop()
        except Exception:  # noqa: BLE001
            pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
