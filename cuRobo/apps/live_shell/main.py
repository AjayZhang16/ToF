#!/usr/bin/env python3
"""统一壳：MuJoCo + Viser + ToF；在 UI 里切换 Demo。

用法::

    python cuRobo/apps/live_shell/main.py --scene table --obs-repr cluster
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
for _p in (
    HERE,
    APPS_DIR,
    CUROBO_DIR,
    LIB_DIR,
    REPO_ROOT / "sensors" / "test",
    REPO_ROOT / "sensors",
    REPO_ROOT,
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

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
    tof_frames_updated,
    tof_update_due,
)
from robot import RIGHT_ARM_YML  # noqa: E402

from demos.emergency_stop.session import EmergencyStopSession  # noqa: E402
from demos.grasp.session import GraspSession  # noqa: E402
from demos.motion_replan.session import MotionReplanSession  # noqa: E402
from demos.nullspace_custom.session import NullspaceCustomSession  # noqa: E402
from demos.nullspace_MPC.session import NullspaceMpcSession  # noqa: E402
from demos.session_api import ShellContext  # noqa: E402
from hand_grip import RightHandGrip  # noqa: E402
from mujoco_physics import MujocoPhysicsDriver, apply_left_arm_hang  # noqa: E402
from obstacles import (  # noqa: E402
    CUP_NEAR_BODIES,
    HAND_NEAR_BODIES,
    ObstacleTracker,
    VoxelObstacleMap,
    cluster_points_to_cuboids,
    cuboids_world_to_base,
    cuboids_world_viz,
    filter_cuboids_near_bodies,
    filter_points_near_bodies,
    filter_points_on_robot,
    load_arm_collision_spheres,
    load_mujoco_collision_geom_ids,
    mujoco_body_scene_cuboids_base,
    pad_scene_cuboids,
    resolve_body_ids,
    world_to_base,
)
from mujoco_video import MujocoVideoRecorder  # noqa: E402
from table_obs_gizmo import TABLE_OBS_BODIES, TableObstacleGizmos  # noqa: E402

DEFAULT_XML = REPO_ROOT / "models" / "scene.xml"
DEFAULT_RECORD_DIR = REPO_ROOT / "recordings"
ARM_YML = RIGHT_ARM_YML
ARM_JOINTS = [f"right_joint{i}" for i in range(1, 8)]
ARM_HOME = np.array([0.0, -0.5, 0.0, -1.2, 0.0, 0.0, 0.0], dtype=np.float32)
TCP_BODY = "right_tcp"
BASE_BODY = "right_base_link"

DEMO_OPTIONS = (
    "grasp",
    "motion_replan",
    "emergency_stop",
    "nullspace_mpc",
    "nullspace_custom",
)
DEMO_LABELS = {
    "grasp": "场景1 · 全局优先抓取",
    "motion_replan": "场景1 · 全局规划重试",
    "emergency_stop": "场景2 · 紧急避障",
    "nullspace_mpc": "场景3 · nullspace_MPC",
    "nullspace_custom": "场景4 · nullspace_custom",
}
# 旧 CLI 别名
DEMO_ALIASES = {"nullspace": "nullspace_mpc"}


def write_arm_q(model, data, q) -> None:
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


def mujoco_tcp_world(model, data):
    import mujoco

    bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, TCP_BODY)
    return (
        data.xpos[bid].copy().astype(np.float64),
        data.xquat[bid].copy().astype(np.float64),
    )


class MujocoSceneObstacleViz:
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
            path = f"/mujoco/shell_scene/{name or i}"
            if gtype == int(mujoco.mjtGeom.mjGEOM_BOX):
                h = server.scene.add_box(
                    path,
                    dimensions=(
                        float(2 * size[0]),
                        float(2 * size[1]),
                        float(2 * size[2]),
                    ),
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
            h.position = tuple(
                np.asarray(data.geom_xpos[gid], dtype=np.float64).tolist()
            )
            h.wxyz = tuple(mat_to_wxyz(data.geom_xmat[gid]).tolist())


def parse_args():
    p = argparse.ArgumentParser(
        description="Live shell：UI 内切换 Demo（grasp / motion_replan / emergency_stop / nullspace_mpc / nullspace_custom）"
    )
    p.add_argument("--xml", type=Path, default=DEFAULT_XML)
    p.add_argument(
        "--scene",
        choices=("none", "obstacles", "table"),
        default="table",
    )
    p.add_argument("--obstacles", action="store_true")
    p.add_argument("--physics", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--phys-substeps", type=int, default=10)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8081)
    p.add_argument(
        "--sensor-hz",
        type=float,
        default=15.0,
        help="ToF 仿真内部帧率（VL53L5CX）。live_shell 仅在 ToF 出新帧时重新读取障碍",
    )
    p.add_argument("--opt-dt", type=float, default=0.03)
    p.add_argument("--no-mujoco-viewer", action="store_true")
    p.add_argument(
        "--record-dir",
        type=Path,
        default=DEFAULT_RECORD_DIR,
        help="MuJoCo 录制输出目录（默认仓库 recordings/）",
    )
    p.add_argument("--record-fps", type=float, default=30.0)
    p.add_argument("--record-width", type=int, default=1280)
    p.add_argument("--record-height", type=int, default=720)
    p.add_argument("--cutoff", type=float, default=CUTOFF_M)
    p.add_argument("--min-range", type=float, default=0.08)
    p.add_argument("--max-obstacle-range", type=float, default=0.40)
    p.add_argument("--obs-repr", choices=("voxel", "cluster"), default="cluster")
    p.add_argument("--voxel-size", type=float, default=0.035)
    p.add_argument("--voxel-decay", type=float, default=0.65)
    p.add_argument("--voxel-confirm-score", type=float, default=1.6)
    p.add_argument("--voxel-min-points", type=int, default=1)
    p.add_argument("--no-voxel-merge", action="store_true")
    p.add_argument("--sphere-radius", type=float, default=0.006)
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
    p.add_argument("--no-tof-collision", action="store_true")
    p.add_argument("--robot-filter-margin", type=float, default=0.03)
    p.add_argument(
        "--hand-filter-radius",
        type=float,
        default=0.06,
        help="忽略手/TCP 附近假障碍（米）。过大时靠近末端的真实障碍也会被删掉",
    )
    p.add_argument(
        "--cup-filter-radius",
        type=float,
        default=0.10,
        help="忽略杯子附近 ToF 点与 cuboid（米）；0 关闭。抓取时不当作障碍",
    )
    p.add_argument("--no-robot-filter", action="store_true")
    p.add_argument("--no-body-filter", action="store_true")
    p.add_argument("--body-scene", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--body-scene-inflate", type=float, default=0.01)
    p.add_argument(
        "--scene-tcp-step",
        type=float,
        default=0.03,
        help="兼容旧入口；live_shell 同步循环每拍灌场景，不再按 TCP 位移节流",
    )
    p.add_argument(
        "--check-tcp-step",
        type=float,
        default=0.03,
        help="兼容旧入口；live_shell 同步循环每拍检查路径",
    )
    p.add_argument(
        "--reach-tol", type=float, default=argparse.SUPPRESS,
        help="覆盖各 Demo 的 TCP 位置阈值（米）；默认抓取 0.01，Demo2 轨迹筛选 0.0005",
    )
    p.add_argument("--plan-collision-activation", type=float, default=0.03)
    p.add_argument("--check-collision-activation", type=float, default=0.01)
    p.add_argument("--check-stride", type=int, default=4)
    p.add_argument("--check-max-pts", type=int, default=48)
    p.add_argument("--pose-weight-factor", type=float, default=0.15)
    p.add_argument("--no-cuda-graph", action="store_true")
    p.add_argument("--soft-dq", type=float, default=0.35)
    p.add_argument("--soft-cooldown-s", type=float, default=0.6)
    p.add_argument("--cmd-index", type=int, default=-1)
    p.add_argument("--servo-cmd", action="store_true")
    p.add_argument(
        "--mpc-cost-log-every", type=int, default=40,
        help="Demo2：首批及每 N 批打印 MPC 预测轨迹的加权分项代价，0 关闭",
    )
    p.add_argument("--plan-attempts", type=int, default=4)
    p.add_argument("--max-replans", type=int, default=8)
    p.add_argument("--check-every", type=int, default=3)
    p.add_argument("--stop-steps", type=int, default=16)
    p.add_argument("--stop-decay", type=float, default=0.72)
    p.add_argument("--no-trajopt", action="store_true")
    p.add_argument("--global-fail-before-mpc", type=int, default=3)
    p.add_argument("--global-retry-every", type=int, default=20)
    p.add_argument("--replan-cost-threshold", type=float, default=0.03)
    p.add_argument("--replan-confirm-checks", type=int, default=2)
    p.add_argument("--replan-cooldown-s", type=float, default=0.8)
    p.add_argument(
        "--replan-path-tol",
        type=float,
        default=0.12,
        help="重规划 TCP 相对原剩余轨迹的最大偏离（米）",
    )
    p.add_argument(
        "--replan-reverse-slack",
        type=float,
        default=0.06,
        help="重规划允许 TCP 相对目标暂时变远的上限（米）",
    )
    p.add_argument(
        "--demo",
        default="grasp",
        help="初始选中的 demo（grasp|motion_replan|emergency_stop|nullspace_mpc|nullspace_custom；仍可在 UI 切换）",
    )
    p.add_argument("--list-demos", action="store_true")
    return p.parse_args()


def main(argv: list[str] | None = None) -> int:
    if argv is not None:
        sys.argv = [sys.argv[0], *argv]
    args = parse_args()
    demo_id = DEMO_ALIASES.get(str(args.demo), str(args.demo))
    if demo_id not in DEMO_OPTIONS:
        print(
            f"未知 --demo={args.demo!r}；可选: {', '.join(DEMO_OPTIONS)}",
            file=sys.stderr,
        )
        return 2
    args.demo = demo_id
    if args.list_demos:
        for k in DEMO_OPTIONS:
            print(f"  {k:18s}  {DEMO_LABELS[k]}")
        return 0

    try:
        import mujoco
        import torch
        import viser
        from curobo.scene import Cuboid
    except ImportError as exc:
        print(f"缺少依赖: {exc}", file=sys.stderr)
        return 1
    if not torch.cuda.is_available():
        print("需要 CUDA（场景1 规划）。", file=sys.stderr)
        return 1

    scene_mode = resolve_scene_mode(scene=args.scene, obstacles=args.obstacles)
    use_physics = (
        bool(args.physics) if args.physics is not None else (scene_mode == "table")
    )
    model = load_model(args.xml.expanduser().resolve(), scene=scene_mode)
    # 离屏录制缓冲（须在创建 Renderer / viewer 前设好）
    glo = model.vis.global_
    glo.offwidth = max(int(glo.offwidth), int(args.record_width), 1280)
    glo.offheight = max(int(glo.offheight), int(args.record_height), 720)
    data = mujoco.MjData(model)
    prefixes = discover_tof_prefixes(model)

    arm_spheres = load_arm_collision_spheres(model, ARM_YML)
    body_geom_ids = (
        [] if args.no_body_filter else load_mujoco_collision_geom_ids(model, geom_group=3)
    )
    hand_body_ids = resolve_body_ids(model, HAND_NEAR_BODIES)
    cup_body_ids = resolve_body_ids(model, CUP_NEAR_BODIES)

    q_hold = clamp_arm_q(model, ARM_HOME)
    hand = RightHandGrip(model)
    write_arm_q(model, data, q_hold)
    apply_left_arm_hang(model, data)
    hand.apply(data)
    mujoco.mj_forward(model, data)

    body_scene_n = 0
    if bool(args.body_scene):
        _bid0 = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, BASE_BODY)
        body_scene_n = len(
            mujoco_body_scene_cuboids_base(
                model,
                data,
                data.xmat[_bid0].reshape(3, 3),
                data.xpos[_bid0],
                inflate=float(args.body_scene_inflate),
            )
        )

    physics: MujocoPhysicsDriver | None = None
    if use_physics:
        physics = MujocoPhysicsDriver(model, hand, ARM_JOINTS)
        physics.capture_hold_pose(data)
        physics.step(data, q_hold, n_steps=400, latch=False)
        if physics.has_cup:
            physics.capture_cup_pose(data)

    tof_readers = tof_sims = None
    sensor_period = 1.0 / max(float(args.sensor_hz), 1e-3)
    if prefixes:
        tof_readers, tof_sims = open_tof_pipeline(
            model, prefixes, seed=0, frame_hz=float(args.sensor_hz)
        )
        sample_rangefinders(model, data)
        step_tof_frames(tof_readers, tof_sims, data, sensor_period)

    mj_view = None
    if not args.no_mujoco_viewer:
        try:
            import mujoco.viewer as mj_viewer

            mj_view = mj_viewer.launch_passive(model, data)
            mj_view.opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
            print("MuJoCo viewer 已同步")
        except Exception as exc:  # noqa: BLE001
            print(f"MuJoCo viewer 未启动: {exc}", file=sys.stderr)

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

    @server.on_client_connect
    def _cam(client) -> None:
        client.camera.position = (
            float(p_tcp_w[0] + 1.4),
            float(p_tcp_w[1] - 1.4),
            float(p_tcp_w[2] + 0.5),
        )
        client.camera.look_at = tuple(float(x) for x in p_tcp_w)

    # —— 公共 GUI + Demo 选择 ——
    shell_status = server.gui.add_markdown(
        f"**Live Shell**  在下方选择 Demo。当前：{DEMO_LABELS[args.demo]}"
    )
    demo_select = server.gui.add_dropdown(
        "当前 Demo",
        options=tuple(DEMO_LABELS[k] for k in DEMO_OPTIONS),
        initial_value=DEMO_LABELS[args.demo],
    )
    show_mj = server.gui.add_checkbox("显示 MuJoCo 场景物体", initial_value=True)
    show_tof_pts = server.gui.add_checkbox("显示 ToF 点云", initial_value=False)
    show_table_obs = server.gui.add_checkbox(
        "显示桌面障碍 gizmo", initial_value=(scene_mode == "table")
    )
    reset_arm_btn = server.gui.add_button("重置右臂（公共）")

    with server.gui.add_folder("MuJoCo 录制"):
        record_md = server.gui.add_markdown(
            "**视角**：在 MuJoCo 窗口里拖相机；录制跟该视角。"
            + ("（需先开 viewer）" if mj_view is None else "")
        )
        record_start_btn = server.gui.add_button("开始录制")
        record_stop_btn = server.gui.add_button("停止并保存")
        record_stop_btn.disabled = True

    want_reset_arm = {"v": False}
    want_record = {"start": False, "stop": False}
    recorder = MujocoVideoRecorder(
        model,
        out_dir=Path(args.record_dir),
        width=int(args.record_width),
        height=int(args.record_height),
        fps=float(args.record_fps),
    )
    next_record = 0.0
    record_period = 1.0 / max(float(args.record_fps), 1e-3)

    @reset_arm_btn.on_click
    def _ra(_e):
        want_reset_arm["v"] = True

    @record_start_btn.on_click
    def _rec_on(_e):
        want_record["start"] = True

    @record_stop_btn.on_click
    def _rec_off(_e):
        want_record["stop"] = True

    mj_viz = MujocoSceneObstacleViz(server, model)
    mj_viz.set_visible(bool(show_mj.value))

    @show_mj.on_update
    def _mj(_e):
        mj_viz.set_visible(bool(show_mj.value))

    table_obs_gizmo = None
    if scene_mode == "table":
        table_obs_gizmo = TableObstacleGizmos(server, model, data)
        if table_obs_gizmo.enabled:
            table_obs_gizmo.set_visible(bool(show_table_obs.value))
            table_obs_gizmo.apply(data)
        else:
            table_obs_gizmo = None
            show_table_obs.disabled = True
    else:
        show_table_obs.disabled = True

    @show_table_obs.on_update
    def _tog(_e):
        if table_obs_gizmo is not None:
            table_obs_gizmo.set_visible(bool(show_table_obs.value))

    floor = Cuboid(
        name="floor",
        dims=[1.2, 1.2, 0.04],
        pose=[0.35, 0.0, -0.25, 1.0, 0.0, 0.0, 0.0],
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
    obs_tracker = (
        None
        if args.no_obs_filter
        else ObstacleTracker(
            match_dist=float(args.obs_match_dist),
            alpha_center=float(args.obs_alpha_center),
            confirm_frames=int(args.obs_confirm_frames),
            lose_frames=int(args.obs_lose_frames),
            max_tracks=int(args.max_cuboids),
            max_dim=float(args.max_obs_dim),
        )
    )

    def _apply_state(n_steps: int = 1) -> None:
        if physics is not None:
            physics.step(data, q_hold, n_steps=max(1, int(n_steps)))
        else:
            write_arm_q(model, data, q_hold)
            hand.apply(data)
            mujoco.mj_forward(model, data)
        if table_obs_gizmo is not None:
            table_obs_gizmo.apply(data)

    def _get_tcp():
        return mujoco_tcp_world(model, data)

    # 挂载两个 demo
    sessions = {
        "grasp": GraspSession(),
        "motion_replan": MotionReplanSession(),
        "emergency_stop": EmergencyStopSession(),
        "nullspace_mpc": NullspaceMpcSession(),
        "nullspace_custom": NullspaceCustomSession(),
    }
    label_to_id = {DEMO_LABELS[k]: k for k in DEMO_OPTIONS}
    current_demo = str(args.demo)

    # 先 mount（创建 GUI），再按初始 demo 激活
    bootstrap_ctx = ShellContext(
        model=model,
        data=data,
        server=server,
        args=args,
        physics=physics,
        hand=hand,
        q_hold=q_hold,
        R_wb=np.eye(3),
        p_wb=np.zeros(3),
        q_wb=np.array([1.0, 0, 0, 0]),
        now=time.time(),
        exec_dt=float(args.opt_dt),
        get_tcp_world=_get_tcp,
        apply_state=_apply_state,
        clamp_arm_q=clamp_arm_q,
        table_obs_gizmo=table_obs_gizmo,
        extras={
            "arm_yml": ARM_YML,
            "body_scene_n": body_scene_n,
            "scene_cuboids": [],
            "scene_updated": False,
            "check_path": False,
            "sync_cycle": True,
        },
    )
    for s in sessions.values():
        s.mount(bootstrap_ctx)
    for k, s in sessions.items():
        s.set_active(k == current_demo)

    def _switch_demo(new_id: str) -> None:
        nonlocal current_demo
        if new_id == current_demo:
            return
        sessions[current_demo].set_active(False)
        current_demo = new_id
        sessions[current_demo].set_active(True)
        shell_status.content = (
            f"**Live Shell**  当前 Demo：**{DEMO_LABELS[current_demo]}**"
        )
        print(f"切换 Demo → {current_demo}")

    cached_pts_w = np.zeros((0, 3), np.float32)
    cached_dists = np.zeros((0,), np.float32)
    cached_tof_cuboids_w: list = []
    last_tof_ids = None
    pc_handle = None
    exec_dt = float(args.opt_dt)
    next_viz = 0.0
    viz_period = 1 / 30
    phys_substeps = max(1, int(args.phys_substeps))
    last_sense_t = time.monotonic()

    print(
        f"Live Shell  scene={scene_mode}  physics={'ON' if use_physics else 'OFF'}  "
        f"demo={current_demo}\n"
        f"同步循环：ToF 有新帧才重读障碍 → 规划 → 执行一步\n"
        f"Viser: http://localhost:{int(args.port)}  （下拉框切换 Demo）"
    )

    try:
        while True:
            cycle_t0 = time.monotonic()
            # 切换涉及 MuJoCo 状态和指令缓存，只能在主循环内进行。
            _switch_demo(label_to_id.get(str(demo_select.value), current_demo))
            now = time.time()
            if table_obs_gizmo is not None:
                table_obs_gizmo.apply(data)

            if physics is not None:
                _apply_state(n_steps=phys_substeps)
            else:
                _apply_state()

            base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, BASE_BODY)
            R_wb = data.xmat[base_id].reshape(3, 3).copy()
            p_wb = data.xpos[base_id].copy()
            q_wb = data.xquat[base_id].copy().astype(np.float64)

            scene_cuboids = bootstrap_ctx.extras.get("scene_cuboids") or []
            scene_updated = False
            tof_updated = False
            check_path = True

            if prefixes and tof_readers is not None:
                tof_dt = max(time.monotonic() - last_sense_t, 1e-3)
                last_sense_t = time.monotonic()
                # 先看 ToF 时钟：没到新帧就不做昂贵的射线采样。
                read_tof = last_tof_ids is None or tof_update_due(tof_sims, tof_dt)
                if read_tof:
                    sample_rangefinders(model, data)
                frames = step_tof_frames(
                    tof_readers, tof_sims, data, tof_dt
                )
                tof_updated = tof_frames_updated(frames, last_tof_ids)
                last_tof_ids = [int(getattr(f, "frame_id", -1)) for f in frames]

                if tof_updated:
                    pts_w, dists, _ = collect_processed_hits(
                        model, data, prefixes, frames, cutoff=float(args.cutoff)
                    )
                    if (
                        not args.no_robot_filter
                        and len(pts_w)
                        and (arm_spheres or body_geom_ids)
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
                    if len(pts_w) and hand_body_ids and args.hand_filter_radius > 0:
                        pts_w, dists, _ = filter_points_near_bodies(
                            pts_w,
                            dists,
                            data,
                            hand_body_ids,
                            float(args.hand_filter_radius),
                        )
                    if len(pts_w) and cup_body_ids and args.cup_filter_radius > 0:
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
                    cached_pts_w, cached_dists = pts_w, dists

                    if args.no_tof_collision:
                        cached_tof_cuboids_w = []
                    else:
                        keep_r = cached_dists <= float(args.max_obstacle_range)
                        pts_w_f = cached_pts_w[keep_r]
                        if args.obs_repr == "voxel":
                            raw_w = voxel_map.update(pts_w_f)
                            cached_tof_cuboids_w = (
                                raw_w
                                if args.no_obs_filter
                                else obs_tracker.update(raw_w)
                            )
                        elif len(pts_w_f) == 0:
                            cached_tof_cuboids_w = (
                                []
                                if args.no_obs_filter
                                else obs_tracker.update([])
                            )
                        else:
                            raw_w, _n = cluster_points_to_cuboids(
                                pts_w_f,
                                eps=float(args.cluster_eps),
                                min_samples=int(args.cluster_min_samples),
                                pad=float(args.sphere_radius),
                                max_cuboids=int(args.max_cuboids),
                                include_noise=bool(args.include_noise_cuboids),
                                max_dim=float(args.max_obs_dim),
                            )
                            cached_tof_cuboids_w = (
                                raw_w
                                if args.no_obs_filter
                                else obs_tracker.update(raw_w)
                            )

                cuboids_w = list(cached_tof_cuboids_w)
                if cuboids_w and hand_body_ids and args.hand_filter_radius > 0:
                    cuboids_w = filter_cuboids_near_bodies(
                        cuboids_w,
                        data,
                        hand_body_ids,
                        float(args.hand_filter_radius),
                        max_drop_dim=0.10,
                    )
                if cuboids_w and cup_body_ids and args.cup_filter_radius > 0:
                    cuboids_w = filter_cuboids_near_bodies(
                        cuboids_w,
                        data,
                        cup_body_ids,
                        float(args.cup_filter_radius),
                    )
                obs_b = cuboids_world_to_base(cuboids_w, R_wb, p_wb)
                body_b = []
                if args.body_scene:
                    body_b = mujoco_body_scene_cuboids_base(
                        model,
                        data,
                        R_wb,
                        p_wb,
                        inflate=float(args.body_scene_inflate),
                    )
                combined = list(body_b) + list(obs_b)
                scene_cuboids = pad_scene_cuboids(
                    floor, combined, int(args.max_cuboids) + len(body_b)
                )
                scene_updated = True

            now = time.time()
            if want_reset_arm["v"]:
                want_reset_arm["v"] = False
                sessions[current_demo].set_active(False)
                sessions[current_demo].set_active(True)
                q_hold[:] = clamp_arm_q(model, ARM_HOME)
                hand.open()
                _apply_state(n_steps=20)
                print("右臂已重置。")

            if want_record["start"]:
                want_record["start"] = False
                if mj_view is None:
                    record_md.content = (
                        "**录制失败**：未启动 MuJoCo viewer（去掉 --no-mujoco-viewer）。"
                    )
                    print("[record] 需要 MuJoCo viewer 才能跟你的视角")
                else:
                    try:
                        out = recorder.start()
                        next_record = now
                        record_start_btn.disabled = True
                        record_stop_btn.disabled = False
                        record_md.content = (
                            f"**录制中** → `{out.name}`  "
                            f"{args.record_width}x{args.record_height}"
                            f"@{args.record_fps:g}fps  "
                            "请在 MuJoCo 窗口调视角"
                        )
                        print(f"[record] 开始 → {out}")
                    except Exception as exc:  # noqa: BLE001
                        record_md.content = f"**录制失败**：{exc}"
                        print(f"[record] 启动失败: {exc}")

            if want_record["stop"]:
                want_record["stop"] = False
                saved = recorder.stop()
                record_start_btn.disabled = False
                record_stop_btn.disabled = True
                if saved is not None:
                    record_md.content = f"**已保存** `{saved}`"
                else:
                    record_md.content = "**已停止**（无帧）"

            ctx = ShellContext(
                model=model,
                data=data,
                server=server,
                args=args,
                physics=physics,
                hand=hand,
                q_hold=q_hold,
                R_wb=R_wb,
                p_wb=p_wb,
                q_wb=q_wb,
                now=now,
                exec_dt=exec_dt,
                get_tcp_world=_get_tcp,
                apply_state=_apply_state,
                clamp_arm_q=clamp_arm_q,
                table_obs_gizmo=table_obs_gizmo,
                extras={
                    "arm_yml": ARM_YML,
                    "body_scene_n": body_scene_n,
                    "scene_cuboids": scene_cuboids,
                    "scene_updated": scene_updated,
                    "tof_updated": tof_updated,
                    "check_path": check_path,
                    "sync_cycle": True,
                },
            )
            bootstrap_ctx.extras = ctx.extras
            sessions[current_demo].poll(ctx)

            if physics is not None:
                _apply_state(n_steps=phys_substeps)
            else:
                _apply_state()

            if mj_view is not None and not mj_view.is_running():
                print("\nMuJoCo viewer 已关闭，退出。")
                break

            now = time.time()
            if now >= next_viz:
                next_viz = now + viz_period
                if mj_view is not None:
                    mj_view.sync()
                robot_proxy.sync(data)
                p_tcp_w, q_tcp_w = _get_tcp()
                tcp_frame.position = tuple(p_tcp_w.tolist())
                tcp_frame.wxyz = tuple(q_tcp_w.tolist())
                if bool(show_mj.value):
                    mj_viz.sync(data)
                if bool(show_tof_pts.value) and len(cached_pts_w) > 0:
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
                        pc_handle.visible = True
                elif pc_handle is not None:
                    pc_handle.visible = False

            # 录制跟 MuJoCo viewer 相机（你拖的视角）
            if recorder.active and mj_view is not None and now >= next_record:
                next_record = now + record_period
                try:
                    recorder.grab(data, mj_view.cam, scene_option=mj_view.opt)
                except Exception as exc:  # noqa: BLE001
                    print(f"[record] 抓帧失败: {exc}")
                    recorder.stop()
                    record_start_btn.disabled = False
                    record_stop_btn.disabled = True
                    record_md.content = f"**录制中断**：{exc}"

            remain = exec_dt - (time.monotonic() - cycle_t0)
            if remain > 0:
                time.sleep(remain)
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        sessions["nullspace_mpc"].close()
        try:
            recorder.stop()
        except Exception:  # noqa: BLE001
            pass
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
