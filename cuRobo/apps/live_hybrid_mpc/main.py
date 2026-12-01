#!/usr/bin/env python3
"""官方风格 Hybrid：MotionPlanner 全局 + MPC 局部跟踪。

用法::

    source /home/guangyun/curobo/.venv/bin/activate
    cd ~/Desktop/fiveages_w2_mujoco
    python cuRobo/apps/live_hybrid_mpc/main.py --scene obstacles
    python cuRobo/apps/live_hybrid_mpc/main.py --scene table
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
    resolve_scene_mode,
    sample_rangefinders,
    step_tof_frames,
)
from robot import RIGHT_ARM_YML  # noqa: E402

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
from planner_exec import controlled_stop  # noqa: E402
from hybrid import HybridController  # noqa: E402
from hand_grip import RightHandGrip  # noqa: E402
from mujoco_physics import MujocoPhysicsDriver, apply_left_arm_hang  # noqa: E402
from table_obs_gizmo import (  # noqa: E402
    TABLE_OBS_BODIES,
    TABLE_SCENE_PRESETS,
    TableObstacleGizmos,
)
from traj_path_viz import (  # noqa: E402
    TrajectoryPathViz,
    remaining_tcp_path_world,
)

DEFAULT_XML = REPO_ROOT / "models" / "scene.xml"
ARM_YML = RIGHT_ARM_YML
ARM_JOINTS = [f"right_joint{i}" for i in range(1, 8)]
# 与 cuRobo yml default_joint_position 一致，限位内安全姿态
ARM_HOME = np.array([0.0, -0.5, 0.0, -1.2, 0.0, 0.0, 0.0], dtype=np.float32)
TCP_BODY = "right_tcp"
BASE_BODY = "right_base_link"


class TofCuboidViz:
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
    """Viser 叠加：ToF 方块障碍 / 抓取桌水杯。"""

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
            # 可拖动桌面障碍用 gizmo 表示，避免双重视觉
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
                # MuJoCo cylinder: size=(radius, half-height), axis = local +Z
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
    """把右臂关节裁进 MuJoCo 限位（留一点边距，避免规划起点越界）。"""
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
    p = argparse.ArgumentParser(description="MotionPlanner 全局 + MPC 局部 Hybrid")
    p.add_argument("--xml", type=Path, default=DEFAULT_XML)
    p.add_argument(
        "--scene",
        choices=("none", "obstacles", "table"),
        default=None,
        help="附加场景：none / obstacles（ToF 方块）/ table（右手前桌子+水杯）",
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
        help="启用 MuJoCo mj_step 物理（默认：table 场景开，其它关）",
    )
    p.add_argument(
        "--phys-substeps",
        type=int,
        default=10,
        help="每控制拍物理子步数（timestep=1ms 时 10≈10ms）",
    )
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8081)
    p.add_argument("--duration", type=float, default=0.0)
    p.add_argument("--sensor-hz", type=float, default=15.0)
    p.add_argument("--opt-dt", type=float, default=0.03, help="MPC/伺服节拍（对齐官方 ~0.03）")
    p.add_argument(
        "--scene-tcp-step",
        type=float,
        default=0.03,
        help="末端 TCP 累计位移达到该值（米）才灌一次障碍场景；0 关闭位移触发",
    )
    p.add_argument(
        "--check-tcp-step",
        type=float,
        default=0.03,
        help="末端 TCP 累计位移达到该值（米）才检查剩余全局路径；0 关闭位移触发",
    )
    p.add_argument(
        "--check-every",
        type=int,
        default=0,
        help="可选：每 N 控制拍也检查路径；0=仅按 TCP 位移",
    )
    p.add_argument(
        "--scene-every",
        type=int,
        default=0,
        help="可选：每 N 控制拍也灌场景；0=仅按 TCP 位移",
    )
    p.add_argument(
        "--replan-cost-threshold",
        type=float,
        default=0.01,
        help="剩余路径碰撞代价超过该值才考虑重规划（与 global_first 一致）",
    )
    p.add_argument(
        "--replan-confirm-checks",
        type=int,
        default=2,
        help="代价连续超阈值多少次检查后才重规划",
    )
    p.add_argument(
        "--replan-cooldown-s",
        type=float,
        default=0.8,
        help="两次全局重规划之间的最短间隔（秒）",
    )
    p.add_argument("--soft-dq", type=float, default=0.35, help="单步关节位移阈值，超则软重启")
    p.add_argument("--soft-cooldown-s", type=float, default=0.6)
    p.add_argument(
        "--cmd-index",
        type=int,
        default=-1,
        help="命令窗帧：-1=窗末（有位移），0=窗首（部分配置≈原地）",
    )
    p.add_argument(
        "--servo-cmd",
        action="store_true",
        help="经 JointTargetServo 平滑；默认直接采用 MPC 指令（对齐官方）",
    )
    p.add_argument("--check-stride", type=int, default=4)
    p.add_argument("--check-max-pts", type=int, default=48)
    p.add_argument("--max-replans", type=int, default=8)
    p.add_argument("--reach-tol", type=float, default=0.01, help="到达判定 TCP 误差（米）")
    p.add_argument("--plan-attempts", type=int, default=4)
    p.add_argument("--plan-collision-activation", type=float, default=0.03)
    p.add_argument("--check-collision-activation", type=float, default=0.01)
    p.add_argument("--pose-weight-factor", type=float, default=0.15)
    p.add_argument("--no-cuda-graph", action="store_true")
    p.add_argument(
        "--no-mujoco-viewer",
        action="store_true",
        help="不打开 MuJoCo 原生窗口（仍用 Viser）",
    )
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
    p.add_argument("--sphere-radius", type=float, default=0.006)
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
        default=0.15,
        help="忽略手/TCP 附近 ToF 点与 cuboid 的半径（米）；0 关闭",
    )
    p.add_argument(
        "--cup-filter-radius",
        type=float,
        default=0.05,
        help="忽略杯子附近 ToF 点与 cuboid（米）；0 关闭。抓取时不当作障碍",
    )
    p.add_argument("--no-robot-filter", action="store_true")
    p.add_argument("--no-body-filter", action="store_true")
    p.add_argument(
        "--body-scene",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="把机身/左臂/头碰撞体灌进规划场景，避免右臂捅肚子（默认开）",
    )
    p.add_argument(
        "--body-scene-inflate",
        type=float,
        default=0.01,
        help="机身场景 Cuboid 外扩（米）",
    )
    p.add_argument("--stop-steps", type=int, default=12)
    p.add_argument("--stop-decay", type=float, default=0.72)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        import mujoco
        import torch
        import viser
        from curobo.scene import Cuboid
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
    model = load_model(
        args.xml.expanduser().resolve(),
        scene=scene_mode,
    )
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

    q_hold = clamp_arm_q(model, ARM_HOME)
    v_hold = np.zeros(7, np.float32)
    hand = RightHandGrip(model)
    physics: MujocoPhysicsDriver | None = None
    write_arm_q(model, data, q_hold)
    apply_left_arm_hang(model, data)  # 左臂下垂，随后被 physics hold 钉住
    hand.apply(data)
    mujoco.mj_forward(model, data)

    # 机身 Cuboid 要占规划 cache；提前计数，避免 max_cuboids+8 装不下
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
    plan_max_cuboids = int(args.max_cuboids) + int(body_scene_n)
    print(
        f"自滤: 臂球={len(arm_spheres)} 机身geom={len(body_geom_ids)} "
        f"手邻域={len(hand_body_ids)}×{args.hand_filter_radius:g}m  "
        f"杯邻域={len(cup_body_ids)}×{args.cup_filter_radius:g}m  "
        f"机身进规划={'ON' if args.body_scene else 'OFF'}"
        f"(n={body_scene_n}, inflate={args.body_scene_inflate:g}m)  "
        f"plan_slots={plan_max_cuboids}"
    )
    if use_physics:
        physics = MujocoPhysicsDriver(model, hand, ARM_JOINTS)
        # 锁定「加物理前」的全身姿态（躯干/左臂/头等），只让杯子做动力学
        physics.capture_hold_pose(data)
        physics.step(data, q_hold, n_steps=400, latch=False)
        physics.capture_cup_pose(data)  # 稳定落桌后的位姿作为重置目标
        print(
            f"物理已接入: mj_step  substeps={int(args.phys_substeps)}  "
            f"timestep={model.opt.timestep:g}s  "
            f"cup={'yes' if physics.has_cup else 'no'}  "
            f"hold_joints={len(physics.hold_qadr)}"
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
            # 关掉 rangefinder 黄线，避免刷屏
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
        "**状态**：拖目标 →「确认：开始 Hybrid」（全局规划 + MPC 跟踪）"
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
    start_btn = server.gui.add_button("确认：开始 Hybrid")
    pick_seq_btn = server.gui.add_button("往返抓取（起点→目标→抓→回起点）")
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
            "**物理**：ON（手-杯无接触；靠近后抓紧>0.4 闩锁带走）"
            if use_physics
            else "**物理**：OFF（仅运动学，抓不起杯子）"
        )
        if not use_physics:
            reset_cup_btn.disabled = True
    goal_readout = server.gui.add_markdown(
        f"目标: ({p_goal_w[0]:.3f}, {p_goal_w[1]:.3f}, {p_goal_w[2]:.3f})"
    )

    want = {
        "start": False,
        "pick_seq": False,
        "stop": False,
        "reset_arm": False,
        "reset_cup": False,
        "scene": None,
    }
    active = False
    gizmo_pose = {"position": p_goal_w.copy(), "wxyz": q_tcp_w.copy()}
    locked_goal = {"position": p_goal_w.copy(), "wxyz": q_tcp_w.copy()}
    # phase: None | to_goal | dwell | gripping | to_home
    pick_seq = {
        "phase": None,
        "home_pos": None,
        "home_quat": None,
        "t_phase": 0.0,
    }
    hybrid: HybridController | None = None
    device = torch.device("cuda:0")
    floor = Cuboid(
        name="floor",
        dims=[1.2, 1.2, 0.04],
        pose=[0.35, 0.0, -0.25, 1.0, 0.0, 0.0, 0.0],
    )
    replan_count = 0
    step_i = 0
    last_scene_pack: tuple | None = None
    scene_tcp_anchor: np.ndarray | None = None
    check_tcp_anchor: np.ndarray | None = None
    block_streak = 0
    last_replan_t = -1e9
    PICK_DWELL_S = 1.0
    PICK_GRIP_SETTLE_S = 0.6
    PICK_GRIP_AMOUNT = 0.15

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
        if mj_viz is not None:
            mj_viz.set_visible(bool(show_mj_obstacles.value))

    @start_btn.on_click
    def _on_start(_e):
        want["start"] = True

    @pick_seq_btn.on_click
    def _on_pick_seq(_e):
        want["pick_seq"] = True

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

    def _build_obs(R_wb, p_wb):
        if args.no_tof_collision or len(cached_pts_w) == 0:
            if args.obs_repr == "voxel":
                raw_w = voxel_map.update(np.zeros((0, 3), np.float32))
            else:
                raw_w = []
            cuboids_w = (
                raw_w if args.no_obs_filter else obs_tracker.update(raw_w)
            )
            return (
                cuboids_world_to_base(cuboids_w, R_wb, p_wb),
                cuboids_world_viz(cuboids_w),
                0,
            )
        if len(cached_dists) != len(cached_pts_w):
            return [], [], 0
        keep = cached_dists <= float(args.max_obstacle_range)
        pts_w_f = cached_pts_w[keep]
        n_pts = int(len(pts_w_f))
        if args.obs_repr == "voxel":
            raw_w = voxel_map.update(pts_w_f)
            cuboids_w = (
                raw_w if args.no_obs_filter else obs_tracker.update(raw_w)
            )
        else:
            if n_pts == 0:
                cuboids_w = [] if args.no_obs_filter else obs_tracker.update([])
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
        return (
            cuboids_world_to_base(cuboids_w, R_wb, p_wb),
            cuboids_world_viz(cuboids_w),
            n_pts,
        )

    def _scene_list(R_wb, p_wb):
        nonlocal cached_obs_w
        # 桌面 gizmo 障碍不进规划：只靠 ToF 点云（MuJoCo 里仍有实体）
        obs_b, viz, n_pts = _build_obs(R_wb, p_wb)
        cached_obs_w = viz
        body_b: list = []
        if bool(args.body_scene):
            body_b = mujoco_body_scene_cuboids_base(
                model,
                data,
                R_wb,
                p_wb,
                inflate=float(args.body_scene_inflate),
            )
        # 机身/左臂优先占位，不挤占 ToF cuboid 名额
        combined = list(body_b) + list(obs_b)
        scene = pad_scene_cuboids(
            floor,
            combined,
            int(args.max_cuboids) + len(body_b),
        )
        return scene, len(obs_b) + len(body_b), n_pts

    def _update_plan_path(h: HybridController) -> None:
        gt = getattr(h, "global_traj", None)
        if gt is None or getattr(gt, "position", None) is None:
            plan_path_viz.clear()
            return
        if not bool(show_plan_path.value):
            return
        try:
            pts = remaining_tcp_path_world(
                model,
                data,
                gt.position,
                ARM_JOINTS,
                TCP_BODY,
                q_meas=q_hold,
                start_index=int(getattr(gt, "index", 0) or 0),
                prepend_tcp=True,
                max_pts=80,
            )
            if len(pts) < 2:
                plan_path_viz.clear()
            else:
                plan_path_viz.set_path(pts)
        except Exception as exc:  # noqa: BLE001
            print(f"规划轨迹可视化跳过: {exc}")

    def _ensure_hybrid() -> HybridController:
        nonlocal hybrid
        if hybrid is not None:
            return hybrid
        status.content = "**状态**：加载 Hybrid（MotionPlanner + MPC）…"
        hybrid = HybridController(
            device=device,
            robot_yml=str(ARM_YML),
            floor=floor,
            max_cuboids=int(plan_max_cuboids),
            opt_dt=float(args.opt_dt),
            plan_activation=float(args.plan_collision_activation),
            check_activation=float(args.check_collision_activation),
            check_stride=int(args.check_stride),
            check_max_pts=int(args.check_max_pts),
            use_cuda_graph=not args.no_cuda_graph,
            pose_weight_factor=float(args.pose_weight_factor),
            plan_attempts=int(args.plan_attempts),
            soft_dq=float(args.soft_dq),
            soft_cooldown_s=float(args.soft_cooldown_s),
            cmd_index=int(args.cmd_index),
            direct_cmd=not bool(args.servo_cmd),
        )
        hybrid.ensure_loaded(q_hold)
        return hybrid

    print(f"Viser: http://localhost:{server.get_port()}")
    print(
        f"Hybrid: opt_dt={args.opt_dt:g}s  "
        f"replan cost>={args.replan_cost_threshold:g} "
        f"confirm×{args.replan_confirm_checks} "
        f"cd={args.replan_cooldown_s:g}s  "
        f"sceneΔtcp={args.scene_tcp_step*100:.1f}cm  "
        f"checkΔtcp={args.check_tcp_step*100:.1f}cm  "
        f"obs={args.obs_repr}"
    )
    if use_physics:
        print(
            "抓取：手靠近杯子后点「抓紧」(>0.4) 闩锁到掌心；"
            "手-杯已排除接触，避免挤飞；「松开」(<0.2) 释放"
        )

    exec_dt = float(args.opt_dt)
    phys_substeps = max(1, int(args.phys_substeps))
    viz_period = 1.0 / 30.0
    t0 = time.time()
    next_sensor = next_viz = next_exec = next_phys = t0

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
            # 物理步进后再次钉住，避免重力拉走
            table_obs_gizmo.apply(data)
            mujoco.mj_forward(model, data)

    try:
        while True:
            now = time.time()
            if args.duration > 0 and (now - t0) >= args.duration:
                break

            # 物理场景：按 wall-clock 追赶；运动学：每圈一次 forward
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
                _scene_list(R_wb, p_wb)

            if want["stop"]:
                want["stop"] = False
                if active or pick_seq["phase"] is not None:
                    active = False
                    pick_seq["phase"] = None
                    print("\n已停止。")
                    status.content = "**状态**：已停止。"
                    if bool(show_gizmo.value):
                        goal_ctrl.visible = True

            if want["scene"]:
                scene_name = str(want["scene"])
                want["scene"] = None
                if active or pick_seq["phase"] is not None:
                    active = False
                    pick_seq["phase"] = None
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
                if active or pick_seq["phase"] is not None:
                    active = False
                    pick_seq["phase"] = None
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

            def _begin_hybrid_to(
                pos_w: np.ndarray,
                quat_w: np.ndarray,
                *,
                label: str,
            ) -> bool:
                nonlocal active, replan_count, step_i, q_hold, next_exec
                nonlocal scene_tcp_anchor, check_tcp_anchor, last_scene_pack
                nonlocal block_streak, last_replan_t
                q_hold = clamp_arm_q(model, q_hold)
                h = _ensure_hybrid()
                locked_goal["position"] = np.asarray(pos_w, dtype=np.float64).copy()
                locked_goal["wxyz"] = np.asarray(quat_w, dtype=np.float64).copy()
                replan_count = 0
                step_i = 0
                block_streak = 0
                last_replan_t = -1e9
                pos_b, quat_b = pose_base_from_world(
                    locked_goal["position"],
                    locked_goal["wxyz"],
                    R_wb,
                    p_wb,
                    q_wb,
                )
                scene, n_cub, n_pts = _scene_list(R_wb, p_wb)
                last_scene_pack = (scene, n_cub)
                print(f"\n—— {label} ——")
                if table_obs_gizmo is not None:
                    table_obs_gizmo.print_poses(data)
                print(
                    f"目标 world=({locked_goal['position'][0]:.3f},"
                    f"{locked_goal['position'][1]:.3f},"
                    f"{locked_goal['position'][2]:.3f})  "
                    f"cuboids={n_cub} pts={n_pts}"
                )
                ok, st = h.start(q_hold, pos_b, quat_b, scene)
                print(
                    f"全局规划: {st.detail}  plan={st.plan_ms:.0f}ms  "
                    f"scene={st.scene_ms:.0f}ms"
                )
                if ok:
                    _update_plan_path(h)
                    active = True
                    goal_ctrl.visible = False
                    next_exec = time.time()
                    p_tcp1, _ = mujoco_tcp_world(model, data)
                    scene_tcp_anchor = np.asarray(p_tcp1, dtype=np.float64).copy()
                    check_tcp_anchor = scene_tcp_anchor.copy()
                    status.content = (
                        f"**状态**：{label} 运行中  replan={replan_count}"
                    )
                    return True
                plan_path_viz.clear()
                active = False
                status.content = f"**状态**：启动失败 — {st.detail}"
                return False

            if want["start"]:
                want["start"] = False
                pick_seq["phase"] = None
                try:
                    _begin_hybrid_to(
                        gizmo_pose["position"],
                        gizmo_pose["wxyz"],
                        label="Hybrid（全局规划 → MPC）",
                    )
                except Exception as exc:  # noqa: BLE001
                    active = False
                    status.content = f"**状态**：启动异常：{exc}"
                    print(f"启动异常: {exc}")

            if want["pick_seq"]:
                want["pick_seq"] = False
                try:
                    home_p, home_q = mujoco_tcp_world(model, data)
                    pick_seq["home_pos"] = np.asarray(home_p, dtype=np.float64).copy()
                    pick_seq["home_quat"] = np.asarray(home_q, dtype=np.float64).copy()
                    hand.open()
                    grip_slider.value = 0.0
                    if physics is not None and physics.has_cup and physics.latched:
                        physics.latched = False
                    ok = _begin_hybrid_to(
                        gizmo_pose["position"],
                        gizmo_pose["wxyz"],
                        label="往返抓取：去目标",
                    )
                    if ok:
                        pick_seq["phase"] = "to_goal"
                        print(
                            "往返抓取：记录起点 "
                            f"({pick_seq['home_pos'][0]:.3f},"
                            f"{pick_seq['home_pos'][1]:.3f},"
                            f"{pick_seq['home_pos'][2]:.3f})"
                        )
                    else:
                        pick_seq["phase"] = None
                except Exception as exc:  # noqa: BLE001
                    active = False
                    pick_seq["phase"] = None
                    status.content = f"**状态**：往返抓取启动异常：{exc}"
                    print(f"往返抓取启动异常: {exc}")

            # 往返抓取：到达后等待 / 抓紧 / 回起点
            if (
                not active
                and pick_seq["phase"] == "dwell"
                and now - float(pick_seq["t_phase"]) >= PICK_DWELL_S
            ):
                hand.close(PICK_GRIP_AMOUNT)
                grip_slider.value = float(PICK_GRIP_AMOUNT)
                pick_seq["phase"] = "gripping"
                pick_seq["t_phase"] = now
                status.content = (
                    f"**状态**：往返抓取：抓紧中（grip={PICK_GRIP_AMOUNT:.2f}）…"
                )
                print(f"往返抓取：抓紧 grip={PICK_GRIP_AMOUNT:.2f}")

            if (
                not active
                and pick_seq["phase"] == "gripping"
                and now - float(pick_seq["t_phase"]) >= PICK_GRIP_SETTLE_S
            ):
                try:
                    ok = _begin_hybrid_to(
                        pick_seq["home_pos"],
                        pick_seq["home_quat"],
                        label="往返抓取：回起点",
                    )
                    pick_seq["phase"] = "to_home" if ok else None
                except Exception as exc:  # noqa: BLE001
                    active = False
                    pick_seq["phase"] = None
                    status.content = f"**状态**：回起点启动异常：{exc}"
                    print(f"回起点启动异常: {exc}")

            if active and hybrid is not None and now >= next_exec:
                next_exec = now + exec_dt
                p_tcp_now, _ = mujoco_tcp_world(model, data)
                p_tcp_now = np.asarray(p_tcp_now, dtype=np.float64).copy()

                scene_tcp_step = float(args.scene_tcp_step)
                check_tcp_step = float(args.check_tcp_step)
                scene_period = int(args.scene_every)
                check_period = int(args.check_every)

                do_scene = last_scene_pack is None or scene_tcp_anchor is None
                if (
                    not do_scene
                    and scene_tcp_step > 0.0
                    and scene_tcp_anchor is not None
                    and float(np.linalg.norm(p_tcp_now - scene_tcp_anchor))
                    >= scene_tcp_step
                ):
                    do_scene = True
                if (
                    not do_scene
                    and scene_period > 0
                    and step_i % scene_period == 0
                ):
                    do_scene = True

                do_check = check_tcp_anchor is None
                if (
                    not do_check
                    and check_tcp_step > 0.0
                    and check_tcp_anchor is not None
                    and float(np.linalg.norm(p_tcp_now - check_tcp_anchor))
                    >= check_tcp_step
                ):
                    do_check = True
                if (
                    not do_check
                    and check_period > 0
                    and step_i % check_period == 0
                ):
                    do_check = True

                # 查路径前必须灌最新障碍，避免 checker 仍是旧场景
                if do_check:
                    do_scene = True

                scene_ms = 0.0
                if do_scene or last_scene_pack is None:
                    scene, n_cub, _n_pts = _scene_list(R_wb, p_wb)
                    last_scene_pack = (scene, n_cub)
                else:
                    scene, n_cub = last_scene_pack
                    if cached_obs_w is not None:
                        n_cub = len(cached_obs_w)

                if do_scene:
                    t_sc = time.time()
                    hybrid.update_scene(scene)
                    scene_ms = (time.time() - t_sc) * 1000.0
                    scene_tcp_anchor = p_tcp_now.copy()
                if do_check:
                    check_tcp_anchor = p_tcp_now.copy()

                # 与 global_first 一致：代价门槛 + 连续确认 + 冷却
                if do_check:
                    _raw_hit, cost = hybrid.remaining_global_blocked()
                    thr = float(args.replan_cost_threshold)
                    confirm_n = max(1, int(args.replan_confirm_checks))
                    cooldown = float(args.replan_cooldown_s)
                    significant = float(cost) >= thr
                    if significant:
                        block_streak += 1
                    else:
                        block_streak = 0

                    cooled = (now - float(last_replan_t)) >= cooldown
                    should_replan = (
                        significant and block_streak >= confirm_n and cooled
                    )
                    if significant and not should_replan and step_i % 10 == 0:
                        reason = []
                        if block_streak < confirm_n:
                            reason.append(f"确认 {block_streak}/{confirm_n}")
                        if not cooled:
                            reason.append(
                                f"冷却中 {now - float(last_replan_t):.2f}/{cooldown:.2f}s"
                            )
                        print(
                            f"… 路径代价 cost={cost:.4f}≥{thr:g}，暂不重规划"
                            f"（{', '.join(reason) or '等待'}）"
                        )

                    if should_replan:
                        print(
                            f"⚠ 全局路径受阻 cost={cost:.4f} → 减速 + MotionPlanner 重规划"
                        )
                        status.content = "**状态**：路径受阻，减速重规划…"
                        block_streak = 0
                        last_replan_t = now

                        def _write(q):
                            nonlocal q_hold
                            q_hold = np.asarray(q, dtype=np.float32).reshape(-1)
                            _apply_state()

                        q_hold, v_hold = controlled_stop(
                            q_hold,
                            v_hold,
                            write_fn=_write,
                            steps=int(args.stop_steps),
                            dt=exec_dt,
                            decay=float(args.stop_decay),
                        )
                        replan_count += 1
                        if replan_count > int(args.max_replans):
                            active = False
                            pick_seq["phase"] = None
                            status.content = (
                                f"**状态**：重规划超过 {args.max_replans} 次，已停止"
                            )
                            print("重规划次数用尽。")
                            if bool(show_gizmo.value):
                                goal_ctrl.visible = True
                            continue
                        print(f"—— 重规划 #{replan_count} ——")
                        scene, n_cub, _ = _scene_list(R_wb, p_wb)
                        last_scene_pack = (scene, n_cub)
                        ok, st_re = hybrid.replan(q_hold, scene)
                        print(
                            f"重规划: {st_re.detail}  plan={st_re.plan_ms:.0f}ms"
                        )
                        p_after, _ = mujoco_tcp_world(model, data)
                        scene_tcp_anchor = np.asarray(p_after, dtype=np.float64).copy()
                        check_tcp_anchor = scene_tcp_anchor.copy()
                        if not ok:
                            plan_path_viz.clear()
                            active = False
                            pick_seq["phase"] = None
                            status.content = (
                                f"**状态**：重规划失败 — {st_re.detail}"
                            )
                            if bool(show_gizmo.value):
                                goal_ctrl.visible = True
                            continue
                        _update_plan_path(hybrid)

                q_cmd, st = hybrid.mpc_step(q_hold)
                if not st.skipped:
                    q_cmd = clamp_arm_q(model, q_cmd)
                    v_hold = (q_cmd.astype(np.float32) - q_hold) / max(exec_dt, 1e-6)
                    q_hold = q_cmd.astype(np.float32).copy()
                else:
                    v_hold = np.zeros_like(q_hold)
                _apply_state()
                # 每拍刷新：剩余轨迹 + 起点钉在当前 TCP
                if hybrid.global_traj is not None:
                    _update_plan_path(hybrid)
                step_i += 1

                p_now, _ = mujoco_tcp_world(model, data)
                err = float(np.linalg.norm(p_now - locked_goal["position"]))
                if step_i % 10 == 0:
                    d_scene = (
                        float(np.linalg.norm(p_now - scene_tcp_anchor))
                        if scene_tcp_anchor is not None
                        else 0.0
                    )
                    print(
                        f"  step={step_i} mpc={st.mpc_ms:.0f}ms "
                        f"scene={scene_ms:.0f}ms "
                        f"err={err*1000:.0f}mm d_scene={d_scene*100:.1f}cm "
                        f"{st.detail}"
                    )
                    status.content = (
                        f"**状态**：Hybrid  mpc={st.mpc_ms:.0f}ms  "
                        f"err={err*1000:.0f}mm  replan={replan_count}  "
                        f"cuboids={n_cub}  dq={st.planned_dq:.3f}"
                    )
                if err < float(args.reach_tol):
                    print(
                        f"\n到达目标  err={err*1000:.1f}mm  replans={replan_count}"
                    )
                    active = False
                    phase = pick_seq["phase"]
                    if phase == "to_goal":
                        pick_seq["phase"] = "dwell"
                        pick_seq["t_phase"] = now
                        status.content = (
                            f"**状态**：已到目标，等待 {PICK_DWELL_S:.0f}s 后抓取…"
                        )
                        print(f"往返抓取：到达目标，等待 {PICK_DWELL_S:.0f}s")
                    elif phase == "to_home":
                        pick_seq["phase"] = None
                        status.content = (
                            f"**状态**：往返抓取完成  err={err*1000:.1f}mm  "
                            f"replan={replan_count}"
                        )
                        print("往返抓取：已回起点，完成。")
                        if bool(show_gizmo.value):
                            goal_ctrl.visible = True
                    else:
                        status.content = (
                            f"**状态**：到达  err={err*1000:.1f}mm  "
                            f"replan={replan_count}"
                        )
                        if bool(show_gizmo.value):
                            goal_ctrl.visible = True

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
                if mj_viz is not None and bool(show_mj_obstacles.value):
                    mj_viz.sync(data)
                if bool(show_tof_cuboids.value):
                    tof_viz.sync(cached_obs_w)
                if bool(show_tof_points.value) and len(cached_pts_w) > 0:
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
                if not active and bool(show_gizmo.value) and not goal_ctrl.visible:
                    goal_ctrl.visible = True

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
