#!/usr/bin/env python3
"""Demo「nullspace_MPC / 场景3」框架：驻点避障 UI + 占位控制器（算法待接入）。

用法::

    python cuRobo/apps/live_shell/main.py --demo nullspace_mpc --scene table
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DEMOS_DIR = HERE.parent
CUROBO_DIR = DEMOS_DIR.parent
APPS_DIR = CUROBO_DIR / "apps"
REPO_ROOT = CUROBO_DIR.parent
LIB_DIR = CUROBO_DIR / "lib"
for _p in (
    HERE,
    DEMOS_DIR,
    LIB_DIR,
    APPS_DIR,
    CUROBO_DIR,
    REPO_ROOT / "sensors" / "test",
    REPO_ROOT / "sensors",
):
    sys.path.insert(0, str(_p))

from live_mujoco_viser import MujocoRobotProxy, mat_to_wxyz  # noqa: E402
from live_tof import (  # noqa: E402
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
from table_obs_gizmo import TABLE_OBS_BODIES, TableObstacleGizmos  # noqa: E402

from demos.nullspace_MPC.controller import NullspaceHoldController  # noqa: E402
from demos.nullspace_MPC.presets import NULLSPACE_SCENE_PRESETS  # noqa: E402

DEFAULT_XML = REPO_ROOT / "models" / "scene.xml"
ARM_YML = RIGHT_ARM_YML
ARM_JOINTS = [f"right_joint{i}" for i in range(1, 8)]
ARM_HOME = np.array([0.0, -0.5, 0.0, -1.2, 0.0, 0.0, 0.0], dtype=np.float32)
TCP_BODY = "right_tcp"
BASE_BODY = "right_base_link"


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


class MujocoSceneObstacleViz:
    def __init__(self, server, model):
        import mujoco

        self.handles = []
        self.visible = True
        body_ids = set()
        for bname in ("grasp_table", "cup", *TABLE_OBS_BODIES):
            bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid >= 0:
                body_ids.add(int(bid))
        for i in range(model.ngeom):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) or ""
            on_body = int(model.geom_bodyid[i]) in body_ids
            by_name = name.startswith(("table_", "cup_"))
            if not (on_body or by_name):
                continue
            if name.startswith("table_obs_") and name.endswith("_geom"):
                continue
            gtype = int(model.geom_type[i])
            size = model.geom_size[i]
            rgba = model.geom_rgba[i]
            color = (int(rgba[0] * 255), int(rgba[1] * 255), int(rgba[2] * 255))
            path = f"/mujoco/ns_scene/{name or i}"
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


def parse_args():
    p = argparse.ArgumentParser(
        description="场景3框架：驻点/零空间避障（算法占位）"
    )
    p.add_argument("--xml", type=Path, default=DEFAULT_XML)
    p.add_argument(
        "--scene",
        choices=("none", "obstacles", "table"),
        default="table",
        help="附加场景（场景3默认 table）",
    )
    p.add_argument("--obstacles", action="store_true")
    p.add_argument("--physics", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--phys-substeps", type=int, default=10)
    p.add_argument("--host", type=str, default="0.0.0.0")
    p.add_argument("--port", type=int, default=8082)
    p.add_argument("--sensor-hz", type=float, default=15.0)
    p.add_argument("--opt-dt", type=float, default=0.03)
    p.add_argument("--no-mujoco-viewer", action="store_true")
    p.add_argument("--cutoff", type=float, default=2.0)
    p.add_argument(
        "--refresh-tcp-goal",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="每拍把 hold 目标刷新为当前 TCP（默认开）",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        import mujoco
        import viser
    except ImportError as exc:
        print(f"缺少依赖: {exc}", file=sys.stderr)
        return 1

    scene_mode = resolve_scene_mode(scene=args.scene, obstacles=args.obstacles)
    use_physics = (
        bool(args.physics) if args.physics is not None else (scene_mode == "table")
    )
    model = load_model(args.xml.expanduser().resolve(), scene=scene_mode)
    data = mujoco.MjData(model)
    prefixes = discover_tof_prefixes(model)

    q_hold = clamp_arm_q(model, ARM_HOME)
    hand = RightHandGrip(model)
    write_arm_q(model, data, q_hold)
    apply_left_arm_hang(model, data)
    hand.apply(data)
    mujoco.mj_forward(model, data)

    physics: MujocoPhysicsDriver | None = None
    if use_physics:
        physics = MujocoPhysicsDriver(model, hand, ARM_JOINTS)
        physics.capture_hold_pose(data)
        physics.step(data, q_hold, n_steps=400, latch=False)
        if physics.has_cup:
            physics.capture_cup_pose(data)

    tof_readers, tof_sims = (None, None)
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

    # —— 与场景1不同的 UI：无全局开始 / 往返抓取 / 目标 gizmo / 抓取 ——
    status = server.gui.add_markdown(
        "**场景3 · 零空间驻点避障（框架）**\n"
        "算法未接入：开始后关节保持，仅跑通启停与场景加载。"
    )
    show_mj = server.gui.add_checkbox("显示 MuJoCo 场景物体", initial_value=True)
    show_table_obs = server.gui.add_checkbox(
        "显示桌面障碍 gizmo", initial_value=(scene_mode == "table")
    )
    with server.gui.add_folder("场景3 预设"):
        preset_btns = {
            name: server.gui.add_button(name) for name in NULLSPACE_SCENE_PRESETS
        }
        if scene_mode != "table":
            for b in preset_btns.values():
                b.disabled = True
    start_btn = server.gui.add_button("开始：驻点避障（占位）")
    stop_btn = server.gui.add_button("停止")
    reset_arm_btn = server.gui.add_button("重置右臂")
    hold_readout = server.gui.add_markdown("hold TCP: —")

    want = {"start": False, "stop": False, "reset_arm": False, "scene": None}

    @start_btn.on_click
    def _on_start(_e):
        want["start"] = True

    @stop_btn.on_click
    def _on_stop(_e):
        want["stop"] = True

    @reset_arm_btn.on_click
    def _on_reset(_e):
        want["reset_arm"] = True

    def _make_loader(name: str):
        def _fn(_e):
            want["scene"] = name

        return _fn

    for _n, _b in preset_btns.items():
        _b.on_click(_make_loader(_n))

    table_obs_gizmo: TableObstacleGizmos | None = None
    if scene_mode == "table":
        table_obs_gizmo = TableObstacleGizmos(server, model, data)
        if table_obs_gizmo.enabled:
            table_obs_gizmo.set_visible(bool(show_table_obs.value))
            table_obs_gizmo.apply(data)
        else:
            table_obs_gizmo = None

    mj_viz = MujocoSceneObstacleViz(server, model)
    mj_viz.set_visible(bool(show_mj.value))

    @show_mj.on_update
    def _on_mj(_e):
        mj_viz.set_visible(bool(show_mj.value))

    @show_table_obs.on_update
    def _on_tog(_e):
        if table_obs_gizmo is not None:
            table_obs_gizmo.set_visible(bool(show_table_obs.value))

    ctrl = NullspaceHoldController(
        robot_yml=str(ARM_YML),
        refresh_tcp_goal_each_step=bool(args.refresh_tcp_goal),
        algorithm=None,  # ← 日后接入零空间 / MPC-钉TCP 算法
    )
    active = False
    exec_dt = float(args.opt_dt)
    next_exec = 0.0
    next_viz = 0.0
    viz_period = 1.0 / 30.0
    phys_substeps = max(1, int(args.phys_substeps))
    next_phys = 0.0
    next_sensor = 0.0

    def _apply_state(n_steps: int = 1) -> None:
        if physics is not None:
            physics.step(data, q_hold, n_steps=max(1, int(n_steps)))
        else:
            write_arm_q(model, data, q_hold)
            hand.apply(data)
            mujoco.mj_forward(model, data)
        if table_obs_gizmo is not None:
            table_obs_gizmo.apply(data)

    print(
        f"Nullspace demo 框架  scene={scene_mode}  physics={'ON' if use_physics else 'OFF'}  "
        f"Viser=http://localhost:{int(args.port)}"
    )
    print("提示：点「场景3」加载预设，再点「开始：驻点避障（占位）」。")

    try:
        while True:
            now = time.time()
            if table_obs_gizmo is not None:
                table_obs_gizmo.apply(data)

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

            if prefixes and tof_readers is not None and now >= next_sensor:
                next_sensor = now + sensor_period
                sample_rangefinders(model, data)
                frames = step_tof_frames(
                    tof_readers, tof_sims, data, sensor_period
                )
                pts_w, dists, _ = collect_processed_hits(
                    model, data, prefixes, frames, cutoff=float(args.cutoff)
                )
                # 框架暂不灌规划场景；仅留给算法接入时用
                _ = (pts_w, dists)

            if want["stop"]:
                want["stop"] = False
                if active:
                    ctrl.stop()
                    active = False
                    print("\n已停止。")
                    status.content = "**状态**：已停止。"

            if want["scene"]:
                scene_name = str(want["scene"])
                want["scene"] = None
                if active:
                    ctrl.stop()
                    active = False
                    print(f"\n已停止（加载「{scene_name}」）。")
                cfg = NULLSPACE_SCENE_PRESETS.get(scene_name) or {}
                if table_obs_gizmo is not None and cfg.get("obstacles"):
                    table_obs_gizmo.set_poses(cfg["obstacles"], data)
                    table_obs_gizmo.print_poses(data, prefix=f"桌面障碍[{scene_name}]")
                cup_w = cfg.get("cup_world")
                if physics is not None and physics.has_cup and cup_w is not None:
                    physics.place_cup(data, cup_w, cfg.get("cup_quat_wxyz"))
                    print(f"水杯 → {cup_w}")
                arm_q = cfg.get("arm_q")
                if arm_q is not None:
                    q_hold = clamp_arm_q(model, np.asarray(arm_q, dtype=np.float32))
                    hand.open()
                    if physics is not None and physics.has_cup and physics.latched:
                        physics.latched = False
                    _apply_state(n_steps=20)
                    print("手臂已放到预设起点。")
                status.content = f"**状态**：已加载「{scene_name}」（框架）"

            if want["reset_arm"]:
                want["reset_arm"] = False
                if active:
                    ctrl.stop()
                    active = False
                q_hold = clamp_arm_q(model, ARM_HOME)
                hand.open()
                _apply_state(n_steps=20)
                print("右臂已重置。")
                status.content = "**状态**：右臂已重置。"

            if want["start"]:
                want["start"] = False
                p_w, q_w = mujoco_tcp_world(model, data)
                pos_b, quat_b = pose_base_from_world(p_w, q_w, R_wb, p_wb, q_wb)
                ok, detail = ctrl.start(q_hold, pos_b, quat_b, scene_cuboids=None)
                active = bool(ok)
                next_exec = time.time()
                hold_readout.content = (
                    f"hold TCP base=({pos_b[0]:.3f},{pos_b[1]:.3f},{pos_b[2]:.3f})"
                )
                status.content = f"**状态**：驻点运行中 — {detail}"
                print(f"开始驻点: {detail}")
                if ctrl.algorithm is None:
                    print("（算法未接入：当前仅保持关节角 / 可选刷新 TCP hold 状态）")

            if active and now >= next_exec:
                next_exec = now + exec_dt
                p_w, q_w = mujoco_tcp_world(model, data)
                pos_b, quat_b = pose_base_from_world(p_w, q_w, R_wb, p_wb, q_wb)
                q_cmd, detail = ctrl.step(q_hold, pos_b, quat_b)
                q_hold = clamp_arm_q(model, q_cmd)
                _apply_state()
                if ctrl._step_i % 20 == 0:
                    status.content = f"**状态**：{detail}"
                    hold_readout.content = (
                        f"hold TCP base=({pos_b[0]:.3f},{pos_b[1]:.3f},{pos_b[2]:.3f})"
                    )

            if mj_view is not None and not mj_view.is_running():
                print("\nMuJoCo viewer 已关闭，退出。")
                break

            if now >= next_viz:
                next_viz = now + viz_period
                if mj_view is not None:
                    mj_view.sync()
                robot_proxy.sync(data)
                p_tcp_w, q_tcp_w = mujoco_tcp_world(model, data)
                tcp_frame.position = tuple(p_tcp_w.tolist())
                tcp_frame.wxyz = tuple(q_tcp_w.tolist())
                if bool(show_mj.value):
                    mj_viz.sync(data)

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
