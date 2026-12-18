"""场景1 Session：全局规划 + 受阻多次重试（挂到 live_shell）。"""

from __future__ import annotations

import time

import numpy as np

from demos.session_api import DemoSession, ShellContext, sync_cycle
from table_obs_gizmo import (
    TABLE_OBS_BLUE_HOME,
    TABLE_OBS_PARK_POSE,
    TABLE_SCENE_PRESETS,
)


def _pose_base_from_world(p_w, q_w, R_wb, p_wb, q_wb):
    def quat_mul(a, b):
        w1, x1, y1, z1 = a
        w2, x2, y2, z2 = b
        return np.array(
            [
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ],
            dtype=np.float64,
        )

    q_conj = np.array([q_wb[0], -q_wb[1], -q_wb[2], -q_wb[3]], dtype=np.float64)
    return (R_wb.T @ (p_w - p_wb)).astype(np.float64), quat_mul(q_conj, q_w)


class MotionReplanSession(DemoSession):
    id = "motion_replan"
    title = "场景1 · 全局规划重试"

    def __init__(self) -> None:
        self._folder = None
        self._handles: list = []
        self._want = {"start": False, "stop": False, "scene": None}
        self._visible = False
        self._active = False
        self._ctrl = None
        self._status = None
        self._goal_ctrl = None
        self._goal_readout = None
        self._show_gizmo = None
        self._gizmo_pose = None
        self._locked_goal = None
        self._device = None
        self._next_exec = 0.0
        self._plan_path_viz = None
        self._show_plan_path = None
        self._table_obs_gizmo = None
        self._data = None
        self._blue_parked = False
        self._v_hold = np.zeros(7, dtype=np.float32)

    def mount(self, ctx: ShellContext) -> None:
        self._table_obs_gizmo = ctx.table_obs_gizmo
        self._data = ctx.data
        import torch
        from curobo.scene import Cuboid
        from traj_path_viz import TrajectoryPathViz, remaining_tcp_path_world

        server = ctx.server
        self._device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        p_tcp, q_tcp = ctx.get_tcp_world()
        p_goal = np.asarray(p_tcp, dtype=np.float64) + np.array([0.05, -0.05, 0.0])
        self._gizmo_pose = {"position": p_goal.copy(), "wxyz": np.asarray(q_tcp).copy()}
        self._locked_goal = {
            "position": p_goal.copy(),
            "wxyz": np.asarray(q_tcp).copy(),
        }

        self._goal_ctrl = server.scene.add_transform_controls(
            "/motion_replan/goal/tcp",
            scale=0.25,
            depth_test=True,
            position=tuple(p_goal.tolist()),
            wxyz=tuple(np.asarray(q_tcp).tolist()),
        )
        self._goal_ctrl.visible = False

        self._folder = server.gui.add_folder(self.title)
        with self._folder:
            self._status = server.gui.add_markdown(
                "**拖目标 gizmo → 开始**。全轨迹执行，受阻后减速并重规划。"
            )
            self._show_gizmo = server.gui.add_checkbox(
                "显示目标 gizmo", initial_value=True
            )
            self._show_plan_path = server.gui.add_checkbox(
                "显示规划轨迹", initial_value=True
            )
            with server.gui.add_folder("障碍场景预设"):
                for name in TABLE_SCENE_PRESETS:
                    b = server.gui.add_button(name)

                    def _loader(n=name):
                        def _fn(_e):
                            self._want["scene"] = n

                        return _fn

                    b.on_click(_loader())
                    self._handles.append(b)
            start_btn = server.gui.add_button("确认：开始（全局规划重试）")
            stop_btn = server.gui.add_button("停止")
            self._goal_readout = server.gui.add_markdown(
                f"目标: ({p_goal[0]:.3f}, {p_goal[1]:.3f}, {p_goal[2]:.3f})"
            )
            self._handles.extend(
                [
                    self._status,
                    self._show_gizmo,
                    self._show_plan_path,
                    start_btn,
                    stop_btn,
                    self._goal_readout,
                ]
            )

        self._plan_path_viz = TrajectoryPathViz(
            server, name="/motion_replan/tcp_path"
        )
        self._plan_path_viz.set_visible(True)
        self._remaining_tcp = remaining_tcp_path_world
        self._floor = Cuboid(
            name="floor",
            dims=[1.2, 1.2, 0.04],
            pose=[0.35, 0.0, -0.25, 1.0, 0.0, 0.0, 0.0],
        )
        self._ARM_JOINTS = [f"right_joint{i}" for i in range(1, 8)]
        self._TCP_BODY = "right_tcp"

        @self._show_gizmo.on_update
        def _g(_e):
            if self._visible:
                self._goal_ctrl.visible = bool(self._show_gizmo.value) and not self._active

        @self._show_plan_path.on_update
        def _p(_e):
            if self._plan_path_viz is not None:
                self._plan_path_viz.set_visible(
                    bool(self._visible and self._show_plan_path.value)
                )

        @start_btn.on_click
        def _s(_e):
            self._want["start"] = True

        @stop_btn.on_click
        def _t(_e):
            self._want["stop"] = True

        self.set_active(False)

    def _park_blue_obs(self) -> None:
        gizmo = self._table_obs_gizmo
        if gizmo is None or self._data is None:
            return
        n = gizmo.set_poses({"table_obs_blue": TABLE_OBS_PARK_POSE}, self._data)
        if hasattr(gizmo, "set_item_visible"):
            gizmo.set_item_visible("table_obs_blue", False)
        self._blue_parked = True
        print(f"[motion_replan] 已停泊 table_obs_blue → (10,10,*)  wrote={n}")

    def _restore_blue_obs(self) -> None:
        gizmo = self._table_obs_gizmo
        if gizmo is None or self._data is None or not self._blue_parked:
            return
        n = gizmo.set_poses({"table_obs_blue": TABLE_OBS_BLUE_HOME}, self._data)
        if hasattr(gizmo, "set_item_visible"):
            gizmo.set_item_visible("table_obs_blue", True)
        self._blue_parked = False
        print(f"[motion_replan] 已还原 table_obs_blue → 粉墙位  wrote={n}")

    def set_active(self, active: bool) -> None:
        self._visible = bool(active)
        if self._folder is not None and hasattr(self._folder, "visible"):
            self._folder.visible = bool(active)
        for h in self._handles:
            if hasattr(h, "visible"):
                try:
                    h.visible = bool(active)
                except Exception:  # noqa: BLE001
                    pass
            if hasattr(h, "disabled"):
                try:
                    h.disabled = not bool(active)
                except Exception:  # noqa: BLE001
                    pass
        if self._goal_ctrl is not None:
            show = bool(active) and bool(self._show_gizmo and self._show_gizmo.value)
            self._goal_ctrl.visible = show and not self._active
        if self._plan_path_viz is not None:
            self._plan_path_viz.set_visible(
                bool(active)
                and bool(self._show_plan_path and self._show_plan_path.value)
            )
        if active:
            self._park_blue_obs()
        else:
            self._stop_motion()
            self._restore_blue_obs()

    def _stop_motion(self) -> None:
        self._active = False
        self._v_hold[:] = 0.0
        if self._ctrl is not None:
            self._ctrl.traj = None
        if self._plan_path_viz is not None:
            self._plan_path_viz.clear()
        if self._goal_ctrl is not None and self._visible and self._show_gizmo:
            self._goal_ctrl.visible = bool(self._show_gizmo.value)

    def _ensure_ctrl(self, ctx: ShellContext):
        if self._ctrl is not None:
            return self._ctrl
        from demos.motion_replan.controller import MotionReplanController

        args = ctx.args
        plan_max = int(getattr(args, "max_cuboids", 96)) + int(
            ctx.extras.get("body_scene_n", 0)
        )
        self._ctrl = MotionReplanController(
            device=str(self._device),
            robot_yml=str(ctx.extras["arm_yml"]),
            floor=self._floor,
            max_cuboids=plan_max,
            plan_activation=float(getattr(args, "plan_collision_activation", 0.03)),
            check_activation=float(getattr(args, "check_collision_activation", 0.01)),
            check_stride=int(getattr(args, "check_stride", 4)),
            check_max_pts=int(getattr(args, "check_max_pts", 48)),
            plan_attempts=int(getattr(args, "plan_attempts", 4)),
            enable_trajopt=not bool(getattr(args, "no_trajopt", False)),
            use_cuda_graph=not bool(getattr(args, "no_cuda_graph", False)),
            max_replans=int(getattr(args, "max_replans", 8)),
            check_every=int(getattr(args, "check_every", 3)),
            stop_steps=int(getattr(args, "stop_steps", 16)),
            stop_decay=float(getattr(args, "stop_decay", 0.72)),
            replan_path_tol=float(getattr(args, "replan_path_tol", 0.12)),
            replan_reverse_slack=float(getattr(args, "replan_reverse_slack", 0.06)),
        )
        self._ctrl.ensure_loaded(ctx.q_hold)
        if self._status:
            self._status.content = "**状态**：MotionPlanner 已加载。"
        return self._ctrl

    def _update_path(self, ctx: ShellContext) -> None:
        if self._plan_path_viz is None or not self._show_plan_path.value:
            return
        c = self._ctrl
        if c is None or c.traj is None:
            self._plan_path_viz.clear()
            return
        try:
            pts = self._remaining_tcp(
                ctx.model,
                ctx.data,
                c.traj.position,
                self._ARM_JOINTS,
                self._TCP_BODY,
                q_meas=ctx.q_hold,
                start_index=int(getattr(c.traj, "index", 0) or 0),
                prepend_tcp=True,
                max_pts=80,
            )
            if len(pts) < 2:
                self._plan_path_viz.clear()
            else:
                self._plan_path_viz.set_path(pts)
        except Exception as exc:  # noqa: BLE001
            print(f"[motion_replan] 轨迹可视化跳过: {exc}")

    def poll(self, ctx: ShellContext) -> None:
        if not self._visible:
            return

        if self._goal_ctrl is not None and self._goal_ctrl.visible:
            self._gizmo_pose["position"] = np.asarray(
                self._goal_ctrl.position, dtype=np.float64
            )
            self._gizmo_pose["wxyz"] = np.asarray(
                self._goal_ctrl.wxyz, dtype=np.float64
            )
            p = self._gizmo_pose["position"]
            if self._goal_readout is not None:
                self._goal_readout.content = (
                    f"目标: ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})"
                )

        if self._want["stop"]:
            self._want["stop"] = False
            self._stop_motion()
            if self._status:
                self._status.content = "**状态**：已停止。"
            print("[motion_replan] 已停止")

        if self._want["scene"]:
            name = str(self._want["scene"])
            self._want["scene"] = None
            self._stop_motion()
            cfg = TABLE_SCENE_PRESETS.get(name) or {}
            gizmo = ctx.table_obs_gizmo
            if gizmo is not None and cfg.get("obstacles"):
                gizmo.set_poses(cfg["obstacles"], ctx.data)
                gizmo.print_poses(ctx.data, prefix=f"[motion_replan]{name}")
            if ctx.physics is not None and ctx.physics.has_cup and cfg.get("cup_world"):
                ctx.physics.place_cup(
                    ctx.data, cfg["cup_world"], cfg.get("cup_quat_wxyz")
                )
            if cfg.get("arm_q") is not None:
                ctx.q_hold[:] = ctx.clamp_arm_q(
                    ctx.model, np.asarray(cfg["arm_q"], dtype=np.float32)
                )
                ctx.hand.open()
                if ctx.physics is not None and ctx.physics.latched:
                    ctx.physics.latched = False
                ctx.apply_state(n_steps=20)
            goal_w = cfg.get("goal_world") or cfg.get("tcp_world")
            if goal_w is not None and self._goal_ctrl is not None:
                gq = cfg.get("goal_quat_wxyz") or cfg.get("tcp_quat_wxyz")
                p = np.asarray(goal_w, dtype=np.float64)
                q = (
                    np.asarray(gq, dtype=np.float64)
                    if gq is not None
                    else np.asarray(ctx.get_tcp_world()[1])
                )
                self._gizmo_pose["position"] = p.copy()
                self._gizmo_pose["wxyz"] = q.copy()
                self._goal_ctrl.position = tuple(p.tolist())
                self._goal_ctrl.wxyz = tuple(q.tolist())
                self._goal_ctrl.visible = bool(self._show_gizmo.value)
            if self._status:
                self._status.content = f"**状态**：已加载「{name}」"
            print(f"[motion_replan] 加载预设 {name}")

        if self._want["start"]:
            self._want["start"] = False
            try:
                c = self._ensure_ctrl(ctx)
                scene = ctx.extras.get("scene_cuboids") or []
                pos_b, quat_b = _pose_base_from_world(
                    self._gizmo_pose["position"],
                    self._gizmo_pose["wxyz"],
                    ctx.R_wb,
                    ctx.p_wb,
                    ctx.q_wb,
                )
                self._locked_goal["position"] = self._gizmo_pose["position"].copy()
                self._locked_goal["wxyz"] = self._gizmo_pose["wxyz"].copy()
                print("\n—— 全局规划重试 ——")
                ok, st = c.start(ctx.q_hold, pos_b, quat_b, scene)
                print(f"启动: {st.detail}")
                if ok:
                    self._active = True
                    self._next_exec = time.time()
                    self._v_hold[:] = 0.0
                    self._goal_ctrl.visible = False
                    self._update_path(ctx)
                    if self._status:
                        self._status.content = f"**状态**：执行中  {st.detail}"
                else:
                    self._active = False
                    if self._status:
                        self._status.content = f"**状态**：启动失败 — {st.detail}"
            except Exception as exc:  # noqa: BLE001
                self._active = False
                print(f"[motion_replan] 启动异常: {exc}")
                if self._status:
                    self._status.content = f"**状态**：异常 {exc}"

        if not self._active or self._ctrl is None:
            return
        now = ctx.now
        if not sync_cycle(ctx) and now < self._next_exec:
            return
        if not sync_cycle(ctx):
            self._next_exec = now + ctx.exec_dt

        scene = ctx.extras.get("scene_cuboids") or []
        if sync_cycle(ctx) or ctx.extras.get("scene_updated", False):
            self._ctrl.update_scene(scene)
            ctx.extras["scene_updated"] = False

        if sync_cycle(ctx) or self._ctrl.should_check():
            blocked, cost = self._ctrl.remaining_blocked()
            if blocked:
                print(
                    f"⚠ [motion_replan] 剩余轨迹碰撞 cost={cost:.4f} → 减速重规划"
                )
                if self._status:
                    self._status.content = "**状态**：路径受阻，受控减速…"

                def _write(q):
                    ctx.q_hold[:] = ctx.clamp_arm_q(ctx.model, q)
                    ctx.apply_state()

                ok, st = self._ctrl.replan_after_block(
                    ctx.q_hold,
                    self._v_hold,
                    scene,
                    write_fn=_write,
                    exec_dt=ctx.exec_dt,
                )
                self._v_hold[:] = 0.0
                if not ok:
                    print(f"[motion_replan] {st.detail}")
                    if self._ctrl.traj is None or st.done:
                        self._stop_motion()
                        if self._status:
                            self._status.content = f"**状态**：{st.detail}"
                        return
                    if self._status:
                        self._status.content = f"**状态**：{st.detail}，继续原轨迹"
                    return
                print(f"[motion_replan] {st.detail}")
                self._update_path(ctx)
                if self._status:
                    self._status.content = f"**状态**：{st.detail}"
                return

        q_cmd, st = self._ctrl.step_waypoint()
        if q_cmd is None:
            p_now, _ = ctx.get_tcp_world()
            err = float(np.linalg.norm(p_now - self._locked_goal["position"]))
            print(f"\n[motion_replan] {st.detail}  err={err*1000:.1f}mm")
            self._stop_motion()
            if self._status:
                self._status.content = (
                    f"**状态**：{st.detail}  err={err*1000:.0f}mm"
                )
            return

        q_cmd = ctx.clamp_arm_q(ctx.model, q_cmd)
        self._v_hold = (q_cmd.astype(np.float32) - ctx.q_hold) / max(ctx.exec_dt, 1e-6)
        ctx.q_hold[:] = q_cmd
        ctx.apply_state()
        self._update_path(ctx)

        p_now, _ = ctx.get_tcp_world()
        err = float(np.linalg.norm(p_now - self._locked_goal["position"]))
        if self._ctrl._step_i % 10 == 0:
            print(
                f"  [motion_replan] {st.detail} err={err*1000:.0f}mm "
                f"replan={st.replan_count}"
            )
            if self._status:
                self._status.content = (
                    f"**状态**：{st.detail}  err={err*1000:.0f}mm  "
                    f"replan={st.replan_count}"
                )
        reach = float(getattr(ctx.args, "reach_tol", 0.01))
        if err < reach:
            print(f"\n[motion_replan] 到达目标 err={err*1000:.1f}mm")
            self._stop_motion()
            if self._status:
                self._status.content = f"**状态**：到达 err={err*1000:.1f}mm"
