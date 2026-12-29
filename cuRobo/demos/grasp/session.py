"""场景1 Session：全局优先 + MPC（挂到 live_shell）。"""

from __future__ import annotations

import numpy as np

from demos.session_api import DemoSession, ShellContext, sync_cycle
from table_obs_gizmo import (
    TABLE_OBS_BLUE_HOME,
    TABLE_OBS_PARK_POSE,
    TABLE_SCENE_PRESETS,
)

PICK_DWELL_S = 1.0
PICK_GRIP_SETTLE_S = 0.6
PICK_GRIP_AMOUNT = 0.15  # 往返抓取闭合量；≥ latch_grip 即判成功
GOAL_MPC_SWITCH_M = 0.03  # 「开始」：TCP 距目标小于此值时切 MPC 并一直保持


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


class GraspSession(DemoSession):
    id = "grasp"
    title = "场景1 · 全局优先抓取"

    def __init__(self) -> None:
        self._folder = None
        self._handles: list = []
        self._want = {
            "start": False,
            "pick_seq": False,
            "stop": False,
            "scene": None,
            "reset_cup": False,
        }
        # phase: None | to_goal | dwell | gripping | to_home
        self._pick = {
            "phase": None,
            "home_pos": None,
            "home_quat": None,
            "t_phase": 0.0,
        }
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
        self._replan_count = 0
        self._step_i = 0
        self._plan_path_viz = None
        self._show_plan_path = None
        self._table_obs_gizmo = None
        self._data = None
        self._blue_parked = False
        # 「开始」专用：进入目标 3 cm 后切到保持 MPC，直到点停止
        self._hold_at_goal = False
        self._mpc_hold = False
        self._grip_slider = None
        self._grip_status = None
        self._reset_cup_btn = None
        self._physics_on = False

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
            "/goal/tcp",
            scale=0.25,
            depth_test=True,
            position=tuple(p_goal.tolist()),
            wxyz=tuple(np.asarray(q_tcp).tolist()),
        )
        self._goal_ctrl.visible = False

        self._folder = server.gui.add_folder(self.title)
        with self._folder:
            self._status = server.gui.add_markdown(
                "**拖目标 gizmo → 开始**。失败回退 MPC。"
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
            start_btn = server.gui.add_button("确认：开始（全局优先）")
            pick_seq_btn = server.gui.add_button("往返抓取（起点→目标→抓→回起点）")
            stop_btn = server.gui.add_button("停止算法")
            physics_on = ctx.physics is not None
            self._physics_on = physics_on
            with server.gui.add_folder("右手抓取"):
                self._grip_slider = server.gui.add_slider(
                    "开合 (0开→1闭)", min=0.0, max=1.0, step=0.05, initial_value=0.0
                )
                open_btn = server.gui.add_button("松开")
                close_btn = server.gui.add_button("抓紧")
                reset_cup_btn = server.gui.add_button("重置杯子位置")
                self._reset_cup_btn = reset_cup_btn
                self._grip_status = server.gui.add_markdown(
                    "**物理**：ON（手-杯无接触；靠近后抓紧>0.15 闩锁带走）"
                    if physics_on
                    else "**物理**：OFF（仅运动学，抓不起杯子）"
                )
                if not physics_on:
                    reset_cup_btn.disabled = True
            self._goal_readout = server.gui.add_markdown(
                f"目标: ({p_goal[0]:.3f}, {p_goal[1]:.3f}, {p_goal[2]:.3f})"
            )
            self._handles.extend(
                [
                    self._status,
                    self._show_gizmo,
                    self._show_plan_path,
                    start_btn,
                    pick_seq_btn,
                    stop_btn,
                    self._grip_slider,
                    open_btn,
                    close_btn,
                    reset_cup_btn,
                    self._grip_status,
                    self._goal_readout,
                ]
            )

        self._plan_path_viz = TrajectoryPathViz(server)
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

        @pick_seq_btn.on_click
        def _pseq(_e):
            self._want["pick_seq"] = True

        @stop_btn.on_click
        def _t(_e):
            self._want["stop"] = True

        @open_btn.on_click
        def _open(_e):
            ctx.hand.open()
            if self._grip_slider is not None:
                self._grip_slider.value = 0.0

        @close_btn.on_click
        def _close(_e):
            ctx.hand.close(1.0)
            if self._grip_slider is not None:
                self._grip_slider.value = 1.0

        @reset_cup_btn.on_click
        def _rc(_e):
            self._want["reset_cup"] = True

        @self._grip_slider.on_update
        def _grip(_e):
            ctx.hand.set_amount(float(self._grip_slider.value))

        self.set_active(False)

    def _park_blue_obs(self) -> None:
        """场景1：把小蓝方块停到远处（粉墙留给抓取）。"""
        gizmo = self._table_obs_gizmo
        if gizmo is None or self._data is None:
            return
        n = gizmo.set_poses({"table_obs_blue": TABLE_OBS_PARK_POSE}, self._data)
        if hasattr(gizmo, "set_item_visible"):
            gizmo.set_item_visible("table_obs_blue", False)
        self._blue_parked = True
        print(f"[grasp] 已停泊 table_obs_blue → (10,10,*)  wrote={n}")

    def _restore_blue_obs(self) -> None:
        gizmo = self._table_obs_gizmo
        if gizmo is None or self._data is None or not self._blue_parked:
            return
        n = gizmo.set_poses({"table_obs_blue": TABLE_OBS_BLUE_HOME}, self._data)
        if hasattr(gizmo, "set_item_visible"):
            gizmo.set_item_visible("table_obs_blue", True)
        self._blue_parked = False
        print(f"[grasp] 已还原 table_obs_blue → 粉墙位  wrote={n}")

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
            # self._active = 运动是否在跑（非 session 选中）
            self._goal_ctrl.visible = show and not self._active
        if self._plan_path_viz is not None:
            self._plan_path_viz.set_visible(
                bool(active)
                and bool(self._show_plan_path and self._show_plan_path.value)
            )
        if self._reset_cup_btn is not None:
            self._reset_cup_btn.disabled = (not bool(active)) or (not self._physics_on)
        if active:
            self._park_blue_obs()
        else:
            self._cancel_pick()
            self._stop_motion()
            self._restore_blue_obs()

    def _cancel_pick(self) -> None:
        self._pick["phase"] = None

    def _stop_motion(self) -> None:
        self._active = False
        self._mpc_hold = False
        if self._plan_path_viz is not None:
            self._plan_path_viz.clear()
        if self._goal_ctrl is not None and self._visible and self._show_gizmo:
            self._goal_ctrl.visible = bool(self._show_gizmo.value)

    def _update_goal_hold(self, ctx: ShellContext, err: float) -> None:
        """「开始」模式：进入目标 3 cm 后切 MPC，之后一直求解，直到点「停止算法」。"""
        c = self._ctrl
        if self._mpc_hold or c is None:
            return
        if err >= GOAL_MPC_SWITCH_M:
            return
        scene = ctx.extras.get("scene_cuboids") or []
        try:
            pos_b, quat_b = _pose_base_from_world(
                self._locked_goal["position"],
                self._locked_goal["wxyz"],
                ctx.R_wb,
                ctx.p_wb,
                ctx.q_wb,
            )
            c.hold_mpc(ctx.q_hold, pos_b, quat_b, scene)
        except Exception as exc:  # noqa: BLE001
            print(f"[grasp] 切保持 MPC 失败: {exc}")
            return
        self._mpc_hold = True
        print(
            f"\n[grasp] 距目标 {err*1000:.1f}mm < {GOAL_MPC_SWITCH_M*100:.0f}cm，"
            "切 MPC 并保持，点「停止算法」结束"
        )

    def _begin_move_to(
        self, ctx: ShellContext, pos_w, quat_w, *, label: str, hold_at_goal: bool = False
    ) -> bool:
        c = self._ensure_ctrl(ctx)
        self._hold_at_goal = bool(hold_at_goal)
        self._mpc_hold = False
        scene = ctx.extras.get("scene_cuboids") or []
        pos_b, quat_b = _pose_base_from_world(
            pos_w, quat_w, ctx.R_wb, ctx.p_wb, ctx.q_wb
        )
        self._locked_goal["position"] = np.asarray(pos_w, dtype=np.float64).copy()
        self._locked_goal["wxyz"] = np.asarray(quat_w, dtype=np.float64).copy()
        self._replan_count = 0
        self._step_i = 0
        print(f"\n—— {label} ——")
        ok, st = c.start(ctx.q_hold, pos_b, quat_b, scene)
        print(f"启动: mode={st.mode} {st.detail}")
        if ok:
            self._active = True
            self._next_exec = ctx.now
            if self._goal_ctrl is not None:
                self._goal_ctrl.visible = False
            self._update_path(ctx)
            if self._status:
                self._status.content = f"**状态**：{label}  mode={st.mode}"
            return True
        self._active = False
        if self._status:
            self._status.content = f"**状态**：启动失败 — {st.detail}"
        return False

    def _ensure_ctrl(self, ctx: ShellContext):
        if self._ctrl is not None:
            return self._ctrl
        from demos.grasp.controller import GlobalFirstController

        args = ctx.args
        plan_max = int(getattr(args, "max_cuboids", 96)) + int(
            ctx.extras.get("body_scene_n", 0)
        )
        self._ctrl = GlobalFirstController(
            device=str(self._device),
            robot_yml=str(ctx.extras["arm_yml"]),
            floor=self._floor,
            max_cuboids=plan_max,
            opt_dt=float(getattr(args, "opt_dt", 0.03)),
            plan_activation=float(
                getattr(args, "plan_collision_activation", 0.03)
            ),
            check_activation=float(
                getattr(args, "check_collision_activation", 0.01)
            ),
            check_stride=int(getattr(args, "check_stride", 4)),
            check_max_pts=int(getattr(args, "check_max_pts", 48)),
            pose_weight_factor=1.0,
            pose_position_scale=1.0,
            pose_orientation_scale=40.0,
            use_cuda_graph=not bool(getattr(args, "no_cuda_graph", False)),
            soft_dq=float(getattr(args, "soft_dq", 0.35)),
            soft_cooldown_s=float(getattr(args, "soft_cooldown_s", 0.6)),
            cmd_index=int(getattr(args, "cmd_index", -1)),
            direct_cmd=not bool(getattr(args, "servo_cmd", False)),
            plan_attempts=int(getattr(args, "plan_attempts", 4)),
            global_fail_before_mpc=int(
                getattr(args, "global_fail_before_mpc", 3)
            ),
            global_retry_every=int(getattr(args, "global_retry_every", 20)),
            replan_cost_threshold=float(
                getattr(args, "replan_cost_threshold", 0.03)
            ),
            replan_confirm_checks=int(
                getattr(args, "replan_confirm_checks", 2)
            ),
            replan_cooldown_s=float(getattr(args, "replan_cooldown_s", 0.8)),
            replan_path_tol=float(getattr(args, "replan_path_tol", 0.12)),
            replan_reverse_slack=float(getattr(args, "replan_reverse_slack", 0.06)),
        )
        self._ctrl.ensure_loaded(ctx.q_hold)
        if self._status:
            self._status.content = "**状态**：GlobalFirst 已加载。"
        return self._ctrl

    def _update_path(self, ctx: ShellContext) -> None:
        if self._plan_path_viz is None or not self._show_plan_path.value:
            return
        c = self._ctrl
        if c is None:
            self._plan_path_viz.clear()
            return
        q_traj = None
        start_index = 0
        max_pts = 80
        if getattr(c, "mode", "") == "mpc":
            q_traj = getattr(c, "mpc_horizon_q", None)
            max_pts = 80
        elif c.global_traj is not None:
            q_traj = c.global_traj.position
            start_index = int(getattr(c.global_traj, "index", 0) or 0)
        if q_traj is None or len(q_traj) == 0:
            self._plan_path_viz.clear()
            return
        try:
            pts = self._remaining_tcp(
                ctx.model,
                ctx.data,
                q_traj,
                self._ARM_JOINTS,
                self._TCP_BODY,
                q_meas=ctx.q_hold,
                start_index=start_index,
                prepend_tcp=True,
                max_pts=max_pts,
            )
            if len(pts) < 2:
                self._plan_path_viz.clear()
            else:
                self._plan_path_viz.set_path(pts)
        except Exception as exc:  # noqa: BLE001
            print(f"[grasp] 轨迹可视化跳过: {exc}")

    def poll(self, ctx: ShellContext) -> None:
        if not self._visible:
            return

        # 同步 gizmo → pose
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

        if ctx.physics is not None and self._grip_status is not None:
            self._grip_status.content = (
                f"**物理**：ON  "
                f"{'已抓住杯子' if ctx.physics.latched else '未抓住'}  "
                f"grip={ctx.hand.amount:.2f}"
            )

        if self._want["stop"]:
            self._want["stop"] = False
            self._cancel_pick()
            self._stop_motion()
            if self._status:
                self._status.content = "**状态**：算法已停止。"
            print("[grasp] 已停止")

        if self._want["reset_cup"]:
            self._want["reset_cup"] = False
            if ctx.physics is not None and ctx.physics.has_cup:
                ctx.hand.open()
                if self._grip_slider is not None:
                    self._grip_slider.value = 0.0
                ctx.physics.reset_cup(ctx.data)
                print("[grasp] 杯子已重置到桌面初始位置")

        if self._want["scene"]:
            name = str(self._want["scene"])
            self._want["scene"] = None
            self._cancel_pick()
            self._stop_motion()
            cfg = TABLE_SCENE_PRESETS.get(name) or {}
            gizmo = ctx.table_obs_gizmo
            if gizmo is not None and cfg.get("obstacles"):
                gizmo.set_poses(cfg["obstacles"], ctx.data)
                gizmo.print_poses(ctx.data, prefix=f"[grasp]{name}")
            if ctx.physics is not None and ctx.physics.has_cup and cfg.get("cup_world"):
                ctx.physics.place_cup(
                    ctx.data, cfg["cup_world"], cfg.get("cup_quat_wxyz")
                )
            if cfg.get("arm_q") is not None:
                ctx.q_hold[:] = ctx.clamp_arm_q(
                    ctx.model, np.asarray(cfg["arm_q"], dtype=np.float32)
                )
                ctx.hand.open()
                if self._grip_slider is not None:
                    self._grip_slider.value = 0.0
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
            print(f"[grasp] 加载预设 {name}")

        if self._want["start"]:
            self._want["start"] = False
            self._cancel_pick()
            try:
                self._begin_move_to(
                    ctx,
                    self._gizmo_pose["position"],
                    self._gizmo_pose["wxyz"],
                    label="全局优先",
                    hold_at_goal=True,
                )
            except Exception as exc:  # noqa: BLE001
                self._active = False
                print(f"[grasp] 启动异常: {exc}")
                if self._status:
                    self._status.content = f"**状态**：异常 {exc}"

        if self._want["pick_seq"]:
            self._want["pick_seq"] = False
            try:
                home_p, home_q = ctx.get_tcp_world()
                self._pick["home_pos"] = np.asarray(home_p, dtype=np.float64).copy()
                self._pick["home_quat"] = np.asarray(home_q, dtype=np.float64).copy()
                ctx.hand.open()
                if self._grip_slider is not None:
                    self._grip_slider.value = 0.0
                if ctx.physics is not None and ctx.physics.has_cup and ctx.physics.latched:
                    ctx.physics.latched = False
                ok = self._begin_move_to(
                    ctx,
                    self._gizmo_pose["position"],
                    self._gizmo_pose["wxyz"],
                    label="往返抓取：去目标",
                )
                if ok:
                    self._pick["phase"] = "to_goal"
                    print(
                        "[grasp] 往返抓取：记录起点 "
                        f"({self._pick['home_pos'][0]:.3f},"
                        f"{self._pick['home_pos'][1]:.3f},"
                        f"{self._pick['home_pos'][2]:.3f})"
                    )
                else:
                    self._cancel_pick()
            except Exception as exc:  # noqa: BLE001
                self._active = False
                self._cancel_pick()
                print(f"[grasp] 往返抓取启动异常: {exc}")
                if self._status:
                    self._status.content = f"**状态**：往返抓取启动异常 {exc}"

        now = ctx.now
        if (
            not self._active
            and self._pick["phase"] == "dwell"
            and now - float(self._pick["t_phase"]) >= PICK_DWELL_S
        ):
            ctx.hand.close(PICK_GRIP_AMOUNT)
            if self._grip_slider is not None:
                self._grip_slider.value = float(PICK_GRIP_AMOUNT)
            self._pick["phase"] = "gripping"
            self._pick["t_phase"] = now
            if self._status:
                self._status.content = (
                    f"**状态**：往返抓取：抓紧中（grip={PICK_GRIP_AMOUNT:.2f}）…"
                )
            print(f"[grasp] 往返抓取：抓紧 grip={PICK_GRIP_AMOUNT:.2f}")

        if (
            not self._active
            and self._pick["phase"] == "gripping"
            and now - float(self._pick["t_phase"]) >= PICK_GRIP_SETTLE_S
        ):
            try:
                ok = self._begin_move_to(
                    ctx,
                    self._pick["home_pos"],
                    self._pick["home_quat"],
                    label="往返抓取：回起点",
                )
                self._pick["phase"] = "to_home" if ok else None
            except Exception as exc:  # noqa: BLE001
                self._active = False
                self._cancel_pick()
                print(f"[grasp] 回起点启动异常: {exc}")
                if self._status:
                    self._status.content = f"**状态**：回起点启动异常 {exc}"

        if not self._active or self._ctrl is None:
            return
        if not sync_cycle(ctx) and now < self._next_exec:
            return
        if not sync_cycle(ctx):
            self._next_exec = now + ctx.exec_dt
        self._step_i += 1

        scene = ctx.extras.get("scene_cuboids") or []
        update_scene = True if sync_cycle(ctx) else bool(
            ctx.extras.get("scene_updated", False)
        )
        if self._ctrl is not None and getattr(self._ctrl, "mode", "") == "mpc":
            update_scene = True
        check_path = True if sync_cycle(ctx) else bool(
            ctx.extras.get("check_path", False)
        )
        q_cmd, st = self._ctrl.step(
            ctx.q_hold,
            scene,
            check_path=check_path,
            update_scene=update_scene,
        )
        ctx.extras["scene_updated"] = False
        ctx.extras["check_path"] = False
        if st.replan_count:
            self._replan_count = int(st.replan_count)
        ctx.q_hold[:] = ctx.clamp_arm_q(ctx.model, q_cmd)
        ctx.apply_state()
        self._update_path(ctx)

        p_now, _ = ctx.get_tcp_world()
        err = float(np.linalg.norm(p_now - self._locked_goal["position"]))
        if self._step_i % 10 == 0:
            print(
                f"  [grasp] step={self._step_i} mode={st.mode} "
                f"err={err*1000:.0f}mm {st.detail}"
            )
            if self._status:
                hold = "  保持中（点「停止算法」结束）" if self._mpc_hold else ""
                self._status.content = (
                    f"**状态**：{st.mode}  err={err*1000:.0f}mm  "
                    f"replan={self._replan_count}{hold}"
                )
        if self._hold_at_goal:
            self._update_goal_hold(ctx, err)
            return
        reach = float(getattr(ctx.args, "reach_tol", 0.01))
        if err < reach:
            print(f"\n[grasp] 到达目标 err={err*1000:.1f}mm")
            self._stop_motion()
            phase = self._pick["phase"]
            if phase == "to_goal":
                self._pick["phase"] = "dwell"
                self._pick["t_phase"] = now
                if self._status:
                    self._status.content = (
                        f"**状态**：已到目标，等待 {PICK_DWELL_S:.0f}s 后抓取…"
                    )
                print(f"[grasp] 往返抓取：到达目标，等待 {PICK_DWELL_S:.0f}s")
            elif phase == "to_home":
                self._cancel_pick()
                if self._status:
                    self._status.content = (
                        f"**状态**：往返抓取完成  err={err*1000:.1f}mm"
                    )
                print("[grasp] 往返抓取：已回起点，完成。")
            elif self._status:
                self._status.content = f"**状态**：到达 err={err*1000:.1f}mm"
