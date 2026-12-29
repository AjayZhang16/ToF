"""场景2 Session：紧急避障。

流程：
  approach  MotionPlanner 全局轨迹去目标（纯全局，不重规划、不切 MPC）
  hold      途中 ToF 发现障碍挡住剩余路径 → 受控刹停，停住一小会儿
  return    用 MPC 避开障碍，回到起点（home）

没有障碍时走完 approach，抓取后同样用 MPC 回 home。
"""

from __future__ import annotations

import time

import numpy as np

from demos.emergency_stop.geometry import BlockConfirm, point_ahead_on_path
from demos.emergency_stop.presets import (
    EMERGENCY_SCENE_PRESETS,
    SUDDEN_OBS_AHEAD_M,
    SUDDEN_OBS_AUTO_FRAC,
)
from demos.grasp.session import (
    PICK_DWELL_S,
    PICK_GRIP_AMOUNT,
    PICK_GRIP_SETTLE_S,
    _pose_base_from_world,
)
from demos.session_api import DemoSession, ShellContext
from table_obs_gizmo import (
    TABLE_OBS_BLUE_HOME,
    TABLE_OBS_PARK_POSE,
    TABLE_OBS_PINK_POSE,
)

HOLD_S = 0.8  # 刹停后停住多久再回 home
HOME_REACH_TOL = 0.02  # MPC 回 home 的到位阈值（米）
RETURN_TIMEOUT_S = 25.0
_OBS_QUAT = (1.0, 0.0, 0.0, 0.0)


class EmergencyStopSession(DemoSession):
    id = "emergency_stop"
    title = "场景2 · 紧急避障"

    def __init__(self) -> None:
        self._folder = None
        self._handles: list = []
        self._want = {
            "start": False,
            "stop": False,
            "scene": False,
            "drop": False,
            "clear": False,
        }
        # phase: None | approach | dwell | gripping | hold | return
        self._phase: str | None = None
        self._t_phase = 0.0
        self._home: dict = {"pos": None, "quat": None}
        self._visible = False
        self._ctrl = None
        self._status = None
        self._goal_ctrl = None
        self._goal_readout = None
        self._show_gizmo = None
        self._show_plan_path = None
        self._auto_drop = None
        self._plan_path_viz = None
        self._gizmo_pose = None
        self._goal_world = None
        self._device = None
        self._table_obs_gizmo = None
        self._data = None
        self._confirm: BlockConfirm | None = None
        self._dropped = False
        self._parked = False
        self._v_hold = np.zeros(7, dtype=np.float32)
        self._step_i = 0

    # ------------------------------------------------------------------ GUI
    def mount(self, ctx: ShellContext) -> None:
        import torch
        from curobo.scene import Cuboid
        from traj_path_viz import TrajectoryPathViz, remaining_tcp_path_world

        self._table_obs_gizmo = ctx.table_obs_gizmo
        self._data = ctx.data
        self._device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        server = ctx.server

        p_tcp, q_tcp = ctx.get_tcp_world()
        p_goal = np.asarray(p_tcp, dtype=np.float64) + np.array([0.05, -0.05, 0.0])
        self._gizmo_pose = {"position": p_goal.copy(), "wxyz": np.asarray(q_tcp).copy()}
        self._goal_world = {"position": p_goal.copy(), "wxyz": np.asarray(q_tcp).copy()}

        self._goal_ctrl = server.scene.add_transform_controls(
            "/emergency_stop/goal/tcp",
            scale=0.25,
            depth_test=True,
            position=tuple(p_goal.tolist()),
            wxyz=tuple(np.asarray(q_tcp).tolist()),
        )
        self._goal_ctrl.visible = False

        self._folder = server.gui.add_folder(self.title)
        with self._folder:
            self._status = server.gui.add_markdown(
                "**先点「场景2」加载预设，再点「开始」**。"
                "途中会突然出现障碍，机械臂停下后用 MPC 回 home。"
            )
            self._show_gizmo = server.gui.add_checkbox(
                "显示目标 gizmo", initial_value=True
            )
            self._show_plan_path = server.gui.add_checkbox(
                "显示规划轨迹", initial_value=True
            )
            self._auto_drop = server.gui.add_checkbox(
                f"走到 {int(SUDDEN_OBS_AUTO_FRAC * 100)}% 时自动出现障碍",
                initial_value=True,
            )
            scene_btn = server.gui.add_button("场景2")
            start_btn = server.gui.add_button("开始（抓取 → 遇障停 → MPC 回 home）")
            drop_btn = server.gui.add_button("立即在路径前方放障碍")
            clear_btn = server.gui.add_button("撤走障碍")
            stop_btn = server.gui.add_button("停止")
            self._goal_readout = server.gui.add_markdown(
                f"目标: ({p_goal[0]:.3f}, {p_goal[1]:.3f}, {p_goal[2]:.3f})"
            )
            self._handles.extend(
                [
                    self._status,
                    self._show_gizmo,
                    self._show_plan_path,
                    self._auto_drop,
                    scene_btn,
                    start_btn,
                    drop_btn,
                    clear_btn,
                    stop_btn,
                    self._goal_readout,
                ]
            )

        self._plan_path_viz = TrajectoryPathViz(server, name="/emergency_stop/tcp_path")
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
                self._goal_ctrl.visible = (
                    bool(self._show_gizmo.value) and self._phase is None
                )

        @self._show_plan_path.on_update
        def _p(_e):
            if self._plan_path_viz is not None:
                self._plan_path_viz.set_visible(
                    bool(self._visible and self._show_plan_path.value)
                )

        for btn, key in (
            (scene_btn, "scene"),
            (start_btn, "start"),
            (drop_btn, "drop"),
            (clear_btn, "clear"),
            (stop_btn, "stop"),
        ):

            def _mk(k=key):
                def _fn(_e):
                    self._want[k] = True

                return _fn

            btn.on_click(_mk())

        self.set_active(False)

    # ------------------------------------------------------------ 场景物体
    def _set_obstacle(self, name: str, pose, visible: bool) -> None:
        gizmo = self._table_obs_gizmo
        if gizmo is None or self._data is None:
            return
        gizmo.set_poses({name: pose}, self._data)
        if hasattr(gizmo, "set_item_visible"):
            gizmo.set_item_visible(name, visible)

    def _park_obstacles(self) -> None:
        """粉墙、蓝障都先放到远处；桌子、杯槽、杯子保持原位。"""
        self._set_obstacle("table_obs_left", TABLE_OBS_PARK_POSE, False)
        self._set_obstacle("table_obs_blue", TABLE_OBS_PARK_POSE, False)
        self._parked = True
        self._dropped = False

    def _restore_obstacles(self) -> None:
        if not self._parked:
            return
        self._set_obstacle("table_obs_left", TABLE_OBS_PINK_POSE, True)
        self._set_obstacle("table_obs_blue", TABLE_OBS_BLUE_HOME, True)
        self._parked = False
        self._dropped = False

    def _clear_sudden_obstacle(self) -> None:
        self._set_obstacle("table_obs_blue", TABLE_OBS_PARK_POSE, False)
        self._dropped = False

    def _drop_obstacle(self, ctx: ShellContext) -> bool:
        """在剩余全局路径前方 SUDDEN_OBS_AHEAD_M 处放下蓝障。"""
        c = self._ctrl
        if c is None or c.global_traj is None:
            return False
        pts = self._remaining_tcp(
            ctx.model,
            ctx.data,
            c.global_traj.position,
            self._ARM_JOINTS,
            self._TCP_BODY,
            q_meas=ctx.q_hold,
            start_index=int(getattr(c.global_traj, "index", 0) or 0),
            prepend_tcp=True,
            max_pts=80,
        )
        p = point_ahead_on_path(pts, SUDDEN_OBS_AHEAD_M)
        if p is None:
            return False
        self._set_obstacle(
            "table_obs_blue", (tuple(float(x) for x in p), _OBS_QUAT), True
        )
        self._dropped = True
        print(
            f"[emergency_stop] 突然出现障碍 → ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})"
        )
        if self._status:
            self._status.content = "**状态**：前方突然出现障碍，等待 ToF 识别…"
        return True

    # ------------------------------------------------------------ 生命周期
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
            self._goal_ctrl.visible = show and self._phase is None
        if self._plan_path_viz is not None:
            self._plan_path_viz.set_visible(
                bool(active)
                and bool(self._show_plan_path and self._show_plan_path.value)
            )
        if active:
            self._park_obstacles()
        else:
            self._stop_motion()
            self._restore_obstacles()

    def _stop_motion(self) -> None:
        self._phase = None
        self._v_hold[:] = 0.0
        if self._plan_path_viz is not None:
            self._plan_path_viz.clear()
        if self._goal_ctrl is not None and self._visible and self._show_gizmo:
            self._goal_ctrl.visible = bool(self._show_gizmo.value)

    def _set_status(self, text: str) -> None:
        if self._status is not None:
            self._status.content = f"**状态**：{text}"

    # ------------------------------------------------------------ 控制器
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
            plan_activation=float(getattr(args, "plan_collision_activation", 0.03)),
            check_activation=float(getattr(args, "check_collision_activation", 0.01)),
            check_stride=int(getattr(args, "check_stride", 4)),
            check_max_pts=int(getattr(args, "check_max_pts", 48)),
            pose_weight_factor=float(getattr(args, "pose_weight_factor", 0.15)),
            use_cuda_graph=not bool(getattr(args, "no_cuda_graph", False)),
            soft_dq=float(getattr(args, "soft_dq", 0.35)),
            soft_cooldown_s=float(getattr(args, "soft_cooldown_s", 0.6)),
            cmd_index=int(getattr(args, "cmd_index", -1)),
            direct_cmd=not bool(getattr(args, "servo_cmd", False)),
            plan_attempts=int(getattr(args, "plan_attempts", 4)),
            replan_cost_threshold=float(getattr(args, "replan_cost_threshold", 0.03)),
            replan_confirm_checks=int(getattr(args, "replan_confirm_checks", 2)),
            allow_global_retry=False,
        )
        self._ctrl.ensure_loaded(ctx.q_hold)
        self._confirm = BlockConfirm(
            self._ctrl.replan_cost_threshold, self._ctrl.replan_confirm_checks
        )
        self._set_status("MotionPlanner + MPC 已加载。")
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
        if getattr(c, "mode", "") == "mpc":
            q_traj = getattr(c, "mpc_horizon_q", None)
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
                max_pts=80,
            )
            if len(pts) < 2:
                self._plan_path_viz.clear()
            else:
                self._plan_path_viz.set_path(pts)
        except Exception as exc:  # noqa: BLE001
            print(f"[emergency_stop] 轨迹可视化跳过: {exc}")

    def _write_q(self, ctx: ShellContext, q) -> None:
        ctx.q_hold[:] = ctx.clamp_arm_q(ctx.model, np.asarray(q, dtype=np.float32))
        ctx.apply_state()

    # ------------------------------------------------------------ 动作
    def _load_preset(self, ctx: ShellContext) -> None:
        cfg = EMERGENCY_SCENE_PRESETS["场景2"]
        self._stop_motion()
        self._park_obstacles()
        if ctx.physics is not None and ctx.physics.has_cup and cfg.get("cup_world"):
            ctx.physics.place_cup(ctx.data, cfg["cup_world"], cfg.get("cup_quat_wxyz"))
        if cfg.get("arm_q") is not None:
            ctx.q_hold[:] = ctx.clamp_arm_q(
                ctx.model, np.asarray(cfg["arm_q"], dtype=np.float32)
            )
            ctx.hand.open()
            if ctx.physics is not None and ctx.physics.latched:
                ctx.physics.latched = False
            ctx.apply_state(n_steps=20)
        p = np.asarray(cfg["goal_world"], dtype=np.float64)
        q = np.asarray(cfg["goal_quat_wxyz"], dtype=np.float64)
        self._gizmo_pose = {"position": p.copy(), "wxyz": q.copy()}
        self._goal_ctrl.position = tuple(p.tolist())
        self._goal_ctrl.wxyz = tuple(q.tolist())
        self._goal_ctrl.visible = bool(self._show_gizmo.value)
        self._set_status("已加载「场景2」：桌子/杯子在位，粉墙和蓝障停在远处。")
        print("[emergency_stop] 加载预设 场景2")

    def _begin_task(self, ctx: ShellContext) -> None:
        c = self._ensure_ctrl(ctx)
        scene = ctx.extras.get("scene_cuboids") or []
        self._clear_sudden_obstacle()
        home_p, home_q = ctx.get_tcp_world()
        self._home["pos"] = np.asarray(home_p, dtype=np.float64).copy()
        self._home["quat"] = np.asarray(home_q, dtype=np.float64).copy()
        self._goal_world = {
            "position": self._gizmo_pose["position"].copy(),
            "wxyz": self._gizmo_pose["wxyz"].copy(),
        }
        pos_b, quat_b = _pose_base_from_world(
            self._goal_world["position"],
            self._goal_world["wxyz"],
            ctx.R_wb,
            ctx.p_wb,
            ctx.q_wb,
        )
        ctx.hand.open()
        print("\n—— 紧急避障：MotionPlanner 去目标 ——")
        ok, st = c.start(ctx.q_hold, pos_b, quat_b, scene)
        if not ok or c.mode != "global":
            print(f"[emergency_stop] 全局规划失败: {st.detail}")
            self._set_status(f"全局规划失败 — {st.detail}")
            self._stop_motion()
            return
        self._confirm.reset()
        self._v_hold[:] = 0.0
        self._step_i = 0
        self._phase = "approach"
        self._goal_ctrl.visible = False
        self._update_path(ctx)
        self._set_status("接近目标（MotionPlanner 全局轨迹）")

    def _emergency_stop(self, ctx: ShellContext, cost: float) -> None:
        from planner_exec import controlled_stop

        print(f"⚠ [emergency_stop] 前方有障碍 cost={cost:.4f} → 受控刹停")
        self._set_status("发现障碍，紧急刹停…")
        args = ctx.args
        controlled_stop(
            ctx.q_hold,
            self._v_hold,
            write_fn=lambda q: self._write_q(ctx, q),
            steps=int(getattr(args, "stop_steps", 16)),
            dt=float(ctx.exec_dt),
            decay=float(getattr(args, "stop_decay", 0.72)),
        )
        self._v_hold[:] = 0.0
        self._phase = "hold"
        self._t_phase = ctx.now
        if self._plan_path_viz is not None:
            self._plan_path_viz.clear()
        self._set_status(f"已停住，{HOLD_S:.1f}s 后用 MPC 回 home")

    def _begin_return(self, ctx: ShellContext, label: str) -> None:
        c = self._ctrl
        scene = ctx.extras.get("scene_cuboids") or []
        pos_b, quat_b = _pose_base_from_world(
            self._home["pos"], self._home["quat"], ctx.R_wb, ctx.p_wb, ctx.q_wb
        )
        print(f"\n—— {label}：MPC 回 home ——")
        ok, st = c.start_mpc(ctx.q_hold, pos_b, quat_b, scene)
        print(f"启动: mode={st.mode} {st.detail}")
        self._phase = "return"
        self._t_phase = ctx.now
        self._v_hold[:] = 0.0
        self._step_i = 0
        self._set_status(f"{label}：MPC 回 home")

    # ------------------------------------------------------------ 主循环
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
            self._set_status("已停止。")
            print("[emergency_stop] 已停止")

        if self._want["scene"]:
            self._want["scene"] = False
            self._load_preset(ctx)

        if self._want["clear"]:
            self._want["clear"] = False
            self._clear_sudden_obstacle()
            self._set_status("障碍已撤走。")

        if self._want["start"]:
            self._want["start"] = False
            try:
                self._begin_task(ctx)
            except Exception as exc:  # noqa: BLE001
                self._phase = None
                print(f"[emergency_stop] 启动异常: {exc}")
                self._set_status(f"异常 {exc}")

        if self._want["drop"]:
            self._want["drop"] = False
            if self._phase == "approach":
                self._drop_obstacle(ctx)
            else:
                self._set_status("请先点「开始」，接近目标途中才能放障碍。")

        if self._phase is None or self._ctrl is None:
            return

        now = ctx.now
        scene = ctx.extras.get("scene_cuboids") or []

        if self._phase == "dwell":
            if now - self._t_phase >= PICK_DWELL_S:
                ctx.hand.close(PICK_GRIP_AMOUNT)
                self._phase = "gripping"
                self._t_phase = now
                self._set_status(f"抓紧中（grip={PICK_GRIP_AMOUNT:.2f}）…")
            return
        if self._phase == "gripping":
            if now - self._t_phase >= PICK_GRIP_SETTLE_S:
                try:
                    self._begin_return(ctx, "抓取完成")
                except Exception as exc:  # noqa: BLE001
                    self._phase = None
                    print(f"[emergency_stop] 回 home 启动异常: {exc}")
                    self._set_status(f"回 home 启动异常 {exc}")
            return
        if self._phase == "hold":
            if now - self._t_phase >= HOLD_S:
                try:
                    self._begin_return(ctx, "紧急避障")
                except Exception as exc:  # noqa: BLE001
                    self._phase = None
                    print(f"[emergency_stop] 回 home 启动异常: {exc}")
                    self._set_status(f"回 home 启动异常 {exc}")
            return

        c = self._ctrl
        self._step_i += 1

        if self._phase == "approach":
            # 先把最新 ToF 障碍灌进规划器，再检查剩余全局路径。
            c.update_scene(scene)
            if (
                self._auto_drop is not None
                and bool(self._auto_drop.value)
                and not self._dropped
                and c.global_traj is not None
                and len(c.global_traj.position) > 0
                and c.global_traj.index / len(c.global_traj.position)
                >= SUDDEN_OBS_AUTO_FRAC
            ):
                self._drop_obstacle(ctx)

            _hit, cost = c.remaining_global_blocked()
            if self._confirm.update(cost):
                self._emergency_stop(ctx, cost)
                return

            q_cmd, st = c.step(
                ctx.q_hold, scene, check_path=False, update_scene=False
            )
            q_cmd = ctx.clamp_arm_q(ctx.model, q_cmd)
            self._v_hold = (q_cmd.astype(np.float32) - ctx.q_hold) / max(
                ctx.exec_dt, 1e-6
            )
            ctx.q_hold[:] = q_cmd
            ctx.apply_state()
            self._update_path(ctx)

            p_now, _ = ctx.get_tcp_world()
            err = float(np.linalg.norm(p_now - self._goal_world["position"]))
            if self._step_i % 10 == 0:
                print(
                    f"  [emergency_stop] approach err={err*1000:.0f}mm "
                    f"cost={cost:.4f} {st.detail}"
                )
                self._set_status(f"接近目标  err={err*1000:.0f}mm  cost={cost:.3f}")
            reach = float(getattr(ctx.args, "reach_tol", 0.01))
            if err < reach:
                print(f"\n[emergency_stop] 到达目标 err={err*1000:.1f}mm（未遇障）")
                if self._plan_path_viz is not None:
                    self._plan_path_viz.clear()
                self._phase = "dwell"
                self._t_phase = now
                self._set_status(f"已到目标，等待 {PICK_DWELL_S:.0f}s 后抓取…")
            return

        if self._phase == "return":
            q_cmd, st = c.step(
                ctx.q_hold, scene, check_path=False, update_scene=True
            )
            ctx.q_hold[:] = ctx.clamp_arm_q(ctx.model, q_cmd)
            ctx.apply_state()
            self._update_path(ctx)

            p_now, _ = ctx.get_tcp_world()
            err = float(np.linalg.norm(p_now - self._home["pos"]))
            if self._step_i % 10 == 0:
                print(f"  [emergency_stop] return err={err*1000:.0f}mm {st.detail}")
                self._set_status(f"MPC 回 home  err={err*1000:.0f}mm")
            if err < HOME_REACH_TOL:
                print(f"\n[emergency_stop] 已回 home err={err*1000:.1f}mm")
                self._stop_motion()
                self._set_status(f"已回 home  err={err*1000:.1f}mm")
            elif now - self._t_phase > RETURN_TIMEOUT_S:
                print(f"\n[emergency_stop] 回 home 超时 err={err*1000:.1f}mm")
                self._stop_motion()
                self._set_status(f"回 home 超时  err={err*1000:.0f}mm")
