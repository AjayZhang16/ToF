"""场景2 Session：MPC 钉 TCP + 碰撞冗余避障（布局与场景3相同）。"""

from __future__ import annotations

import time

import numpy as np
import torch

from demos.nullspace_custom.controller import ARM_JOINTS, TCP_BODY
from demos.nullspace_custom.presets import SCENE3_TCP_WORLD
from demos.nullspace_MPC.controller import MpcNullspaceAlgorithm, NullspaceHoldController
from demos.nullspace_MPC.presets import NULLSPACE_SCENE_PRESETS
from demos.session_api import DemoSession, ShellContext, sync_cycle
from table_obs_gizmo import TABLE_OBS_BLUE_HOME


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


def _arm_dof_meta(model):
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


def _jacobian_ik_to_tcp(
    model,
    data,
    target_pos_w: np.ndarray,
    *,
    dof_cols: list[int],
    limits: list[tuple[float, float]],
    qadrs: list[int],
    iters: int = 24,
    step: float = 0.45,
    damp: float = 1e-3,
) -> np.ndarray:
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
    return np.array([float(data.qpos[a]) for a in qadrs], dtype=np.float32)


# 与场景3相同的停泊套路
_PARK_XYZ = np.array([10.0, 10.0, 0.0], dtype=np.float64)
_PARK_BODIES_FIXED = ("grasp_table",)
_PARK_FREEJOINTS = ("table_obs_left",)
_PARK_OBS_QUAT = (1.0, 0.0, 0.0, 0.0)


class NullspaceMpcSession(DemoSession):
    id = "nullspace_mpc"
    title = "场景2 · nullspace_MPC"

    def __init__(self) -> None:
        self._folder = None
        self._handles: list = []
        self._want = {"start": False, "stop": False, "scene": None}
        self._ctrl = NullspaceHoldController(
            algorithm=None, refresh_tcp_goal_each_step=False
        )
        self._algo: MpcNullspaceAlgorithm | None = None
        self._running = False
        self._next_exec = 0.0
        self._status = None
        self._hold_md = None
        self._refresh_cb = None
        self._fix_ori_cb = None
        self._visible = False
        self._model = None
        self._data = None
        self._physics = None
        self._table_obs_gizmo = None
        self._dof_meta = None
        self._parked = False
        self._home_fixed: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._home_cup: np.ndarray | None = None
        self._home_free: dict[str, np.ndarray] = {}

    def mount(self, ctx: ShellContext) -> None:
        import mujoco

        server = ctx.server
        self._model = ctx.model
        self._data = ctx.data
        self._physics = ctx.physics
        self._table_obs_gizmo = ctx.table_obs_gizmo
        self._dof_meta = _arm_dof_meta(ctx.model)

        self._home_fixed.clear()
        for name in _PARK_BODIES_FIXED:
            bid = mujoco.mj_name2id(ctx.model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid < 0:
                continue
            self._home_fixed[name] = (
                np.asarray(ctx.model.body_pos[bid], dtype=np.float64).copy(),
                np.asarray(ctx.model.body_quat[bid], dtype=np.float64).copy(),
            )
        self._home_cup = None
        if ctx.physics is not None and getattr(ctx.physics, "has_cup", False):
            adr = int(ctx.physics.cup_qadr)
            self._home_cup = np.asarray(
                ctx.data.qpos[adr : adr + 7], dtype=np.float64
            ).copy()
        elif mujoco.mj_name2id(ctx.model, mujoco.mjtObj.mjOBJ_BODY, "cup") >= 0:
            jid = mujoco.mj_name2id(ctx.model, mujoco.mjtObj.mjOBJ_JOINT, "cup_free")
            if jid >= 0:
                adr = int(ctx.model.jnt_qposadr[jid])
                self._home_cup = np.asarray(
                    ctx.data.qpos[adr : adr + 7], dtype=np.float64
                ).copy()
        self._home_free.clear()
        for name in _PARK_FREEJOINTS:
            jid = mujoco.mj_name2id(
                ctx.model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_free"
            )
            if jid < 0:
                continue
            adr = int(ctx.model.jnt_qposadr[jid])
            self._home_free[name] = np.asarray(
                ctx.data.qpos[adr : adr + 7], dtype=np.float64
            ).copy()

        self._folder = server.gui.add_folder(self.title)
        with self._folder:
            self._status = server.gui.add_markdown(
                "**MPC 驻点避障**（布局=场景3）：默认钉 **XYZ**（姿态自由）；可勾选固定姿态。"
            )
            self._hold_md = server.gui.add_markdown("hold TCP: —")
            self._fix_ori_cb = server.gui.add_checkbox(
                "固定末端姿态", initial_value=False
            )
            self._refresh_cb = server.gui.add_checkbox(
                "每批刷新末端目标（按批次起点 TCP）", initial_value=False
            )
            start_btn = server.gui.add_button("开始：驻点避障（MPC）")
            stop_btn = server.gui.add_button("停止")
            with server.gui.add_folder("预设"):
                for name in NULLSPACE_SCENE_PRESETS:
                    b = server.gui.add_button(name)

                    def _loader(n=name):
                        def _fn(_e):
                            self._want["scene"] = n

                        return _fn

                    b.on_click(_loader())
                    self._handles.append(b)
            self._handles.extend(
                [
                    self._status,
                    self._hold_md,
                    self._fix_ori_cb,
                    self._refresh_cb,
                    start_btn,
                    stop_btn,
                ]
            )

        @start_btn.on_click
        def _s(_e):
            self._want["start"] = True

        @stop_btn.on_click
        def _t(_e):
            self._want["stop"] = True

        self.set_active(False)

    def _park_table_and_cup(self) -> None:
        import mujoco

        if self._model is None or self._data is None or self._parked:
            return
        for name in self._home_fixed:
            bid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid < 0:
                continue
            self._model.body_pos[bid, :] = _PARK_XYZ
        if self._physics is not None and getattr(self._physics, "has_cup", False):
            self._physics.place_cup(
                self._data,
                _PARK_XYZ + np.array([0.0, 0.0, 1.13]),
                (1.0, 0.0, 0.0, 0.0),
                capture=False,
            )
        elif self._home_cup is not None:
            jid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, "cup_free")
            if jid >= 0:
                adr = int(self._model.jnt_qposadr[jid])
                self._data.qpos[adr : adr + 3] = _PARK_XYZ + np.array([0.0, 0.0, 1.13])
                self._data.qpos[adr + 3 : adr + 7] = np.array(
                    [1.0, 0.0, 0.0, 0.0], dtype=np.float64
                )
                dof = int(self._model.jnt_dofadr[jid])
                self._data.qvel[dof : dof + 6] = 0.0
        park_poses = {
            name: (
                tuple((_PARK_XYZ + np.array([0.0, 0.5 * i, 1.2])).tolist()),
                _PARK_OBS_QUAT,
            )
            for i, name in enumerate(_PARK_FREEJOINTS)
        }
        gizmo = self._table_obs_gizmo
        if gizmo is not None:
            if park_poses:
                gizmo.set_poses(park_poses, self._data)
            for name in _PARK_FREEJOINTS:
                if hasattr(gizmo, "set_item_visible"):
                    gizmo.set_item_visible(name, False)
            gizmo.set_poses({"table_obs_blue": TABLE_OBS_BLUE_HOME}, self._data)
            if hasattr(gizmo, "set_item_visible"):
                gizmo.set_item_visible("table_obs_blue", True)
        else:
            for name in self._home_free:
                jid = mujoco.mj_name2id(
                    self._model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_free"
                )
                if jid < 0:
                    continue
                adr = int(self._model.jnt_qposadr[jid])
                self._data.qpos[adr : adr + 3] = _PARK_XYZ + np.array([0.0, 0.0, 1.2])
                self._data.qpos[adr + 3 : adr + 7] = np.array(
                    _PARK_OBS_QUAT, dtype=np.float64
                )
                dof = int(self._model.jnt_dofadr[jid])
                self._data.qvel[dof : dof + 6] = 0.0
        mujoco.mj_forward(self._model, self._data)
        self._parked = True
        print("[nullspace_mpc] 已停泊桌子+杯槽+杯子+粉墙；蓝方→粉墙位（同场景3）")

    def _restore_table_and_cup(self) -> None:
        import mujoco

        if self._model is None or self._data is None or not self._parked:
            return
        for name, (pos0, quat0) in self._home_fixed.items():
            bid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid < 0:
                continue
            self._model.body_pos[bid, :] = pos0
            self._model.body_quat[bid, :] = quat0
        if self._home_cup is not None:
            if self._physics is not None and getattr(self._physics, "has_cup", False):
                adr = int(self._physics.cup_qadr)
                self._data.qpos[adr : adr + 7] = self._home_cup
                self._data.qvel[
                    self._physics.cup_dofadr : self._physics.cup_dofadr + 6
                ] = 0.0
            else:
                jid = mujoco.mj_name2id(
                    self._model, mujoco.mjtObj.mjOBJ_JOINT, "cup_free"
                )
                if jid >= 0:
                    adr = int(self._model.jnt_qposadr[jid])
                    self._data.qpos[adr : adr + 7] = self._home_cup
                    dof = int(self._model.jnt_dofadr[jid])
                    self._data.qvel[dof : dof + 6] = 0.0
        restore_poses = {
            name: (tuple(q7[:3].tolist()), tuple(q7[3:7].tolist()))
            for name, q7 in self._home_free.items()
        }
        gizmo = self._table_obs_gizmo
        if gizmo is not None and restore_poses:
            gizmo.set_poses(restore_poses, self._data)
            for name in _PARK_FREEJOINTS:
                if hasattr(gizmo, "set_item_visible"):
                    gizmo.set_item_visible(name, True)
        else:
            for name, q7 in self._home_free.items():
                jid = mujoco.mj_name2id(
                    self._model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_free"
                )
                if jid < 0:
                    continue
                adr = int(self._model.jnt_qposadr[jid])
                self._data.qpos[adr : adr + 7] = q7
                dof = int(self._model.jnt_dofadr[jid])
                self._data.qvel[dof : dof + 6] = 0.0
        mujoco.mj_forward(self._model, self._data)
        self._parked = False
        print("[nullspace_mpc] 已还原桌子+杯槽+杯子+粉墙")

    def _reassert_parked_table(self) -> None:
        import mujoco

        if not self._parked or self._model is None:
            return
        for name in self._home_fixed:
            bid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid < 0:
                continue
            self._model.body_pos[bid, :] = _PARK_XYZ

    def _ik_arm_to(self, ctx: ShellContext, target_w: np.ndarray) -> float:
        if self._dof_meta is None:
            self._dof_meta = _arm_dof_meta(ctx.model)
        cols, limits, qadrs = self._dof_meta
        ctx.q_hold[:] = ctx.clamp_arm_q(ctx.model, ctx.q_hold)
        ctx.apply_state(n_steps=1)
        q_new = _jacobian_ik_to_tcp(
            ctx.model,
            ctx.data,
            target_w,
            dof_cols=cols,
            limits=limits,
            qadrs=qadrs,
        )
        ctx.q_hold[:] = ctx.clamp_arm_q(ctx.model, q_new)
        ctx.apply_state(n_steps=8)
        p_now, _ = ctx.get_tcp_world()
        return float(np.linalg.norm(np.asarray(p_now) - np.asarray(target_w)))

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
        if active:
            self._park_table_and_cup()
        else:
            self._ctrl.stop()
            self._running = False
            self._want.update(start=False, stop=False, scene=None)
            self._restore_table_and_cup()

    def close(self) -> None:
        self._running = False
        self._ctrl.close()

    def _ensure_algo(self, ctx: ShellContext) -> MpcNullspaceAlgorithm:
        if self._algo is not None:
            return self._algo
        from curobo.scene import Cuboid

        args = ctx.args
        floor = Cuboid(
            name="floor",
            dims=[1.2, 1.2, 0.04],
            pose=[0.35, 0.0, -0.25, 1.0, 0.0, 0.0, 0.0],
        )
        plan_max = int(getattr(args, "max_cuboids", 96)) + int(
            ctx.extras.get("body_scene_n", 0)
        )
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        refresh = bool(self._refresh_cb.value) if self._refresh_cb else False
        fix_ori = bool(self._fix_ori_cb.value) if self._fix_ori_cb else False
        self._algo = MpcNullspaceAlgorithm(
            device=device,
            robot_yml=str(ctx.extras["arm_yml"]),
            floor=floor,
            max_cuboids=plan_max,
            opt_dt=float(getattr(args, "opt_dt", 0.03)),
            # 环境碰撞权重使用算法默认值，超差时再临时降低碰撞权重。
            collision_activation=0.08,
            pose_weight_factor=1.0,
            pose_cost_scale=40.0,
            fix_orientation=fix_ori,
            collision_emergency_scale=0.05,
            use_cuda_graph=not bool(getattr(args, "no_cuda_graph", False)),
            joint_bounds=np.asarray(self._dof_meta[1]) if self._dof_meta else None,
            track_tol=float(getattr(args, "reach_tol", MpcNullspaceAlgorithm.track_tol)),
            cost_log_every=int(getattr(args, "mpc_cost_log_every", 40)),
            direct_cmd=not bool(getattr(args, "servo_cmd", False)),
            soft_dq=float(getattr(args, "soft_dq", 0.35)),
            update_goal_each_step=refresh,
        )
        self._ctrl.algorithm = self._algo
        return self._algo

    def poll(self, ctx: ShellContext) -> None:
        if not self._visible:
            return
        self._reassert_parked_table()
        if self._want["stop"]:
            self._want["stop"] = False
            self._want["start"] = False
            if self._running:
                self._ctrl.stop()
                self._running = False
                if self._status:
                    self._status.content = "**状态**：已停止。"
                print("[nullspace_mpc] 已停止")

        if self._want["scene"]:
            name = str(self._want["scene"])
            self._want["scene"] = None
            if self._running:
                self._ctrl.stop()
                self._running = False
            cfg = NULLSPACE_SCENE_PRESETS.get(name) or {}
            gizmo = ctx.table_obs_gizmo
            if gizmo is not None and cfg.get("obstacles"):
                gizmo.set_poses(cfg["obstacles"], ctx.data)
                if hasattr(gizmo, "set_item_visible"):
                    gizmo.set_item_visible("table_obs_blue", True)
                    gizmo.set_item_visible("table_obs_left", False)
                gizmo.print_poses(ctx.data, prefix=f"[nullspace_mpc]{name}")
            if cfg.get("arm_q") is not None:
                ctx.q_hold[:] = ctx.clamp_arm_q(
                    ctx.model, np.asarray(cfg["arm_q"], dtype=np.float32)
                )
                ctx.hand.open()
                ctx.apply_state(n_steps=20)
            tcp_w = cfg.get("tcp_world") or SCENE3_TCP_WORLD
            err = self._ik_arm_to(ctx, np.asarray(tcp_w, dtype=np.float64))
            p_now, _ = ctx.get_tcp_world()
            if self._status:
                self._status.content = (
                    f"**状态**：已加载「{name}」  "
                    f"tcp→({tcp_w[0]:.3f},{tcp_w[1]:.3f},{tcp_w[2]:.3f})  "
                    f"IK_err={err*1000:.0f}mm"
                )
            print(
                f"[nullspace_mpc] 加载预设 {name}  "
                f"tcp_world=({tcp_w[0]:.3f},{tcp_w[1]:.3f},{tcp_w[2]:.3f})  "
                f"reached=({p_now[0]:.3f},{p_now[1]:.3f},{p_now[2]:.3f})  "
                f"err={err*1000:.1f}mm"
            )

        refresh = bool(self._refresh_cb.value)
        fix_ori = bool(self._fix_ori_cb.value)
        mode_changed = self._running and (
            fix_ori != self._ctrl.fix_orientation
            or refresh != self._ctrl.refresh_tcp_goal_each_step
        )
        if self._want["start"] or mode_changed:
            keep_goal = not self._want["start"] and not self._ctrl.refresh_tcp_goal_each_step
            self._want["start"] = False
            try:
                self._ensure_algo(ctx)
                self._ctrl.refresh_tcp_goal_each_step = refresh
                self._ctrl.fix_orientation = fix_ori
                if keep_goal:
                    pos_b, quat_b = self._ctrl.hold_tcp_pos_b, self._ctrl.hold_tcp_quat_b
                else:
                    p_w, q_w = ctx.get_tcp_world()
                    pos_b, quat_b = _pose_base_from_world(
                        p_w, q_w, ctx.R_wb, ctx.p_wb, ctx.q_wb
                    )
                scene = ctx.extras.get("scene_cuboids") or []
                ok, detail = self._ctrl.start(
                    ctx.q_hold, pos_b, quat_b, scene_cuboids=scene
                )
                self._running = bool(ok)
                mode = "每批刷新 TCP" if refresh else "锁定启动 TCP"
                ori = "固定姿态" if fix_ori else "姿态自由"
                if self._hold_md is not None:
                    self._hold_md.content = (
                        f"hold TCP base=({pos_b[0]:.3f},{pos_b[1]:.3f},{pos_b[2]:.3f})  "
                        f"[{mode} | {ori}]"
                    )
                if self._status:
                    self._status.content = (
                        f"**状态**：运行中 — {detail}（{mode} | {ori}）"
                    )
                print(f"[nullspace_mpc] 开始: {detail} ({mode} | {ori})")
            except Exception as exc:  # noqa: BLE001
                self._ctrl.stop()
                self._running = False
                print(f"[nullspace_mpc] 启动异常: {exc}")
                if self._status:
                    self._status.content = f"**状态**：异常 {exc}"

        # ctx.now 采自点云处理之前，不能用来推算实际下发间隔。
        sync = sync_cycle(ctx)
        if self._running and (sync or time.monotonic() >= self._next_exec):
            try:
                q_cmd, detail = self._ctrl.step(
                    ctx.q_hold,
                    scene_cuboids=ctx.extras.get("scene_cuboids") or [],
                    sync=sync,
                )
            except Exception as exc:
                self._ctrl.stop()
                self._running = False
                print(f"[nullspace_mpc] 后台求解异常: {exc}")
                if self._status:
                    self._status.content = f"**状态**：后台求解异常 {exc}"
                return
            if q_cmd is None and not detail:
                return
            if not sync:
                self._next_exec = time.monotonic() + ctx.exec_dt
            if q_cmd is None:
                if self._status:
                    self._status.content = f"**状态**：保持当前位置，继续求解。{detail}"
                return
            ctx.q_hold[:] = ctx.clamp_arm_q(ctx.model, q_cmd)
            ctx.apply_state()
            if self._ctrl._step_i == 1 or self._ctrl._step_i % 20 == 0:
                if not refresh:
                    p_w, q_w = ctx.get_tcp_world()
                    pos_b, _ = _pose_base_from_world(
                        p_w, q_w, ctx.R_wb, ctx.p_wb, ctx.q_wb
                    )
                    err = float(np.linalg.norm(pos_b - self._ctrl.hold_tcp_pos_b))
                    detail += f" hold_err={err*1000:.2f}mm"
                if self._status is not None:
                    self._status.content = f"**状态**：{detail}"
                if self._ctrl._step_i % 40 == 0:
                    print(f"  [nullspace_mpc] {detail}")
