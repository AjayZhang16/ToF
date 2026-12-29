"""场景4 Session：自写零空间避障 + TCP 目标坐标系微调。"""

from __future__ import annotations

import numpy as np

from demos.nullspace_custom.controller import (
    ARM_JOINTS,
    TCP_BODY,
    CustomNullspaceAlgorithm,
    NullspaceCustomController,
)
from demos.nullspace_custom.presets import (
    NULLSPACE_CUSTOM_PRESETS,
    SCENE3_TCP_QUAT_WXYZ,
    SCENE3_TCP_WORLD,
)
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
    """纯位置雅可比 IK，返回 7 轴 q。"""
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


# 场景4 停泊：与 obstacles 里闲置 slot 同套路，切 demo 可还原
_PARK_XYZ = np.array([10.0, 10.0, 0.0], dtype=np.float64)
_PARK_BODIES_FIXED = ("grasp_table",)  # 杯槽是其子 body，一起走
_PARK_FREEJOINTS = ("table_obs_left",)  # 粉墙等 freejoint 障碍
_PARK_OBS_QUAT = (1.0, 0.0, 0.0, 0.0)


class NullspaceCustomSession(DemoSession):
    id = "nullspace_custom"
    title = "场景4 · nullspace_custom"

    def __init__(self) -> None:
        self._folder = None
        self._handles: list = []
        self._want = {"start": False, "stop": False, "scene": None, "snap_tcp": False}
        self._algo = CustomNullspaceAlgorithm()
        self._ctrl = NullspaceCustomController(algorithm=self._algo)
        self._running = False
        self._next_exec = 0.0
        self._status = None
        self._hold_md = None
        self._fix_ori_cb = None
        self._goal_readout = None
        self._show_gizmo = None
        self._goal_ctrl = None
        self._gizmo_pose = {
            "position": np.asarray(SCENE3_TCP_WORLD, dtype=np.float64).copy(),
            "wxyz": np.asarray(SCENE3_TCP_QUAT_WXYZ, dtype=np.float64).copy(),
        }
        self._gizmo_dirty = False
        self._syncing_gizmo = False
        self._dof_meta = None
        self._visible = False
        self._model = None
        self._data = None
        self._physics = None
        self._parked = False
        self._home_fixed: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        self._home_cup: np.ndarray | None = None
        self._home_free: dict[str, np.ndarray] = {}
        self._table_obs_gizmo = None

    def mount(self, ctx: ShellContext) -> None:
        import mujoco

        server = ctx.server
        self._model = ctx.model
        self._data = ctx.data
        self._physics = ctx.physics
        self._table_obs_gizmo = ctx.table_obs_gizmo
        self._dof_meta = _arm_dof_meta(ctx.model)
        # 记下桌子/杯子/粉墙原位，切回抓取时还原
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
        p0 = self._gizmo_pose["position"]
        q0 = self._gizmo_pose["wxyz"]

        self._goal_ctrl = server.scene.add_transform_controls(
            "/nullspace_custom/tcp_target",
            scale=0.25,
            depth_test=True,
            position=tuple(p0.tolist()),
            wxyz=tuple(q0.tolist()),
        )
        self._goal_ctrl.visible = False

        @self._goal_ctrl.on_update
        def _on_gizmo(_e):
            if self._syncing_gizmo or self._running or not self._visible:
                return
            self._gizmo_pose["position"] = np.asarray(
                self._goal_ctrl.position, dtype=np.float64
            )
            self._gizmo_pose["wxyz"] = np.asarray(
                self._goal_ctrl.wxyz, dtype=np.float64
            )
            self._gizmo_dirty = True

        self._folder = server.gui.add_folder(self.title)
        with self._folder:
            self._status = server.gui.add_markdown(
                "**自写零空间**：开始后固定 TCP 位置，可选同时固定启动时的姿态。零空间避障"
                f"（激活 {self._algo.activation*100:.0f} cm）。"
            )
            self._hold_md = server.gui.add_markdown("hold TCP: —")
            self._fix_ori_cb = server.gui.add_checkbox(
                "固定末端姿态", initial_value=False
            )
            self._show_gizmo = server.gui.add_checkbox(
                "显示 TCP 目标坐标系", initial_value=True
            )
            self._goal_readout = server.gui.add_markdown(
                f"目标: ({p0[0]:.3f}, {p0[1]:.3f}, {p0[2]:.3f})"
            )
            snap_btn = server.gui.add_button("臂 → 目标坐标系（IK）")
            start_btn = server.gui.add_button("开始：自定义零空间")
            stop_btn = server.gui.add_button("停止")
            with server.gui.add_folder("预设"):
                for name in NULLSPACE_CUSTOM_PRESETS:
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
                    self._show_gizmo,
                    self._goal_readout,
                    snap_btn,
                    start_btn,
                    stop_btn,
                ]
            )

        @self._show_gizmo.on_update
        def _vis(_e):
            if self._goal_ctrl is not None:
                self._goal_ctrl.visible = bool(self._visible) and bool(
                    self._show_gizmo.value
                ) and not self._running

        @snap_btn.on_click
        def _snap(_e):
            self._want["snap_tcp"] = True

        @start_btn.on_click
        def _s(_e):
            self._want["start"] = True

        @stop_btn.on_click
        def _t(_e):
            self._want["stop"] = True

        self.set_active(False)

    def _park_table_and_cup(self) -> None:
        """把抓取桌（含杯槽）、杯子、粉墙挪到远处；不删 body，切 demo 可还原。"""
        import mujoco

        if self._model is None or self._data is None or self._parked:
            return
        for name, (pos0, quat0) in self._home_fixed.items():
            del pos0, quat0
            bid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid < 0:
                continue
            # 必须用切片写入，整行赋值有时不回写 mjModel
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
        # 粉墙停远处；小蓝方留在原粉墙位供零空间避障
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
            for name, q7 in self._home_free.items():
                del q7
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
        print("[nullspace_custom] 已停泊桌子+杯槽+杯子+粉墙；蓝方→粉墙位")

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
                self._data.qvel[self._physics.cup_dofadr : self._physics.cup_dofadr + 6] = 0.0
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
        print("[nullspace_custom] 已还原桌子+杯槽+杯子+粉墙")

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
            show = (
                bool(active)
                and bool(self._show_gizmo and self._show_gizmo.value)
                and not self._running
            )
            self._goal_ctrl.visible = show
        if active:
            self._park_table_and_cup()
        else:
            if self._running:
                self._ctrl.stop()
                self._running = False
            self._restore_table_and_cup()

    def _set_gizmo(self, pos_w, quat_wxyz) -> None:
        p = np.asarray(pos_w, dtype=np.float64).reshape(3).copy()
        q = np.asarray(quat_wxyz, dtype=np.float64).reshape(4).copy()
        self._gizmo_pose["position"] = p
        self._gizmo_pose["wxyz"] = q
        if self._goal_ctrl is not None:
            self._syncing_gizmo = True
            try:
                self._goal_ctrl.position = tuple(p.tolist())
                self._goal_ctrl.wxyz = tuple(q.tolist())
            finally:
                self._syncing_gizmo = False
        if self._goal_readout is not None:
            self._goal_readout.content = (
                f"目标: ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})"
            )

    def _ik_arm_to(self, ctx: ShellContext, target_w: np.ndarray) -> float:
        if self._dof_meta is None:
            self._dof_meta = _arm_dof_meta(ctx.model)
        cols, limits, qadrs = self._dof_meta
        # 把当前 q_hold 写进 data，再以之为种子做 IK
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

    def _apply_gizmo_ik(self, ctx: ShellContext) -> None:
        target = self._gizmo_pose["position"]
        err = self._ik_arm_to(ctx, target)
        p_now, q_now = ctx.get_tcp_world()
        # 微调后把坐标系姿态跟到真实 TCP，位置仍以 gizmo 为准（便于继续拖）
        self._set_gizmo(self._gizmo_pose["position"], q_now)
        if self._status is not None:
            self._status.content = (
                f"**状态**：TCP IK  err={err*1000:.0f}mm  "
                f"tcp=({p_now[0]:.3f},{p_now[1]:.3f},{p_now[2]:.3f})"
            )

    def _reassert_parked_table(self) -> None:
        """停泊期内每拍钉死桌子 body_pos，防止被其它逻辑冲掉。"""
        import mujoco

        if not self._parked or self._model is None or self._data is None:
            return
        for name in self._home_fixed:
            bid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_BODY, name)
            if bid < 0:
                continue
            self._model.body_pos[bid, :] = _PARK_XYZ

    def poll(self, ctx: ShellContext) -> None:
        if not self._visible:
            return
        self._reassert_parked_table()
        now = ctx.now
        if self._want["stop"]:
            self._want["stop"] = False
            if self._running:
                self._ctrl.stop()
                self._running = False
                if self._goal_ctrl is not None and self._show_gizmo:
                    self._goal_ctrl.visible = bool(self._show_gizmo.value)
                if self._status:
                    self._status.content = "**状态**：已停止。"
                print("[nullspace_custom] 已停止")

        if self._want["scene"]:
            name = str(self._want["scene"])
            self._want["scene"] = None
            if self._running:
                self._ctrl.stop()
                self._running = False
            cfg = NULLSPACE_CUSTOM_PRESETS.get(name) or {}
            gizmo = ctx.table_obs_gizmo
            if gizmo is not None and cfg.get("obstacles"):
                gizmo.set_poses(cfg["obstacles"], ctx.data)
                if hasattr(gizmo, "set_item_visible"):
                    gizmo.set_item_visible("table_obs_blue", True)
                    gizmo.set_item_visible("table_obs_left", False)
            if cfg.get("arm_q") is not None:
                ctx.q_hold[:] = ctx.clamp_arm_q(
                    ctx.model, np.asarray(cfg["arm_q"], dtype=np.float32)
                )
                ctx.hand.open()
                ctx.apply_state(n_steps=20)
            tcp_w = cfg.get("tcp_world") or SCENE3_TCP_WORLD
            tcp_q = cfg.get("tcp_quat_wxyz") or SCENE3_TCP_QUAT_WXYZ
            self._set_gizmo(tcp_w, tcp_q)
            err = self._ik_arm_to(ctx, np.asarray(tcp_w, dtype=np.float64))
            p_now, q_now = ctx.get_tcp_world()
            self._set_gizmo(tcp_w, q_now)
            if self._goal_ctrl is not None and self._show_gizmo:
                self._goal_ctrl.visible = bool(self._show_gizmo.value)
            if self._status:
                self._status.content = (
                    f"**状态**：已加载「{name}」  "
                    f"tcp→({tcp_w[0]:.3f},{tcp_w[1]:.3f},{tcp_w[2]:.3f})  "
                    f"IK_err={err*1000:.0f}mm"
                )
            print(
                f"[nullspace_custom] 加载预设 {name}  "
                f"tcp_world=({tcp_w[0]:.3f},{tcp_w[1]:.3f},{tcp_w[2]:.3f})  "
                f"reached=({p_now[0]:.3f},{p_now[1]:.3f},{p_now[2]:.3f})  "
                f"err={err*1000:.1f}mm"
            )

        if self._want["snap_tcp"]:
            self._want["snap_tcp"] = False
            if not self._running:
                self._apply_gizmo_ik(ctx)
                print(
                    "[nullspace_custom] 臂 → 目标 "
                    f"{tuple(float(x) for x in self._gizmo_pose['position'])}"
                )

        # 拖动目标坐标系：未运行时实时 IK 微调臂
        if self._gizmo_dirty and not self._running:
            self._gizmo_dirty = False
            self._apply_gizmo_ik(ctx)
            if self._goal_readout is not None:
                p = self._gizmo_pose["position"]
                self._goal_readout.content = (
                    f"目标: ({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})"
                )

        starting = self._want["start"]
        if starting:
            self._want["start"] = False
            # 开始前先对齐一次到当前 gizmo，保证 hold 与微调一致
            if not self._running:
                self._apply_gizmo_ik(ctx)
            self._algo.dt = float(ctx.exec_dt)
            self._algo.bind_mujoco(ctx.model, ctx.data)
            self._algo.set_base_pose(ctx.R_wb, ctx.p_wb)
            p_w, q_w = ctx.get_tcp_world()
            pos_b, quat_b = _pose_base_from_world(
                p_w, q_w, ctx.R_wb, ctx.p_wb, ctx.q_wb
            )
            scene = ctx.extras.get("scene_cuboids") or []
            ok, detail = self._ctrl.start(
                ctx.q_hold, pos_b, quat_b, scene_cuboids=scene
            )
            self._running = bool(ok)
            self._next_exec = now
            if self._goal_ctrl is not None:
                self._goal_ctrl.visible = False
            if self._status:
                self._status.content = f"**状态**：运行中 — {detail}"
            print(f"[nullspace_custom] 开始: {detail}")

        if self._running and (sync_cycle(ctx) or now >= self._next_exec):
            if not sync_cycle(ctx):
                self._next_exec = now + ctx.exec_dt
            # 在控制拍切换任务维度，不重置开始时记录的位置和姿态。
            fix_ori = bool(self._fix_ori_cb.value)
            mode_changed = fix_ori != self._algo.fix_orientation
            if starting or mode_changed:
                self._algo.fix_orientation = fix_ori
                p = self._ctrl.hold_tcp_pos_b
                ori = "固定启动姿态" if fix_ori else "姿态自由"
                self._hold_md.content = (
                    f"hold TCP base=({p[0]:.3f},{p[1]:.3f},{p[2]:.3f})  [{ori}]"
                )
            self._algo.set_base_pose(ctx.R_wb, ctx.p_wb)
            p_w, q_w = ctx.get_tcp_world()
            pos_b, quat_b = _pose_base_from_world(
                p_w, q_w, ctx.R_wb, ctx.p_wb, ctx.q_wb
            )
            scene = ctx.extras.get("scene_cuboids") or []
            # pos_b = 当前测量 TCP（基座系）；hold 在算法内部
            q_cmd, detail = self._ctrl.step(
                ctx.q_hold, pos_b, quat_b, scene_cuboids=scene
            )
            ctx.q_hold[:] = ctx.clamp_arm_q(ctx.model, q_cmd)
            ctx.apply_state()
            if starting or mode_changed or self._ctrl._step_i % 20 == 0:
                self._status.content = f"**状态**：{detail}"
