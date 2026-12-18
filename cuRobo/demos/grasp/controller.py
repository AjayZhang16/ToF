"""全局优先 + 失败回退 MPC：成功全局后从 MPC 切回。

策略：
  1) 启动 / 受阻时优先 MotionPlanner 全局规划与重规划
  2) 连续失败达到阈值 → 切到 MPC 继续往目标走
  3) MPC 运行中周期性再试全局；一旦成功 → 切回沿全局轨迹执行
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class GFStats:
    plan_ms: float = 0.0
    mpc_ms: float = 0.0
    scene_ms: float = 0.0
    planned_dq: float = 0.0
    replan_count: int = 0
    global_fail_streak: int = 0
    skipped: bool = False
    mode: str = "idle"  # idle | global | mpc
    detail: str = ""


@dataclass
class GlobalFirstController:
    """全局轨迹执行优先；多次失败后用 MPC，并持续尝试切回全局。"""

    device: torch.device
    robot_yml: str
    floor: object
    max_cuboids: int = 96
    opt_dt: float = 0.03
    plan_activation: float = 0.03
    check_activation: float = 0.01
    check_stride: int = 4
    check_max_pts: int = 48
    use_cuda_graph: bool = True
    use_graph_seed: bool = True
    pose_weight_factor: float = 0.15
    plan_attempts: int = 4
    soft_dq: float = 0.35
    soft_cooldown_s: float = 0.6
    cmd_index: int = -1
    direct_cmd: bool = True
    # 连续全局失败多少次后切 MPC
    global_fail_before_mpc: int = 3
    # MPC 模式下每隔多少控制拍再试一次全局
    global_retry_every: int = 20
    # 路径受阻重规划：抬高阈值 / 连续确认 / 冷却，抑制 ToF 毛刺
    replan_cost_threshold: float = 0.03
    replan_confirm_checks: int = 2
    replan_cooldown_s: float = 0.8
    # 重规划须贴近原剩余轨迹；允许小幅绕障，拦住明显反向。
    replan_path_tol: float = 0.12
    replan_reverse_slack: float = 0.06

    planner: object | None = field(default=None, init=False, repr=False)
    mpc: object | None = field(default=None, init=False, repr=False)
    servo: object | None = field(default=None, init=False, repr=False)
    joint_names: list[str] = field(default_factory=list, init=False)
    current_js: object | None = field(default=None, init=False, repr=False)
    global_traj: object | None = field(default=None, init=False, repr=False)
    mpc_horizon_q: np.ndarray | None = field(default=None, init=False, repr=False)
    goal_pos_b: np.ndarray | None = field(default=None, init=False, repr=False)
    goal_quat_b: np.ndarray | None = field(default=None, init=False, repr=False)
    replan_count: int = field(default=0, init=False)
    mode: str = field(default="idle", init=False)
    global_fail_streak: int = field(default=0, init=False)
    _step_i: int = field(default=0, init=False)
    _traj_checker: object | None = field(default=None, init=False, repr=False)
    _goal_ok: bool = field(default=False, init=False)
    _soft_last_t: float = field(default=-1e9, init=False)
    _traj_acc: float = field(default=0.0, init=False)
    _block_streak: int = field(default=0, init=False)
    _last_replan_t: float = field(default=-1e9, init=False)

    def _drop_solvers(self) -> None:
        """释放 planner/MPC，便于切换 use_cuda_graph 后重建。"""
        self.planner = None
        self.mpc = None
        self.servo = None
        self.current_js = None
        self.global_traj = None
        self.mpc_horizon_q = None
        self._traj_checker = None

    def ensure_loaded(self, q_init: np.ndarray) -> None:
        if self.mpc is not None and self.planner is not None:
            return
        from curobo.model_predictive_control import (
            ModelPredictiveControl,
            ModelPredictiveControlCfg,
        )
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        from curobo.servo import JointTargetServo
        from curobo.types import DeviceCfg

        from planner_exec import ReplanController

        scene_floor = {
            "cuboid": {
                "floor": {
                    "dims": list(self.floor.dims),
                    "pose": list(self.floor.pose),
                }
            }
        }
        cache = {
            "cuboid": int(self.max_cuboids) + 8,
            "obb": int(self.max_cuboids) + 8,
        }
        dcfg = DeviceCfg(device=self.device, dtype=torch.float32)

        print("加载 MotionPlanner（全局优先）…")
        p_cfg = MotionPlannerCfg.create(
            robot=str(self.robot_yml),
            scene_model=dict(scene_floor),
            collision_cache=dict(cache),
            device_cfg=dcfg,
            use_cuda_graph=bool(self.use_cuda_graph),
            self_collision_check=True,
            graph_planner_algorithm="rrt",
            enable_trajopt=True,
            optimizer_collision_activation_distance=float(self.plan_activation),
        )
        self.planner = MotionPlanner(p_cfg)
        try:
            self.planner.warmup(enable_graph=True, num_warmup_iterations=2)
        except Exception as exc:  # noqa: BLE001
            print(f"MotionPlanner.warmup 跳过: {exc}")

        print("加载 ModelPredictiveControl（回退）…")
        common = dict(
            robot=str(self.robot_yml),
            scene_model=dict(scene_floor),
            collision_cache=dict(cache),
            device_cfg=dcfg,
            use_cuda_graph=bool(self.use_cuda_graph),
            self_collision_check=True,
            optimization_dt=float(self.opt_dt),
            interpolation_steps=4,
            num_seeds=1,
            non_terminal_tool_pose_weight_factor=float(self.pose_weight_factor),
            optimizer_collision_activation_distance=float(self.plan_activation),
        )
        gs = bool(self.use_graph_seed)
        try:
            m_cfg = ModelPredictiveControlCfg.create(**common, use_graph_seed=gs)
        except TypeError:
            common.pop("optimizer_collision_activation_distance", None)
            try:
                m_cfg = ModelPredictiveControlCfg.create(**common, use_graph_seed=gs)
            except Exception as exc:  # noqa: BLE001
                print(f"use_graph_seed 不可用，回退: {exc}")
                m_cfg = ModelPredictiveControlCfg.create(
                    **common, use_graph_seed=False
                )
                gs = False
                self.use_graph_seed = False
        except Exception as exc:  # noqa: BLE001
            print(f"use_graph_seed 不可用，回退: {exc}")
            common2 = dict(common)
            common2.pop("optimizer_collision_activation_distance", None)
            try:
                m_cfg = ModelPredictiveControlCfg.create(
                    **common2, use_graph_seed=False
                )
            except TypeError:
                m_cfg = ModelPredictiveControlCfg.create(
                    **{k: v for k, v in common2.items() if k != "use_graph_seed"},
                    use_graph_seed=False,
                )
            gs = False
            self.use_graph_seed = False
        self.mpc = ModelPredictiveControl(m_cfg)
        self.joint_names = list(self.mpc.joint_names)
        self.servo = JointTargetServo(
            joint_limits=self.mpc.kinematics.get_joint_limits(),
            servo_dt_s=float(self.opt_dt),
            kp=8.0,
            kd=0.1,
        )
        q = np.asarray(q_init, dtype=np.float32).reshape(-1)
        self.current_js = self._make_js(q)
        self.servo.reset(self.current_js)
        self.mpc.setup(self.current_js)
        if gs and hasattr(self.mpc, "warmup_graph_seed"):
            try:
                self.mpc.warmup_graph_seed()
            except Exception as exc:  # noqa: BLE001
                print(f"warmup_graph_seed 跳过: {exc}")
        if hasattr(self.mpc, "enable_tool_pose_tracking"):
            self.mpc.enable_tool_pose_tracking()

        self._traj_checker = ReplanController(
            planner=self.planner,
            joint_names=list(self.planner.joint_names),
            device=self.device,
            floor=self.floor,
            max_cuboids=int(self.max_cuboids),
            check_stride=int(self.check_stride),
            check_max_pts=int(self.check_max_pts),
            collision_activation=float(self.check_activation),
        )
        try:
            from obstacles import pad_scene_cuboids

            self._traj_checker.update_scene(
                pad_scene_cuboids(self.floor, [], int(self.max_cuboids))
            )
            self._traj_checker.warmup_collision_check(q)
        except Exception as exc:  # noqa: BLE001
            print(f"碰撞预热跳过: {exc}")

        print(
            f"GlobalFirst ready  joints={self.joint_names}\n"
            f"  优先=全局轨迹  回退=MPC  "
            f"fail→MPC@{self.global_fail_before_mpc}  "
            f"MPC中每{self.global_retry_every}拍试全局\n"
            f"  重规划: cost>={self.replan_cost_threshold:g}  "
            f"连续确认×{self.replan_confirm_checks}  "
            f"冷却={self.replan_cooldown_s:g}s\n"
            f"  plan_act={self.plan_activation*100:.1f}cm  "
            f"check_act={self.check_activation*100:.1f}cm  "
            f"opt_dt={self.opt_dt:g}s"
        )

    def _make_js(self, q, velocity=None, acceleration=None):
        from curobo.types import JointState

        pos = torch.as_tensor(q, device=self.device, dtype=torch.float32).view(1, -1)
        js = JointState.from_position(pos, joint_names=self.joint_names)
        js.velocity = (
            torch.zeros_like(pos)
            if velocity is None
            else (
                velocity
                if torch.is_tensor(velocity)
                else torch.as_tensor(
                    velocity, device=self.device, dtype=torch.float32
                ).view(1, -1)
            )
        )
        js.acceleration = (
            torch.zeros_like(pos)
            if acceleration is None
            else (
                acceleration
                if torch.is_tensor(acceleration)
                else torch.as_tensor(
                    acceleration, device=self.device, dtype=torch.float32
                ).view(1, -1)
            )
        )
        return js

    def _goal_tool(self, pos_b, quat_b, owner):
        from curobo.types import GoalToolPose, Pose

        link = owner.tool_frames[0]
        pos = torch.as_tensor(pos_b, dtype=torch.float32, device=self.device).reshape(
            1, 3
        )
        quat = torch.as_tensor(quat_b, dtype=torch.float32, device=self.device).reshape(
            1, 4
        )
        quat = quat / torch.clamp(torch.linalg.norm(quat, dim=-1, keepdim=True), min=1e-8)
        return GoalToolPose.from_poses(
            {link: Pose(position=pos, quaternion=quat)},
            ordered_tool_frames=owner.tool_frames,
            num_goalset=1,
        )

    def update_scene(
        self, scene_cuboids: list, *, reset_graph: bool = False
    ) -> None:
        """增量灌场景到 planner / MPC；traj 检查共用 planner 的 checker，不再重复 load。"""
        from obstacles import apply_cuboids_to_checker

        for checker in (
            getattr(self.planner, "scene_collision_checker", None),
            getattr(self.mpc, "scene_collision_checker", None),
        ):
            apply_cuboids_to_checker(checker, scene_cuboids)
        if reset_graph:
            gp = getattr(self.planner, "graph_planner", None)
            if gp is not None:
                try:
                    gp.reset_buffer()
                except Exception:  # noqa: BLE001
                    pass

    def plan_global(
        self, q: np.ndarray, pos_b, quat_b, *, keep_prev: bool = False
    ) -> tuple[bool, str, float]:
        from planner_exec import ReplanController

        assert self.planner is not None and self._traj_checker is not None
        helper = ReplanController(
            planner=self.planner,
            joint_names=list(self.planner.joint_names),
            device=self.device,
            floor=self.floor,
            max_cuboids=int(self.max_cuboids),
            check_stride=int(self.check_stride),
            check_max_pts=int(self.check_max_pts),
            collision_activation=float(self.check_activation),
        )
        prev = self.global_traj if keep_prev else None
        if prev is not None:
            # 重规划相似度按实测关节对齐剩余段；跟点索引在碰撞检查后会还原。
            self._align_global_traj_index()
        traj, detail, ms = helper.plan(
            q,
            pos_b,
            quat_b,
            max_attempts=int(self.plan_attempts),
            enable_trajopt=True,
            enable_graph_attempt=1,
            prev_traj=prev,
            path_tol=float(self.replan_path_tol),
            reverse_slack=float(self.replan_reverse_slack),
        )
        # 失败时保留旧轨迹，避免 step() 跟全局时 traj 被清成 None
        if traj is not None:
            self.global_traj = traj
            traj.index = 0
            self._traj_acc = 0.0
        return traj is not None, detail, ms

    def set_mpc_goal(self, pos_b, quat_b, *, use_graph_seed: bool) -> bool:
        assert self.mpc is not None and self.current_js is not None
        goal = self._goal_tool(pos_b, quat_b, self.mpc)
        if use_graph_seed and hasattr(self.mpc, "update_goal_tool_poses_with_graph_seed"):
            try:
                ok = bool(
                    self.mpc.update_goal_tool_poses_with_graph_seed(
                        goal, current_state=self.current_js
                    )
                )
                if ok:
                    self._goal_ok = True
                    self._disable_mpc_joint_tracking()
                    return True
            except Exception as exc:  # noqa: BLE001
                print(f"graph_seed 回退: {exc}")
        ok = bool(self.mpc.update_goal_tool_poses(goal, run_ik=False))
        self._goal_ok = bool(ok)
        self._disable_mpc_joint_tracking()
        return ok

    def _disable_mpc_joint_tracking(self) -> None:
        """graph seed 会打开关节目标跟踪；回退 MPC 只跟末端，避免朝 IK 关节插值穿障。"""
        if self.mpc is None:
            return
        disable = getattr(self.mpc, "disable_joint_position_tracking", None)
        if callable(disable):
            disable()

    def _enter_mpc(self, q: np.ndarray, reason: str) -> bool:
        q = np.asarray(q, dtype=np.float32).reshape(-1)
        self.current_js = self._make_js(q)
        if self.current_js.velocity is not None:
            self.current_js.velocity.zero_()
        self.servo.reset(self.current_js)
        assert self.goal_pos_b is not None and self.goal_quat_b is not None
        ok = self.set_mpc_goal(self.goal_pos_b, self.goal_quat_b, use_graph_seed=True)
        self.mode = "mpc"
        self.mpc_horizon_q = None
        self._step_i = 0
        print(f"→ 切 MPC（{reason}）")
        return ok

    def _enter_global(self, reason: str) -> None:
        self.mode = "global"
        self.mpc_horizon_q = None
        self.global_fail_streak = 0
        self._traj_acc = 0.0
        self._step_i = 0
        self._block_streak = 0
        print(f"→ 切全局轨迹（{reason}）")

    @staticmethod
    def _is_cuda_graph_capture_error(exc: BaseException) -> bool:
        msg = str(exc).lower()
        return (
            "capture_end" in msg
            or "calling instantiate" in msg
            or "cuda graph" in msg
            or "during capture" in msg
            or "streamcapture" in msg
            or "captureinvalidated" in msg
        )

    def start(
        self, q: np.ndarray, pos_b, quat_b, scene_cuboids: list
    ) -> tuple[bool, GFStats]:
        try:
            return self._start_impl(q, pos_b, quat_b, scene_cuboids)
        except Exception as exc:  # noqa: BLE001
            if self.use_cuda_graph and self._is_cuda_graph_capture_error(exc):
                print(
                    f"CUDA Graph 异常（{exc}），关闭 use_cuda_graph 后重建求解器重试…"
                )
                self.use_cuda_graph = False
                self._drop_solvers()
                return self._start_impl(q, pos_b, quat_b, scene_cuboids)
            raise

    def _start_impl(
        self, q: np.ndarray, pos_b, quat_b, scene_cuboids: list
    ) -> tuple[bool, GFStats]:
        self.ensure_loaded(q)
        stats = GFStats()
        t0 = time.time()
        self.update_scene(scene_cuboids, reset_graph=True)
        stats.scene_ms = (time.time() - t0) * 1000.0
        self.goal_pos_b = np.asarray(pos_b, dtype=np.float64).reshape(3)
        self.goal_quat_b = np.asarray(quat_b, dtype=np.float64).reshape(4)
        self.replan_count = 0
        self.global_fail_streak = 0
        self.mpc_horizon_q = None
        self._step_i = 0
        self._traj_acc = 0.0
        self._block_streak = 0
        self._last_replan_t = -1e9

        q = np.asarray(q, dtype=np.float32).reshape(-1)
        self.current_js = self._make_js(q)
        self.servo.reset(self.current_js)

        limit = max(1, int(self.global_fail_before_mpc))
        last_detail = ""
        plan_ms = 0.0
        for i in range(limit):
            ok, detail, ms = self.plan_global(q, pos_b, quat_b)
            plan_ms += ms
            last_detail = detail
            if ok:
                self._enter_global(f"启动成功 attempt={i+1}/{limit}")
                stats.plan_ms = plan_ms
                stats.mode = self.mode
                stats.detail = f"{detail} | mode=global"
                return True, stats
            self.global_fail_streak = i + 1
            print(f"全局启动失败 {i+1}/{limit}: {detail}")

        stats.plan_ms = plan_ms
        ok_mpc = self._enter_mpc(q, f"全局连续失败 {limit} 次")
        stats.mode = self.mode
        stats.global_fail_streak = self.global_fail_streak
        stats.detail = f"{last_detail} | fallback MPC seed={'ok' if ok_mpc else 'fail'}"
        return bool(ok_mpc), stats

    def _nearest_global_index(self) -> int | None:
        if self.global_traj is None or self.current_js is None:
            return None
        q = (
            self.current_js.position.detach()
            .cpu()
            .numpy()
            .reshape(1, -1)
            .astype(np.float32)
        )
        d = np.linalg.norm(self.global_traj.position - q, axis=1)
        return int(np.argmin(d))

    def _align_global_traj_index(self) -> None:
        nearest = self._nearest_global_index()
        if nearest is not None and self.global_traj is not None:
            self.global_traj.index = nearest

    def remaining_global_blocked(self) -> tuple[bool, float]:
        if self.global_traj is None or self._traj_checker is None:
            return False, 0.0
        saved = int(self.global_traj.index)
        nearest = self._nearest_global_index()
        try:
            # 检查从实测最近路点起的剩余段；跟点索引保持上次指令位置。
            if nearest is not None:
                self.global_traj.index = min(saved, nearest)
            return self._traj_checker.remaining_collides(self.global_traj)
        finally:
            self.global_traj.index = saved

    def _store_mpc_viz_traj(self, result, fallback_pos) -> None:
        """可视化用完整预测 horizon；命令窗只有 interpolation_steps 步，太短。"""
        pos = None
        state = getattr(result, "robot_state_sequence", None)
        seq = getattr(state, "joint_state", None)
        if seq is not None:
            pos = getattr(seq, "position", None)
        if pos is None:
            pos = fallback_pos
        if pos is None:
            self.mpc_horizon_q = None
            return
        q = pos[0] if getattr(pos, "ndim", 0) == 3 else pos
        self.mpc_horizon_q = q.detach().cpu().numpy().astype(np.float32)

    def _advance_global(self, q_meas: np.ndarray) -> np.ndarray:
        """按顺序 advance 路点（与纯全局一致，跟点时不做 sync）。"""
        q_meas = np.asarray(q_meas, dtype=np.float32).reshape(-1)
        if self.global_traj is None:
            return q_meas.copy()
        dt_traj = max(float(getattr(self.global_traj, "dt", 0.02) or 0.02), 1e-3)
        self._traj_acc += float(self.opt_dt) / dt_traj
        n_adv = max(1, int(self._traj_acc))
        self._traj_acc -= float(n_adv)
        q_cmd = q_meas.astype(np.float32).copy()
        for _ in range(n_adv):
            if self.global_traj.done():
                break
            nxt = self.global_traj.advance()
            if nxt is not None:
                q_cmd = np.asarray(nxt, dtype=np.float32).reshape(-1)
        if self.global_traj.done() and len(self.global_traj.position):
            q_cmd = np.asarray(self.global_traj.position[-1], dtype=np.float32).reshape(
                -1
            )
        self.current_js = self._make_js(q_cmd)
        return q_cmd

    def _try_replan_global(
        self, q: np.ndarray, scene: list, *, keep_prev: bool = False
    ) -> tuple[bool, GFStats]:
        assert self.goal_pos_b is not None and self.goal_quat_b is not None
        self.replan_count += 1
        stats = GFStats(
            replan_count=self.replan_count,
            global_fail_streak=self.global_fail_streak,
            mode=self.mode,
        )
        t0 = time.time()
        self.update_scene(scene, reset_graph=True)
        stats.scene_ms = (time.time() - t0) * 1000.0
        q = np.asarray(q, dtype=np.float32).reshape(-1)
        self.current_js = self._make_js(q)
        if self.current_js.velocity is not None:
            self.current_js.velocity.zero_()
        ok, detail, ms = self.plan_global(
            q, self.goal_pos_b, self.goal_quat_b, keep_prev=keep_prev
        )
        stats.plan_ms = ms
        stats.detail = detail
        if ok:
            self.global_fail_streak = 0
            stats.global_fail_streak = 0
        else:
            self.global_fail_streak += 1
            stats.global_fail_streak = self.global_fail_streak
        return ok, stats

    def mpc_step(self, q_meas: np.ndarray) -> tuple[np.ndarray, GFStats]:
        assert self.mpc is not None and self.servo is not None
        stats = GFStats(
            replan_count=self.replan_count,
            global_fail_streak=self.global_fail_streak,
            mode="mpc",
        )
        q_meas = np.asarray(q_meas, dtype=np.float32).reshape(-1)
        vel = None
        if self.current_js is not None and self.current_js.velocity is not None:
            vel = self.current_js.velocity
        self.current_js = self._make_js(q_meas, velocity=vel)

        t0 = time.time()
        result = self.mpc.optimize_action_sequence(self.current_js)
        stats.mpc_ms = (time.time() - t0) * 1000.0
        seq = getattr(result, "action_sequence", None)
        if seq is None or getattr(seq, "position", None) is None:
            stats.detail = "MPC no action"
            return q_meas, stats
        pos = seq.position
        if pos.ndim < 2 or pos.shape[1] == 0:
            stats.detail = "MPC empty horizon"
            return q_meas, stats
        self._store_mpc_viz_traj(result, pos)

        h = int(pos.shape[1])
        idx = int(self.cmd_index)
        if idx < 0:
            idx = h + idx
        idx = max(0, min(h - 1, idx))
        vel_t = (
            seq.velocity[:, idx, :]
            if getattr(seq, "velocity", None) is not None
            else None
        )
        acc_t = (
            seq.acceleration[:, idx, :]
            if getattr(seq, "acceleration", None) is not None
            else None
        )
        cmd = self._make_js(pos[:, idx, :], velocity=vel_t, acceleration=acc_t)
        q_cmd_raw = (
            cmd.position.detach().cpu().numpy().reshape(-1).astype(np.float64)
        )
        planned_dq = float(np.linalg.norm(q_cmd_raw - q_meas.astype(np.float64)))
        stats.planned_dq = planned_dq

        if (
            planned_dq > float(self.soft_dq)
            and (time.time() - float(self._soft_last_t)) >= float(self.soft_cooldown_s)
        ):
            self.current_js = self._make_js(q_meas)
            if self.current_js.velocity is not None:
                self.current_js.velocity.zero_()
            self.servo.reset(self.current_js)
            if self.goal_pos_b is not None and self.goal_quat_b is not None:
                self.set_mpc_goal(
                    self.goal_pos_b, self.goal_quat_b, use_graph_seed=True
                )
            self._soft_last_t = time.time()
            stats.skipped = True
            stats.detail = f"soft_skip dq={planned_dq:.3f}"
            return q_meas, stats

        if bool(self.direct_cmd):
            self.current_js = cmd
            if self.current_js.velocity is not None:
                self.current_js.velocity = self.current_js.velocity.clamp(-2, 2)
            self.servo.reset(self.current_js)
        else:
            self.servo.set_target(cmd)
            self.current_js = self.servo.step(self.current_js)
            if self.current_js.velocity is not None:
                self.current_js.velocity = self.current_js.velocity.clamp(-1, 1)
        q_cmd = (
            self.current_js.position.detach().cpu().numpy().reshape(-1).astype(np.float32)
        )
        stats.detail = f"mpc_ok H={h} idx={idx} dq={planned_dq:.4f}"
        return q_cmd, stats

    def step(
        self,
        q_meas: np.ndarray,
        scene_cuboids: list,
        *,
        check_path: bool = False,
        update_scene: bool = False,
    ) -> tuple[np.ndarray, GFStats]:
        """一拍控制：global 跟轨迹 / mpc 局部；并处理失败切换与切回。"""
        q_meas = np.asarray(q_meas, dtype=np.float32).reshape(-1)
        stats = GFStats(
            replan_count=self.replan_count,
            global_fail_streak=self.global_fail_streak,
            mode=self.mode,
        )
        limit = max(1, int(self.global_fail_before_mpc))

        if update_scene:
            t0 = time.time()
            self.update_scene(scene_cuboids)
            stats.scene_ms = (time.time() - t0) * 1000.0

        if self.mode == "global":
            if check_path and self.global_traj is not None:
                _raw_hit, cost = self.remaining_global_blocked()
                thr = float(self.replan_cost_threshold)
                confirm_n = max(1, int(self.replan_confirm_checks))
                cooldown = float(self.replan_cooldown_s)
                significant = float(cost) >= thr
                if significant:
                    self._block_streak += 1
                else:
                    if _raw_hit and float(cost) > 0.0:
                        # 低于阈值：当毛刺，不累计、不重规划
                        pass
                    self._block_streak = 0

                now_t = time.time()
                cooled = (now_t - float(self._last_replan_t)) >= cooldown
                should_replan = (
                    significant
                    and self._block_streak >= confirm_n
                    and cooled
                )
                if significant and not should_replan:
                    reason = []
                    if self._block_streak < confirm_n:
                        reason.append(
                            f"确认 {self._block_streak}/{confirm_n}"
                        )
                    if not cooled:
                        reason.append(
                            f"冷却中 {now_t - float(self._last_replan_t):.2f}/{cooldown:.2f}s"
                        )
                    if self._step_i % 10 == 0:
                        print(
                            f"… 路径代价 cost={cost:.4f}≥{thr:g}，暂不重规划"
                            f"（{', '.join(reason) or '等待'}）"
                        )

                if should_replan:
                    print(
                        f"⚠ 全局路径受阻 cost={cost:.4f} → 重规划"
                        f"（连续失败 {self.global_fail_streak}/{limit}）"
                    )
                    self._block_streak = 0
                    self._last_replan_t = now_t
                    ok, st = self._try_replan_global(
                        q_meas, scene_cuboids, keep_prev=True
                    )
                    stats.plan_ms = st.plan_ms
                    stats.scene_ms += st.scene_ms
                    stats.replan_count = self.replan_count
                    stats.global_fail_streak = self.global_fail_streak
                    if ok:
                        stats.detail = f"global replan ok | {st.detail}"
                        stats.mode = "global"
                        q_cmd = self._advance_global(q_meas)
                        stats.planned_dq = float(
                            np.linalg.norm(
                                q_cmd.astype(np.float64) - q_meas.astype(np.float64)
                            )
                        )
                        self._step_i += 1
                        return q_cmd, stats
                    print(f"全局重规划失败: {st.detail}")
                    if self.global_fail_streak >= limit:
                        self._enter_mpc(
                            q_meas,
                            f"全局连续失败 {self.global_fail_streak} 次",
                        )
                        stats.mode = "mpc"
                        # fall through to MPC this tick
                    else:
                        stats.detail = (
                            f"global replan fail streak={self.global_fail_streak} "
                            f"| hold blocked | {st.detail}"
                        )
                        stats.mode = "global"
                        # 旧剩余轨迹仍被挡住，停在当前关节，避免继续往障碍里跟点。
                        self._step_i += 1
                        return q_meas.astype(np.float32).copy(), stats

            if self.mode == "global":
                q_cmd = self._advance_global(q_meas)
                stats.planned_dq = float(
                    np.linalg.norm(q_cmd.astype(np.float64) - q_meas.astype(np.float64))
                )
                rem = (
                    self.global_traj.remaining
                    if self.global_traj is not None
                    else 0
                )
                stats.detail = f"global follow rem={rem}"
                stats.mode = "global"
                self._step_i += 1
                return q_cmd, stats

        # MPC 模式（含刚从 global 切过来）
        retry_every = max(1, int(self.global_retry_every))
        if self._step_i > 0 and (self._step_i % retry_every == 0):
            print(
                f"MPC 中尝试全局规划（每 {retry_every} 拍）…"
            )
            ok, st = self._try_replan_global(q_meas, scene_cuboids)
            stats.plan_ms = st.plan_ms
            stats.scene_ms += st.scene_ms
            stats.replan_count = self.replan_count
            if ok:
                self._enter_global("MPC 运行中全局成功")
                stats.mode = "global"
                stats.global_fail_streak = 0
                stats.detail = f"switch→global | {st.detail}"
                q_cmd = self._advance_global(q_meas)
                stats.planned_dq = float(
                    np.linalg.norm(q_cmd.astype(np.float64) - q_meas.astype(np.float64))
                )
                self._step_i += 1
                return q_cmd, stats
            # 失败不累加到启动阈值以外：MPC 中失败只打印，streak 可保留
            print(f"MPC 中全局仍失败: {st.detail}")

        q_cmd, mstats = self.mpc_step(q_meas)
        mstats.plan_ms = stats.plan_ms
        mstats.scene_ms = stats.scene_ms
        mstats.replan_count = self.replan_count
        mstats.global_fail_streak = self.global_fail_streak
        mstats.mode = "mpc"
        if mstats.detail:
            mstats.detail = f"mode=mpc | {mstats.detail}"
        self._step_i += 1
        return q_cmd, mstats
