"""官方风格 Hybrid：MotionPlanner 全局轨迹 + MPC 局部跟踪 + JointTargetServo。

对应 cuRobo 文档思路（v0.7.6 MPC 页）：
  - MPC 只做局部优化，易在障碍后卡住
  - 用 MotionGen/MotionPlanner 生成全局轨迹
  - 执行用 MPC 对最终笛卡尔目标做反应式跟踪，并随 ToF 更新障碍
  - 若全局剩余路径被新障碍挡住 → 受控停 → MotionPlanner 重规划 → MPC graph_seed 重启
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class HybridStats:
    plan_ms: float = 0.0
    mpc_ms: float = 0.0
    scene_ms: float = 0.0
    n_cuboids: int = 0
    n_pts: int = 0
    tcp_err: float = 0.0
    planned_dq: float = 0.0
    replan_count: int = 0
    skipped: bool = False
    detail: str = ""


@dataclass
class HybridController:
    """MotionPlanner（全局）+ ModelPredictiveControl（局部）+ JointTargetServo。"""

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
    # action_sequence 已是 trim 后的近端命令窗；-1=窗末端（有位移），0=窗首（部分配置≈当前、几乎不动）
    cmd_index: int = -1
    direct_cmd: bool = True  # True：像官方一样直接采用 MPC 指令；False：再经 Servo

    planner: object | None = field(default=None, init=False, repr=False)
    mpc: object | None = field(default=None, init=False, repr=False)
    servo: object | None = field(default=None, init=False, repr=False)
    joint_names: list[str] = field(default_factory=list, init=False)
    current_js: object | None = field(default=None, init=False, repr=False)
    global_traj: object | None = field(default=None, init=False, repr=False)
    goal_pos_b: np.ndarray | None = field(default=None, init=False, repr=False)
    goal_quat_b: np.ndarray | None = field(default=None, init=False, repr=False)
    replan_count: int = field(default=0, init=False)
    _traj_checker: object | None = field(default=None, init=False, repr=False)
    _goal_ok: bool = field(default=False, init=False)
    _soft_last_t: float = field(default=-1e9, init=False)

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

        print("加载 MotionPlanner（全局）…")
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

        print("加载 ModelPredictiveControl（局部）…")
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
            m_cfg = ModelPredictiveControlCfg.create(
                **common, use_graph_seed=gs
            )
        except TypeError:
            common.pop("optimizer_collision_activation_distance", None)
            try:
                m_cfg = ModelPredictiveControlCfg.create(
                    **common, use_graph_seed=gs
                )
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
                    **{
                        k: v
                        for k, v in common2.items()
                        if k != "use_graph_seed"
                    },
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

        # 用 MotionPlanner 的 checker 做剩余全局轨迹碰撞检查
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
            f"Hybrid ready  joints={self.joint_names}\n"
            f"  全局=MotionPlanner  局部=MPC+JointTargetServo\n"
            f"  plan_act={self.plan_activation*100:.1f}cm  "
            f"check_act={self.check_activation*100:.1f}cm  "
            f"opt_dt={self.opt_dt:g}s  graph_seed={self.use_graph_seed}"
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
        """增量灌场景到 planner / MPC（固定 slot 名，避免 clear+全量 load）。"""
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

    def plan_global(self, q: np.ndarray, pos_b, quat_b) -> tuple[bool, str, float]:
        """MotionPlanner 全局规划，成功则缓存轨迹供监控。"""
        from planner_exec import ReplanController

        assert self.planner is not None and self._traj_checker is not None
        # 复用 ReplanController.plan 提取插值轨迹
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
        traj, detail, ms = helper.plan(
            q,
            pos_b,
            quat_b,
            max_attempts=int(self.plan_attempts),
            enable_trajopt=True,
            enable_graph_attempt=1,
        )
        self.global_traj = traj
        if traj is not None:
            traj.index = 0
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
                    return True
            except Exception as exc:  # noqa: BLE001
                print(f"graph_seed 回退: {exc}")
        ok = bool(self.mpc.update_goal_tool_poses(goal, run_ik=False))
        self._goal_ok = bool(ok)
        return ok

    def start(
        self, q: np.ndarray, pos_b, quat_b, scene_cuboids: list
    ) -> tuple[bool, HybridStats]:
        """全局规划 + 播种 MPC。"""
        self.ensure_loaded(q)
        stats = HybridStats()
        t0 = time.time()
        self.update_scene(scene_cuboids, reset_graph=True)
        stats.scene_ms = (time.time() - t0) * 1000.0
        self.goal_pos_b = np.asarray(pos_b, dtype=np.float64).reshape(3)
        self.goal_quat_b = np.asarray(quat_b, dtype=np.float64).reshape(4)
        self.replan_count = 0

        q = np.asarray(q, dtype=np.float32).reshape(-1)
        self.current_js = self._make_js(q)
        self.servo.reset(self.current_js)

        ok, detail, ms = self.plan_global(q, pos_b, quat_b)
        stats.plan_ms = ms
        stats.detail = detail
        if not ok:
            return False, stats

        ok_g = self.set_mpc_goal(pos_b, quat_b, use_graph_seed=True)
        if not ok_g:
            stats.detail += " | MPC goal seed fail"
            return False, stats
        stats.detail += " | MPC seeded"
        return True, stats

    def remaining_global_blocked(self) -> tuple[bool, float]:
        if self.global_traj is None or self._traj_checker is None:
            return False, 0.0
        # 用当前关节对齐轨迹进度：找最近路点
        if self.current_js is not None:
            q = (
                self.current_js.position.detach()
                .cpu()
                .numpy()
                .reshape(1, -1)
                .astype(np.float32)
            )
            d = np.linalg.norm(self.global_traj.position - q, axis=1)
            self.global_traj.index = int(np.argmin(d))
        return self._traj_checker.remaining_collides(self.global_traj)

    def replan(
        self, q: np.ndarray, scene_cuboids: list
    ) -> tuple[bool, HybridStats]:
        assert self.goal_pos_b is not None and self.goal_quat_b is not None
        self.replan_count += 1
        stats = HybridStats(replan_count=self.replan_count)
        t0 = time.time()
        self.update_scene(scene_cuboids, reset_graph=True)
        stats.scene_ms = (time.time() - t0) * 1000.0
        q = np.asarray(q, dtype=np.float32).reshape(-1)
        self.current_js = self._make_js(q)
        if self.current_js.velocity is not None:
            self.current_js.velocity.zero_()
        self.servo.reset(self.current_js)
        ok, detail, ms = self.plan_global(q, self.goal_pos_b, self.goal_quat_b)
        stats.plan_ms = ms
        stats.detail = detail
        if not ok:
            return False, stats
        ok_g = self.set_mpc_goal(
            self.goal_pos_b, self.goal_quat_b, use_graph_seed=True
        )
        stats.detail += " | MPC reseeded" if ok_g else " | MPC reseed fail"
        return ok_g, stats

    def soft_reseed(self, q: np.ndarray, reason: str = "") -> float:
        """零速 + graph_seed 软重启（抑制剧烈步进后的甩臂）。"""
        assert self.mpc is not None and self.servo is not None
        q = np.asarray(q, dtype=np.float32).reshape(-1)
        self.current_js = self._make_js(q)
        if self.current_js.velocity is not None:
            self.current_js.velocity.zero_()
        self.servo.reset(self.current_js)
        t0 = time.time()
        if self.goal_pos_b is not None and self.goal_quat_b is not None:
            self.set_mpc_goal(
                self.goal_pos_b, self.goal_quat_b, use_graph_seed=True
            )
        self._soft_last_t = time.time()
        if reason:
            print(f"软重启: {reason}")
        return (time.time() - t0) * 1000.0

    def mpc_step(self, q_meas: np.ndarray) -> tuple[np.ndarray, HybridStats]:
        """一步局部 MPC：从 trim 后的近端命令窗取指令。

        action_sequence 不是全 horizon，而是 [command_start, command_end) 短窗。
        窗首（index=0）在非 B 样条或 start_idx=0 时≈当前构型 → 看起来“不动”；
        默认取窗末（-1），与 live_mpc_pointcloud 一致，仍是近端而非全轨迹末端。
        """
        assert self.mpc is not None and self.servo is not None
        stats = HybridStats(replan_count=self.replan_count)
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
        q0 = pos[:, 0, :].detach().cpu().numpy().reshape(-1).astype(np.float64)
        planned_dq = float(np.linalg.norm(q_cmd_raw - q_meas.astype(np.float64)))
        dq0 = float(np.linalg.norm(q0 - q_meas.astype(np.float64)))
        stats.planned_dq = planned_dq

        if (
            planned_dq > float(self.soft_dq)
            and (time.time() - float(self._soft_last_t)) >= float(self.soft_cooldown_s)
        ):
            self.soft_reseed(q_meas, reason=f"violent dq={planned_dq:.4f}")
            stats.skipped = True
            stats.detail = f"soft_skip dq={planned_dq:.3f}"
            return q_meas, stats

        if bool(self.direct_cmd):
            # 官方：command = result.action; start_state = command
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
        stats.detail = f"mpc_ok H={h} idx={idx} dq0={dq0:.4f} dq={planned_dq:.4f}"
        return q_cmd, stats
