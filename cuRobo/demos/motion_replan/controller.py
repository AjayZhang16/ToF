"""场景1：MotionPlanner 全轨迹 + 受阻减速后同目标重规划。

策略：
  1) 规划到目标的完整关节轨迹并开环回放
  2) 周期性检查剩余路点；挡住则受控减速
  3) 以实际关节状态为起点，对同一目标再规划，直到到达或重试次数用尽
不切换 MPC。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch

from planner_exec import JointTrajectory, ReplanController, controlled_stop


@dataclass
class MotionReplanStats:
    plan_ms: float = 0.0
    replan_count: int = 0
    traj_index: int = 0
    traj_len: int = 0
    blocked: bool = False
    cost: float = 0.0
    done: bool = False
    detail: str = ""


@dataclass
class MotionReplanController:
    device: torch.device | str
    robot_yml: str
    floor: object
    max_cuboids: int = 96
    plan_activation: float = 0.03
    check_activation: float = 0.01
    check_stride: int = 4
    check_max_pts: int = 48
    plan_attempts: int = 4
    enable_trajopt: bool = True
    use_cuda_graph: bool = True
    max_replans: int = 8
    check_every: int = 3
    stop_steps: int = 16
    stop_decay: float = 0.72
    replan_path_tol: float = 0.12
    replan_reverse_slack: float = 0.06

    planner: object | None = field(default=None, init=False, repr=False)
    checker: ReplanController | None = field(default=None, init=False, repr=False)
    traj: JointTrajectory | None = field(default=None, init=False, repr=False)
    replan_count: int = field(default=0, init=False)
    _step_i: int = field(default=0, init=False)
    _goal_pos_b: np.ndarray | None = field(default=None, init=False, repr=False)
    _goal_quat_b: np.ndarray | None = field(default=None, init=False, repr=False)

    def ensure_loaded(self, q_init: np.ndarray) -> None:
        if self.planner is not None:
            return
        from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
        from curobo.types import DeviceCfg

        device = (
            self.device
            if isinstance(self.device, torch.device)
            else torch.device(str(self.device))
        )
        self.device = device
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
        print("加载 MotionPlanner（全局规划重试）…")
        cfg = MotionPlannerCfg.create(
            robot=str(self.robot_yml),
            scene_model=dict(scene_floor),
            collision_cache=dict(cache),
            device_cfg=DeviceCfg(device=device, dtype=torch.float32),
            use_cuda_graph=bool(self.use_cuda_graph),
            self_collision_check=True,
            graph_planner_algorithm="rrt",
            enable_trajopt=bool(self.enable_trajopt),
            optimizer_collision_activation_distance=float(self.plan_activation),
        )
        planner = MotionPlanner(cfg)
        try:
            planner.warmup(enable_graph=True, num_warmup_iterations=2)
        except Exception as exc:  # noqa: BLE001
            print(f"MotionPlanner.warmup 跳过: {exc}")
        self.planner = planner
        self.checker = ReplanController(
            planner=planner,
            joint_names=list(planner.joint_names),
            device=device,
            floor=self.floor,
            max_cuboids=int(self.max_cuboids),
            check_stride=int(self.check_stride),
            check_max_pts=int(self.check_max_pts),
            collision_activation=float(self.check_activation),
        )
        try:
            self.checker.warmup_collision_check(q_init)
        except Exception as exc:  # noqa: BLE001
            print(f"碰撞预热跳过: {exc}")
        print(
            f"碰撞裕度: 规划激活={self.plan_activation*100:.1f}cm  "
            f"执行检查={self.check_activation*100:.1f}cm  "
            f"max_replans={self.max_replans}"
        )

    def update_scene(self, scene_cuboids: list) -> None:
        if self.checker is None:
            return
        self.checker.update_scene(scene_cuboids)

    def plan_from(
        self,
        q: np.ndarray,
        pos_b,
        quat_b,
        scene_cuboids: list,
        *,
        keep_prev: bool = False,
    ) -> tuple[bool, MotionReplanStats]:
        stats = MotionReplanStats(replan_count=self.replan_count)
        self.ensure_loaded(q)
        assert self.checker is not None
        self.update_scene(scene_cuboids)
        self._goal_pos_b = np.asarray(pos_b, dtype=np.float64).reshape(3).copy()
        self._goal_quat_b = np.asarray(quat_b, dtype=np.float64).reshape(4).copy()
        prev = self.traj if keep_prev else None
        if prev is not None and len(prev.position):
            q_now = np.asarray(q, dtype=np.float32).reshape(1, -1)
            d = np.linalg.norm(prev.position - q_now, axis=1)
            prev.index = int(np.argmin(d))
        traj, detail, ms = self.checker.plan(
            np.asarray(q, dtype=np.float32).reshape(-1),
            self._goal_pos_b,
            self._goal_quat_b,
            max_attempts=int(self.plan_attempts),
            enable_trajopt=bool(self.enable_trajopt),
            prev_traj=prev,
            path_tol=float(self.replan_path_tol),
            reverse_slack=float(self.replan_reverse_slack),
        )
        stats.plan_ms = float(ms)
        stats.detail = detail
        if traj is None:
            if not keep_prev:
                self.traj = None
            return False, stats
        self.traj = traj
        self._step_i = 0
        stats.traj_len = len(traj.position)
        stats.detail = f"{detail}  {ms:.0f}ms"
        return True, stats

    def start(
        self, q: np.ndarray, pos_b, quat_b, scene_cuboids: list
    ) -> tuple[bool, MotionReplanStats]:
        self.replan_count = 0
        return self.plan_from(q, pos_b, quat_b, scene_cuboids)

    def remaining_blocked(self) -> tuple[bool, float]:
        if self.traj is None or self.checker is None:
            return False, 0.0
        return self.checker.remaining_collides(self.traj)

    def replan_after_block(
        self,
        q: np.ndarray,
        v: np.ndarray,
        scene_cuboids: list,
        *,
        write_fn,
        exec_dt: float,
    ) -> tuple[bool, MotionReplanStats]:
        stats = MotionReplanStats(blocked=True, replan_count=self.replan_count)
        q_stop, _v_stop = controlled_stop(
            q,
            v,
            write_fn=write_fn,
            steps=int(self.stop_steps),
            dt=float(exec_dt),
            decay=float(self.stop_decay),
        )
        self.replan_count += 1
        stats.replan_count = self.replan_count
        if self.replan_count > int(self.max_replans):
            self.traj = None
            stats.done = True
            stats.detail = f"重规划超过 {self.max_replans} 次"
            return False, stats
        if self._goal_pos_b is None or self._goal_quat_b is None:
            stats.detail = "无锁定目标"
            return False, stats
        old = self.traj
        ok, plan_st = self.plan_from(
            q_stop,
            self._goal_pos_b,
            self._goal_quat_b,
            scene_cuboids,
            keep_prev=True,
        )
        plan_st.blocked = True
        plan_st.replan_count = self.replan_count
        if not ok:
            self.traj = old
            plan_st.detail = f"重规划 #{self.replan_count} 未采用: {plan_st.detail}"
            return False, plan_st
        plan_st.detail = f"重规划 #{self.replan_count}: {plan_st.detail}"
        return ok, plan_st

    def step_waypoint(self) -> tuple[np.ndarray | None, MotionReplanStats]:
        stats = MotionReplanStats(replan_count=self.replan_count)
        if self.traj is None:
            stats.done = True
            stats.detail = "无轨迹"
            return None, stats
        q_cmd = self.traj.advance()
        self._step_i += 1
        stats.traj_index = int(self.traj.index)
        stats.traj_len = len(self.traj.position)
        if q_cmd is None:
            stats.done = True
            stats.detail = "轨迹播完"
            self.traj = None
            return None, stats
        stats.detail = f"执行 {stats.traj_index}/{stats.traj_len}"
        return np.asarray(q_cmd, dtype=np.float32).reshape(-1), stats

    def should_check(self) -> bool:
        return self._step_i % max(1, int(self.check_every)) == 0
