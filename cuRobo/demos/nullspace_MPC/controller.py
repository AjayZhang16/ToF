"""场景2：MPC 任务冗余驻点避障。

主任务：只钉 TCP 的 XYZ（姿态自由，ToolPoseCriteria.track_position）；
次任务：scene_collision / self_collision 在同一优化里推开身体。
姿态自由度 + 1 轴运动学冗余可被碰撞项占用 —— 仍是优化折中，不是雅可比零空间投影。
"""

from __future__ import annotations

import gc
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Protocol

import numpy as np
import torch

BATCH_STEPS = 4
# 按允许的最大单步增量确定帧间检查的分段数。
MIN_CHECK_SEGMENTS = 4
MAX_CHECK_DQ = 0.01  # rad，七关节增量范数


class NullspaceAlgorithm(Protocol):
    """可替换的算法插件。"""

    def reset(self, q: np.ndarray, tcp_pos_b: np.ndarray, tcp_quat_b: np.ndarray) -> None: ...

    update_goal_each_step: bool

    def set_fix_orientation(self, enabled: bool) -> None: ...

    def plan_batch(
        self,
        q_meas: np.ndarray,
        *,
        scene_cuboids: list | None = None,
    ) -> tuple[np.ndarray | None, str]:
        """返回四步独立的 CPU 关节指令，或拒绝整批。"""
        ...


@dataclass(frozen=True)
class _BatchCheck:
    """四步必须全部合格；记录整批峰值及末步误差。"""

    accepted: bool
    pos_err: float
    last_pos_err: float
    rot_err_deg: float | None = None
    last_rot_err_deg: float | None = None

    def errors(self) -> str:
        text = f"tcp_max={self.pos_err*1000:.2f}mm last={self.last_pos_err*1000:.2f}mm"
        if self.rot_err_deg is not None:
            text += f" rot_max={self.rot_err_deg:.3f}° last_rot={self.last_rot_err_deg:.3f}°"
        return text


@dataclass
class MpcNullspaceAlgorithm:
    """MPC：钉 TCP + 碰撞代价做冗余避障。"""

    device: torch.device | str
    robot_yml: str
    floor: object
    max_cuboids: int = 96
    opt_dt: float = 0.03
    # 碰撞软代价激活间隙：球-障碍表面距离 < 该值开始惩罚；
    # 优化会尽量把间隙推回 ≥ 该值（不是硬约束）。
    collision_activation: float = 0.08
    # 仅降低优化器的环境碰撞权重，不改自碰撞和可行性检查。
    scene_collision_weight: float = 1000.0
    # 非终端位姿权重因子：1.0 = 整段 horizon 都按终端同等钉 TCP
    pose_weight_factor: float = 1.0
    # 再把 tool_pose 代价整体放大（默认 yml 位置权 5000，碰撞 10000）
    pose_cost_scale: float = 40.0
    # True：钉位置+姿态；False：只钉 XYZ（姿态自由，留给避障）
    fix_orientation: bool = False
    # 四步中任一步超差，临时压低碰撞权重并重优化一次
    collision_emergency_scale: float = 0.05
    use_cuda_graph: bool = True
    use_graph_seed: bool = False  # 驻点不换目标，一般不需 graph seed
    # 从 MuJoCo 复制的关节范围；后台线程不访问仿真状态。
    joint_bounds: np.ndarray | None = None
    # 末端相对 hold 的允许跟踪误差 [m]；筛选 horizon 取用点
    track_tol: float = 0.0005
    orientation_tol_deg: float = 2.0  # 仅固定姿态时筛选 TCP 最短旋转角
    direct_cmd: bool = True
    soft_dq: float = 0.35
    # True：每批把 MPC goal 设为该批起点的 TCP
    # False：只用 reset 时锁定的 TCP（严格驻点）
    update_goal_each_step: bool = False
    cost_log_every: int = 40  # 首批及每 N 批复算分项，0 关闭

    mpc: object | None = field(default=None, init=False, repr=False)
    servo: object | None = field(default=None, init=False, repr=False)
    joint_names: list[str] = field(default_factory=list, init=False)
    current_js: object | None = field(default=None, init=False, repr=False)
    hold_pos_b: np.ndarray | None = field(default=None, init=False, repr=False)
    hold_quat_b: np.ndarray | None = field(default=None, init=False, repr=False)
    _goal_ok: bool = field(default=False, init=False)
    _step_i: int = field(default=0, init=False)
    _w_live: dict = field(default_factory=dict, init=False, repr=False)
    _w_base: dict = field(default_factory=dict, init=False, repr=False)
    _ee_priority_mode: bool = field(default=False, init=False)

    def _configure_optimizer(self, rollout_configs) -> None:
        """只改优化器配置，在 cuRobo 克隆权重和捕获 CUDA Graph 前设置。"""
        scaled = set()
        for cfg in rollout_configs:
            pose = cfg.cost_cfg.tool_pose_cfg if cfg.cost_cfg is not None else None
            if pose is not None and id(pose) not in scaled:
                # 一个配置可供多个 rollout 使用，不原地反复乘共享张量。
                pose.weight = pose.weight * self.pose_cost_scale
                scaled.add(id(pose))
            if cfg.constraint_cfg is None:
                continue
            scene = cfg.constraint_cfg.scene_collision_cfg
            if scene is not None:
                scene.weight.fill_(self.scene_collision_weight)
                scene.use_sweep = False
                scene.use_sweep_kernel = False
                scene.use_speed_metric = False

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

    def _drop_mpc(self) -> None:
        """释放 MPC，便于切换 use_cuda_graph 后重建。"""
        self.mpc = None
        self.servo = None
        self.current_js = None
        self.joint_names = []
        self._goal_ok = False
        self._w_live.clear()
        self._w_base.clear()
        self._ee_priority_mode = False

    def _recover_cuda(self) -> None:
        gc.collect()
        try:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001
            print(f"[nullspace_mpc] CUDA 同步跳过: {exc}")

    def ensure_loaded(self, q_init: np.ndarray) -> None:
        if self.mpc is not None and self.servo is not None:
            return
        try:
            self._load_mpc(q_init)
        except Exception as exc:  # noqa: BLE001
            self._drop_mpc()
            if not (
                self.use_cuda_graph and self._is_cuda_graph_capture_error(exc)
            ):
                raise
            print(
                f"[nullspace_mpc] CUDA Graph 异常（{exc}），"
                "关闭 use_cuda_graph 后重建求解器重试…"
            )
            self.use_cuda_graph = False
            self._recover_cuda()
            try:
                self._load_mpc(q_init)
            except Exception:
                self._drop_mpc()
                raise

    def _load_mpc(self, q_init: np.ndarray) -> None:
        from curobo.model_predictive_control import (
            ModelPredictiveControl,
            ModelPredictiveControlCfg,
        )
        from curobo.servo import JointTargetServo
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
        dcfg = DeviceCfg(device=device, dtype=torch.float32)
        print("加载 ModelPredictiveControl（零空间/驻点避障）…")
        common = dict(
            robot=str(self.robot_yml),
            scene_model=dict(scene_floor),
            collision_cache=dict(cache),
            device_cfg=dcfg,
            use_cuda_graph=bool(self.use_cuda_graph),
            self_collision_check=True,
            optimization_dt=float(self.opt_dt),
            interpolation_steps=BATCH_STEPS,
            num_seeds=1,
            non_terminal_tool_pose_weight_factor=float(self.pose_weight_factor),
            optimizer_collision_activation_distance=float(self.collision_activation),
        )
        try:
            m_cfg = ModelPredictiveControlCfg.create(
                **common, use_graph_seed=bool(self.use_graph_seed)
            )
        except TypeError:
            common.pop("optimizer_collision_activation_distance", None)
            try:
                m_cfg = ModelPredictiveControlCfg.create(
                    **common, use_graph_seed=bool(self.use_graph_seed)
                )
            except Exception as exc:  # noqa: BLE001
                print(f"MPC cfg 回退: {exc}")
                m_cfg = ModelPredictiveControlCfg.create(
                    **{k: v for k, v in common.items() if k != "use_graph_seed"},
                    use_graph_seed=False,
                )
                self.use_graph_seed = False
        except Exception as exc:  # noqa: BLE001
            print(f"MPC cfg 回退: {exc}")
            common2 = dict(common)
            common2.pop("optimizer_collision_activation_distance", None)
            m_cfg = ModelPredictiveControlCfg.create(
                **{k: v for k, v in common2.items() if k != "use_graph_seed"},
                use_graph_seed=False,
            )
            self.use_graph_seed = False

        self._configure_optimizer(m_cfg.optimizer_rollout_configs)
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
        self._capture_weight_bases()
        self._apply_orientation_mode()
        # setup 会按完整位姿捕获 Graph；切到当前姿态模式后再预热一次。
        poses = self.mpc.compute_kinematics(self.current_js).tool_poses
        warm_pos = poses.position.reshape(-1, 3)[0].detach().cpu().numpy()
        warm_quat = poses.quaternion.reshape(-1, 4)[0].detach().cpu().numpy()
        self.set_goal(warm_pos, warm_quat, use_graph_seed=False)
        self.mpc.reset_robot(self.current_js)
        self.mpc.optimize_action_sequence(self.current_js)
        self.mpc.reset_robot(self.current_js)
        pose_w_info = self._w_live["tool_pose"][0].tolist()
        self._ee_priority_mode = False
        ori_mode = "钉XYZ+姿态" if self.fix_orientation else "钉XYZ（姿态自由）"
        print(
            f"NullspaceMPC ready  joints={self.joint_names}\n"
            f"  主任务={ori_mode}  次任务=scene/self collision\n"
            f"  希望间隙≥{self.collision_activation*100:.0f}cm"
            f"（激活距离={self.collision_activation*100:.0f}cm，软代价）  "
            f"scene_collision_w={self.scene_collision_weight:g}  sweep=off  "
            f"pose_factor={self.pose_weight_factor:g}  pose_scale×{self.pose_cost_scale:g}  "
            f"tool_pose_w={pose_w_info}  opt_dt={self.opt_dt:g}s  "
            f"goal={'每批刷新' if self.update_goal_each_step else '锁定启动 XYZ'}"
        )

    def _set_tool_pose_criteria(self, *, fix_orientation: bool) -> None:
        """切换 ToolPoseCriteria：track_pose / track_position。"""
        assert self.mpc is not None
        from curobo.types import ToolPoseCriteria

        device_cfg = getattr(self.mpc, "device_cfg", None)
        frames = list(self.mpc.tool_frames)
        kwargs = {}
        if device_cfg is not None:
            kwargs["device_cfg"] = device_cfg
        if fix_orientation:
            criteria = {
                frame: ToolPoseCriteria.track_pose(
                    non_terminal_scale=float(self.pose_weight_factor), **kwargs
                )
                for frame in frames
            }
        else:
            criteria = {
                frame: ToolPoseCriteria.track_position(**kwargs) for frame in frames
            }
        if hasattr(self.mpc, "update_tool_pose_criteria"):
            self.mpc.update_tool_pose_criteria(criteria)
        elif hasattr(self.mpc, "enable_tool_pose_tracking"):
            self.mpc.enable_tool_pose_tracking()
            print("[nullspace_mpc] 警告：无 update_tool_pose_criteria，回退为钉位姿")

    def _apply_orientation_mode(self) -> None:
        """按 fix_orientation 更新 criteria 与 tool_pose 姿态权。"""
        if self.mpc is None:
            return
        fix = bool(self.fix_orientation)
        self._set_tool_pose_criteria(fix_orientation=fix)
        for w, base in zip(self._w_live["tool_pose"], self._w_base["tool_pose"]):
            w.view(-1)[1] = base.view(-1)[1] if fix else 0.0

    def set_fix_orientation(self, enabled: bool) -> None:
        """运行时切换是否固定末端姿态。"""
        enabled = bool(enabled)
        if bool(self.fix_orientation) == enabled and self.mpc is not None:
            return
        self.fix_orientation = enabled
        if self.mpc is None:
            return
        self._apply_orientation_mode()
        mode = "固定姿态" if enabled else "姿态自由"
        ori_w = self._w_live["tool_pose"][0].view(-1)[1].item()
        print(f"[nullspace_mpc] 切换 → {mode}  ori_w={ori_w:g}")

    def _capture_weight_bases(self) -> None:
        """保留每个优化项自己的基线，不混入 metrics/auxiliary 的 [1, 1]。"""
        for name in ("tool_pose", "scene_collision", "self_collision"):
            unique = {}
            for rollout in self.mpc.core.optimizer_rollouts:
                for cost in rollout.get_cost_component_by_name(name):
                    for w in (cost._weight, cost.config.weight):
                        unique[w.data_ptr()] = w
            self._w_live[name] = list(unique.values())
            self._w_base[name] = [w.detach().clone() for w in unique.values()]
        if not self._w_live["tool_pose"]:
            raise RuntimeError("MPC 优化器缺少 tool_pose 代价")

    def _apply_weight_mode(self, *, emergency: bool) -> None:
        """从基线恢复；emergency 时临时压低碰撞，优先保末端。"""
        for name in ("scene_collision", "self_collision"):
            bases = self._w_base.get(name, ())
            lives = self._w_live.get(name) or []
            if len(lives) != len(bases):
                continue
            for live, base in zip(lives, bases):
                live.copy_(base)
                if emergency:
                    live.mul_(float(self.collision_emergency_scale))
        self._ee_priority_mode = bool(emergency)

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

    def _goal_tool(self, pos_b, quat_b):
        from curobo.types import GoalToolPose, Pose

        assert self.mpc is not None
        link = self.mpc.tool_frames[0]
        pos = torch.as_tensor(pos_b, dtype=torch.float32, device=self.device).reshape(
            1, 3
        )
        quat = torch.as_tensor(quat_b, dtype=torch.float32, device=self.device).reshape(
            1, 4
        )
        quat = quat / torch.clamp(torch.linalg.norm(quat, dim=-1, keepdim=True), min=1e-8)
        return GoalToolPose.from_poses(
            {link: Pose(position=pos, quaternion=quat)},
            ordered_tool_frames=self.mpc.tool_frames,
            num_goalset=1,
        )

    def set_goal(self, pos_b, quat_b, *, use_graph_seed: bool = False) -> bool:
        assert self.mpc is not None and self.current_js is not None
        goal = self._goal_tool(pos_b, quat_b)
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
                print(f"[nullspace_mpc] graph_seed 回退: {exc}")
        ok = bool(self.mpc.update_goal_tool_poses(goal, run_ik=False))
        self._goal_ok = bool(ok)
        return ok

    def update_scene(self, scene_cuboids: list) -> None:
        if self.mpc is None:
            return
        from obstacles import apply_cuboids_to_checker

        apply_cuboids_to_checker(
            getattr(self.mpc, "scene_collision_checker", None), scene_cuboids
        )

    def _horizon_tcp_errors(self, pos_seq) -> tuple[np.ndarray, np.ndarray | None] | None:
        """一次 FK 求各帧相对 MPC 目标的距离（米）和可选的最短旋转角（度）。"""
        assert self.mpc is not None
        if self.hold_pos_b is None:
            return None
        pos = pos_seq
        if torch.is_tensor(pos):
            # 常见布局 [1, H, dof] 或 [H, dof]
            if pos.ndim == 3:
                qh = pos[0]
            elif pos.ndim == 2:
                qh = pos
            else:
                return None
        else:
            arr = np.asarray(pos, dtype=np.float32)
            if arr.ndim == 3:
                qh = torch.as_tensor(arr[0], device=self.device, dtype=torch.float32)
            elif arr.ndim == 2:
                qh = torch.as_tensor(arr, device=self.device, dtype=torch.float32)
            else:
                return None
        h = int(qh.shape[0])
        if h <= 0:
            return None
        from curobo.types import JointState

        # 注意：不要走 _make_js（会把 [H,dof] view 成一行）
        js = JointState.from_position(qh, joint_names=self.joint_names)
        js.velocity = torch.zeros_like(qh)
        js.acceleration = torch.zeros_like(qh)
        try:
            kin = self.mpc.compute_kinematics(js)
        except Exception as exc:  # noqa: BLE001
            print(f"[nullspace_mpc] horizon FK 失败: {exc}")
            return None
        tp = getattr(kin, "tool_poses", None)
        if tp is None or getattr(tp, "position", None) is None:
            return None
        # 单条轨迹，取与 _goal_tool 一致的第一个工具；兼容 [1,H,L,D] 和 [H,L,D]。
        p = tp.position
        if p.numel() == 0 or p.numel() % (h * 3):
            return None
        tcp = p.reshape(h, -1, 3)[:, 0]
        if self.fix_orientation:
            quat = getattr(tp, "quaternion", None)
            if quat is None or self.hold_quat_b is None or quat.numel() * 3 != p.numel() * 4:
                return None
            tcp = torch.cat((tcp, quat.reshape(h, -1, 4)[:, 0]), dim=-1)
        poses = tcp.detach().cpu().numpy().astype(np.float64)
        distances = np.linalg.norm(poses[:, :3] - self.hold_pos_b, axis=1)
        if poses.shape[1] == 3:
            return distances, None

        # q 和 -q 表示同一姿态；零长度或无效四元数不能通过筛选。
        q = poses[:, 3:]
        target = self.hold_quat_b
        norms = np.linalg.norm(q, axis=1) * np.linalg.norm(target)
        cos_half = np.full(h, np.nan)
        np.divide(np.abs(q @ target), norms, out=cos_half, where=norms > 1e-12)
        angles = np.degrees(2.0 * np.arccos(np.clip(cos_half, 0.0, 1.0)))
        return distances, angles

    def _check_batch(self, commands: np.ndarray) -> _BatchCheck:
        """逐帧检查实际将要下发的指令，不跨过中间的超差帧。"""
        errs = self._horizon_tcp_errors(commands)
        if errs is None:
            return _BatchCheck(False, np.inf, np.inf)
        distances, angles = errs
        valid = np.isfinite(distances) & (distances <= self.track_tol)
        if angles is not None:
            valid &= np.isfinite(angles) & (angles <= self.orientation_tol_deg)
        return _BatchCheck(
            bool(valid.all()), float(distances.max()), float(distances[-1]),
            float(angles.max()) if angles is not None else None,
            float(angles[-1]) if angles is not None else None,
        )

    @torch.no_grad()
    def _scene_penetrations(self, samples: np.ndarray) -> np.ndarray:
        """按采样点、碰撞球查询穿透量，独立于优化器的 8 cm 激活距离和重试权重。"""
        from curobo._src.geom.collision.buffer_collision import CollisionBuffer
        from curobo.types import JointState

        q = torch.as_tensor(samples, dtype=torch.float32, device=self.device)[None]
        js = JointState.from_position(q, joint_names=self.joint_names)
        kin = self.mpc.compute_kinematics(js)
        buf = CollisionBuffer.from_shape(kin.robot_spheres.shape, self.mpc.device_cfg)
        depth = self.mpc.scene_collision_checker.get_sphere_distance(
            state=kin,
            collision_buffer=buf,
            weight=q.new_ones(1),
            activation_distance=q.new_zeros(1),
            sum_distance=False,
        )
        return depth[0].cpu().numpy()

    def _check_interframe(self, q_start: np.ndarray, batch: np.ndarray) -> bool:
        """检查实际限幅后的四段指令，包括从批起点到第一步的运动。"""
        # 固定时序长度，避免 Warp 因每批形状不同而重新编译；偶数分段包含中点。
        segments = max(MIN_CHECK_SEGMENTS, int(np.ceil(self.soft_dq / MAX_CHECK_DQ)))
        segments += segments % 2
        path = np.vstack((q_start, batch))
        samples = np.linspace(
            path[:-1], path[1:], segments, endpoint=False, axis=1, dtype=np.float32
        ).reshape(-1, path.shape[1])
        depth = self._scene_penetrations(np.vstack((samples, path[-1])))
        # 障碍移入手臂时允许脱离，但不允许新增穿透或退出后又压回去。
        return bool(
            np.isfinite(depth).all()
            and np.all(depth <= np.minimum.accumulate(depth, axis=0) + 1e-6)
        )

    @torch.no_grad()
    def _log_costs(self, result, stage: str, check: _BatchCheck) -> None:
        """在切换权重前，用 L-BFGS 线搜索的目标函数复算整段解。"""
        if self.cost_log_every <= 0 or (
            self._step_i != 1 and self._step_i % self.cost_log_every != 0
        ):
            return
        try:
            # metrics_rollout 只用于可行性检查，权重与优化器不同。
            # 单条解复制到线搜索的原批次，避免改变 CUDA Graph 的缓冲区形状。
            rollout = self.mpc.core.optimizer_rollouts[0]
            actions = result.action_buffer.expand(rollout.batch_size, -1, -1).contiguous()
            out = rollout.evaluate_action(actions, use_cuda_graph=False)
            cc = out.costs_and_constraints
            terms = {}
            for group in (cc.costs, cc.constraints, cc.hybrid_costs_constraints):
                for name, value in zip(group.names, group.values):
                    if name == "tool_pose":
                        # cuRobo 按工具交错输出位置、姿态；只统计第一份解。
                        terms["tcp_pos"] = value[0, ..., 0::2].sum()
                        terms["tcp_rot"] = value[0, ..., 1::2].sum()
                    else:
                        terms[name] = value[0].sum()
            terms["total"] = cc.get_sum_cost_and_constraint(sum_horizon=True)[0]
            values = torch.stack(list(terms.values())).tolist()
            detail = " ".join(f"{k}={v:.6g}" for k, v in zip(terms, values))
            scale = self.collision_emergency_scale if self._ee_priority_mode else 1.0
            print(
                f"[mpc_cost] step={self._step_i} stage={stage} "
                f"collision_scale={scale:g} {check.errors()} {detail}"
            )
        except Exception as exc:
            # 兼容没有暴露优化 rollout 的 cuRobo 版本，诊断失败不打断控制。
            self.cost_log_every = 0
            print(f"[mpc_cost] 已停用分项日志：{exc}")

    def reset(
        self, q: np.ndarray, tcp_pos_b: np.ndarray, tcp_quat_b: np.ndarray
    ) -> None:
        self.ensure_loaded(q)
        q = np.asarray(q, dtype=np.float32).reshape(-1)
        self.hold_pos_b = np.asarray(tcp_pos_b, dtype=np.float64).reshape(3).copy()
        self.hold_quat_b = np.asarray(tcp_quat_b, dtype=np.float64).reshape(4).copy()
        self.current_js = self._make_js(q)
        assert self.servo is not None
        self.servo.reset(self.current_js)
        self.mpc.reset_robot(self.current_js)
        self._step_i = 0
        ok = self.set_goal(self.hold_pos_b, self.hold_quat_b, use_graph_seed=False)
        print(
            f"[nullspace_mpc] 锁定 TCP base="
            f"({self.hold_pos_b[0]:.3f},{self.hold_pos_b[1]:.3f},{self.hold_pos_b[2]:.3f}) "
            f"goal={ok}"
        )

    def _spline_start(self):
        """把上一批末状态对齐到 cuRobo 的可控窗口起点。"""
        # B 样条在 command_start_idx 前有一段不受优化变量影响的匀加速段。
        # 反推这段的初值，否则非零速度下每次换批会多前进一个窗口。
        t = self.mpc.trajectory_execution_manager.command_start_idx * self.opt_dt
        js = self.current_js
        return self._make_js(
            js.position - js.velocity * t + 0.5 * js.acceleration * t**2,
            js.velocity - js.acceleration * t,
            js.acceleration,
        )

    def _future_commands(self, result):
        """跳过对齐后的 t=0，取 t=dt..4dt；脱离 CUDA Graph 复用的输出缓冲。"""
        state = getattr(result, "robot_state_sequence", None)
        seq = getattr(state, "joint_state", None)
        pos = getattr(seq, "position", None)
        start = self.mpc.trajectory_execution_manager.command_start_idx + 1
        end = start + BATCH_STEPS
        if pos is None or pos.ndim != 3 or pos.shape[1] < end:
            return None
        if not torch.allclose(pos[:, start - 1], self.current_js.position, atol=1e-6, rtol=0):
            return None
        if self.direct_cmd:
            commands = pos[0, start:end]
            velocity = seq.velocity[:, end - 1].clone() if seq.velocity is not None else None
            acc = seq.acceleration[:, end - 1].clone() if seq.acceleration is not None else None
        else:
            # 按执行顺序预演伺服，重试时仍从同一批起点出发。
            measured = self.current_js
            self.servo.reset(measured)
            rows = []
            for i in range(start, end):
                vel = seq.velocity[:, i] if seq.velocity is not None else None
                self.servo.set_target(self._make_js(pos[:, i], velocity=vel))
                measured = self.servo.step(measured)
                rows.append(measured.position[0].clone())
            commands = torch.stack(rows)
            velocity, acc = measured.velocity, measured.acceleration
        batch = commands.detach().cpu().numpy().copy()
        if not np.isfinite(batch).all():
            return None
        if self.joint_bounds is not None:
            lo, hi = self.joint_bounds.T
            np.clip(batch, lo + 1e-3, hi - 1e-3, out=batch)
        if velocity is not None:
            velocity = velocity.clamp(-2, 2)
        return batch, self._make_js(batch[-1], velocity=velocity, acceleration=acc)

    def plan_batch(
        self,
        q_meas: np.ndarray,
        *,
        scene_cuboids: list | None = None,
    ) -> tuple[np.ndarray | None, str]:
        """单个后台线程独占求解器。q_meas 是本批的起点，即上一批末状态。"""
        try:
            return self._plan_batch_impl(q_meas, scene_cuboids=scene_cuboids)
        except Exception as exc:  # noqa: BLE001
            if not (
                self.use_cuda_graph and self._is_cuda_graph_capture_error(exc)
            ):
                raise
            if self.hold_pos_b is None or self.hold_quat_b is None:
                raise
            print(
                f"[nullspace_mpc] CUDA Graph 异常（{exc}），"
                "关闭 use_cuda_graph 后重建求解器重试…"
            )
            self.use_cuda_graph = False
            self._drop_mpc()
            self._recover_cuda()
            self.reset(q_meas, self.hold_pos_b, self.hold_quat_b)
            return self._plan_batch_impl(q_meas, scene_cuboids=scene_cuboids)

    def _plan_batch_impl(
        self,
        q_meas: np.ndarray,
        *,
        scene_cuboids: list | None = None,
    ) -> tuple[np.ndarray | None, str]:
        assert self.mpc is not None and self.servo is not None
        q_meas = np.asarray(q_meas, dtype=np.float32).reshape(-1)
        self._step_i += 1

        if scene_cuboids is not None:
            self.update_scene(scene_cuboids)

        self.current_js = self._make_js(
            q_meas, self.current_js.velocity, self.current_js.acceleration
        )
        if self.update_goal_each_step:
            # 预取时仿真尚未走到批末，目标须按预测起点计算。
            poses = self.mpc.compute_kinematics(self.current_js).tool_poses
            self.hold_pos_b = poses.position.reshape(-1, 3)[0].cpu().numpy().copy()
            self.hold_quat_b = poses.quaternion.reshape(-1, 4)[0].cpu().numpy().copy()
        if self.update_goal_each_step or not self._goal_ok:
            self.set_goal(self.hold_pos_b, self.hold_quat_b, use_graph_seed=False)

        spline_start = self._spline_start()
        mpc_ms = 0.0
        for stage in ("initial", "retry"):
            if stage == "retry":
                self._apply_weight_mode(emergency=True)
            try:
                t0 = time.perf_counter()
                result = self.mpc.optimize_action_sequence(spline_start)
                mpc_ms += (time.perf_counter() - t0) * 1000.0
                candidate = self._future_commands(result)
                if candidate is None:
                    reason = "missing or invalid trajectory"
                    break
                batch, terminal = candidate
                check = self._check_batch(batch)
                self._log_costs(result, stage, check)
                reason = f"{check.errors()} tol={self.track_tol*1000:g}mm"
                if self.fix_orientation:
                    reason += f" rot_tol={self.orientation_tol_deg:g}°"
                if not check.accepted:
                    continue
                dq = np.diff(batch, axis=0, prepend=q_meas[None])
                peak = float(np.linalg.norm(dq, axis=1).max())
                if peak > self.soft_dq:
                    reason = f"soft_skip dq_max={peak:.4f}"
                    break
                if not self._check_interframe(q_meas, batch):
                    # 碰撞拒绝不走降低碰撞权重的重试，下一拍按最新场景重新规划。
                    reason = "interframe_collision"
                    break
                self.current_js = terminal
                return batch, (
                    f"mpc={mpc_ms:.0f}ms batch={self._step_i} stage={stage} "
                    f"dq_max={peak:.5f} {reason}"
                )
            finally:
                if stage == "retry":
                    self._apply_weight_mode(emergency=False)
        self.current_js = self._make_js(q_meas)
        self.servo.reset(self.current_js)
        self.mpc.reset_robot(self.current_js)
        return None, f"mpc={mpc_ms:.0f}ms replan_next_tick batch={self._step_i} {reason}"


def _solve_batch(
    algorithm: NullspaceAlgorithm, q: np.ndarray, scene: list | None, reset_args,
):
    """仅在同一个工作线程里初始化、重置和调用 MPC。"""
    if reset_args is not None:
        pos, quat, fix, refresh = reset_args
        algorithm.update_goal_each_step = refresh
        algorithm.set_fix_orientation(fix)
        algorithm.reset(q, pos, quat)
    return algorithm.plan_batch(q, scene_cuboids=scene)


@dataclass
class NullspaceHoldController:
    """主线程消费指令。异步模式预取下一批；live_shell 同步模式每拍等一批、只执行一步。"""

    device: str = "cuda:0"
    robot_yml: str = ""
    refresh_tcp_goal_each_step: bool = False
    fix_orientation: bool = False
    algorithm: NullspaceAlgorithm | None = None

    active: bool = field(default=False, init=False)
    hold_tcp_pos_b: np.ndarray | None = field(default=None, init=False)
    hold_tcp_quat_b: np.ndarray | None = field(default=None, init=False)
    _step_i: int = field(default=0, init=False)
    _detail: str = field(default="", init=False)
    _commands: deque = field(default_factory=deque, init=False)
    _pending: Future | None = field(default=None, init=False)
    _worker: ThreadPoolExecutor = field(
        default_factory=lambda: ThreadPoolExecutor(max_workers=1, thread_name_prefix="demo2-mpc"),
        init=False,
    )

    def _submit(self, q, scene, *, reset=False) -> None:
        assert self._pending is None and self.algorithm is not None
        reset_args = None
        if reset:
            reset_args = (
                self.hold_tcp_pos_b.copy(), self.hold_tcp_quat_b.copy(),
                self.fix_orientation, self.refresh_tcp_goal_each_step,
            )
        self._pending = self._worker.submit(
            _solve_batch, self.algorithm, q.copy(), deepcopy(scene), reset_args
        )

    def start(
        self,
        q: np.ndarray,
        tcp_pos_b: np.ndarray,
        tcp_quat_b: np.ndarray,
        scene_cuboids: list | None = None,
    ) -> tuple[bool, str]:
        self.stop()
        q = np.asarray(q, dtype=np.float32).reshape(-1)
        self.hold_tcp_pos_b = np.asarray(tcp_pos_b, dtype=np.float64).reshape(3).copy()
        self.hold_tcp_quat_b = np.asarray(tcp_quat_b, dtype=np.float64).reshape(4).copy()
        self.active = True
        self._step_i = 0
        if self.algorithm is not None:
            self._submit(q, scene_cuboids, reset=True)
            self._detail = "MPC 四步缓存，等待首批"
        else:
            self._detail = "algorithm=stub（关节保持）"
        return True, self._detail

    def stop(self) -> None:
        self.active = False
        self._commands.clear()
        if self._pending is not None:
            # 已经在算的任务不能强行中断；丢弃引用，下一次 reset 与它串行。
            self._pending.cancel()
            self._pending = None
        self._detail = "stopped"

    def close(self) -> None:
        self.stop()
        self._worker.shutdown(wait=True, cancel_futures=True)

    def step(
        self,
        q_meas: np.ndarray,
        tcp_pos_b: np.ndarray | None = None,
        tcp_quat_b: np.ndarray | None = None,
        *,
        scene_cuboids: list | None = None,
        sync: bool = False,
    ) -> tuple[np.ndarray | None, str]:
        """到期时最多弹出一步；(None, '') 表示仍在计算，下一轮立即轮询。

        sync=True：等本批算完，只执行第一步，丢掉预取，下一拍用新障碍重算。
        """
        q_meas = np.asarray(q_meas, dtype=np.float32).reshape(-1)
        if not self.active:
            return None, "idle"
        if self.algorithm is None:
            self._step_i += 1
            return q_meas.copy(), f"stub hold step={self._step_i}"
        if sync:
            self._commands.clear()
            if self._pending is None:
                self._submit(q_meas, scene_cuboids)
            batch, self._detail = self._pending.result()
            self._pending = None
            if batch is None:
                return None, self._detail
            if batch.shape != (BATCH_STEPS, q_meas.size):
                raise ValueError(f"MPC 指令批次尺寸错误: {batch.shape}")
            self._step_i += 1
            return np.asarray(batch[0], dtype=np.float32).reshape(-1), self._detail
        if not self._commands:
            assert self._pending is not None
            if not self._pending.done():
                return None, ""
            batch, self._detail = self._pending.result()
            self._pending = None
            if batch is None:
                self._submit(q_meas, scene_cuboids)
                return None, self._detail
            if batch.shape != (BATCH_STEPS, q_meas.size):
                raise ValueError(f"MPC 指令批次尺寸错误: {batch.shape}")
            self._commands.extend(batch)
            self._submit(batch[-1], scene_cuboids)
        self._step_i += 1
        return self._commands.popleft(), self._detail
