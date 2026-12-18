"""MotionPlanner 全轨迹规划、剩余段碰撞检查、受控减速、同目标重规划。"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch


@dataclass
class JointTrajectory:
    """插值后的关节轨迹（位置为主）。"""

    position: np.ndarray  # (T, dof) float32
    velocity: np.ndarray | None = None  # (T, dof)
    dt: float = 0.02
    index: int = 0
    source: str = ""

    @property
    def remaining(self) -> int:
        return max(0, len(self.position) - self.index)

    def done(self) -> bool:
        return self.index >= len(self.position)

    def peek(self) -> np.ndarray | None:
        if self.done():
            return None
        return self.position[self.index]

    def advance(self) -> np.ndarray | None:
        q = self.peek()
        if q is not None:
            self.index += 1
        return q

    def remaining_positions(
        self, *, stride: int = 1, max_pts: int = 64, pad: bool = True
    ) -> np.ndarray:
        """抽取剩余路点。pad=True 时固定长度为 max_pts（不足则重复最后一点）。"""
        dof = int(self.position.shape[1])
        max_pts = max(1, int(max_pts))
        if self.done():
            return np.zeros((0, dof), np.float32)
        pts = self.position[self.index :: max(1, int(stride))]
        if len(pts) > max_pts:
            idx = np.linspace(0, len(pts) - 1, max_pts).astype(np.int64)
            pts = pts[idx]
        pts = pts.astype(np.float32, copy=False)
        if pad and len(pts) < max_pts:
            last = pts[-1]
            pts = np.concatenate(
                [pts, np.repeat(last.reshape(1, -1), max_pts - len(pts), axis=0)],
                axis=0,
            )
        return pts


def _subsample_rows(pts: np.ndarray, max_pts: int) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float32)
    if pts.ndim != 2 or len(pts) <= max_pts:
        return pts
    idx = np.linspace(0, len(pts) - 1, max(2, int(max_pts))).astype(np.int64)
    return pts[idx]


def evaluate_replan_similarity(
    old_tcp: np.ndarray,
    new_tcp: np.ndarray,
    goal_pos: np.ndarray,
    *,
    path_tol: float = 0.12,
    reverse_slack: float = 0.06,
) -> tuple[bool, str]:
    """重规划轨迹须贴近原剩余路径，且不能明显远离目标。"""
    old_tcp = np.asarray(old_tcp, dtype=np.float64).reshape(-1, 3)
    new_tcp = np.asarray(new_tcp, dtype=np.float64).reshape(-1, 3)
    goal = np.asarray(goal_pos, dtype=np.float64).reshape(3)
    if len(new_tcp) == 0:
        return False, "empty_new"
    d_new = np.linalg.norm(new_tcp - goal[None, :], axis=1)
    d0 = float(d_new[0])
    d_max = float(d_new.max())
    slack = max(0.0, float(reverse_slack))
    if d_max > d0 + slack:
        return (
            False,
            f"reverse d_max={d_max*1000:.0f}mm d0={d0*1000:.0f}mm "
            f"slack={slack*1000:.0f}mm",
        )
    tol = float(path_tol)
    if len(old_tcp) >= 2 and tol > 0.0:
        dist = np.linalg.norm(new_tcp[:, None, :] - old_tcp[None, :, :], axis=2)
        nn_max = float(dist.min(axis=1).max())
        if nn_max > tol:
            return False, f"deviate nn_max={nn_max*1000:.0f}mm tol={tol*1000:.0f}mm"
    return True, "ok"


@dataclass
class ReplanController:
    planner: object
    joint_names: list[str]
    device: torch.device
    floor: object
    max_cuboids: int = 48
    check_stride: int = 4
    check_max_pts: int = 48
    collision_activation: float = 0.0
    _weight: torch.Tensor = field(init=False, repr=False)
    _act: torch.Tensor = field(init=False, repr=False)
    _buffer: object | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self._weight = torch.ones(1, device=self.device, dtype=torch.float32)
        self._act = torch.full(
            (1,),
            float(self.collision_activation),
            device=self.device,
            dtype=torch.float32,
        )

    def make_js(self, q: np.ndarray, velocity: np.ndarray | None = None):
        from curobo.types import JointState

        pos = torch.as_tensor(q, device=self.device, dtype=torch.float32).view(1, -1)
        js = JointState.from_position(pos, joint_names=self.joint_names)
        js.velocity = (
            torch.zeros_like(pos)
            if velocity is None
            else torch.as_tensor(velocity, device=self.device, dtype=torch.float32).view(
                1, -1
            )
        )
        js.acceleration = torch.zeros_like(pos)
        return js

    def goal_from_tcp(self, pos_b, quat_b):
        from curobo.types import GoalToolPose, Pose

        link = self.planner.tool_frames[0]
        pos = torch.as_tensor(pos_b, dtype=torch.float32, device=self.device).reshape(1, 3)
        quat = torch.as_tensor(quat_b, dtype=torch.float32, device=self.device).reshape(1, 4)
        quat = quat / torch.clamp(torch.linalg.norm(quat, dim=-1, keepdim=True), min=1e-8)
        return GoalToolPose.from_poses(
            {link: Pose(position=pos, quaternion=quat)},
            ordered_tool_frames=self.planner.tool_frames,
            num_goalset=1,
        )

    def update_scene(self, scene_cuboids: list, *, reset_graph: bool = True) -> None:
        from obstacles import apply_cuboids_to_checker

        apply_cuboids_to_checker(
            self.planner.scene_collision_checker, scene_cuboids
        )
        if reset_graph:
            gp = getattr(self.planner, "graph_planner", None)
            if gp is not None:
                try:
                    gp.reset_buffer()
                except Exception:  # noqa: BLE001
                    pass

    def _sphere_collision_cost(self, q: np.ndarray) -> float:
        """单姿态机身球体与当前场景障碍的最大碰撞代价。"""
        from curobo._src.geom.collision.buffer_collision import CollisionBuffer
        from curobo.types import DeviceCfg, JointState

        pos = torch.as_tensor(q, device=self.device, dtype=torch.float32).view(1, -1)
        js = JointState.from_position(pos, joint_names=self.joint_names)
        js.velocity = torch.zeros_like(pos)
        js.acceleration = torch.zeros_like(pos)
        spheres = self.planner.compute_kinematics(js).robot_spheres
        if spheres.ndim == 2:
            spheres = spheres.view(1, 1, spheres.shape[0], spheres.shape[1])
        elif spheres.ndim == 3:
            spheres = spheres.unsqueeze(0)
        elif spheres.ndim == 4 and spheres.shape[0] != 1 and spheres.shape[1] == 1:
            spheres = spheres.permute(1, 0, 2, 3).contiguous()
        elif spheres.ndim == 4 and spheres.shape[0] != 1:
            spheres = spheres.reshape(1, -1, spheres.shape[-2], spheres.shape[-1])
        else:
            if spheres.ndim != 4:
                return 0.0
        buf = CollisionBuffer.from_shape(
            spheres.shape, DeviceCfg(device=self.device, dtype=torch.float32)
        )
        cost = self.planner.scene_collision_checker.get_sphere_distance_raw(
            query_spheres=spheres,
            collision_buffer=buf,
            weight=self._weight,
            activation_distance=self._act,
            sum_distance=True,
        )
        return float(cost.max().detach().cpu())

    @staticmethod
    def _fmt_tensor(t, *, scale: float = 1.0, unit: str = "") -> str:
        if t is None:
            return "None"
        try:
            arr = t.detach().float().reshape(-1).cpu().numpy()
        except Exception:  # noqa: BLE001
            return str(t)
        if arr.size == 0:
            return "[]"
        lo, hi = float(arr.min()) * scale, float(arr.max()) * scale
        mean = float(arr.mean()) * scale
        return f"min={lo:.4g} max={hi:.4g} mean={mean:.4g}{unit}"

    def _constraint_summary(self, metrics) -> list[str]:
        lines: list[str] = []
        if metrics is None:
            return lines
        cc = getattr(metrics, "costs_and_constraints", None)
        if cc is None:
            return lines
        for bucket_name in ("constraints", "hybrid_costs_constraints"):
            bucket = getattr(cc, bucket_name, None)
            if bucket is None:
                continue
            names = getattr(bucket, "names", None) or []
            values = getattr(bucket, "values", None) or []
            for name, val in zip(names, values):
                try:
                    mx = float(val.max().detach().cpu())
                except Exception:  # noqa: BLE001
                    continue
                if mx <= 1e-6:
                    continue
                lines.append(f"{bucket_name}.{name} max={mx:.4g}")
        return lines

    def diagnose_plan_failure(
        self,
        q_start: np.ndarray,
        pos_b,
        quat_b,
        result,
    ) -> str:
        """汇总 IK / 起点碰撞 / TrajOpt 误差与约束，便于定位失败原因。"""
        parts: list[str] = []
        pos_b = np.asarray(pos_b, dtype=np.float64).reshape(3)
        quat_b = np.asarray(quat_b, dtype=np.float64).reshape(4)
        parts.append(
            f"goal_b pos=({pos_b[0]:.3f},{pos_b[1]:.3f},{pos_b[2]:.3f}) "
            f"quat=({quat_b[0]:.3f},{quat_b[1]:.3f},{quat_b[2]:.3f},{quat_b[3]:.3f})"
        )
        q_start = np.asarray(q_start, dtype=np.float32).reshape(-1)
        parts.append("q_start=[" + ",".join(f"{x:.3f}" for x in q_start.tolist()) + "]")

        try:
            start_cost = self._sphere_collision_cost(q_start)
            parts.append(f"start_collision_cost={start_cost:.4g}")
        except Exception as exc:  # noqa: BLE001
            parts.append(f"start_collision_cost=err({exc})")

        # 当前 TCP（基座系）→ 目标距离
        try:
            kin = self.planner.compute_kinematics(self.make_js(q_start))
            tcp_p = kin.tool_poses.position.reshape(-1, 3)[0].detach().cpu().numpy()
            d = float(np.linalg.norm(tcp_p - pos_b))
            parts.append(
                f"tcp_now=({tcp_p[0]:.3f},{tcp_p[1]:.3f},{tcp_p[2]:.3f}) "
                f"delta={d*1000:.1f}mm"
            )
        except Exception as exc:  # noqa: BLE001
            parts.append(f"tcp_now=err({exc})")

        # 单独跑 IK，区分「目标构型不可达」vs「路径优化失败」
        try:
            goal = self.goal_from_tcp(pos_b, quat_b)
            start = self.make_js(q_start)
            ik = self.planner.ik_solver.solve_pose(
                goal,
                return_seeds=getattr(
                    self.planner.trajopt_solver.config, "num_seeds", 12
                ),
                current_state=start,
            )
            n_ok = int(torch.count_nonzero(ik.success).item())
            n_all = int(ik.success.numel())
            parts.append(f"IK success={n_ok}/{n_all}")
            if ik.position_error is not None:
                parts.append(
                    "IK pos_err " + self._fmt_tensor(ik.position_error, scale=1000.0, unit="mm")
                )
            if ik.rotation_error is not None:
                parts.append(
                    "IK rot_err " + self._fmt_tensor(ik.rotation_error, unit="rad")
                )
            if n_ok > 0:
                try:
                    q_goal = ik.solution[ik.success][0].detach().cpu().numpy().reshape(-1)
                    gcost = self._sphere_collision_cost(q_goal)
                    parts.append(f"ik_goal_collision_cost={gcost:.4g}")
                except Exception as exc:  # noqa: BLE001
                    parts.append(f"ik_goal_collision_cost=err({exc})")
            elif n_ok == 0:
                parts.append("原因候选: IK 无解（姿态超限 / 目标落在障碍内 / 自碰）")
        except Exception as exc:  # noqa: BLE001
            parts.append(f"IK diagnose err: {exc}")

        if result is None:
            parts.append("plan_pose returned None（通常全部 attempt 的 IK 失败）")
            return " | ".join(parts)

        src = getattr(result, "trajectory_source", None)
        parts.append(f"src={src}")
        if result.success is not None:
            parts.append(f"success={bool(result.success.any())}")
        if result.feasible is not None:
            try:
                parts.append(f"feasible_any={bool(result.feasible.any())}")
            except Exception:  # noqa: BLE001
                parts.append(f"feasible={result.feasible}")
        if result.position_error is not None:
            parts.append(
                "pos_err " + self._fmt_tensor(result.position_error, scale=1000.0, unit="mm")
            )
        if result.rotation_error is not None:
            parts.append(
                "rot_err " + self._fmt_tensor(result.rotation_error, unit="rad")
            )
        if result.seed_cost is not None:
            parts.append("seed_cost " + self._fmt_tensor(result.seed_cost))

        for label, metrics in (
            ("metrics", getattr(result, "metrics", None)),
            ("interp_metrics", getattr(result, "interpolated_metrics", None)),
        ):
            cons = self._constraint_summary(metrics)
            if cons:
                parts.append(f"{label}: " + "; ".join(cons))

        dbg = getattr(result, "debug_info", None) or {}
        if isinstance(dbg, dict):
            val = dbg.get("validation")
            if isinstance(val, dict) and val:
                bits = []
                for k, v in val.items():
                    if torch.is_tensor(v):
                        bits.append(f"{k}[{self._fmt_tensor(v)}]")
                    else:
                        bits.append(f"{k}={v}")
                parts.append("validation: " + "; ".join(bits))
            if "trajectory_source" in dbg:
                parts.append(f"dbg_src={dbg.get('trajectory_source')}")

        # 粗判主因
        try:
            pose_bad = False
            if result.position_error is not None:
                pose_bad = pose_bad or float(result.position_error.max()) > 0.005
            if result.rotation_error is not None:
                pose_bad = pose_bad or float(result.rotation_error.max()) > 0.05
            feas_ok = True
            if result.feasible is not None:
                feas_ok = bool(result.feasible.any())
            if not feas_ok:
                parts.append("原因候选: 约束不可行（障碍/自碰/关节限）")
            elif pose_bad:
                parts.append("原因候选: 末端位姿未收敛")
        except Exception:  # noqa: BLE001
            pass
        return " | ".join(parts)

    def tcp_path(self, q_traj: np.ndarray, *, max_pts: int = 32) -> np.ndarray:
        """关节轨迹对应的 TCP 位置（规划基座系）。"""
        from curobo.types import JointState

        pts = _subsample_rows(
            np.asarray(q_traj, dtype=np.float32).reshape(-1, len(self.joint_names)),
            max_pts,
        )
        pos = torch.as_tensor(pts, device=self.device, dtype=torch.float32)
        js = JointState.from_position(pos, joint_names=self.joint_names)
        kin = self.planner.compute_kinematics(js)
        tcp = kin.tool_poses.position.reshape(-1, 3)
        return tcp.detach().cpu().numpy().astype(np.float64)

    def _plan_once(
        self,
        q_start: np.ndarray,
        pos_b,
        quat_b,
        *,
        max_attempts: int,
        enable_trajopt: bool,
        enable_graph_attempt: int,
    ) -> tuple[JointTrajectory | None, str, float]:
        import time

        from curobo._src.state.state_joint_trajectory_ops import trim_joint_state_trajectory

        goal = self.goal_from_tcp(pos_b, quat_b)
        start = self.make_js(q_start)
        t0 = time.time()
        result = self.planner.plan_pose(
            goal,
            start,
            max_attempts=int(max_attempts),
            enable_graph_attempt=int(enable_graph_attempt),
            finetune_attempts=1 if enable_trajopt else 0,
            outer_iterations=2 if enable_trajopt else 1,
        )
        ms = (time.time() - t0) * 1000.0
        if result is None or result.success is None or not bool(result.success.any()):
            src = getattr(result, "trajectory_source", None) if result is not None else None
            detail = self.diagnose_plan_failure(q_start, pos_b, quat_b, result)
            print(f"规划失败诊断: {detail}")
            return None, f"FAIL src={src}", ms

        traj = result.get_interpolated_plan()
        if traj is None:
            detail = self.diagnose_plan_failure(q_start, pos_b, quat_b, result)
            print(f"规划失败诊断: {detail}")
            return None, "FAIL no interpolated plan", ms

        pos = traj.position
        if pos.ndim == 4:
            traj = traj[:, 0]
            pos = traj.position
        elif pos.ndim == 2:
            traj = traj.unsqueeze(0)
            pos = traj.position

        valid_h = int(pos.shape[-2])
        last = getattr(result, "interpolated_last_tstep", None)
        if last is not None:
            try:
                valid_h = min(valid_h, int(last.reshape(-1)[0].item()) + 1)
            except Exception:  # noqa: BLE001
                pass
        trimmed = trim_joint_state_trajectory(traj, 0, valid_h)
        tpos = trimmed.position
        while tpos.ndim > 2:
            tpos = tpos[0]
        q_np = tpos.detach().cpu().numpy().astype(np.float32)
        vel_np = None
        if trimmed.velocity is not None:
            v = trimmed.velocity
            while v.ndim > 2:
                v = v[0]
            vel_np = v.detach().cpu().numpy().astype(np.float32)
        dt = 0.02
        if trimmed.dt is not None:
            try:
                dt = float(trimmed.dt.reshape(-1)[0].item())
            except Exception:  # noqa: BLE001
                pass
        src = str(getattr(result, "trajectory_source", "") or "ok")
        return (
            JointTrajectory(position=q_np, velocity=vel_np, dt=max(dt, 1e-3), source=src),
            f"ok src={src} T={len(q_np)}",
            ms,
        )

    def plan(
        self,
        q_start: np.ndarray,
        pos_b,
        quat_b,
        *,
        max_attempts: int = 4,
        enable_trajopt: bool = True,
        enable_graph_attempt: int = 1,
        prev_traj: JointTrajectory | None = None,
        path_tol: float = 0.12,
        reverse_slack: float = 0.06,
        constraint_tries: int = 3,
    ) -> tuple[JointTrajectory | None, str, float]:
        # enable_graph_attempt>=1：先用线性种子做 TrajOpt，再启用 RRT 图种子。
        # 图种子偶发带碰撞（cuRobo#641），全程 graph 容易导致「可达却 FAIL」。
        use_constraint = prev_traj is not None and len(prev_traj.position) > 0
        tries = max(1, int(constraint_tries) if use_constraint else 1)
        total_ms = 0.0
        last_detail = "FAIL"
        old_tcp = None
        if use_constraint:
            remain = prev_traj.remaining_positions(
                stride=1, max_pts=max(2, int(self.check_max_pts)), pad=False
            )
            if len(remain) == 0:
                remain = np.asarray(prev_traj.position[-1:], dtype=np.float32)
            old_tcp = self.tcp_path(remain)
        for i in range(tries):
            # 重规划第 1 次只用线性种子；后续才允许图种子，但仍须过相似度检查。
            if use_constraint and i == 0:
                graph_attempt = int(max_attempts)
            else:
                graph_attempt = int(enable_graph_attempt)
            traj, detail, ms = self._plan_once(
                q_start,
                pos_b,
                quat_b,
                max_attempts=int(max_attempts),
                enable_trajopt=enable_trajopt,
                enable_graph_attempt=graph_attempt,
            )
            total_ms += ms
            last_detail = detail
            if traj is None:
                if use_constraint and i + 1 < tries:
                    print(f"重规划第 {i + 1}/{tries} 次失败: {detail}")
                    continue
                return None, detail, total_ms
            if not use_constraint:
                return traj, detail, total_ms
            new_tcp = self.tcp_path(traj.position)
            ok, reason = evaluate_replan_similarity(
                old_tcp,
                new_tcp,
                pos_b,
                path_tol=float(path_tol),
                reverse_slack=float(reverse_slack),
            )
            if ok:
                return traj, f"{detail} keep_path", total_ms
            last_detail = f"REJECT {reason} | {detail}"
            print(f"重规划约束未满足 ({i + 1}/{tries}): {reason}")
        return None, last_detail, total_ms

    def _waypoints_collision_cost(self, pts: np.ndarray) -> float:
        """固定长度路点场景碰撞代价。

        按相对首点 TCP 的笛卡尔距离做近高远低加权后取 max：
        ``max_i( exp(-‖p_i-p_0‖/σ) · c_i )``，σ=0.25m。
        用 max 而非均值，避免大量近端自由路点把远端碰撞冲掉。
        """
        from curobo._src.geom.collision.buffer_collision import CollisionBuffer
        from curobo.types import DeviceCfg, JointState

        pos = torch.as_tensor(pts, device=self.device, dtype=torch.float32)
        if pos.ndim == 1:
            pos = pos.view(1, -1)
        js = JointState.from_position(pos, joint_names=self.joint_names)
        js.velocity = torch.zeros_like(pos)
        js.acceleration = torch.zeros_like(pos)
        kin = self.planner.compute_kinematics(js)
        spheres = kin.robot_spheres
        # 统一成 [1, H, n_spheres, 4]
        if spheres.ndim == 2:
            spheres = spheres.view(1, 1, spheres.shape[0], spheres.shape[1])
        elif spheres.ndim == 3:
            spheres = spheres.unsqueeze(0)
        elif spheres.ndim == 4:
            if spheres.shape[0] != 1 and spheres.shape[1] == 1:
                spheres = spheres.permute(1, 0, 2, 3).contiguous()
            elif spheres.shape[0] != 1:
                spheres = spheres.reshape(
                    1, -1, spheres.shape[-2], spheres.shape[-1]
                )
        else:
            return 0.0

        shape = spheres.shape
        if self._buffer is None or getattr(self._buffer, "shape", None) != shape:
            self._buffer = CollisionBuffer.from_shape(
                shape, DeviceCfg(device=self.device, dtype=torch.float32)
            )
        cost = self.planner.scene_collision_checker.get_sphere_distance_raw(
            query_spheres=spheres,
            collision_buffer=self._buffer,
            weight=self._weight,
            activation_distance=self._act,
            sum_distance=True,
        )
        # sum_distance → 每路点一个标量；horizon 维与 spheres 对齐
        h = int(spheres.shape[1])
        c = cost.reshape(cost.shape[0], -1)[0, :h]
        tp = getattr(kin, "tool_poses", None)
        if tp is not None and getattr(tp, "position", None) is not None:
            # [B, H, L, 3] → 与 spheres 同布局取首个 tool frame
            tcp_all = tp.position[..., 0, :]
            if tcp_all.shape[0] == 1 and tcp_all.shape[1] == h:
                tcp = tcp_all[0]
            elif tcp_all.shape[0] == h and tcp_all.shape[1] == 1:
                tcp = tcp_all[:, 0]
            else:
                tcp = tcp_all.reshape(-1, 3)[:h]
            if tcp.shape[0] == h:
                d = torch.linalg.norm(tcp - tcp[:1], dim=-1)
                w = torch.exp(-d / 0.25)
                return float((w * c).max().detach().cpu())
        return float(c.max().detach().cpu())

    def remaining_collides(self, traj: JointTrajectory) -> tuple[bool, float]:
        """检查剩余路点是否碰撞。路点 horizon 固定为 check_max_pts（末点 pad）。"""
        pts = traj.remaining_positions(
            stride=int(self.check_stride),
            max_pts=int(self.check_max_pts),
            pad=True,
        )
        if len(pts) == 0:
            return False, 0.0
        cost = self._waypoints_collision_cost(pts)
        return cost > 1e-4, cost

    def warmup_collision_check(self, q: np.ndarray | None = None) -> None:
        """预热固定 H 的碰撞 kernel，避免执行中首次编译卡顿。"""
        h = max(1, int(self.check_max_pts))
        stride = max(1, int(self.check_stride))
        dof = len(self.joint_names)
        if q is None:
            q = np.zeros(dof, np.float32)
        q = np.asarray(q, dtype=np.float32).reshape(-1)
        # 构造足够长的假轨迹，抽样+pad 后 horizon 恰好为 check_max_pts
        n = max(h * stride, h)
        pos = np.repeat(q.reshape(1, -1), n, axis=0)
        traj = JointTrajectory(position=pos.astype(np.float32), dt=0.02)
        self.remaining_collides(traj)


def controlled_stop(
    q: np.ndarray,
    v: np.ndarray,
    *,
    write_fn,
    steps: int = 16,
    dt: float = 0.02,
    decay: float = 0.72,
    v_eps: float = 0.03,
) -> tuple[np.ndarray, np.ndarray]:
    """关节空间受控减速到接近静止。"""
    q = np.asarray(q, dtype=np.float64).reshape(-1).copy()
    v = np.asarray(v, dtype=np.float64).reshape(-1).copy()
    for _ in range(max(1, int(steps))):
        if float(np.linalg.norm(v)) < float(v_eps):
            v[:] = 0.0
            break
        v *= float(decay)
        q = q + v * float(dt)
        write_fn(q.astype(np.float32))
        import time

        time.sleep(max(float(dt), 0.0))
    v[:] = 0.0
    write_fn(q.astype(np.float32))
    return q.astype(np.float32), v.astype(np.float32)
