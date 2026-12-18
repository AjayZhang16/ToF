"""统一壳用的 Demo Session 接口。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ShellContext:
    """主循环每拍传给 demo 的共享状态。"""

    model: Any
    data: Any
    server: Any
    args: Any
    physics: Any | None
    hand: Any
    q_hold: Any  # np.ndarray，demo 可原地更新
    R_wb: Any
    p_wb: Any
    q_wb: Any
    now: float
    exec_dt: float
    get_tcp_world: Callable[[], tuple]
    apply_state: Callable[..., None]
    clamp_arm_q: Callable
    table_obs_gizmo: Any | None = None
    extras: dict = field(default_factory=dict)


def sync_cycle(ctx: ShellContext) -> bool:
    """主循环锁步：本拍规划并执行一步。ToF 是否出新帧见 extras['tof_updated']。"""
    return bool(ctx.extras.get("sync_cycle"))


def tof_updated(ctx: ShellContext) -> bool:
    """本拍 ToF 是否产出了新帧并重建了点云障碍。"""
    return bool(ctx.extras.get("tof_updated"))


class DemoSession(ABC):
    id: str
    title: str

    @abstractmethod
    def mount(self, ctx: ShellContext) -> None:
        """创建本 demo 专用 GUI（放在已选中的 folder 内或自行 add_folder）。"""

    @abstractmethod
    def set_active(self, active: bool) -> None:
        """选中/取消：显隐控件，取消时须停止运动。"""

    @abstractmethod
    def poll(self, ctx: ShellContext) -> None:
        """处理按钮 want、控制步进；可改 ctx.q_hold。"""
