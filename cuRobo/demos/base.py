"""Demo 插件约定（场景 + 算法）。

app（live_shell）只负责 MuJoCo / Viser / ToF / 物理循环；
具体布局与控制策略放在 ``cuRobo/demos/<name>/``。

当前 ``grasp`` 仍以 ``run.main()`` 自包含实现（从旧 live_global_first 迁入），
后续抽壳时按本协议把 GUI / tick 拆进 Demo 子类即可。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class DemoInfo:
    """注册表用的静态描述。"""

    id: str
    title: str
    description: str = ""
    # 可调用 ``module:main`` 或返回 int 的入口
    entry: str = ""


@dataclass
class RuntimeHooks:
    """壳留给 demo 的句柄（抽壳后使用；grasp 暂未接满）。"""

    model: Any = None
    data: Any = None
    server: Any = None
    args: Any = None
    physics: Any = None
    get_tcp_world: Callable[[], tuple] | None = None
    get_base_world: Callable[[], tuple] | None = None
    apply_arm_q: Callable[[Any], None] | None = None
    build_scene_cuboids: Callable[..., list] | None = None
    extras: dict = field(default_factory=dict)


class BaseDemo(ABC):
    """未来 demo 插件基类。"""

    info: DemoInfo

    @abstractmethod
    def setup(self, hooks: RuntimeHooks) -> None:
        """注册本 demo 的 GUI / 控制器 / 预设。"""

    @abstractmethod
    def on_enter(self) -> None:
        """用户选中本 demo。"""

    @abstractmethod
    def on_leave(self) -> None:
        """离开本 demo（须停止运动、隐藏专用控件）。"""

    @abstractmethod
    def tick(self, hooks: RuntimeHooks) -> Any:
        """主循环一拍；返回关节指令 ``q`` 或 ``None``（保持）。"""
