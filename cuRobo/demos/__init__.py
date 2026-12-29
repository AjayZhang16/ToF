"""场景 + 算法 demo 注册表。

用法::

    from demos import list_demos, get_demo_entry
    get_demo_entry("grasp")()  # 运行场景1
"""

from __future__ import annotations

from importlib import import_module
from typing import Callable

from demos.base import DemoInfo

# id → (模块路径, 可调用属性名, 展示信息)
_REGISTRY: dict[str, tuple[str, str, DemoInfo]] = {
    "grasp": (
        "demos.grasp.run",
        "main",
        DemoInfo(
            id="grasp",
            title="场景1 · 全局优先抓取",
            description="桌子+水杯；MotionPlanner 全局轨迹，失败回退 MPC；往返抓取。",
            entry="demos.grasp.run:main",
        ),
    ),
    "motion_replan": (
        "demos.motion_replan.run",
        "main",
        DemoInfo(
            id="motion_replan",
            title="场景1 · 全局规划重试",
            description="桌子+水杯；MotionPlanner 全轨迹，受阻后同目标多次重规划。",
            entry="demos.motion_replan.run:main",
        ),
    ),
    "emergency_stop": (
        "demos.emergency_stop.run",
        "main",
        DemoInfo(
            id="emergency_stop",
            title="场景2 · 紧急避障",
            description="桌子+水杯；MotionPlanner 抓取途中突然出现障碍，刹停后用 MPC 回 home。",
            entry="demos.emergency_stop.run:main",
        ),
    ),
    "nullspace_mpc": (
        "demos.nullspace_MPC.run",
        "main",
        DemoInfo(
            id="nullspace_mpc",
            title="场景3 · nullspace_MPC",
            description="MPC 钉 XYZ + scene_collision 任务冗余避障。",
            entry="demos.nullspace_MPC.run:main",
        ),
    ),
    "nullspace_custom": (
        "demos.nullspace_custom.run",
        "main",
        DemoInfo(
            id="nullspace_custom",
            title="场景4 · nullspace_custom",
            description="自写零空间：钉 XYZ + (I-J⁺J) 避障；算法待接入。",
            entry="demos.nullspace_custom.run:main",
        ),
    ),
}

# 旧 id 别名
_ALIASES = {"nullspace": "nullspace_mpc"}


def list_demos() -> list[DemoInfo]:
    return [info for _, _, info in _REGISTRY.values()]


def get_demo_info(demo_id: str) -> DemoInfo:
    demo_id = _ALIASES.get(demo_id, demo_id)
    if demo_id not in _REGISTRY:
        known = ", ".join(_REGISTRY)
        raise KeyError(f"未知 demo「{demo_id}」。可选: {known}")
    return _REGISTRY[demo_id][2]


def get_demo_entry(demo_id: str) -> Callable[[], int]:
    """返回 ``main() -> int``。"""
    demo_id = _ALIASES.get(demo_id, demo_id)
    mod_name, attr, _ = _REGISTRY[demo_id]
    mod = import_module(mod_name)
    fn = getattr(mod, attr, None)
    if fn is None:
        raise RuntimeError(f"demo「{demo_id}」入口 {mod_name}.{attr} 不存在（可能尚未实现）")
    return fn


__all__ = [
    "DemoInfo",
    "list_demos",
    "get_demo_info",
    "get_demo_entry",
]
