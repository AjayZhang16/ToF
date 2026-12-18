"""场景1：桌子抓取 + 全局优先 / MPC。"""

from demos.base import DemoInfo

INFO = DemoInfo(
    id="grasp",
    title="场景1 · 全局优先抓取",
    description="MotionPlanner 全局轨迹，失败回退 MPC。",
    entry="demos.grasp.run:main",
)

__all__ = ["INFO"]
