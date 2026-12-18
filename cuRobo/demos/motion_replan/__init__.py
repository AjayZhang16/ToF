"""场景1：全局规划 + 受阻多次重试。"""

from demos.base import DemoInfo

INFO = DemoInfo(
    id="motion_replan",
    title="场景1 · 全局规划重试",
    description="MotionPlanner 全轨迹；受阻减速后对同一目标重规划，不切 MPC。",
    entry="demos.motion_replan.run:main",
)

__all__ = ["INFO"]
