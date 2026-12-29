"""场景2：紧急避障（抓取途中突然出现障碍 → 停 → MPC 回 home）。"""

from demos.base import DemoInfo

INFO = DemoInfo(
    id="emergency_stop",
    title="场景2 · 紧急避障",
    description="MotionPlanner 抓取；途中突然出现障碍则受控停住，再用 MPC 避障回 home。",
    entry="demos.emergency_stop.session:EmergencyStopSession",
)

__all__ = ["INFO"]
