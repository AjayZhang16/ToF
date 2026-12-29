"""场景2（紧急避障）布局：桌子 / 杯槽 / 杯子不动，粉墙和蓝障先放到远处。"""

from __future__ import annotations

from table_obs_gizmo import TABLE_SCENE_PRESETS

# 起点 / 杯子 / 目标直接复用抓取场景的数值，保证两个场景可对照。
_BASE = TABLE_SCENE_PRESETS["场景1"]

EMERGENCY_SCENE_PRESETS: dict[str, dict] = {
    "场景2": {
        "arm_q": _BASE["arm_q"],
        "tcp_world": _BASE["tcp_world"],
        "tcp_quat_wxyz": _BASE["tcp_quat_wxyz"],
        "goal_world": _BASE["goal_world"],
        "goal_quat_wxyz": _BASE["goal_quat_wxyz"],
        "cup_world": _BASE["cup_world"],
        "cup_quat_wxyz": _BASE["cup_quat_wxyz"],
    },
}

# 突然出现的障碍：沿剩余路径前方多远（米）放下蓝障
SUDDEN_OBS_AHEAD_M = 0.25
# 自动触发：已走完轨迹的比例
SUDDEN_OBS_AUTO_FRAC = 0.30
