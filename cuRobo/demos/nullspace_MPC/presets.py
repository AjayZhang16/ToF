"""场景2（nullspace_MPC）布局：与场景3同桌同障碍，便于对照算法。"""

from __future__ import annotations

from demos.nullspace_custom.presets import SCENE3_TCP_QUAT_WXYZ, SCENE3_TCP_WORLD
from table_obs_gizmo import TABLE_OBS_BLUE_HOME

# 与场景3一致：粉墙停远处，小蓝方在原粉墙位；TCP 初值同 SCENE3
NULLSPACE_SCENE_PRESETS: dict[str, dict] = {
    "场景3": {
        "obstacles": {
            "table_obs_blue": TABLE_OBS_BLUE_HOME,
        },
        "arm_q": (
            -0.3154,
            -1.3075,
            -0.0395,
            -1.2763,
            -0.0051,
            0.8907,
            -0.3238,
        ),
        "tcp_world": SCENE3_TCP_WORLD,
        "tcp_quat_wxyz": SCENE3_TCP_QUAT_WXYZ,
    },
}
