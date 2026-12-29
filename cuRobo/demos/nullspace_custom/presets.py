"""场景4 布局预设（可与 nullspace_MPC 同桌对照）。"""

from __future__ import annotations

from table_obs_gizmo import TABLE_OBS_BLUE_HOME

# 末端初始 / 目标坐标系默认世界坐标
SCENE3_TCP_WORLD = (0.624, -0.285, 1.391)
SCENE3_TCP_QUAT_WXYZ = (0.4668, 0.4668, 0.5311, 0.5311)

NULLSPACE_CUSTOM_PRESETS: dict[str, dict] = {
    "场景4": {
        "obstacles": {
            # 小蓝方在原粉墙位（粉墙本身已停远处）
            "table_obs_blue": TABLE_OBS_BLUE_HOME,
        },
        # 种子关节；加载时会再 IK 到 tcp_world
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
        # 桌子/杯槽/杯子/粉墙：进 session 时停泊到远处（切回抓取再还原）
    },
}
