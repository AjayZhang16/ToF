"""FiveAges W2 cuRobo robot configs."""

from __future__ import annotations

from pathlib import Path

ROBOT_DIR = Path(__file__).resolve().parent
LEFT_ARM_YML = ROBOT_DIR / "fiveages_w2_left_arm.yml"
LEFT_ARM_URDF = ROBOT_DIR / "fiveages_w2_left_arm.urdf"
RIGHT_ARM_YML = ROBOT_DIR / "fiveages_w2_right_arm.yml"
RIGHT_ARM_URDF = ROBOT_DIR / "fiveages_w2_right_arm.urdf"


def left_arm_content_path():
    """Return cuRobo ContentPath for the W2 left arm (7-DoF).

    Requires the cuRobo Python environment.
    """
    from curobo._src.types.content_path import ContentPath

    return ContentPath(
        robot_config_absolute_path=str(LEFT_ARM_YML),
        robot_urdf_absolute_path=str(LEFT_ARM_URDF),
        robot_asset_absolute_path=str(ROBOT_DIR),
    )


# MuJoCo 零位时 left_base_link 的世界位姿（用于把规划障碍变到臂基座系）
# 来源: scene.xml 默认 qpos 下 mj_forward
LEFT_BASE_WORLD_POS = (0.10525, 0.062, 1.54746)
LEFT_BASE_WORLD_QUAT_WXYZ = (0.70710678, -0.70710678, 0.0, 0.0)
