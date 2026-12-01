"""FiveAges W2 cuRobo robot configs（右臂主线）。"""

from __future__ import annotations

from pathlib import Path

ROBOT_DIR = Path(__file__).resolve().parent
RIGHT_ARM_YML = ROBOT_DIR / "fiveages_w2_right_arm.yml"
RIGHT_ARM_URDF = ROBOT_DIR / "fiveages_w2_right_arm.urdf"


def right_arm_content_path():
    """Return cuRobo ContentPath for the W2 right arm (7-DoF)."""
    from curobo._src.types.content_path import ContentPath

    return ContentPath(
        robot_config_absolute_path=str(RIGHT_ARM_YML),
        robot_urdf_absolute_path=str(RIGHT_ARM_URDF),
        robot_asset_absolute_path=str(ROBOT_DIR),
    )
