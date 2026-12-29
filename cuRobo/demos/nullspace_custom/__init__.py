"""场景4：自写零空间避障（差分 IK / 自定义算法）。"""

from demos.base import DemoInfo

INFO = DemoInfo(
    id="nullspace_custom",
    title="场景4 · nullspace_custom",
    description="自写零空间避障：固定末端位置，可选同时固定启动时的姿态。",
    entry="demos.nullspace_custom.run:main",
)

__all__ = ["INFO"]
