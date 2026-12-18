"""场景2：MPC 任务冗余驻点避障。"""

from demos.base import DemoInfo

INFO = DemoInfo(
    id="nullspace_mpc",
    title="场景2 · nullspace_MPC",
    description="MPC 钉 XYZ + scene_collision 任务冗余避障。",
    entry="demos.nullspace_MPC.run:main",
)

__all__ = ["INFO"]
