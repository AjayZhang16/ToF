"""兼容转发：控制器已迁至 ``demos.grasp.controller``。"""
from __future__ import annotations

import sys
from pathlib import Path

_CUROBO = Path(__file__).resolve().parents[2]
if str(_CUROBO) not in sys.path:
    sys.path.insert(0, str(_CUROBO))

from demos.grasp.controller import GFStats, GlobalFirstController  # noqa: E402

__all__ = ["GFStats", "GlobalFirstController"]
