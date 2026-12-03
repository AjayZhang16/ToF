"""L3: interpolation curves.

Ported from `arms_controller_common/utils/Interpolation.h` and
`JointTrajectoryManager::calculatePhase`.

The original supports LINEAR / TANH / DOUBLES / NONE.  DOUBLES delegates to
`lina_planning`'s moveJ planner (S-curve with zero velocity/acceleration
boundaries), which is not vendored with this MuJoCo project, so it is emulated
here with a rest-to-rest smoothstep. That keeps the same qualitative behaviour
(zero velocity and acceleration at both ends) without the C++ dependency.
"""
from __future__ import annotations

from enum import Enum

import numpy as np


class InterpolationType(str, Enum):
    LINEAR = "linear"
    TANH = "tanh"
    DOUBLES = "doubles"
    NONE = "none"


def parse_interpolation_type(value: str | InterpolationType,
                             fallback: InterpolationType = InterpolationType.LINEAR
                             ) -> InterpolationType:
    if isinstance(value, InterpolationType):
        return value
    mapping = {
        "linear": InterpolationType.LINEAR,
        "tanh": InterpolationType.TANH,
        "doubles": InterpolationType.DOUBLES,
        "none": InterpolationType.NONE,
    }
    return mapping.get(str(value).strip().lower(), fallback)


def phase(t: float, kind: InterpolationType | str = InterpolationType.LINEAR,
          tanh_scale: float = 3.0) -> float:
    """Map normalised progress in [0, 1] to an interpolation phase.

    Mirrors `JointTrajectoryManager::calculatePhase`:

        LINEAR  -> percent
        TANH    -> tanh(percent * scale)              (clamped to [0, 1])
        DOUBLES -> rest-to-rest S curve              (stand-in for lina_planning)
        NONE    -> 1.0                               (instant step)
    """
    kind = parse_interpolation_type(kind)
    p = float(np.clip(t, 0.0, 1.0))

    if kind is InterpolationType.NONE:
        return 1.0
    if p >= 1.0:
        return 1.0
    if kind is InterpolationType.LINEAR:
        return p
    if kind is InterpolationType.TANH:
        scale = tanh_scale if tanh_scale > 0.0 else 3.0
        return float(np.clip(np.tanh(p * scale), 0.0, 1.0))
    if kind is InterpolationType.DOUBLES:
        # Rest-to-rest: zero velocity and acceleration at both boundaries.
        # 6t^5 - 15t^4 + 10t^3
        return float(p * p * p * (10.0 + p * (-15.0 + 6.0 * p)))
    return p
