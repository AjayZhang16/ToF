"""L3: joint-space trajectory generator.

Ported from `arms_controller_common/utils/JointTrajectoryManager`.

The original has three modes (SINGLE_NODE, MULTI_NODE_BASIC, MULTI_NODE_ADVANCED).
Here we keep SINGLE_NODE (one start, one goal, timed interpolation) and
MULTI_NODE (piecewise through waypoints), which covers the `moveJ` and
`setTrajectory` paths used by the arm controller.

Key behaviour preserved from the original:
  * start comes from the *last sent* command, not from the measured state,
    so re-targeting mid-motion blends instead of jumping back
  * progress is advanced by wall/step time, not by a fixed step count
  * once complete, `next()` keeps returning the goal
"""
from __future__ import annotations

from typing import List, Optional, Sequence

import numpy as np

from .interpolation import InterpolationType, parse_interpolation_type, phase


class JointTrajectory:
    """Timed joint-space interpolation between configurations."""

    def __init__(self, interpolation: InterpolationType | str = InterpolationType.TANH,
                 tanh_scale: float = 3.0) -> None:
        self.interpolation = parse_interpolation_type(interpolation)
        self.tanh_scale = tanh_scale

        self._start: Optional[np.ndarray] = None
        self._goal: Optional[np.ndarray] = None
        self._waypoints: List[np.ndarray] = []
        self._segment_durations: List[float] = []
        self._duration: float = 0.0
        self._elapsed: float = 0.0
        self._completed: bool = True
        self._multi: bool = False

    # ------------------------------------------------------------- lifecycle
    def start(self, start: Sequence[float], goal: Sequence[float],
              duration: float) -> None:
        self._start = np.asarray(start, dtype=float).copy()
        self._goal = np.asarray(goal, dtype=float).copy()
        if self._start.shape != self._goal.shape:
            raise ValueError(
                f"start/goal size mismatch: {self._start.shape} vs {self._goal.shape}"
            )
        self._duration = max(float(duration), 0.0)
        self._elapsed = 0.0
        self._completed = self._duration <= 0.0
        self._multi = False
        self._waypoints = []
        self._segment_durations = []

    def start_multi(self, waypoints: Sequence[Sequence[float]],
                    durations: Optional[Sequence[float]] = None,
                    total_duration: Optional[float] = None) -> None:
        """Piecewise trajectory through 2+ waypoints (first is the start)."""
        pts = [np.asarray(w, dtype=float).copy() for w in waypoints]
        if len(pts) < 2:
            raise ValueError("multi-node trajectory needs at least 2 waypoints")
        n = len(pts) - 1
        if durations is None:
            if total_duration is None:
                total_duration = 3.0
            lens = np.array([
                np.linalg.norm(pts[i + 1] - pts[i]) for i in range(n)
            ])
            if lens.sum() <= 1e-12:
                lens = np.ones(n)
            durations = list(total_duration * lens / lens.sum())
        if len(durations) != n:
            raise ValueError("durations length must equal len(waypoints) - 1")

        self._waypoints = pts
        self._segment_durations = [float(d) for d in durations]
        self._duration = float(sum(self._segment_durations))
        self._elapsed = 0.0
        self._completed = self._duration <= 0.0
        self._multi = True
        self._start = pts[0]
        self._goal = pts[-1]

    def reset(self) -> None:
        self._start = None
        self._goal = None
        self._waypoints = []
        self._segment_durations = []
        self._duration = 0.0
        self._elapsed = 0.0
        self._completed = True
        self._multi = False

    # -------------------------------------------------------------- queries
    @property
    def completed(self) -> bool:
        return self._completed

    @property
    def duration(self) -> float:
        return self._duration

    @property
    def elapsed(self) -> float:
        return self._elapsed

    @property
    def goal(self) -> Optional[np.ndarray]:
        return None if self._goal is None else self._goal.copy()

    def next(self, dt: float) -> Optional[np.ndarray]:
        """Advance by `dt` seconds and return the command for this tick."""
        if self._start is None or self._goal is None:
            return None

        if not self._completed:
            self._elapsed += max(float(dt), 0.0)
            if self._duration <= 0.0 or self._elapsed >= self._duration:
                self._elapsed = self._duration
                self._completed = True

        if self._multi:
            return self._multi_point()
        return self._single_point()

    # ------------------------------------------------------------ internals
    def _single_point(self) -> np.ndarray:
        frac = 0.0 if self._duration <= 0.0 else self._elapsed / self._duration
        a = phase(frac, self.interpolation, self.tanh_scale)
        return a * self._goal + (1.0 - a) * self._start

    def _multi_point(self) -> np.ndarray:
        if self._completed:
            return self._waypoints[-1].copy()

        remaining = self._elapsed
        for i, seg_dur in enumerate(self._segment_durations):
            if remaining <= seg_dur or i == len(self._segment_durations) - 1:
                frac = 1.0 if seg_dur <= 0.0 else min(remaining / seg_dur, 1.0)
                a = phase(frac, self.interpolation, self.tanh_scale)
                return a * self._waypoints[i + 1] + (1.0 - a) * self._waypoints[i]
            remaining -= seg_dur
        return self._waypoints[-1].copy()
