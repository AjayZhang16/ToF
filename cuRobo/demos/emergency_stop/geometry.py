"""紧急避障 Demo 的纯几何小工具（无 MuJoCo / cuRobo 依赖，便于单测）。"""

from __future__ import annotations

import numpy as np


def point_ahead_on_path(
    path_w: np.ndarray, dist_ahead: float, *, max_frac: float = 0.7
) -> np.ndarray | None:
    """沿折线（第 0 点为当前 TCP）走 ``dist_ahead`` 米，返回该处世界坐标。

    路径总长不够时，退到总长的 ``max_frac``，保证障碍落在尚未走完的路径上。
    折线点数不足或几乎没有长度时返回 ``None``。
    """
    pts = np.asarray(path_w, dtype=np.float64).reshape(-1, 3)
    if len(pts) < 2:
        return None
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = float(seg.sum())
    if total < 1e-3:
        return None
    target = min(float(dist_ahead), total * float(max_frac))
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    i = int(np.searchsorted(cum, target, side="right") - 1)
    i = max(0, min(i, len(seg) - 1))
    span = max(float(seg[i]), 1e-9)
    t = (target - float(cum[i])) / span
    return pts[i] + (pts[i + 1] - pts[i]) * float(np.clip(t, 0.0, 1.0))


class BlockConfirm:
    """路径被挡的连续确认：连续 ``need`` 次 cost≥阈值才算真挡住，抑制 ToF 毛刺。"""

    def __init__(self, threshold: float, need: int) -> None:
        self.threshold = float(threshold)
        self.need = max(1, int(need))
        self.streak = 0

    def reset(self) -> None:
        self.streak = 0

    def update(self, cost: float) -> bool:
        if float(cost) >= self.threshold:
            self.streak += 1
        else:
            self.streak = 0
        return self.streak >= self.need
