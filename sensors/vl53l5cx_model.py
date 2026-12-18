"""把 MuJoCo 的射线测距结果后处理成 ST VL53L5CX 风格的输出。

对齐 ST DS13754 数据手册 / ULD (Ultra Lite Driver) 的字段语义，
但受限于"基于射线"的仿真方式，只能做到近似。

每个 zone 输出的字段（与 ULD 对应）:
  - distance_mm        测距结果（毫米）
  - target_status      状态码（ST 风格）
  - range_sigma_mm     距离标准差估计（毫米）
  - signal_per_spad    每 SPAD 的回波强度
  - ambient_per_spad   环境光水平
  - reflectance        估计反射率（%）
  - nb_target_detected 检测到的目标数
  - motion_indicator   运动指示（粗糙实现）

未建模的部分:
  多目标直方图峰值、盖板串扰标定、真实环境光子统计、I2C/API 时序。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

# =====================================================================
# 量程与精度参数（取自数据手册 8x8 连续测距，暗室条件）
# =====================================================================

# 最小可测距离：低于此值会进入 CLIPPED_NEAR 状态
MIN_RANGE_M = 0.02

# 最大量程：中心 4x4 区比边缘远，因为边缘区接收到的光更弱
MAX_RANGE_INNER_M = 3.50        # 中心区（2<=r<=5 且 2<=c<=5）
MAX_RANGE_CORNER_M = 3.10       # 外围区

# 保守模式（强环境光 / 低反射率目标）——量程大幅缩水
MAX_RANGE_INNER_CONSERVATIVE_M = 0.90
MAX_RANGE_CORNER_CONSERVATIVE_M = 0.60

# 帧率：8x8 连续测距时的典型值
FRAME_HZ = 15.0

# 精度标定：手册给的是 2.7σ 置信区间，所以要除以 2.7 换成 1σ
NEAR_ACC_M = 0.015      # 20~200 mm 内 ±15 mm @ 2.7σ
NEAR_DIST_M = 0.20      # 上述精度的适用范围上限
FAR_ACC_FRAC = 0.05     # 超过 200 mm 后 ~±5% @ 2.7σ

# =====================================================================
# ST 风格的状态码（沿用 ULD 常见取值）
# =====================================================================
STATUS_NOT_UPDATED = 0              # 该区尚未刷新（初始值）
STATUS_VALID = 5                    # 测距有效
STATUS_SIGMA_FAIL = 6               # 抖动过大，判为无效
STATUS_SIGNAL_FAIL = 7              # 回波太弱，判为无效
STATUS_RANGE_VALID_LARGE_PULSE = 8  # 脉冲过宽（多路径/干扰），距离仍可用
STATUS_RANGE_VALID_NO_WRAP = 9      # 有效且无量程回绕
STATUS_RANGE_CLIPPED_NEAR = 10      # 太近，被钳制到最小量程
STATUS_NO_TARGET = 11               # 无回波
STATUS_WRAPAROUND = 12              # 量程回绕（远处目标混叠成近处）
STATUS_OUT_OF_BOUNDS = 13           # 【本模拟扩展】超出该区量程上限

# 状态码 -> 名字，用于打印
STATUS_NAME = {
    STATUS_NOT_UPDATED: "NOT_UPDATED",
    STATUS_VALID: "VALID",
    STATUS_SIGMA_FAIL: "SIGMA_FAIL",
    STATUS_SIGNAL_FAIL: "SIGNAL_FAIL",
    STATUS_RANGE_VALID_LARGE_PULSE: "VALID_LARGE_PULSE",
    STATUS_RANGE_VALID_NO_WRAP: "VALID_NO_WRAP",
    STATUS_RANGE_CLIPPED_NEAR: "CLIPPED_NEAR",
    STATUS_NO_TARGET: "NO_TARGET",
    STATUS_WRAPAROUND: "WRAPAROUND",
    STATUS_OUT_OF_BOUNDS: "OUT_OF_BOUNDS",
}


def status_name(code: int) -> str:
    """状态码转可读名字；未知码原样带出，方便发现新增状态。"""
    return STATUS_NAME.get(int(code), f"UNKNOWN({code})")


def _sigma_m(distance_m: float) -> float:
    """由数据手册的 2.7σ 精度边界反推 1σ 标准差（单位: 米）。

    近距（<=200mm）用固定绝对值 15mm，远距用 5% 相对误差。
    """
    if distance_m <= NEAR_DIST_M:
        return NEAR_ACC_M / 2.7
    return (FAR_ACC_FRAC * distance_m) / 2.7


def _is_inner(r: int, c: int) -> bool:
    """中心 4x4 区判断：中心区的量程比边缘大。

    8x8 中索引 2~5 刚好是中间 4 行/列。
    """
    return 2 <= r <= 5 and 2 <= c <= 5


def _max_range_m(r: int, c: int, conservative: bool) -> float:
    """取该 zone 允许的最大量程（米），取决于位置和是否保守模式。"""
    if _is_inner(r, c):
        return MAX_RANGE_INNER_CONSERVATIVE_M if conservative else MAX_RANGE_INNER_M
    return MAX_RANGE_CORNER_CONSERVATIVE_M if conservative else MAX_RANGE_CORNER_M


@dataclass
class VL53L5CXConfig:
    """模拟器配置。所有字段都有默认值，可直接 VL53L5CXConfig() 使用。"""
    frame_hz: float = FRAME_HZ          # 输出帧率
    min_range_m: float = MIN_RANGE_M    # 最小量程
    conservative: bool = False          # True = 短量程模式
    seed: Optional[int] = None          # 随机种子；固定后可复现噪声
    # 是否模拟弱信号/远距离下的 sigma、signal 失败
    enable_quality_fails: bool = True
    # 运动检测阈值：相邻两帧距离变化超过此值就标记为运动
    motion_threshold_m: float = 0.03


@dataclass
class VL53L5CXFrame:
    """一帧 8x8 测距结果（ULD 风格字段）。所有距离字段单位是毫米。"""

    # 测距距离；只有状态有效时才有意义
    distance_mm: np.ndarray = field(default_factory=lambda: np.zeros((8, 8), np.float32))
    # 状态码；初始全为 NOT_UPDATED(0)，表示"还没测过"
    target_status: np.ndarray = field(default_factory=lambda: np.full((8, 8), STATUS_NOT_UPDATED, np.uint8))
    # 距离标准差估计
    range_sigma_mm: np.ndarray = field(default_factory=lambda: np.zeros((8, 8), np.float32))
    # 每 SPAD 回波强度（无量纲）
    signal_per_spad: np.ndarray = field(default_factory=lambda: np.zeros((8, 8), np.float32))
    # 环境光水平（无量纲）
    ambient_per_spad: np.ndarray = field(default_factory=lambda: np.zeros((8, 8), np.float32))
    # 估计反射率（%）
    reflectance: np.ndarray = field(default_factory=lambda: np.zeros((8, 8), np.float32))
    # 检测到的目标个数
    nb_target_detected: np.ndarray = field(default_factory=lambda: np.zeros((8, 8), np.uint8))
    # 运动标记（1=该区检测到变化）
    motion_indicator: np.ndarray = field(default_factory=lambda: np.zeros((8, 8), np.uint8))
    # 帧号：每产出一帧 +1
    frame_id: int = 0
    # 产出该帧时的仿真时间（秒）
    timestamp_s: float = 0.0

    def valid_mask(self) -> np.ndarray:
        """哪些 zone 的测距结果可用。

        包含三种状态：
          VALID             —— 正常
          VALID_LARGE_PULSE —— 有干扰但距离可信
          VALID_NO_WRAP     —— 有效且无回绕
        """
        s = self.target_status
        return (
            (s == STATUS_VALID)
            | (s == STATUS_RANGE_VALID_LARGE_PULSE)
            | (s == STATUS_RANGE_VALID_NO_WRAP)
        )

    def distance_m(self) -> np.ndarray:
        """返回米制距离数组；无效 zone 填 NaN，便于直接做统计/求最小值。"""
        out = self.distance_mm.astype(np.float64) * 1e-3
        out = np.where(self.valid_mask(), out, np.nan)
        return out

    def summary(self) -> str:
        """单行摘要，用于每帧的标题行。"""
        valid = int(self.valid_mask().sum())
        no_tgt = int((self.target_status == STATUS_NO_TARGET).sum())
        return (
            f"frame={self.frame_id} t={self.timestamp_s:.3f}s "
            f"valid={valid}/64 no_target={no_tgt}/64 "
            f"motion={int(self.motion_indicator.sum())}/64"
        )


class VL53L5CXSimulator:
    """把 MuJoCo 的米制距离网格转成 ~15Hz 的 VL53L5CX 风格帧。

    输入是"连续、无噪声"的射线距离，本类负责做三件事:
      1. 时间降采样（物理步长通常远小于 1/15 s）
      2. 加测距噪声 + 模拟质量失败
      3. 判定状态码、填充 ULD 各字段
    """

    def __init__(self, config: Optional[VL53L5CXConfig] = None):
        self.cfg = config or VL53L5CXConfig()
        self._rng = np.random.default_rng(self.cfg.seed)
        self._acc = 0.0        # 时间累加器：攒够 1/frame_hz 才产出一帧
        self._time_s = 0.0     # 内部累计的仿真时间
        self._frame_id = 0
        # frame_id=-1 表示"还没产出任何帧"（与第一帧的 0 区分开）
        self._last = VL53L5CXFrame(frame_id=-1)
        # 上一帧的有效距离，用于算 motion_indicator
        self._prev_distance_mm = np.full((8, 8), np.nan, dtype=np.float32)

    def reset(self) -> None:
        """清空内部状态，回到刚构造时的样子（可复用于多次实验）。"""
        self._acc = 0.0
        self._time_s = 0.0
        self._frame_id = 0
        self._last = VL53L5CXFrame(frame_id=-1)
        self._prev_distance_mm[:] = np.nan

    @property
    def last_frame(self) -> VL53L5CXFrame:
        """最近一帧。还没出帧时 frame_id == -1。"""
        return self._last

    def update_due(self, dt: float) -> bool:
        """下一次 update(dt) 是否会产出新帧。不改内部状态。"""
        period = 1.0 / max(float(self.cfg.frame_hz), 1e-9)
        return (self._acc + float(dt)) >= period

    def update(self, distance_m_8x8: np.ndarray, dt: float) -> VL53L5CXFrame:
        """吃进一个 8x8 原始的米制距离网格（-1/NaN 表示无命中），返回最新帧。

        ★ 必须每个物理步都调用：内部用 _acc 累积 dt 判定是否到 1/15 s。
          如果只在需要显示时才调用，周期永远凑不满，frame_id 会一直停在 -1。

        调用频率高于 frame_hz 时，返回的是上一帧缓存（frame_id 不变）。
        """
        self._time_s += dt
        self._acc += dt
        period = 1.0 / self.cfg.frame_hz
        if self._acc < period:
            return self._last        # 还没到一个周期，直接返回旧帧

        # 用 while 而不是 if：万一 dt 很大（或掉帧），一次补齐多个周期，
        # 避免累加器无限增长
        while self._acc >= period:
            self._acc -= period

        raw = np.asarray(distance_m_8x8, dtype=float).reshape(8, 8)
        frame = VL53L5CXFrame(frame_id=self._frame_id, timestamp_s=self._time_s)
        self._frame_id += 1

        # ---- 逐 zone 生成 ULD 字段 ----
        for r in range(8):
            for c in range(8):
                d = raw[r, c]
                self._fill_zone(frame, r, c, d)

        # ---- 运动检测：与上一帧对比 ----
        for r in range(8):
            for c in range(8):
                if not frame.valid_mask()[r, c]:
                    continue         # 本帧无效就不参与比较
                prev = self._prev_distance_mm[r, c]
                cur = frame.distance_mm[r, c]
                # 阈值换算成毫米后再比较
                if np.isfinite(prev) and abs(cur - prev) >= self.cfg.motion_threshold_m * 1000.0:
                    frame.motion_indicator[r, c] = 1

        # 只把"有效"的距离留作下一帧的参考，无效位置保留旧值
        self._prev_distance_mm = np.where(
            frame.valid_mask(), frame.distance_mm, self._prev_distance_mm
        )
        self._last = frame
        return frame

    def _fill_zone(self, frame: VL53L5CXFrame, r: int, c: int, d_m: float) -> None:
        """填充单个 zone 的所有 ULD 字段。

        d_m 是 MuJoCo 给的原始距离（米）；-1 或 NaN 表示没有命中。
        判定顺序：无命中 → 加噪声 → 太近 → 太远 → 质量失败 → 有效。
        """
        # 环境光：仿真里给个暗室量级的随机值
        ambient = float(self._rng.uniform(0.5, 2.0))
        frame.ambient_per_spad[r, c] = ambient

        # ---- 情况 1：MuJoCo 报 -1，说明射线没打到任何几何 ----
        if not np.isfinite(d_m) or d_m < 0:
            frame.target_status[r, c] = STATUS_NO_TARGET
            frame.nb_target_detected[r, c] = 0
            # 无目标时也有微弱底噪
            frame.signal_per_spad[r, c] = float(self._rng.uniform(0.0, 0.5))
            return

        # ---- 加测距噪声 ----
        sig_m = _sigma_m(max(d_m, self.cfg.min_range_m))
        d_noisy = d_m + float(self._rng.normal(0.0, sig_m))   # 高斯噪声
        # 报告的 sigma 在理论值上下浮动 ±20%，更接近真实驱动的表现
        sigma_mm = sig_m * 1000.0 * float(self._rng.uniform(0.8, 1.2))
        frame.range_sigma_mm[r, c] = sigma_mm

        # ---- 反射率与信号强度（都很粗糙的经验模型） ----
        # 反射率假设为中等灰度：均值 40%，截断到 5~88%
        reflectance = float(np.clip(self._rng.normal(40.0, 8.0), 5.0, 88.0))
        frame.reflectance[r, c] = reflectance
        # 信号强度按 1/d² 衰减；再加 ±30% 随机波动，上限 4095
        signal = (reflectance / 40.0) * 200.0 / max(d_noisy, 0.05) ** 2
        signal = float(np.clip(signal * self._rng.uniform(0.7, 1.3), 0.0, 4095.0))
        frame.signal_per_spad[r, c] = signal

        max_r = _max_range_m(r, c, self.cfg.conservative)

        # ---- 情况 2：太近，被钳制到最小量程 ----
        if d_noisy < self.cfg.min_range_m:
            frame.target_status[r, c] = STATUS_RANGE_CLIPPED_NEAR
            frame.distance_mm[r, c] = self.cfg.min_range_m * 1000.0
            frame.nb_target_detected[r, c] = 1
            return

        # ---- 情况 3：超出该区量程上限 ----
        # 注意这里不写 distance_mm，保持默认 0；
        # 消费方必须靠 target_status 判断，不能只看数值。
        if d_noisy > max_r:
            frame.target_status[r, c] = STATUS_OUT_OF_BOUNDS
            frame.nb_target_detected[r, c] = 0
            return

        # ---- 情况 4：质量检查（可选） ----
        if self.cfg.enable_quality_fails:
            # 回波太弱
            if signal < 3.0:
                frame.target_status[r, c] = STATUS_SIGNAL_FAIL
                frame.nb_target_detected[r, c] = 0
                return
            # 抖动过大：阈值随距离放宽（远距离本身就更不准）
            if sigma_mm > max(25.0, 0.08 * d_noisy * 1000.0):
                frame.target_status[r, c] = STATUS_SIGMA_FAIL
                frame.nb_target_detected[r, c] = 0
                return
            # 2% 概率遇到多路径/大脉冲：距离仍可信，但打个标记
            if self._rng.random() < 0.02:
                frame.target_status[r, c] = STATUS_RANGE_VALID_LARGE_PULSE
                frame.distance_mm[r, c] = d_noisy * 1000.0
                frame.nb_target_detected[r, c] = 1
                return

        # ---- 情况 5：一切正常 ----
        frame.target_status[r, c] = STATUS_VALID
        frame.distance_mm[r, c] = d_noisy * 1000.0
        frame.nb_target_detected[r, c] = 1
