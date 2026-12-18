# VL53L5CX（8×8）——对齐数据手册的 MuJoCo 模型

在 MuJoCo `rangefinder` 能做到的范围内，对齐 ST DS13754 / ULD 风格输出。

## 已对齐 / 近似

| 项目     | 数据手册                                  | 仿真                                       |
| -------- | ----------------------------------------- | ------------------------------------------ |
| 分区     | 8×8                                       | 8×8 `rangefinder`                          |
| 探测视场  | **45°×45°**（对角线 63°），sharpener 14%  | 分区射线覆盖 **45.0°×45.0°**               |
| FoI 参考 | 50°@75% / 65°@10%                         | 使用探测体积（表 2）                       |
| 最大量程 | 最高 400 cm                               | 原始 `cutoff=4.0` m；后处理再限制内圈/角落 |
| 最小量程 | 2 cm                                      | `vl53l5cx_model.py` 中为 **0.02 m**        |
| 帧率     | 8×8 连续测距 **15 Hz**                    | 由 `vl53l5cx_model.py` 强制                |
| 精度     | ±15 mm（20–200 mm）；更远约 ±4–5%（2.7σ） | MJCF `noise=0.006`；更细的模型在 Python 中 |
| 封装     | 6.4×3.0×1.5 mm                            | 视觉方块尺寸对齐                           |

## 每分区 ULD 风格字段（`VL53L5CXFrame`）

| 字段                 | 含义                               |
| -------------------- | ---------------------------------- |
| `distance_mm`        | 上报距离（mm）                     |
| `target_status`      | ST 风格状态码（见下）              |
| `range_sigma_mm`     | 测距标准差估计                     |
| `signal_per_spad`    | 粗略信号强度                       |
| `ambient_per_spad`   | 粗略环境光                         |
| `reflectance`        | 估计反射率 %                       |
| `nb_target_detected` | 本仿真中为 0/1                     |
| `motion_indicator`   | 相对上一有效帧，该分区有移动则为 1 |

### `target_status` 状态码

| 码 | 名称              | 说明                   |
| -- | ----------------- | ---------------------- |
| 0  | NOT_UPDATED       | 缓存 / 尚未测量        |
| 5  | VALID             | 可用                   |
| 6  | SIGMA_FAIL        | 噪声过大               |
| 7  | SIGNAL_FAIL       | 回波过弱               |
| 8  | VALID_LARGE_PULSE | 会上报距离，需谨慎使用 |
| 9  | VALID_NO_WRAP     | 保留                   |
| 10 | CLIPPED_NEAR      | 低于最小量程           |
| 11 | NO_TARGET         | 未命中 / 空            |
| 12 | WRAPAROUND        | 保留                   |
| 13 | OUT_OF_BOUNDS     | 超出本仿真分区能力     |

避障请用 `frame.valid_mask()` / `frame.distance_m()`（无效处为 NaN）。

## 尚未建模

多目标直方图峰值、盖板串扰标定、真实环境光子统计、sharpener 调参、I2C/API 时序。

## 用法

查看模型：
```bash
source ~/curobo/.venv/bin/activate
python -m mujoco.viewer --mjcf models/scene.xml
```

读取 + 后处理（推荐）：
```bash
source ~/curobo/.venv/bin/activate
cd ~/Desktop/fiveages_w2_mujoco
python sensors/test/live_tof.py --obstacles -v   # 查看器 + ToF 网格（推荐）
python sensors/test/live_tof_single.py --obstacles
```

代码中：
```python
import mujoco
from test_tof import VL53L5CXReader
from vl53l5cx_model import VL53L5CXSimulator, VL53L5CXConfig

m = mujoco.MjModel.from_xml_path("models/scene.xml")
d = mujoco.MjData(m)
reader = VL53L5CXReader(m)
tof = VL53L5CXSimulator(VL53L5CXConfig())

while True:
    mujoco.mj_step(m, d)
    raw = reader.raw_grid_m(d)          # 8x8 米制，-1 = 未命中
    frame = tof.update(raw, m.opt.timestep)
    dist_m = frame.distance_m()         # 无效处为 NaN
    status = frame.target_status
```

安装位置：`right_vl53l5cx_1` … `right_vl53l5cx_22`，对应右臂 `pcb1`–`pcb22`（见 `sensors/test/tof_mounts_left_link5.json`）。每只 64 条射线。
