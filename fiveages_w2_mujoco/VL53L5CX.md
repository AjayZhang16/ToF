# VL53L5CX (8×8) — datasheet-aligned MuJoCo model

Aligned to ST DS13754 / ULD-style outputs as far as MuJoCo `rangefinder` allows.

## Matched / approximated

| Item | Datasheet | Simulation |
|------|-----------|------------|
| Zones | 8×8 | 8×8 `rangefinder` |
| Detection FoV | **45°×45°** (63° diagonal), sharpener 14% | Zone rays span **45.0°×45.0°** |
| FoI reference | 50°@75% / 65°@10% | Detection volume used (Table 2) |
| Max range | up to 400 cm | raw `cutoff=4.0` m; post-process caps inner/corner |
| Min range | 2 cm | **0.02 m** in `vl53l5cx_model.py` |
| Rate | 8×8 continuous **15 Hz** | enforced in `vl53l5cx_model.py` |
| Accuracy | ±15 mm (20–200 mm); ~±4–5% farther (2.7σ) | MJCF `noise=0.006`; finer model in Python |
| Package | 6.4×3.0×1.5 mm | visual box matched |

## Per-zone ULD-like fields (`VL53L5CXFrame`)

| Field | Meaning |
|-------|---------|
| `distance_mm` | Reported range (mm) |
| `target_status` | ST-like status code (see below) |
| `range_sigma_mm` | Estimated ranging sigma |
| `signal_per_spad` | Crude signal strength |
| `ambient_per_spad` | Crude ambient |
| `reflectance` | Estimated reflectance % |
| `nb_target_detected` | 0/1 in this sim |
| `motion_indicator` | 1 if zone moved vs previous valid frame |

### `target_status` codes

| Code | Name | Notes |
|------|------|-------|
| 0 | NOT_UPDATED | Cached / not yet measured |
| 5 | VALID | Usable |
| 6 | SIGMA_FAIL | Noise too high |
| 7 | SIGNAL_FAIL | Weak return |
| 8 | VALID_LARGE_PULSE | Report distance, treat carefully |
| 9 | VALID_NO_WRAP | Reserved |
| 10 | CLIPPED_NEAR | Below min range |
| 11 | NO_TARGET | No hit / empty |
| 12 | WRAPAROUND | Reserved |
| 13 | OUT_OF_BOUNDS | Beyond zone capability (sim) |

Use `frame.valid_mask()` / `frame.distance_m()` for 避障 (NaN where invalid).

## Still not modeled

Multi-target histogram peaks, cover-glass crosstalk calibration, true ambient photon
statistics, sharpener tuning, I2C/API timing.

## Usage

Viewer:
```bash
conda activate mujoco_w2
python -m mujoco.viewer --mjcf /home/guangyun/Desktop/fiveages_w2_mujoco/scene.xml
```

Read + post-process (recommended):
```bash
conda activate mujoco_w2
cd ~/Desktop/fiveages_w2_mujoco
python test/test_tof.py --box -v           # headless + test box in front of ToF
python test/test_tof.py --box --viewer -v  # viewer + console dump
```

In code:
```python
import mujoco
from test_tof import VL53L5CXReader
from vl53l5cx_model import VL53L5CXSimulator, VL53L5CXConfig

m = mujoco.MjModel.from_xml_path("scene.xml")
d = mujoco.MjData(m)
reader = VL53L5CXReader(m)
tof = VL53L5CXSimulator(VL53L5CXConfig())

while True:
    mujoco.mj_step(m, d)
    raw = reader.raw_grid_m(d)          # 8x8 meters, -1 = no hit
    frame = tof.update(raw, m.opt.timestep)
    dist_m = frame.distance_m()         # NaN where invalid
    status = frame.target_status
```

Mount: `right_vl53l5cx_1` … `right_vl53l5cx_20`，对应右臂 `pcb1`–`pcb20`（见 `test/tof_mounts_left_link5.json`）。每只 64 条射线。
