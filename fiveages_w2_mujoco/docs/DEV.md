# 开发日志（DEV）

按日期记录功能改动、主要涉及文件，以及常用启动方式。  
更碎的问题备忘见同目录 `DevNotes.md`；用法总览见仓库根目录 `README.md`。

环境：

```bash
conda activate mujoco_w2
cd ~/Desktop/fiveages_w2_mujoco
```

---

## 2026-11-09

### 做了什么

- 排查整机质量异常：URDF 里左右激光雷达质量离谱，MJCF 侧已改为约 **1 kg**。
- 确认上游控制器依赖 `ros2_control`，计划在本仓库用纯 Python 重写规划/控制。

### 主要文件

- `scene.xml` / `fiveages_w2.xml`（lidar 质量）
- `fiveages_w2_complete.urdf`（上游仍可能是旧值，已知问题）

### 启动

```bash
python -m mujoco.viewer --mjcf scene.xml
```

---

## 2026-11-11

### 做了什么

- 基于 `fa_w2_ws` 思路重写机械臂控制栈（无 ROS）：状态机 + 插值 + IK。
- 增加控制演示脚本。

### 主要文件

- `w2_control/`（`controller.py` / `fsm.py` / `kinematics.py` 等）
- `test/demo_arm_control.py`
- `CONTROL.md`

### 功能要点

- 支持 HOLD / HOME / MOVEJ / POSE
- 关节空间与笛卡尔（左右臂）指令
- 查看器里可跑末端画圆等演示

### 启动

```bash
python test/demo_arm_control.py            # 无头自检
python test/demo_arm_control.py --viewer   # 可视化
```

---

## 2026-11-12

### 做了什么

#### 1. ToF 实时可视化

- 查看器 + 独立终端双进程；mmap 传 8×8 距离/状态。
- 默认用命中点**小球点云**（按距离上色），隐藏 group 4 射线/site。
- 可选左臂前方方块障碍（`--obstacles` / `--box`），便于空场景立刻看到回波。

#### 2. 多 ToF 挂载

- 用可拖 mocap 标记球记录相对 `left_link5` 的位姿。
- 在 `left_link5` 上增加 8 个 VL53L5CX（合计 9 只，每只 64 条 rangefinder）。
- 挂载表：`test/tof_mounts_left_link5.json`。
- 修正若干嵌入碰撞体的传感器位置；可视化 `*_ray` capsule 的 alpha 设为 0，避免假射线互相命中造成「悬空点」。

#### 3. 性能

- 全量 9 只 ToF 时，`mj_step` 里 rangefinder 曾按 **1 kHz** 全算，单核打满、Control 几乎跟不动。
- 改为按真实芯片约 **15 Hz** 采样（平时 `mjDSBL_SENSOR`，到周期再 `mj_forward`）。
- 点云改为直接用 `sensordata` 画球，不再二次 `mj_ray`。
- 另提供只保留原始一只传感器的脚本，方便调关节。

#### 4. 交互选传感器

- ToF 终端可切换：查看哪一只、点云画哪一只（其它关闭）。

### 主要文件

| 文件 | 作用 |
|------|------|
| `test/live_tof.py` | 全传感器可视化 + 终端交互 |
| `test/live_tof_single.py` | 仅原始 `left_vl53_z` |
| `test/place_tof_marker.py` | 拖球记录挂载位姿 |
| `vl53l5cx_model.py` | 15 Hz 后处理 / 状态码 |
| `scene.xml` / `fiveages_w2.xml` | 多 ToF body/site/sensor；ray alpha |
| `test/tof_mounts_left_link5.json` | 额外 8 只挂载参数 |

### 启动

```bash
# 推荐：先单传感器调关节 / 看点云
python test/live_tof_single.py
python test/live_tof_single.py --obstacles

# 全传感器（15 Hz 采样后可交互）
python test/live_tof.py
python test/live_tof.py --obstacles
python test/live_tof.py --sensor 3          # 初始选中下标 3
python test/live_tof.py --sensor-hz 15
python test/live_tof.py --no-points
python test/live_tof.py --show-rays         # group4；ray 已透明，线几乎看不见

# 记录新挂载位姿（父连杆默认 left_link5）
python test/place_tof_marker.py
# 双击红球 → Ctrl+左键平移 / Ctrl+右键旋转 → Space 打印描述
```

### ToF 终端按键（焦点在该终端）

| 键 | 作用 |
|----|------|
| `0`–`8` | 查看 + 画球都切到该传感器 |
| `v` + 数字 | 只改终端显示 |
| `p` + 数字 | 只改点云 |
| `p` + `-` | 关闭画球 |
| `[` / `]` | 上一个 / 下一个 |

### 已知 tips

- 悬空点：多半是 rangefinder 打到了其它传感器的 `*_ray` 可视化 capsule；`rgba` alpha=0 后射线会忽略它们（见 `DevNotes.md` / `images/` 截图）。
- 物理步长仍是 `timestep=0.001`；变快的关键是 **传感器不要每步都算**。

### 后续可做

- 继续优化仿真环境（参考 `https://daehwakim.com/armor/`）
- 需要时用 `mj_multiRay` 替代内置 rangefinder，进一步控射线成本
- `--show-rays` 可改为画在 `user_scn`，与测距解耦

---

## 脚本速查

| 脚本 | 一句话 |
|------|--------|
| `python -m mujoco.viewer --mjcf scene.xml` | 只看模型 / Control |
| `python test/live_tof_single.py` | 单 ToF，跟手 |
| `python test/live_tof.py` | 多 ToF + 终端切换 |
| `python test/place_tof_marker.py` | 标定挂载位姿 |
| `python test/demo_arm_control.py [--viewer]` | 手臂控制演示 |
