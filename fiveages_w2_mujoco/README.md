# FiveAges W2 MuJoCo 仿真（LinkerHand O7）

把 FiveAges W2 轮式双臂机器人移植到 MuJoCo。保留 URDF 全部视觉网格，
使用 GLB 的 baseColorFactor 作为材质；碰撞几何体放在 group 3（半透明叠加显示）。

## 目录结构

```
fiveages_w2_mujoco/
├── scene.xml                  # MJCF 场景入口（推荐使用）
├── scene_table.xml            # 右手前方桌子+水杯（include scene.xml）
├── fiveages_w2.xml            # scene.xml 的副本
├── fiveages_w2_complete.urdf  # 原始 URDF（上游来源）
├── fiveages_w2_gazebo.sdf     # Gazebo 格式（固定关节已 lump）
├── assets/                    # 网格文件（188 MB，78 个 obj）
├── w2_control/                # 机械臂控制库（纯 Python，无 ROS 依赖）
├── vl53l5cx_model.py          # VL53L5CX 传感器后处理库
├── test/                      # 测试与演示脚本
│   ├── test_tof.py            # 传感器读取（终端打印）
│   ├── live_tof.py            # 传感器可视化（查看器 + 独立终端）
│   └── demo_arm_control.py    # 机械臂控制演示
├── CONTROL.md                 # 控制栈架构说明
├── VL53L5CX.md                # 传感器模型对齐说明
├── docs/                      # 开发日志与截图
│   ├── DEV.md                 # 按日期的开发过程
│   ├── DevNotes.md            # 问题 / tips 备忘
│   └── images/                # 笔记配图
└── cuRobo/                    # ToF 点云 → Mesh.from_pointcloud → Viser 网页
```

## 快速开始

```bash
conda activate mujoco_w2
cd ~/Desktop/fiveages_w2_mujoco
```

### 1. 打开模型查看器

```bash
python -m mujoco.viewer --mjcf scene.xml
```

模型名是 `FiveAges_W2`，网格从同目录的 `assets/` 读取。

地面是 1 m × 1 m 的方格纹理（`<texture builtin="checker">` 程序生成，
不依赖外部图片），方便观察空间尺度：

```xml
<texture name="floor_grid" type="2d" builtin="checker"
         rgb1="0.24 0.28 0.32" rgb2="0.17 0.21 0.25"
         width="512" height="512"/>
<material name="floor_mat" texture="floor_grid"
          texrepeat="10 10" texuniform="true" reflectance="0.02"/>
```

## 执行器配置

54 个 `position` 执行器（每个关节一个）。在查看器里打开 **Control** 面板
（不是 Joint）拖动滑块即可控制。

## 传感器：VL53L5CX 8×8 ToF

右臂上的 20 块 PCB（`pcb1`–`pcb20`）各对应一只 VL53L5CX，挂在 `right_link2`–`right_link5`。
每只仍是 64 个 rangefinder：`right_vl53_1_z00`~`z77` 到 `right_vl53_20_z00`~`z77`。
位姿记在 `test/tof_mounts_left_link5.json`。查看、点云和 MPC 都使用后处理之后的有效距离。
详见 `VL53L5CX.md`。


### 可视化（查看器 + 独立终端实时刷新）

```bash
python test/live_tof.py                # 全部 ToF（较卡）
python test/live_tof_single.py         # 只加载 pcb1 那一只（Control 更跟手）
python test/live_tof_single.py --obstacles
python test/live_tof.py --obstacles    # 左臂前方加方块障碍
python test/live_tof.py --duration 30  # 跑 30 秒
python test/live_tof.py --show-rays    # 同时显示原始射线
python test/live_tof.py --no-points    # 只看数据，不画点云
python test/place_tof_marker.py        # 拖红球记录相对 left_link5 的挂载位姿
```

运行后会同时出现两个窗口：

- `MuJoCo : FiveAges_W2` —— 被动模式查看器，可拖 Control 滑块
- `VL53L5CX ToF` —— 新开的终端，15 Hz 原地刷新 8×8 测距网格

数据通过 mmap 共享内存在两个进程间传递，只跑一份仿真。

#### 点云显示

默认可视化**不画黄色射线**，而是把每条射线的命中点画成小圆球，形成三维点云。
小球按距离渐变配色（红→橙→黄→绿→青→蓝），与终端里的数字颜色一致。

实现要点：

- `scene.xml` 里 64 条射线 geom 和 64 个 sensor site 都放在 **group 4**
- 运行时 `v.opt.geomgroup[4] = 0` / `v.opt.sitegroup[4] = 0` 隐藏它们
- 每帧用 `sensordata` 距离在命中处画球，写进 `viewer.user_scn`

点云直接用 `data.sensordata` 的距离：`hit = site_xpos + site_z × dist`，
不再二次 `mj_ray`（传感器已在 `mj_step` 里算过）。

| 参数 | 说明 |
|---|---|
| `--points` | 画点云小球（默认开启） |
| `--no-points` | 关闭点云 |
| `--show-rays` | 同时显示原始射线 capsule 和 site |
| `--cutoff N` | 超过 N 米不画点（默认 4.0，与 XML 一致） |
| `--scene obstacles` / `--obstacles` | 注入 ToF 方块障碍簇 |
| `--scene table` | 右手前方桌子 + 水杯（也可用 `scene_table.xml`） |
| `--sensor N` / 前缀 | 初始选中的 ToF（运行中可在 ToF 终端切换） |
| `--sensor-hz` | rangefinder 采样率，默认 **15**（与真实 VL53L5CX 一致；物理仍 1 kHz） |

ToF 终端按键（焦点在该终端窗口）：

| 键 | 作用 |
|---|---|
| `0`–`8` | 同时切换「查看」和「画球」到该传感器 |
| `v` 再按数字 | 只改终端查看 |
| `p` 再按数字 | 只改点云画球 |
| `p` 再按 `-` | 关闭画球 |
| `[` / `]` | 上一个 / 下一个（查看+画球一起变） |

### 输出里的单位

| 显示 | 含义 |
|---|---|
| `312` 这类数字 | 距离，单位 **mm** |
| `<20` | 距离过近，被钳制在 20 mm |
| `>4m` | 超出 4.0 m 截止距离 |
| `--` | 无回波（NO_TARGET） |
| `r0`~`r7` / `c0`~`c7` | 网格行列号，不是数值 |

## 机械臂控制

HOLD / HOME / MOVEJ / POSE 状态机 + TANH 关节插值 + 阻尼最小二乘 IK。
详见 `CONTROL.md`。

```bash
python test/demo_arm_control.py            # 无头自检：HOME → MOVEJ → POSE
python test/demo_arm_control.py --viewer   # 可视化，末端画圆
```

代码里调用：

```python
import mujoco
from w2_control import ArmController

m = mujoco.MjModel.from_xml_path("scene.xml")
d = mujoco.MjData(m)
ctrl = ArmController(m, d)

ctrl.command(1)                                 # HOME
ctrl.wait_until_settled()

ctrl.set_joint_target(q_goal)                   # 关节空间
ctrl.set_ee_pose("left", [0.62, 0.52, 0.87])    # 笛卡尔（位置）
ctrl.set_ee_pose("left", p, R)                  # 笛卡尔（位置 + 姿态）
ctrl.set_ee_delta("left", [0.05, 0, 0.02])      # 相对增量
ctrl.hold()                                     # 锁定

ctrl.step(dt)                                   # 写 ctrl + mj_step
```

实测精度：IK 单点约 0.3 mm / 5–6 次迭代；到达后稳态 0.7–0.8 mm。

## 已知问题

1. **两个激光雷达质量异常** —— `fiveages_w2_complete.urdf` 里写的是 3696.2 kg
   （实际约 1 kg）。MJCF（`scene.xml` / `fiveages_w2.xml`）已改成 1 kg，
   但 URDF 和 SDF 仍是旧值。源头在 `fa_w2_ws/install/sensor_models` 包。
   注意：lidar 挂在固定基座上，不影响关节动力学。

2. **空场景几乎无点云** —— 零位时 ToF 朝向空旷处，多数射线返回 `-1`。
   用 `python test/live_tof.py --obstacles` 可在左臂前方加方块墙做验证
   （`MjSpec` 运行时注入，不改 `scene.xml`）。

3. **零位是奇异位形** —— `qpos=0` 时雅可比秩只有 5。控制时须从非奇异的
   HOME 位姿出发（`HOME_POS` 已避开）。
