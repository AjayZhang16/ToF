# FiveAges W2 MuJoCo + cuRobo

轮式双臂 W2 的 MuJoCo 仿真，右臂 ToF 点云避障，cuRobo 全局规划 / Hybrid MPC。

环境、依赖与入口详见 **[ENVIRONMENT.md](ENVIRONMENT.md)**。

## 目录

```
fiveages_w2_mujoco/
├── models/                 # MJCF + assets（网格）
│   ├── scene.xml
│   ├── scene_table.xml
│   └── assets/
├── sensors/                # VL53L5CX 模型与 ToF 测试
├── cuRobo/
│   ├── apps/               # ★ 运行入口
│   ├── lib/                # 障碍 / 轨迹可视化 / 物理 / 规划辅助
│   └── robot/              # 右臂 cuRobo 模型
├── ENVIRONMENT.md
└── README.md
```

## 快速开始

```bash
source ~/curobo/.venv/bin/activate
cd ~/Desktop/fiveages_w2_mujoco

python cuRobo/apps/live_shell/main.py --scene table --obs-repr cluster
```

| 参数 | 作用 |
|------|------|
| `--scene table` | 在 `scene.xml` 上注入桌面场景（桌子、杯子、障碍）。可选 `none` / `obstacles` / `table`。 |
| `--obs-repr cluster` | ToF 点云障碍用聚类 Cuboid 表示。可选 `voxel`（体素）或 `cluster`（聚类）。 |

浏览器打开终端打印的 Viser 地址。Viser「当前 Demo」下拉可切换场景；`--demo grasp|motion_replan|nullspace_mpc|nullspace_custom` 只决定初始项。

## 主入口一览

### 新入口

| 脚本 | 作用 |
|------|------|
| `cuRobo/apps/live_shell` | 统一 Live Shell：grasp / motion_replan / nullspace_mpc / nullspace_custom |

### 旧入口

| 脚本 | 作用 |
|------|------|
| `cuRobo/apps/live_global_first` | 兼容启动器，内部 `--demo grasp` |
| `cuRobo/apps/live_hybrid_mpc` | MotionPlanner + MPC 局部跟踪 |
| `cuRobo/apps/live_motion_replan` | 全轨迹开环 + 受阻重规划 |
| `cuRobo/apps/live_drag_obstacles` | 拖臂 + ToF 障碍（无规划） |
| `sensors/test/live_tof.py` | ToF 终端 + MuJoCo 点云 |

## 模型

MuJoCo 整机 MJCF 在 `models/`，网格在 `models/assets/`。

| 文件 | 作用 |
|------|------|
| `models/scene.xml` | FiveAges W2 整机：轮式底盘、腰腹、头、左右臂与灵巧手；右臂挂 22 块 VL53L5CX。仿真步长 1 ms。 |
| `models/scene_table.xml` | 在整机上叠加右手前方桌子、杯槽、水杯、粉墙/蓝障。Demo 启动用 `--scene table` 运行时注入同等布局，不必单独加载此文件。 |

只看模型：

```bash
python -m mujoco.viewer --mjcf models/scene.xml
python -m mujoco.viewer --mjcf models/scene_table.xml
```

cuRobo 规划用右臂模型：`cuRobo/robot/fiveages_w2_right_arm.yml` / `.urdf`（基座 `right_base_link`，工具系 `right_tcp`）。

## 传感器

右臂多块 VL53L5CX（8×8 rangefinder）。说明见 [`sensors/VL53L5CX.md`](sensors/VL53L5CX.md)。
