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

# 查看模型
python -m mujoco.viewer --mjcf models/scene.xml

# 全局优先规划（桌面抓取）
python cuRobo/apps/live_global_first/main.py --scene table --obs-repr cluster

# Hybrid：全局指路 + MPC 跟踪
python cuRobo/apps/live_hybrid_mpc/main.py --scene table

# ToF 点云可视化
python sensors/test/live_tof.py --obstacles
```

浏览器打开终端打印的 Viser 地址。

## 主入口一览

| 脚本 | 作用 |
|------|------|
| `cuRobo/apps/live_global_first` | 全局轨迹优先，失败切 MPC |
| `cuRobo/apps/live_hybrid_mpc` | MotionPlanner + MPC 局部跟踪 |
| `cuRobo/apps/live_motion_replan` | 全轨迹开环 + 受阻重规划 |
| `cuRobo/apps/live_drag_obstacles` | 拖臂 + ToF 障碍（无规划） |
| `sensors/test/live_tof.py` | ToF 终端 + MuJoCo 点云 |

## 传感器

右臂多块 VL53L5CX（8×8 rangefinder）。说明见 [`sensors/VL53L5CX.md`](sensors/VL53L5CX.md)。
