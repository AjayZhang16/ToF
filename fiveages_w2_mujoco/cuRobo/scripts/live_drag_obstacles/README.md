# live_drag_obstacles

**无运动规划 / 无 MPC**：你直接拖右臂，ToF 点云与障碍 Cuboid 持续刷新。

## 交互

| 方式 | 作用 |
|------|------|
| 左侧 **关节滑条** | 直接写 `right_joint1…7` |
| 场景里 **`/drag/tcp` gizmo** | 拖 TCP → MuJoCo 雅可比 IK（仅位置，非规划） |
| ToF 点云 / Cuboid | 按 `--sensor-hz` 更新 |

## 运行

```bash
source /home/guangyun/curobo/.venv/bin/activate
cd ~/Desktop/fiveages_w2_mujoco
python cuRobo/scripts/live_drag_obstacles/main.py --obstacles
```

浏览器打开 Viser（默认端口 **8082**）。

## 常用参数

| 参数 | 含义 | 默认 |
|------|------|------|
| `--sensor-hz` | ToF / 障碍重建频率 | 15 |
| `--obs-repr` | `voxel` / `cluster` | voxel |
| `--port` | Viser 端口 | 8082 |
| `--ik-iters` | 每次拖动 IK 迭代 | 12 |
| `--no-tcp-ik` | 关掉 TCP 拖动 IK，只保留滑条 |

障碍管线复用 `live_motion_replan/obstacles.py`（体素+消抖）。
