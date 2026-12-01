# live_motion_replan

用 **MotionPlanner 生成完整轨迹**，执行时用 `curobo.scene` 更新 ToF 障碍；若剩余路点被挡住，则**受控减速停下**，以实际关节状态为起点，**对同一目标重规划**。

与 `live_mpc_pointcloud.py`（逐步 MPC）不同：本项目是「先全局规划 → 回放 → 发现阻挡再重规划」。

## 流程

```text
拖 /goal/tcp → 确认
  → MotionPlanner.plan_pose（IK + RRT + TrajOpt）→ 插值轨迹
  → 按 exec_dt 回放关节路点，写回 MuJoCo
  → 周期性：ToF → Cuboid → load_collision_model
  → 对剩余路点做 sphere 碰撞检查
  → 若挡住：controlled_stop → 同目标 replan
  → TCP 误差 < reach_tol 或轨迹播完 → 结束
```

## 运行

```bash
source /home/guangyun/curobo/.venv/bin/activate
cd ~/Desktop/fiveages_w2_mujoco

python cuRobo/apps/live_motion_replan/main.py --scene obstacles
python cuRobo/apps/live_motion_replan/main.py --scene table       # 桌子+水杯抓取
# 兼容旧参数：--obstacles ≡ --scene obstacles
```

浏览器打开 Viser（默认 `http://localhost:8080`）：拖目标 →「确认：开始规划执行」。

`--scene table` 与 Hybrid 对齐：桌子/横放杯/可拖桌面障碍、右手开合闩锁、`mj_step` 物理（可用 `--no-physics` 关）。

## 常用参数

| 参数 | 含义 | 默认 |
|------|------|------|
| `--scene` | `none` / `obstacles` / `table` | none |
| `--exec-dt` | 轨迹回放节拍 | 0.02 |
| `--check-every` | 每 N 步检查剩余碰撞 | 3 |
| `--max-replans` | 最大重规划次数 | 8 |
| `--reach-tol` | 到达阈值（米） | 0.02 |
| `--no-trajopt` | 规划只用 RRT 拟合（更快） | off |
| `--no-tof-collision` | 不用 ToF 障碍 | off |
| `--plan-collision-activation` | 规划时尽早远离障碍 | 0.03（3cm） |
| `--check-collision-activation` | 执行中碰撞检查激活距离 | 0.01（1cm） |
| `--obs-repr` | `voxel`（精细）/ `cluster` | voxel |
| `--voxel-size` | 体素边长 | 0.035 |
| `--sphere-radius` | 外扩 pad | 0.006 |
| `--max-cuboids` | 最大障碍块数 | 96 |
| `--obs-repr cluster` 时 `--cluster-eps` | DBSCAN 邻域 | 0.035 |
| `--no-cuda-graph` | 关闭 CUDA graph | off |
| `--stop-steps` / `--stop-decay` | 受控减速 | 16 / 0.72 |

## 文件

```
live_motion_replan/
├── README.md
├── __main__.py
├── main.py           # Viser / MuJoCo 主循环
├── planner_exec.py   # 规划、碰撞检查、减速、重规划
└── obstacles.py      # ToF → Cuboid / 自滤
```

当前控制 **右臂**（`right_tcp` / `fiveages_w2_right_arm.yml`）。
