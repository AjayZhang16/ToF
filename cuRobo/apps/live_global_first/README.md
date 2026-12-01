# GlobalFirst：全局优先 + MPC 回退

场景 / Viser / ToF / 桌子抓取 / 往返抓取按钮与 `live_hybrid_mpc` 相同，**执行策略不同**：

1. **优先**用 MotionPlanner 生成全局轨迹并跟路点执行  
2. 路径受阻时立刻全局重规划（**不做**长时间受控刹车）  
3. **连续失败** N 次（默认 3）→ 切到 **MPC** 继续往目标走  
4. MPC 运行中每隔 M 拍（默认 20）再试全局；**一旦成功 → 切回全局轨迹**

## 运行

```bash
source /home/guangyun/curobo/.venv/bin/activate
cd ~/Desktop/fiveages_w2_mujoco
python cuRobo/apps/live_global_first/main.py --scene table
```

## 关键参数

| 参数 | 默认 | 含义 |
|------|------|------|
| `--global-fail-before-mpc` | 3 | 连续全局失败几次后切 MPC |
| `--global-retry-every` | 20 | MPC 下每隔多少控制拍再试全局 |
| `--replan-cost-threshold` | 0.01 | 碰撞代价超过才重规划（压 1e-4 毛刺） |
| `--replan-confirm-checks` | 2 | 连续几次超阈值才重规划 |
| `--replan-cooldown-s` | 0.8 | 两次重规划最短间隔 |
| `--scene-tcp-step` | 0.03 | 末端位移达到 3cm 才灌场景 |
| `--check-tcp-step` | 0.03 | 末端位移达到 3cm 才检查剩余路径 |
| `--scene-every` / `--check-every` | 0 | 可选按拍数触发；0=只用位移 |
| `--opt-dt` | 0.03 | 控制节拍（秒） |

灌场景：障碍写入固定 `slot_0…`，首次 `load_collision_model`，之后只改 pose/dims/enable（planner/MPC 各一份，不再对 planner 重复全量加载）。

默认 `--obs-repr voxel`：体素确认 → 贪心合并 → **ObstacleTracker** 再消抖；`--obs-repr cluster` 仍是聚类后再 Tracker。`--no-obs-filter` 可关掉 Tracker。

旧版 Hybrid（全程 MPC 跟踪全局种子）仍可用：

```bash
python cuRobo/apps/live_hybrid_mpc/main.py --scene table
```
