# live_hybrid_mpc

模仿官方文档思路（[MpcSolver](https://nvlabs.github.io/curobo/v0.7.6/_api/curobo.wrap.reacher.mpc.html)）：

> MPC 只做**局部**优化，易在关节限位或障碍后卡住；全局轨迹用 **MotionGen / MotionPlanner**。

## 算法

```text
拖 /goal/tcp → 确认
  1) MotionPlanner.plan_pose  → 全局碰撞自由轨迹（缓存，用于监控）
  2) MPC.update_goal + graph_seed → 局部反应式控制器对准同一笛卡尔目标
  3) 控制环（opt_dt）：
       末端位移达 --scene-tcp-step（默认 3cm）才灌 ToF/桌面障碍
       位移达 --check-tcp-step 才查剩余全局路径
       碰撞代价 ≥ --replan-cost-threshold（默认 0.01），连续确认 + 冷却后
         → 减速 → MotionPlanner 重规划 → MPC 再 seed
       否则 MPC.optimize_action_sequence → 取近端命令窗帧（默认窗末 -1）
         → 直接写回（或 --servo-cmd）
       单步关节位移过大 → 零速 + graph_seed 软重启
       （路径碰撞门控与 live_global_first 一致，抑制 1e-4 级毛刺）
  4) TCP 误差 < reach_tol → 结束
```

与其它脚本对比：

| 脚本 | 全局 | 执行 |
|------|------|------|
| `live_motion_replan` | MotionPlanner | 开环回放轨迹 |
| `live_global_first` | MotionPlanner 优先，失败切 MPC | 全局跟点 / MPC |
| **`live_hybrid_mpc`** | MotionPlanner 轨迹 + 阻挡重规划 | **MPC + Servo 局部跟踪** |

## 运行

```bash
source /home/guangyun/curobo/.venv/bin/activate
cd ~/Desktop/fiveages_w2_mujoco
python cuRobo/apps/live_hybrid_mpc/main.py --scene obstacles   # ToF 方块障碍（默认无物理）
python cuRobo/apps/live_hybrid_mpc/main.py --scene table       # 桌子+水杯（默认开 mj_step）
# 也可用独立 MJCF：python -m mujoco.viewer --mjcf scene_table.xml
```

浏览器打开 Viser → 拖目标 →「确认：开始 Hybrid」。

右手抓取：GUI「右手抓取」里「抓紧 / 松开」。`--scene table` 会接入 MuJoCo `mj_step`；手靠近杯子并抓紧后闩锁到掌心，松开即释放。可用 `--no-physics` 关掉。

## 常用参数

| 参数 | 含义 | 默认 |
|------|------|------|
| `--opt-dt` | MPC/伺服节拍 | 0.03 |
| `--scene-every` | 障碍灌入 MPC 的步间隔 | 3 |
| `--soft-dq` | 单步关节位移阈值（超则软重启） | 0.35 |
| `--plan-collision-activation` | 规划/MPC 激活距离 | 0.03 |
| `--check-collision-activation` | 全局剩余路径检查 | 0.01 |
| `--max-replans` | 阻挡后最大重规划次数 | 8 |

右臂：`right_tcp` / `fiveages_w2_right_arm.yml`。障碍管线复用 `live_motion_replan/obstacles.py`（体素+消抖）。
