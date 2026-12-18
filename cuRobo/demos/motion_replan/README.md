# 场景1 · motion_replan（全局规划多次重试）

用 MotionPlanner 生成完整轨迹并开环回放。执行中若剩余路点被挡住，受控减速停下，以实际关节状态为起点，对**同一目标**重新规划。不切换 MPC。

场景与 `grasp` 相同：桌子、杯子、粉墙；小蓝方停远处。

## 运行

```bash
python cuRobo/apps/live_shell/main.py --scene table --obs-repr cluster --demo motion_replan
```

Viser 下拉选 **场景1 · 全局规划重试**。拖目标 →「确认：开始（全局规划重试）」。

## 流程

```text
拖目标 → 确认
  → MotionPlanner 规划完整轨迹
  → 按控制周期回放路点
  → live_shell 每拍读障碍后检查剩余碰撞（独立入口仍可用 check_every）
  → 挡住：controlled_stop → 同目标 replan（最多 max_replans 次）
  → 新轨迹须贴近原剩余路径，且不明显反向；否则继续原轨迹
  → TCP 误差 < reach_tol 或轨迹播完 → 结束
```

## 文件

- `controller.py` — 规划、检查、减速、重试
- `session.py` — live_shell 插件
- `run.py` — 兼容入口
