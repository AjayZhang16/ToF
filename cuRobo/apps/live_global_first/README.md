# GlobalFirst（兼容入口）

实现已迁到 **`cuRobo/demos/grasp/`**。本目录仅保留薄启动器。

## 运行

```bash
source /home/guangyun/curobo/.venv/bin/activate
cd ~/Desktop/fiveages_w2_mujoco

# 推荐
python cuRobo/apps/live_shell/main.py --demo grasp --scene table --obs-repr cluster

# 旧命令仍可用（内部 --demo grasp）
python cuRobo/apps/live_global_first/main.py --scene table --obs-repr cluster
```

策略说明见 [`../../demos/README.md`](../../demos/README.md) 与原 GlobalFirst 行为：

1. 优先 MotionPlanner 全局轨迹  
2. 路径受阻立即重规划  
3. 连续失败 → MPC，周期性再试全局  

关键参数与以前相同（`--replan-cost-threshold`、`--global-fail-before-mpc` 等），由 `demos/grasp/run.py` 解析。
