# live_shell

统一运行时：**一个进程**里用 Viser 下拉框切换 Demo。

```bash
source ~/curobo/.venv/bin/activate
cd ~/Desktop/fiveages_w2_mujoco
python cuRobo/apps/live_shell/main.py --scene table --obs-repr cluster
```

| Demo | 说明 |
|------|------|
| 场景1 · 全局优先抓取 | `grasp`：去目标，以及往返抓取（去→抓→回） |
| 场景1 · 全局规划重试 | `motion_replan` |
| 场景2 · 紧急避障 | `emergency_stop`：抓取途中突然出现障碍，刹停后 MPC 回 home |
| 场景3 · nullspace_MPC | MPC 钉 XYZ + 碰撞 |
| 场景4 · nullspace_custom | 自写零空间 |

`--demo grasp|motion_replan|emergency_stop|nullspace_mpc|nullspace_custom` 只决定初始项。

主循环每个 `--opt-dt`（默认 0.03 s）锁步一次：Demo 规划 → 执行一步运动。ToF 仍按 `--sensor-hz`（默认 15 Hz）出帧；只有新帧到达时才重新采样射线并重建点云障碍，中间拍沿用上一帧障碍。路径检查和控制仍每拍进行。

## MuJoCo 录制

Viser 里 **MuJoCo 录制 → 开始录制 / 停止并保存**。视角跟 **MuJoCo 窗口** 一致（你在窗口里拖相机即可）。默认输出 `recordings/mujoco_*.mp4`。

```bash
python cuRobo/apps/live_shell/main.py --scene table --obs-repr cluster \
  --record-fps 30 --record-width 1280 --record-height 720
```
