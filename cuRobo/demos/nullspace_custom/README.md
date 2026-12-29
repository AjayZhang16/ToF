# 场景4 · nullspace_custom

自写零空间避障：`controller.py` 中的 `CustomNullspaceAlgorithm.step` 将避障速度投影到末端任务的零空间。

## 运行

```bash
python cuRobo/apps/live_shell/main.py --scene table --obs-repr cluster
```

Viser 下拉选 **场景4 · nullspace_custom**。点预设「场景4」会把末端 IK 到 `(0.624, -0.285, 1.391)`，目标坐标系也落在同一点；拖 gizmo 可微调臂位后再点开始。

**固定末端姿态**默认关闭，只固定 TCP 位置。勾选后同时保持点击「开始」时的实际朝向，状态栏显示角度误差 `rot_err`。运行中可以切换；中途勾选会回到本次启动时的朝向，不会重设位置目标。七轴臂在非奇异位形下，固定姿态后用于避障的冗余自由度从 4 个降到 1 个。

切入场景4 时会把抓取桌（含杯槽）、杯子和粉墙 `table_obs_left` **停泊到远处**；原粉墙位放小正方蓝障 `table_obs_blue`（半边 6 cm）做零空间避障。场景1 会把该蓝障停到远处。

## 与 nullspace_MPC 的区别

| | nullspace_MPC | nullspace_custom |
|--|--|--|
| 方法 | MPC 软代价 | 差分 IK 零空间（自写） |
| 末端 | 位置跟踪，可选姿态跟踪 | 位置主任务，可选六维位姿主任务 |
