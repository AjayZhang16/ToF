# 场景3 · nullspace_MPC（MPC 任务冗余避障）

主任务：默认只钉 TCP 的 **XYZ**（`ToolPoseCriteria.track_position`），可勾选「固定末端姿态」同时跟踪朝向。  
次任务：`scene_collision` / `self_collision` 在同一条 MPC 优化里推开身体。

优化器的 `tool_pose` 配置只放大一次（`pose_cost_scale×40`）：位置权重 `200000`，姿态权重固定时 `8000`、自由时 `0`。环境碰撞按预测帧计算，权重 `1000`，激活距离 **8 cm**，不累加扫掠代价、不按速度缩放。自碰撞和关节平滑配置不变。

## 四步缓存
跳过 cuRobo 指令窗口的当前帧（t=0），从完整关节轨迹取未来连续四步。默认 `--opt-dt 0.03` 对应 30、60、90、120 ms。

`live_shell` 锁步：每拍先读最新障碍，再等本批 MPC 算完，只下发第一步，丢掉其余三步，下一拍用新点云重算。求解在工作线程上完成，主线程等待结果。若本批被拒绝，保持当前位置，下一拍再算。

独立 `run.py` 仍可用异步四步缓存：主循环每个控制周期下发一步，开始执行一批时，后台从这批第 4 步的位置、速度和加速度出发，使用此时的场景快照预求解下一批。只预取一批，不覆盖未执行的指令。若缓存耗尽而求解未完成，保持当前位置，不追赶或跳帧。

四步都须通过 FK 检查：位置误差 ≤ **0.5 mm**（`track_tol`）；固定末端姿态时，最短旋转角还须 ≤ **2°**（`orientation_tol_deg`）。任一步超差，碰撞权重仅在本批重试时降至基线的 5%（环境碰撞为 50），结束立即恢复。仍不合格则整批丢弃（`replan_next_tick`），从当前位置重新求解，连续失败次数不限。停止、重启、切换 Demo、加载预设或切换目标模式会清空缓存并丢弃旧的预取结果。

入缓存前还会独立检查环境碰撞：从批起点到第 4 步，按实际限幅后的关节指令线性插值，每个间隔至少分 4 段，采样间关节增量范数不超过 0.01 rad。检查使用本批场景快照，激活距离为 0，不把 8 cm 当作硬门槛。若任一碰撞球的采样穿透量增加，整批丢弃并重新规划（`interframe_collision`）；起点已有重叠时允许向外脱离。该检查是离散采样，不能保证连续路径或后续动态场景无碰撞。

## 运行

```bash
source ~/curobo/.venv/bin/activate
cd ~/Desktop/fiveages_w2_mujoco
python cuRobo/apps/live_shell/main.py --scene table --obs-repr cluster
```

Viser 里切到 **场景3 · nullspace_MPC**。切入后布局与场景4相同：桌子/粉墙停泊，蓝方在粉墙位，预设「场景3」IK 到 `(0.624, -0.285, 1.391)`。  
首次开始会加载 MPC。若 CUDA Graph 捕获失败，会自动关闭 Graph 并重建求解器后重试。临时关闭可用 `--no-cuda-graph`。

## 查看求解代价

终端的 `[mpc_cost]` 默认在首批及每 40 批打印，`step` 是求解批次号。启动参数 `--mpc-cost-log-every 1` 可逐批打印，`0` 关闭。每次记录会额外做一次前向计算，逐批打印可能影响求解速度。

`stage=initial` 是本批首次求解，`retry` 是超差重试。`collision_scale` 是求解时的碰撞权重倍率。`tcp_pos`、`tcp_rot`、`cspace`（关节限位和平滑等合计）、`self_collision`、`scene_collision` 和 `total` 均按优化器权重复算整段预测轨迹，不是单帧代价或权重。`tcp_max` 和固定姿态时的 `rot_max` 是四步中的最大位置和角度误差；`last` 和 `last_rot` 是第 4 步的误差。

## UI

| 控件 | 作用 |
|------|------|
| 开始 / 停止 | 启停 MPC 驻点 |
| 固定末端姿态 | 关=只钉 XYZ（默认）；开=位置+姿态一起钉 |
| 每批刷新末端目标 | 关=锁定启动 TCP；开=使用每批预测起点的 TCP |
| 预设「场景3」 | 与场景4同布局（蓝方 + TCP） |

## 文件

- `controller.py` — `MpcNullspaceAlgorithm` + `NullspaceHoldController`
- `session.py` — live_shell 插件
- `presets.py` — 「场景3」布局
