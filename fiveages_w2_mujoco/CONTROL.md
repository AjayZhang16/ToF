# W2 机械臂控制栈（MuJoCo 版）

从 `fa_w2_ws` 的 ROS2 控制栈移植到纯 Python + MuJoCo，**去掉所有 ROS 依赖**，
保留原有的分层与接口语义。

## 分层对照

| 层 | ROS2 原始实现 | 本移植 | 移植方式 |
|----|--------------|--------|---------|
| **L4** | `ocs2_arm_controller`（OCS2 SLQ-MPC） | `w2_control.kinematics.Kinematics` | **重写**：阻尼最小二乘 IK |
| **L3** | `StateMoveJ` / `JointTrajectoryManager` / `Interpolation` | `w2_control.fsm` + `trajectory.py` + `interpolation.py` | **移植**，逻辑保持一致 |
| **L2** | `topic_based_ros2_control` + `hardware_interface` | `w2_control.robot.RobotModel` | **重写**：直写 `data.ctrl` |
| **L1** | 驱动器 position 接口 | MJCF 54 个 `position` actuator | 已有 |
| **L0** | Gazebo / Isaac / 真机 | `mujoco.mj_step` | 已有 |

## 保留的语义

这些是从原项目**原样保留**的行为，不是重新设计的：

| 特性 | 说明 |
|---|---|
| FSM 状态码 | `1=HOME` `2=HOLD` `3=POSE(原OCS2)` `4=MOVEJ`，与原 `/fsm_command` 一致 |
| 起点语义 | 插值起点取**上次发出**的命令（`last_sent`），不是实测值 —— 中途改目标会平滑接续而不是跳回 |
| 插值曲线 | `linear` / `tanh` / `doubles` / `none`，`tanh` 的 `phase = tanh(t·scale)` 与原 `calculatePhase` 一致 |
| 时间驱动 | 进度按 `dt` 累加，不是固定步数 |
| 关节钳制 | 用模型 `jnt_range`，对应原 `JointLimitsManager` |
| Home/Rest 位姿 | 直接取自 `ocs2_wbc_controller` 的 `home_pos` / `rest_pos` 数值 |
| 时长参数 | `home_duration=5.0`、`movej_duration=3.0`、`movel_duration=2.0` 与原 YAML 一致 |
| 掩码概念 | 只驱动躯干/头/双臂 20 个关节，双手保持张开（对应原 `joint_mask_`） |

## 放弃的部分（及原因）

| 原能力 | 为什么没搬 |
|---|---|
| **OCS2 MPC / SLQ / DDP** | 深度绑定 `rclcpp` + CppAD 代码生成 + `ament_index`，无法脱离 ROS 构建。IK 提供了"给末端位姿、出关节角"的同等接口 |
| **动力学最优 & 抗扰** | IK 是运动学解，不是最优控制。跟踪滞后（实测圆轨迹 p95 约 15 mm）比 MPC 大 |
| **自碰撞约束** | 原 `selfCollision` 在 MPC 里作为软约束。这里依赖 MJCF 自身接触，但见下方"已知问题" |
| **速度/加速度限** | 原 `jointVelocityLimits` 进优化器。这里由 `duration` 间接控制 |
| **躯干耦合 / bimanual coupling** | `ocs2_wheel_humanoid` 的 `HumanoidMode` 系统未移植 |
| **ROS 话题/服务/TF/RViz** | 全部改为直接函数调用 |

## 文件

```
w2_control/
├── params.py         # 关节顺序、home/rest、时长、IK 参数
├── robot.py          # L2: 命令↔状态、钳制、重力补偿
├── interpolation.py  # L3: linear/tanh/doubles 曲线
├── trajectory.py     # L3: 单段/多段关节轨迹
├── fsm.py            # L3: HOLD/HOME/MOVEJ/POSE 状态机
├── kinematics.py     # L4: 阻尼最小二乘 IK
└── controller.py     # 组装：ArmController
```

测试脚本放在 `test/`：

```
test/
├── test_tof.py          # 传感器读取（终端打印）
├── live_tof.py          # 传感器可视化（查看器 + 独立终端）
└── demo_arm_control.py  # 机械臂控制演示
```

## 用法

```bash
conda activate mujoco_w2
cd ~/Desktop/fiveages_w2_mujoco
python test/demo_arm_control.py            # 无头自检（HOME → MOVEJ → POSE）
python test/demo_arm_control.py --viewer   # 可视化，末端画圆
```

代码里：

```python
import mujoco
from w2_control import ArmController

m = mujoco.MjModel.from_xml_path("scene.xml")
d = mujoco.MjData(m)
ctrl = ArmController(m, d)

ctrl.command(1)                # HOME
ctrl.wait_until_settled()

ctrl.set_joint_target(q_goal)  # 关节空间
ctrl.set_ee_pose("left", [0.62, 0.52, 0.87])          # 笛卡尔（位置）
ctrl.set_ee_pose("left", p, R)                        # 笛卡尔（位置+姿态）
ctrl.set_ee_delta("left", [0.05, 0, 0.02])            # 相对增量
ctrl.hold()                                           # 锁定

ctrl.step(dt)                  # 写 ctrl + mj_step
```

## 实测精度

| 场景 | 误差 |
|---|---|
| IK 单点求解（位置） | ~4e-5 m，6–9 次迭代，约 0.5 ms |
| IK 单点求解（位置+姿态） | 位置 6e-5 m，姿态 5e-5 rad |
| 到达后稳态（含重力补偿） | **0.7–0.8 mm** |
| 圆轨迹连续跟踪（半径 6 cm，0.25 s/段） | 平均 3.1 mm，最大 15.7 mm |

## 已知问题

**1. MJCF 原始碰撞盒重叠** — 已在 `fiveages_w2.xml` / `scene.xml` 里加了 8 条
`<contact><exclude .../></contact>`。原因是 URDF→MJCF 转换后，`chassis_base` 与
`body_link1` 的碰撞盒在 qpos=0 时就重叠 9 cm，把躯干挤出底盘 12 cm，导致所有关节
出现 0.12 rad 稳态误差。拇指内部也有 3 处小穿透（2–8 mm），同样处理。

**2. 位置伺服有稳态下垂** — MuJoCo 的 `position` actuator 是纯 PD，没有积分项，
重力矩会留下 `tau/kp` 的偏差。已通过 `gravity_compensation=True`（默认开启）把
`qfrc_bias` 前馈到 `qfrc_applied` 消除；关闭时误差约 45 mm。

**3. 圆轨迹有跟随滞后** — 每段 0.25 s 的 TANH 插值本身平滑，但伺服跟上需要时间。
缩短 `duration` 不会改善（滞后来自 PD 带宽）。若要更好跟踪，应降低 `duration`
的突变幅度或改用 MPC。
