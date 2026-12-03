# cuRobo 目录：MuJoCo 仿真 + Viser 可视化

本目录把父仓库的 MuJoCo W2 仿真与 [Viser](https://github.com/nerfstudio-project/viser) 网页可视化接起来；
需要避障 mesh 时再调用 [cuRobo](https://github.com/NVlabs/curobo) 的 `Mesh.from_pointcloud`。

| 库 | 角色 |
|----|------|
| **MuJoCo** | 物理仿真、ToF rangefinder |
| **Viser** | 浏览器 3D 可视化（机器人代理几何 + 点云） |
| **cuRobo** | 左臂模型 + MPC；点云聚类 Cuboid 实时避障 |

## 目录

```
cuRobo/
├── README.md
├── requirements.txt
├── robot/                         # ★ W2 左臂 cuRobo 机器人模型
│   ├── fiveages_w2_left_arm.urdf
│   ├── fiveages_w2_left_arm.yml
│   └── fiveages_w2_left_arm_spheres.json
├── data/
└── scripts/
    ├── live_mpc_pointcloud.py     # ★ ToF→聚类 Cuboid→MPC 实时避障
    ├── live_motion_replan/        # ★ MotionPlanner 全轨迹 + 受阻减速重规划
    ├── live_hybrid_mpc/           # ★ MotionPlanner 全局 + MPC 局部
    ├── live_drag_obstacles/       # ★ 手动拖臂 + ToF 点云/障碍（无规划）
    ├── live_mujoco_viser.py       # MuJoCo + Viser（仅可视化）
    ├── test_w2_kinematics.py
    ├── regen_left_arm_urdf.py
    ├── export_tof_pointcloud.py
    └── visualize_viser.py
```

### 手动拖臂 + 障碍可视化（无规划）

```bash
python cuRobo/scripts/live_drag_obstacles/main.py --obstacles
```

关节滑条或拖 `/drag/tcp`；ToF 点云与 Cuboid 持续刷新。详见 [`scripts/live_drag_obstacles/README.md`](scripts/live_drag_obstacles/README.md)。

### MotionPlanner 全轨迹 + 重规划

```bash
python cuRobo/scripts/live_motion_replan/main.py --obstacles
```

详见 [`scripts/live_motion_replan/README.md`](scripts/live_motion_replan/README.md)。


## 实时避障（点 → 聚类 Cuboid → MPC）

ToF 命中是 `numpy [N,3]`。测距过滤后 DBSCAN 聚类，每簇一个 Cuboid（本版 cuRobo 场景碰撞不支持 Sphere）：

```text
世界系命中点 → left_base 系 → DBSCAN → Cuboid × K
→ load_collision_model → MPC.optimize_next_action → 写回左臂 qpos
```

```bash
source /home/guangyun/curobo/.venv/bin/activate
cd ~/Desktop/fiveages_w2_mujoco
# 拖 /goal/tcp →「确认：开始 MPC」→ 闭环跟踪
python cuRobo/scripts/live_mpc_pointcloud.py --obstacles
python cuRobo/scripts/live_mpc_pointcloud.py --no-tof-collision
```

交互：**拖动时臂不动**；确认后 MPC 按 `--mpc-hz` 重优化并执行；「停止 MPC」结束。  
Viser：可勾选手臂规划球 / ToF 障碍 Cuboid。

常用参数：`--mpc-hz`、`--max-obstacle-range`、`--cluster-eps`、`--max-cuboids`、`--live-goal`、`--no-tof-collision`、`--no-cuda-graph`。

## W2 左臂 cuRobo 模型

当前配置的是 **左臂 7-DoF**（`left_joint1`…`left_joint7`），基座为 `left_base_link`，工具系为 `left_tcp`。

碰撞球由 MuJoCo collision 组圆柱近似生成（约 28 个）。完整全身 / 右手尚未配置。

```bash
source /home/guangyun/curobo/.venv/bin/activate
cd ~/Desktop/fiveages_w2_mujoco
python cuRobo/scripts/test_w2_kinematics.py
```

代码里加载：

```python
from pathlib import Path
import sys
sys.path.insert(0, "cuRobo")
from robot import left_arm_content_path
from curobo.kinematics import Kinematics, KinematicsCfg
from curobo._src.types.device_cfg import DeviceCfg

kin = Kinematics(KinematicsCfg.from_content_path(
    left_arm_content_path(),
    device_cfg=DeviceCfg(),  # 默认 CUDA
))
```

把世界系障碍变到臂基座系时，可用 `robot.LEFT_BASE_WORLD_POS / QUAT`（零位近似）。

## 环境

推荐 **`mujoco_w2`**（仿真主环境），并安装 viser：

```bash
conda activate mujoco_w2
pip install viser
```

离线 `visualize_viser.py` / `Mesh.from_pointcloud` 若要用 cuRobo，可改用：

```bash
source /home/guangyun/curobo/.venv/bin/activate
```

## 快速开始（实时，推荐）

```bash
# 仅可视化可用 mujoco_w2；要看 cuRobo 规划球请用 curobo 环境
source /home/guangyun/curobo/.venv/bin/activate
cd ~/Desktop/fiveages_w2_mujoco
python cuRobo/scripts/live_mujoco_viser.py --obstacles
```

浏览器打开终端打印的地址（默认 **http://localhost:8080**）。

- 左侧 GUI 拖 **Left arm joints** → MuJoCo `qpos` 更新 → Viser 机器人代理同步  
- ToF 命中点按 `--sensor-hz`（默认 15）刷新  
- **Show cuRobo spheres / Toggle**：显示或隐藏左臂规划碰撞球（青蓝色半透明）  
- `--wave`：左臂关节 2 自动摆动演示  
- 按钮 **Rebuild cuRobo mesh now**：若当前环境能 `import curobo`，则对当前点云做一次 `Mesh.from_pointcloud`

```bash
# 自动摆臂 + 指定端口
python cuRobo/scripts/live_mujoco_viser.py --obstacles --wave --port 8080

# 低频自动重建 cuRobo mesh（需已安装 curobo）
python cuRobo/scripts/live_mujoco_viser.py --obstacles --mesh-hz 0.5
```

### 实时数据流

```
MuJoCo mj_step / mj_forward
  ├─ data.qpos / geom_xpos     → Viser 碰撞体代理（姿态）
  └─ ToF hit points (15 Hz)    → Viser point cloud
         └─(可选) Mesh.from_pointcloud → Viser mesh
```

机器人在网页里用 **collision 组基础几何**（box/capsule/…）作轻量代理；完整视觉 mesh 有数百万顶点，不适合网页实时推送。

## 离线流程（可选）

```bash
# 1) 导出一帧点云
conda activate mujoco_w2
python cuRobo/scripts/export_tof_pointcloud.py --obstacles

# 2) Mesh.from_pointcloud + 静态 Viser（需 cuRobo 环境）
source /home/guangyun/curobo/.venv/bin/activate
python cuRobo/scripts/visualize_viser.py
```

## 常用参数（live_mujoco_viser.py）

| 参数 | 含义 |
|------|------|
| `--obstacles` | 左臂前方注入方块墙（点云立刻有回波） |
| `--sensor-hz` | ToF 采样频率（默认 15） |
| `--viz-hz` | Viser 刷新上限（默认 30） |
| `--mesh-hz` | cuRobo mesh 自动重建频率；`0`=关 |
| `--wave` | 左臂正弦摆动演示 |
| `--physics` | 启用 `mj_step` 动力学（默认运动学，滑块直接改姿态） |
| `--host` / `--port` | Viser 监听地址 |
