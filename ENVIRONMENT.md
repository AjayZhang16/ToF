# 环境与依赖

日常只需要 **一套环境**：`~/curobo/.venv`（含 MuJoCo、Viser、cuRobo、CUDA PyTorch）。

本机已验证（2025-12）：RTX 5060 Ti · Driver 580 · PyTorch CUDA 13.0。

---

## 1. 激活与自检

```bash
source ~/curobo/.venv/bin/activate
cd ~/Desktop/fiveages_w2_mujoco
python -c "import torch, mujoco, viser, curobo; assert torch.cuda.is_available(); print('ok', torch.__version__, mujoco.__version__)"
```

硬件：NVIDIA GPU（建议 ≥ 8 GB 显存）。规划 Cuboid cache 按 `max_cuboids` 预分配显存。

---

## 2. 已验证版本（本机）

| 包 | 版本 |
|----|------|
| Python | 3.11 |
| PyTorch | 2.14.1+cu130 |
| CUDA（torch） | 13.0 |
| cuRobo | ~0.9（NVlabs/curobo） |
| MuJoCo | 4.0.1 |
| viser | 1.1.1 |
| numpy | 2.x |
| scipy | 1.17.x |
| trimesh | 5.x |
| warp-lang | 1.19.x |
| yourdfpy | 0.0.60 |

### 安装要点

1. **按 [cuRobo 官方文档](https://curobo.org/) 安装**（匹配的 PyTorch / CUDA / Warp）。
2. 本仓库额外常用包见 `cuRobo/requirements.txt`（`mujoco`、`viser`、`numpy`、`scipy`、`trimesh`、`yourdfpy`）。

---

## 3. 常用入口

在仓库根目录执行：

```bash
source ~/curobo/.venv/bin/activate
cd ~/Desktop/fiveages_w2_mujoco

python -m mujoco.viewer --mjcf models/scene.xml
python cuRobo/apps/live_shell/main.py --demo grasp --scene table --obs-repr cluster
# 旧入口仍可用（内部 --demo grasp）
python cuRobo/apps/live_global_first/main.py --scene table --obs-repr cluster
python cuRobo/apps/live_hybrid_mpc/main.py --scene table
python sensors/test/live_tof.py --obstacles
```

| 脚本 | 作用 |
|------|------|
| `cuRobo/apps/live_shell/main.py` | Demo 分发壳（`--demo grasp` / `motion_replan` / `nullspace_mpc` / `nullspace_custom`） |
| `cuRobo/demos/grasp/` | 场景1：全局轨迹优先，失败切 MPC |
| `cuRobo/demos/motion_replan/` | 场景1：全局规划全轨迹，受阻后同目标多次重试 |
| `cuRobo/demos/emergency_stop/` | 场景2：抓取途中突然出现障碍，刹停后 MPC 回 home |
| `cuRobo/apps/live_global_first/main.py` | 兼容入口 → grasp |
| `cuRobo/apps/live_hybrid_mpc/main.py` | MotionPlanner 指路 + MPC 跟踪 |
| `cuRobo/apps/live_motion_replan/main.py` | 全轨迹开环 + 受阻重规划 |
| `cuRobo/apps/live_drag_obstacles/main.py` | 拖臂 + ToF 障碍（无规划） |
| `sensors/test/live_tof.py` | ToF 可视化 |

浏览器打开终端打印的 Viser 地址（常见 8080/8081/8082）。

---

## 4. 仓库路径

```text
fiveages_w2_mujoco/
├── models/                 # MJCF + assets/
├── sensors/                # ToF
├── cuRobo/
│   ├── apps/               # live_shell 等入口
│   ├── demos/              # 场景+算法（grasp / motion_replan / emergency_stop / nullspace_MPC / nullspace_custom）
│   ├── lib/
│   ├── robot/              # 右臂 yml/urdf
│   └── requirements.txt
├── ENVIRONMENT.md
└── README.md
```

apps 会把 `cuRobo/lib`、`sensors` 等插入 `sys.path`，在仓库根启动即可。

---

## 5. 常见问题

| 现象 | 处理 |
|------|------|
| `No module named 'curobo'` | 未激活 `~/curobo/.venv`，或未安装 cuRobo |
| `需要 CUDA` | 规划必须 GPU；检查驱动与 PyTorch CUDA 构建 |
| `Cannot add cuboid, cache is full` | Cuboid 数超过创建时 `max_cuboids+8`；机身进规划时 apps 会按块数扩 cache |
| 起点碰撞代价很大、一直失败 | 近肩机身 Cuboid 穿模；确认近肩过滤或 `--no-body-scene` |
| Viser 打不开 | 看终端打印的 `host:port` |
