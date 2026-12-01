# cuRobo：右臂规划与 ToF 避障

MuJoCo 仿真 + Viser + [cuRobo](https://github.com/NVlabs/curobo)（MotionPlanner / MPC）。

环境说明见仓库根目录 [`ENVIRONMENT.md`](../ENVIRONMENT.md)。

## 目录

```
cuRobo/
├── apps/          # ★ 入口（live_global_first / live_hybrid_mpc / …）
├── lib/           # obstacles、traj_path_viz、planner_exec、物理与抓取
├── robot/         # fiveages_w2_right_arm.yml / .urdf
└── requirements.txt
```

## 推荐运行

```bash
source ~/curobo/.venv/bin/activate
cd ~/Desktop/fiveages_w2_mujoco

python cuRobo/apps/live_global_first/main.py --scene table --obs-repr cluster
python cuRobo/apps/live_hybrid_mpc/main.py --scene table
python cuRobo/apps/live_drag_obstacles/main.py --obstacles
```

各子目录 README 有参数说明。主线为 **右臂**。
