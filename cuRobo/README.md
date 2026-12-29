# cuRobo：右臂规划与 ToF 避障

MuJoCo 仿真 + Viser + [cuRobo](https://github.com/NVlabs/curobo)（MotionPlanner / MPC）。

环境说明见仓库根目录 [`ENVIRONMENT.md`](../ENVIRONMENT.md)。

## 目录

```
cuRobo/
├── apps/          # 入口壳（live_shell 分发 demo；live_hybrid_mpc / …）
├── demos/         # ★ 场景 + 算法（grasp / motion_replan / emergency_stop / nullspace_MPC / nullspace_custom）
├── lib/           # obstacles、traj_path_viz、planner_exec、物理与抓取
├── robot/         # fiveages_w2_right_arm.yml / .urdf
└── requirements.txt
```

启动方式见仓库根目录 [`README.md`](../README.md)。Demo 说明见 [`demos/README.md`](demos/README.md)。主线为 **右臂**。
