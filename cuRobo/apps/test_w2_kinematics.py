#!/usr/bin/env python3
"""冒烟测试：加载 W2 左臂 cuRobo 模型，并与 MuJoCo FK 对比 TCP 位置。

用法::

    source /home/guangyun/curobo/.venv/bin/activate
    # 若要用 MuJoCo 对比，需该环境也装了 mujoco；否则只测 cuRobo 加载
    cd ~/Desktop/fiveages_w2_mujoco
    python cuRobo/apps/test_w2_kinematics.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

CUROBO_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CUROBO_DIR.parent
sys.path.insert(0, str(CUROBO_DIR))

from robot import LEFT_ARM_YML, left_arm_content_path  # noqa: E402


def main() -> int:
    if not LEFT_ARM_YML.is_file():
        print(f"缺少配置: {LEFT_ARM_YML}", file=sys.stderr)
        return 1

    from curobo._src.types.device_cfg import DeviceCfg
    from curobo.kinematics import Kinematics, KinematicsCfg
    from curobo.types import JointState

    content = left_arm_content_path()
    print(f"加载: {content.get_robot_configuration_path()}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_cfg = DeviceCfg(device=device, dtype=torch.float32)
    kin_cfg = KinematicsCfg.from_content_path(content, device_cfg=device_cfg)
    kin = Kinematics(kin_cfg)
    joint_names = list(kin.joint_names) if hasattr(kin, "joint_names") else list(
        kin.config.joint_names
    )
    print(f"关节 ({len(joint_names)}): {joint_names}")
    print(f"tool_frames: {kin.tool_frames if hasattr(kin, 'tool_frames') else kin.config.tool_frames}")

    q = torch.tensor(
        [[0.0, -0.5, 0.0, -1.2, 0.0, 0.0, 0.0]],
        device=device,
        dtype=torch.float32,
    )
    js = JointState.from_position(q, joint_names=joint_names)
    state = kin.compute_kinematics(js)

    # TCP pose
    if hasattr(state, "tool_poses") and state.tool_poses is not None:
        tcp = state.tool_poses["left_tcp"]
        pos = tcp.position.detach().cpu().numpy().reshape(-1)
        quat = tcp.quaternion.detach().cpu().numpy().reshape(-1)
    elif hasattr(state, "ee_position"):
        pos = state.ee_position.detach().cpu().numpy().reshape(-1)
        quat = state.ee_quaternion.detach().cpu().numpy().reshape(-1)
    else:
        # fallback get_link_poses
        poses = kin.get_link_poses(q, ["left_tcp"])
        pos = poses.position.detach().cpu().numpy().reshape(-1)
        quat = poses.quaternion.detach().cpu().numpy().reshape(-1)

    print(f"cuRobo left_tcp pos:  {pos}")
    print(f"cuRobo left_tcp quat: {quat}")

    # 可选：MuJoCo 对比（同关节角，相对 left_base_link）
    try:
        import mujoco

        sys.path.insert(0, str(REPO_ROOT / "sensors" / "test"))
sys.path.insert(0, str(REPO_ROOT / "sensors"))
        from live_tof import load_model

        model = load_model(REPO_ROOT / "models" / "scene.xml", obstacles=False)
        data = mujoco.MjData(model)
        for i, name in enumerate(joint_names):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            data.qpos[int(model.jnt_qposadr[jid])] = float(q[0, i])
        mujoco.mj_forward(model, data)

        base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_base_link")
        tcp_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_tcp")
        # tcp in base frame
        T_w_b = np.eye(4)
        T_w_b[:3, :3] = data.xmat[base_id].reshape(3, 3)
        T_w_b[:3, 3] = data.xpos[base_id]
        T_w_t = np.eye(4)
        T_w_t[:3, :3] = data.xmat[tcp_id].reshape(3, 3)
        T_w_t[:3, 3] = data.xpos[tcp_id]
        T_b_t = np.linalg.inv(T_w_b) @ T_w_t
        mj_pos = T_b_t[:3, 3]
        err = np.linalg.norm(pos[:3] - mj_pos)
        print(f"MuJoCo left_tcp in base: {mj_pos}")
        print(f"|Δpos| = {err:.6f} m")
        if err > 0.01:
            print("警告: FK 偏差 > 1 cm，请检查 URDF 关节原点/轴向。", file=sys.stderr)
            return 2
        print("FK 与 MuJoCo 对齐 OK (< 1 cm)")
    except ImportError:
        print("当前环境无 mujoco，跳过 FK 数值对比。")

    # 碰撞球数量
    try:
        spheres = kin.get_robot_as_spheres(q)
        n = len(spheres[0]) if spheres else 0
        print(f"碰撞球数量: {n}")
    except Exception as exc:
        print(f"get_robot_as_spheres: {exc}")

    print("W2 left-arm cuRobo 模型加载成功。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
