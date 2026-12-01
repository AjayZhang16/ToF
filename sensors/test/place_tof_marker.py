#!/usr/bin/env python3
"""place_tof_marker.py - 在查看器里拖标记球，记录相对某连杆的 ToF 挂载位姿。

用法:
  conda activate mujoco_w2
  cd ~/Desktop/fiveages_w2_mujoco
  python sensors/test/place_tof_marker.py                  # 默认相对 right_link2
  python sensors/test/place_tof_marker.py --parent right_link2

操作:
  1. 双击红色小球选中
  2. Ctrl + 左键拖  —— 平移
     Ctrl + 右键拖  —— 旋转
  3. 青色短棒 = 传感器局部 +Z（出射方向），转到你想要的朝向
  4. 按 Space / Enter —— 在终端打印一份可复制的挂载描述
  5. 关窗退出

把打印出来的内容贴给我，即可在该处添加 ToF。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]  # 项目根目录
DEFAULT_XML = ROOT / "models" / "scene.xml"
DEFAULT_PARENT = "right_link2"


def _mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    """3x3 旋转矩阵 -> quat (w, x, y, z)。"""
    import mujoco

    q = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, R.flatten())
    return q


def _quat_to_mat(q_wxyz: np.ndarray) -> np.ndarray:
    import mujoco

    R = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(R, np.asarray(q_wxyz, dtype=np.float64))
    return R.reshape(3, 3)


def relative_pose(
    parent_pos: np.ndarray,
    parent_mat: np.ndarray,
    child_pos: np.ndarray,
    child_mat: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """世界系位姿 -> 子相对父的 (pos, quat_wxyz)。"""
    Rp = parent_mat.reshape(3, 3)
    Rc = child_mat.reshape(3, 3)
    pos = Rp.T @ (child_pos - parent_pos)
    quat = _mat_to_quat_wxyz(Rp.T @ Rc)
    return pos, quat


def load_model_with_marker(xml: Path, parent: str, start_from_existing: bool):
    """注入 mocap 标记球，返回 (model, parent_name, init hint)。"""
    import mujoco

    spec = mujoco.MjSpec.from_file(str(xml))
    # 先编译一次拿父连杆 / 已有 ToF 的世界位姿，用来初始化标记
    probe = spec.compile()
    pdata = mujoco.MjData(probe)
    mujoco.mj_forward(probe, pdata)

    pid = mujoco.mj_name2id(probe, mujoco.mjtObj.mjOBJ_BODY, parent)
    if pid < 0:
        raise SystemExit(f"找不到父连杆 body: {parent}")

    init_pos = pdata.xpos[pid].copy()
    init_quat = np.array([1.0, 0.0, 0.0, 0.0])
    hint = f"父连杆 {parent} 原点"

    if start_from_existing:
        eid = mujoco.mj_name2id(probe, mujoco.mjtObj.mjOBJ_BODY, "right_vl53l5cx_1")
        if eid >= 0:
            init_pos = pdata.xpos[eid].copy()
            init_quat = _mat_to_quat_wxyz(pdata.xmat[eid].reshape(3, 3))
            hint = "已有 right_vl53l5cx_1 位姿"
        else:
            # 稍微抬到连杆外侧，避免埋在 mesh 里
            init_pos = init_pos + np.array([0.08, 0.0, 0.0])
            hint = f"{parent} 原点 +X 8cm"
    else:
        init_pos = init_pos + np.array([0.08, 0.0, 0.0])

    # 重新 from_file，再加 mocap（probe compile 会消费/污染同一 spec 的情况因版本而异，稳妥重建）
    spec = mujoco.MjSpec.from_file(str(xml))
    body = spec.worldbody.add_body(
        name="tof_place_marker",
        mocap=True,
        pos=init_pos.tolist(),
        quat=init_quat.tolist(),
    )
    body.add_geom(
        name="tof_place_marker_ball",
        type=mujoco.mjtGeom.mjGEOM_SPHERE,
        size=[0.02, 0.0, 0.0],
        rgba=[1.0, 0.15, 0.15, 0.95],
        contype=0,
        conaffinity=0,
        group=0,
    )
    # 局部 +Z 方向指示（出射方向）
    body.add_geom(
        name="tof_place_marker_z",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        size=[0.004, 0.0, 0.0],
        fromto=[0.0, 0.0, 0.0, 0.0, 0.0, 0.09],
        rgba=[0.15, 0.85, 1.0, 1.0],
        contype=0,
        conaffinity=0,
        group=0,
    )
    # 局部 +X 短轴，方便辨认姿态
    body.add_geom(
        name="tof_place_marker_x",
        type=mujoco.mjtGeom.mjGEOM_CAPSULE,
        size=[0.003, 0.0, 0.0],
        fromto=[0.0, 0.0, 0.0, 0.05, 0.0, 0.0],
        rgba=[1.0, 0.85, 0.1, 1.0],
        contype=0,
        conaffinity=0,
        group=0,
    )
    model = spec.compile()
    print(f"标记初始位置: {hint}")
    print(f"  world pos = [{init_pos[0]:.4f} {init_pos[1]:.4f} {init_pos[2]:.4f}]")
    return model, parent


def format_snapshot(parent: str, pos: np.ndarray, quat: np.ndarray, look_parent: np.ndarray) -> str:
    return "\n".join(
        [
            "---------- ToF 挂载描述（可复制） ----------",
            f"名字: <请起名，例如 left_forearm_2>",
            f"父连杆: {parent}",
            f"pos: [{pos[0]:.6f}, {pos[1]:.6f}, {pos[2]:.6f}]",
            f"quat: [{quat[0]:.8f}, {quat[1]:.8f}, {quat[2]:.8f}, {quat[3]:.8f}]  # wxyz",
            f"朝向: 局部 +Z 出射；在父连杆系约 [{look_parent[0]:+.3f}, {look_parent[1]:+.3f}, {look_parent[2]:+.3f}]",
            "型号: VL53L5CX 同款",
            "------------------------------------------",
        ]
    )


def run(args: argparse.Namespace) -> int:
    import mujoco
    from mujoco import viewer as mj_viewer

    if not args.xml.is_file():
        print(f"XML not found: {args.xml}", file=sys.stderr)
        return 1

    model, parent = load_model_with_marker(args.xml, args.parent, not args.fresh)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    parent_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, parent)
    marker_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "tof_place_marker")
    mocap_id = int(model.body_mocapid[marker_id])
    if mocap_id < 0:
        print("标记不是 mocap body", file=sys.stderr)
        return 1

    print(
        "\n操作: 双击红球选中 → Ctrl+左键平移 / Ctrl+右键旋转\n"
        "青色棒 = +Z 出射方向，黄色棒 = +X\n"
        "Space/Enter 打印相对位姿；关窗退出\n"
    )

    snap_request = {"flag": False}

    def on_key(keycode: int) -> None:
        # GLFW: Space=32, Enter=257/335
        if keycode in (32, 257, 335, ord("P"), ord("p")):
            snap_request["flag"] = True

    last_print = 0.0
    with mj_viewer.launch_passive(model, data, key_callback=on_key) as v:
        # 方便看见标记
        v.opt.frame = mujoco.mjtFrame.mjFRAME_BODY
        while v.is_running():
            # 不推进关节，只让 mocap 跟随拖动
            mujoco.mj_forward(model, data)

            p_pos = data.xpos[parent_id].copy()
            p_mat = data.xmat[parent_id].copy()
            m_pos = data.mocap_pos[mocap_id].copy()
            m_quat = data.mocap_quat[mocap_id].copy()
            m_mat = _quat_to_mat(m_quat).flatten()

            rel_pos, rel_quat = relative_pose(p_pos, p_mat, m_pos, m_mat)
            look_parent = (p_mat.reshape(3, 3).T @ m_mat.reshape(3, 3)[:, 2])

            now = time.time()
            if now - last_print > 0.25:
                print(
                    f"\r相对 {parent}: pos=[{rel_pos[0]:+.4f} {rel_pos[1]:+.4f} {rel_pos[2]:+.4f}]  "
                    f"look≈[{look_parent[0]:+.2f} {look_parent[1]:+.2f} {look_parent[2]:+.2f}]   ",
                    end="",
                    flush=True,
                )
                last_print = now

            if snap_request["flag"]:
                snap_request["flag"] = False
                print()  # 换行，避免盖住 \r
                print(format_snapshot(parent, rel_pos, rel_quat, look_parent))

            v.sync()
            time.sleep(0.01)

    print()
    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="拖动 mocap 标记球，记录相对连杆的 ToF 挂载位姿",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--xml", type=Path, default=DEFAULT_XML, help="MuJoCo 场景文件")
    p.add_argument("--parent", default=DEFAULT_PARENT, help="挂载父连杆 body 名")
    p.add_argument(
        "--fresh",
        action="store_true",
        help="不从已有 right_vl53l5cx_1 起步，从父连杆附近开始",
    )
    return p.parse_args()


def main() -> int:
    return run(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
