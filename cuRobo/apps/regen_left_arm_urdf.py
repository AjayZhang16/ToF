#!/usr/bin/env python3
"""从 MuJoCo scene.xml 重新生成 W2 左臂 URDF（FK 对齐）。

需要:
  - mujoco_w2: 读 scene.xml
  - 有 scipy 的环境写 rpy（可用 curobo venv 跑本脚本的后半，或一次跑通）

用法::

    # 推荐：直接用已装 scipy 的 curobo venv，内部会调 mujoco_w2 导出关节数据
    source /home/guangyun/curobo/.venv/bin/activate
    python cuRobo/apps/regen_left_arm_urdf.py
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

CUROBO_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CUROBO_DIR.parent
ROBOT_DIR = CUROBO_DIR / "robot"
XML = REPO_ROOT / "models" / "scene.xml"
MUJOCO_PY = Path.home() / "miniconda3/envs/mujoco_w2/bin/python"


def _dump_chain_from_mujoco() -> list[dict]:
    code = f"""
import mujoco, json
m = mujoco.MjModel.from_xml_path({str(XML)!r})
chain = [
    ("left_base_link", None, None),
    ("left_link1", "left_base_link", "left_joint1"),
    ("left_link2", "left_link1", "left_joint2"),
    ("left_link3", "left_link2", "left_joint3"),
    ("left_link4", "left_link3", "left_joint4"),
    ("left_link5", "left_link4", "left_joint5"),
    ("left_link6", "left_link5", "left_joint6"),
    ("left_link7", "left_link6", "left_joint7"),
    ("left_tcp", "left_link7", "left_tcp_fixed"),
]
out = []
for child, parent, jname in chain:
    bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, child)
    info = {{
        "child": child,
        "parent": parent,
        "joint": jname,
        "pos": m.body_pos[bid].tolist(),
        "quat_wxyz": m.body_quat[bid].tolist(),
    }}
    if jname and jname.startswith("left_joint"):
        jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, jname)
        info["axis"] = m.jnt_axis[jid].tolist()
        info["range"] = m.jnt_range[jid].tolist()
        info["type"] = "revolute"
    elif jname:
        info["type"] = "fixed"
    out.append(info)
print(json.dumps(out))
"""
    py = str(MUJOCO_PY) if MUJOCO_PY.is_file() else sys.executable
    raw = subprocess.check_output([py, "-c", code], text=True)
    return json.loads(raw.strip().splitlines()[-1])


def wxyz_to_rpy(q: list[float]) -> list[float]:
    w, x, y, z = q
    return Rotation.from_quat([x, y, z, w]).as_euler("xyz").tolist()


def main() -> int:
    chain = _dump_chain_from_mujoco()
    lines = [
        '<?xml version="1.0"?>',
        "<!-- FiveAges W2 left arm kinematic URDF for cuRobo (FK-aligned with MuJoCo). -->",
        '<robot name="fiveages_w2_left_arm">',
    ]
    for item in chain:
        child = item["child"]
        lines += [
            f'  <link name="{child}">',
            "    <inertial>",
            '      <origin xyz="0 0 0" rpy="0 0 0"/>',
            '      <mass value="1.0"/>',
            '      <inertia ixx="0.001" ixy="0" ixz="0" iyy="0.001" iyz="0" izz="0.001"/>',
            "    </inertial>",
            "  </link>",
        ]
        if item["parent"] is None:
            continue
        ox, oy, oz = item["pos"]
        rr, rp, ry = wxyz_to_rpy(item["quat_wxyz"])
        lines.append(f'  <joint name="{item["joint"]}" type="{item["type"]}">')
        lines.append(
            f'    <origin xyz="{ox:.8f} {oy:.8f} {oz:.8f}" '
            f'rpy="{rr:.8f} {rp:.8f} {ry:.8f}"/>'
        )
        lines.append(f'    <parent link="{item["parent"]}"/>')
        lines.append(f'    <child link="{child}"/>')
        if item["type"] == "revolute":
            ax = item["axis"]
            lo, hi = item["range"]
            lines.append(
                f'    <axis xyz="{ax[0]:.8f} {ax[1]:.8f} {ax[2]:.8f}"/>'
            )
            lines.append(
                f'    <limit lower="{lo:.8f}" upper="{hi:.8f}" '
                f'effort="100" velocity="2.0"/>'
            )
        lines.append("  </joint>")
    lines.append("</robot>")
    out = ROBOT_DIR / "fiveages_w2_left_arm.urdf"
    out.write_text("\n".join(lines) + "\n")
    print(f"wrote {out}")

    # quick zero-FK check with yourdfpy if available
    try:
        import yourdfpy

        urdf = yourdfpy.URDF.load(
            str(out), load_meshes=False, build_scene_graph=True
        )
        urdf.update_cfg({f"left_joint{i}": 0.0 for i in range(1, 8)})
        pos = urdf.get_transform("left_tcp", "left_base_link")[:3, 3]
        print(f"yourdfpy zero left_tcp: {pos}  (expect ~[0,0,0.8705])")
        if abs(pos[2] - 0.8705) > 1e-3:
            print("WARNING: Z mismatch", file=sys.stderr)
            return 2
    except ImportError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
