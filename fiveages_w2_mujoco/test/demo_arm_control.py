#!/usr/bin/env python3
"""demo_arm_control.py - exercise the ported arm control stack.

Usage:
  conda activate mujoco_w2
  cd ~/Desktop/fiveages_w2_mujoco

  python test/demo_arm_control.py                  # headless self-test
  python test/demo_arm_control.py --viewer         # watch it move

Pipeline under test:
  L4  set_ee_pose -> IK                       (OCS2/MPC slot)
  L3  ArmFSM / JointTrajectory / interpolation
  L2  RobotModel -> data.ctrl
  L1  MJCF position actuators
  L0  mj_step
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent   # test/
ROOT = HERE.parent                       # 项目根目录
sys.path.insert(0, str(ROOT))            # 让 w2_control 可被导入
DEFAULT_XML = ROOT / "scene.xml"

from w2_control import ArmController, ControlParams, FSMStateName
from w2_control.kinematics import quat_to_matrix


def _fmt(q: np.ndarray) -> str:
    return "[" + " ".join(f"{v:+.3f}" for v in q) + "]"


def report(tag: str, ctrl: ArmController) -> None:
    print(f"\n=== {tag} ===")
    print(f"  state       : {ctrl.state.name}")
    print(f"  command     : {_fmt(ctrl.joint_command())}")
    print(f"  measured    : {_fmt(ctrl.joint_positions())}")
    for side in ("left", "right"):
        p, _ = ctrl.ee_pose(side)
        print(f"  {side:5s} ee    : {np.round(p, 4)}")
    info = ctrl.ik_info
    for side in ("left", "right"):
        if info.get(side):
            i = info[side]
            print(f"  {side:5s} IK     : err={i['pos_err']:.2e} m  "
                  f"rot={i['rot_err']:.2e} rad  iters={i['iters']}  "
                  f"converged={i['converged']}")


def run_headless(xml: Path, seconds: float, verbose: bool) -> int:
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    ctrl = ArmController(model, data)

    print(f"XML: {xml}")
    print(f"joints: {ctrl.robot.n_joints}  actuators: {model.nu}  "
          f"timestep: {model.opt.timestep:.4f}s")
    report("initial", ctrl)

    # 1) HOME
    ctrl.command(1)
    ok = ctrl.wait_until_settled(timeout=20.0)
    report(f"HOME (settled={ok})", ctrl)

    # 2) joint-space target: lift both elbows a bit
    q = ctrl.joint_command()
    q2 = q.copy()
    q2[6 + 1] += 0.25   # left_joint2
    q2[13 + 1] += 0.25  # right_joint2
    ctrl.set_joint_target(q2, duration=2.0)
    ok = ctrl.wait_until_settled(timeout=10.0)
    report(f"MOVEJ (settled={ok})", ctrl)

    # 3) Cartesian: move left hand 10 cm forward (+x) and 5 cm up (+z)
    p_left, _ = ctrl.ee_pose("left")
    tgt = p_left + np.array([0.10, 0.0, 0.05])
    info = ctrl.set_ee_pose("left", tgt, duration=2.0)
    print(f"\n[IK] left -> {np.round(tgt,4)} : {info}")
    if info["converged"]:
        ok = ctrl.wait_until_settled(timeout=10.0)
        report(f"POSE (settled={ok})", ctrl)
        p_after, _ = ctrl.ee_pose("left")
        print(f"  target error after motion: {np.linalg.norm(p_after - tgt)*1000:.1f} mm")

    # 4) both arms via IK
    p_r, _ = ctrl.ee_pose("right")
    tgt_r = p_r + np.array([0.08, -0.05, 0.04])
    info_r = ctrl.set_ee_pose("right", tgt_r, duration=2.5)
    print(f"\n[IK] right -> {np.round(tgt_r,4)} : {info_r}")
    if info_r["converged"]:
        ok = ctrl.wait_until_settled(timeout=10.0)
        report(f"POSE both (settled={ok})", ctrl)

    print("\n[done] headless self-test finished")
    return 0


def _hide_heavy_visuals(model: mujoco.MjModel,
                        vertex_threshold: int = 500_000) -> None:
    """Make very heavy visual meshes invisible to speed up rendering.

    This scene carries 4.2M vertices, and the chassis alone is 1.18M. Hiding it
    drops a rendered frame from ~48 ms to ~7 ms. Visual-only: mass, inertia and
    collision geometry are untouched.
    """
    heavy = {i for i in range(model.nmesh)
             if model.mesh_vertnum[i] > vertex_threshold}
    if not heavy:
        return
    for g in range(model.ngeom):
        if model.geom_dataid[g] in heavy:
            model.geom_rgba[g, 3] = 0.0


def run_viewer(xml: Path, fast_render: bool = False, render_hz: float = 15.0) -> int:
    from mujoco import viewer as mj_viewer

    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    ctrl = ArmController(model, data)
    dt = float(model.opt.timestep)

    print("Viewer open. Running scripted demo in real time.")
    print("Commands: HOME -> MOVEJ -> POSE(left) -> POSE(right) -> POSE(both)")
    print(f"(physics 1000 Hz; viewer refreshed at ~{render_hz} Hz)")
    if fast_render:
        _hide_heavy_visuals(model)
        print("  [fast_render] heaviest chassis mesh hidden (visual only)")

    # ONE sync per rendered frame, not per physics step. A single v.sync()
    # costs ~37 ms with this scene, so syncing on every 1 ms step caps the loop
    # at ~24x slower than realtime and looks like a hang. Measured: 15 Hz sync
    # sustains realtime, 20 Hz ~0.97x, 30 Hz drops to 0.68x.
    render_every = max(1, int(round(1.0 / render_hz / dt)))
    tick = [0]

    with mj_viewer.launch_passive(model, data) as v:
        def play(seconds: float, label: str):
            print(f"  ... {label}", flush=True)
            t0 = time.time()
            k_local = 0
            for _ in range(int(seconds / dt)):
                if not v.is_running():
                    return False
                ctrl.step(dt)
                tick[0] += 1
                k_local += 1
                if tick[0] % render_every == 0:
                    v.sync()
                delay = t0 + k_local * dt - time.time()
                if delay > 0:
                    time.sleep(delay)
            return True

        if not play(4.0, "hold"):
            return 0
        ctrl.command(1)
        if not play(5.0, "HOME"):
            return 0
        q = ctrl.joint_command().copy()
        q[6 + 1] += 0.3
        q[13 + 1] += 0.3
        ctrl.set_joint_target(q, duration=3.0)
        if not play(3.0, "MOVEJ"):
            return 0

        p, _ = ctrl.ee_pose("left")
        ctrl.set_ee_pose("left", p + np.array([0.12, 0.0, 0.06]), duration=2.5)
        if not play(3.0, "POSE left"):
            return 0

        p, _ = ctrl.ee_pose("right")
        ctrl.set_ee_pose("right", p + np.array([0.12, 0.0, 0.06]), duration=2.5)
        if not play(3.0, "POSE right"):
            return 0

        # continuous circle with the left hand
        p0, R0 = ctrl.ee_pose("left")
        print("  ... POSE circle (left hand)", flush=True)
        seg_dt = 0.12
        for k in range(60):
            if not v.is_running():
                break
            th = 2 * np.pi * k / 60.0
            tgt = p0 + np.array([0.0, 0.07 * np.sin(th), 0.07 * (np.cos(th) - 1)])
            ctrl.set_ee_pose("left", tgt, duration=seg_dt, use_orientation=False)
            t_seg = time.time()
            k_seg = 0
            for _ in range(int(seg_dt / dt)):
                if not v.is_running():
                    break
                ctrl.step(dt)
                tick[0] += 1
                k_seg += 1
                if tick[0] % render_every == 0:
                    v.sync()
                # pace this segment against its own wall-clock budget
                delay = t_seg + k_seg * dt - time.time()
                if delay > 0:
                    time.sleep(delay)
        print("[done] viewer demo finished")

    # The passive viewer's GLX context does not survive interpreter shutdown on
    # this driver: Xlib reports GLXBadDrawable while tearing the drawable down
    # and the process dies with SIGSEGV *after* the demo has finished. Closing
    # explicitly and skipping interpreter teardown exits cleanly.
    os._exit(0)


def main() -> int:
    ap = argparse.ArgumentParser(description="W2 arm control demo (MuJoCo)")
    ap.add_argument("--xml", type=Path, default=DEFAULT_XML)
    ap.add_argument("--viewer", action="store_true")
    ap.add_argument("--fast-render", action="store_true",
                    help="hide the 1.18M-vertex chassis mesh to raise the frame rate")
    ap.add_argument("--render-hz", type=float, default=15.0,
                    help="viewer refresh rate; 15 keeps realtime on this scene")
    ap.add_argument("--seconds", type=float, default=0.0)
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    if not args.xml.is_file():
        print(f"XML not found: {args.xml}", file=sys.stderr)
        return 1
    if args.viewer:
        return run_viewer(args.xml, fast_render=args.fast_render,
                          render_hz=args.render_hz)
    return run_headless(args.xml, args.seconds, args.verbose)


if __name__ == "__main__":
    raise SystemExit(main())
