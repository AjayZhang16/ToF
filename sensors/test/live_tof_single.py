#!/usr/bin/env python3
"""live_tof_single.py - 只加载右臂第一只 VL53L5CX（right_vl53_1_z*，对应 pcb1）。

与 live_tof.py 的区别:
  - 启动时从 scene.xml 删掉其余 17 只 PCB ToF
  - 只保留 right_vl53l5cx_1（64 射线，后处理与全量模式相同）
  - 点云 / 终端只对这一只传感器，Control 滑条更跟手

用法:
  conda activate mujoco_w2
  cd ~/Desktop/fiveages_w2_mujoco
  python sensors/test/live_tof_single.py
  python sensors/test/live_tof_single.py --obstacles
  python sensors/test/live_tof_single.py --show-rays
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SENSORS_DIR = HERE.parent
ROOT = SENSORS_DIR.parent
sys.path.insert(0, str(SENSORS_DIR))
sys.path.insert(0, str(HERE))

import live_tof as lt  # noqa: E402

DEFAULT_XML = ROOT / "models" / "scene.xml"
PREFIX = lt.PREFIX  # right_vl53_1_z


def load_model_single(xml: Path, obstacles: bool = False):
    """加载场景，只保留 right_vl53l5cx_1 的 64 条射线。"""
    import mujoco

    spec = mujoco.MjSpec.from_file(str(xml))

    for s in list(spec.sensors):
        if s.name and "vl53" in s.name and not s.name.startswith(PREFIX):
            spec.delete(s)
    for i in range(2, 23):
        body = spec.body(f"right_vl53l5cx_{i}")
        if body is not None:
            spec.delete(body)

    if obstacles:
        # 与 live_tof.load_model 同一套多簇障碍
        lt._add_obstacle_cluster(
            spec,
            "tof_obstacles",
            lt._OBS_ROOT_POS,
            lt._OBS_ROOT_QUAT,
            lt._OBS_BOXES,
        )
        palettes = (
            (0.85, 0.40, 0.15, 1.0),
            (0.75, 0.25, 0.55, 1.0),
            (0.25, 0.55, 0.75, 1.0),
            (0.55, 0.65, 0.20, 1.0),
            (0.90, 0.55, 0.20, 1.0),
        )
        for i, (name, pos, quat, boxes) in enumerate(lt._OBS_EXTRA_CLUSTERS):
            lt._add_obstacle_cluster(
                spec, name, pos, quat, boxes, rgba=palettes[(i + 1) % len(palettes)]
            )

    return spec.compile()


def _terminal_cmd(shm_path: str, parent_pid: int) -> list[str] | None:
    """显示进程复用 live_tof.py 的 --display（与传感器数量无关）。"""
    script = str((HERE / "live_tof.py").resolve())
    inner = [sys.executable, script, "--display", shm_path, "--pid", str(parent_pid)]

    if shutil.which("gnome-terminal"):
        return ["gnome-terminal", "--title=VL53L5CX ToF (single)", "--"] + inner
    if shutil.which("konsole"):
        return ["konsole", "-p", "tabtitle=VL53L5CX ToF (single)", "-e"] + inner
    if shutil.which("xfce4-terminal"):
        return ["xfce4-terminal", "-T", "VL53L5CX ToF (single)", "-x"] + inner
    if shutil.which("x-terminal-emulator"):
        return ["x-terminal-emulator", "-T", "VL53L5CX ToF (single)", "-e"] + inner
    if shutil.which("xterm"):
        return ["xterm", "-T", "VL53L5CX ToF (single)", "-e"] + inner
    return None


def run_viewer(args: argparse.Namespace) -> int:
    try:
        import mujoco
        from mujoco import viewer as mj_viewer
    except ImportError as exc:
        print(f"无法加载 mujoco.viewer: {exc}", file=sys.stderr)
        return 1

    from vl53l5cx_model import FRAME_HZ, VL53L5CXConfig, VL53L5CXSimulator

    model = load_model_single(args.xml, obstacles=args.obstacles)
    data = mujoco.MjData(model)

    prefixes = lt.discover_tof_prefixes(model)
    print(f"单传感器模式: nsensor={model.nsensor}, ToF={prefixes}")
    if prefixes != [PREFIX]:
        print(
            f"警告: 期望仅 [{PREFIX!r}]，实际 {prefixes}",
            file=sys.stderr,
        )

    reader = lt.ToFReader(model, prefix=PREFIX)
    cloud = lt.HitPointCloud(model, prefixes=[PREFIX])
    sensor_hz = float(args.sensor_hz)
    if sensor_hz <= 0:
        print("--sensor-hz 必须 > 0", file=sys.stderr)
        return 1
    sensor_period = 1.0 / sensor_hz
    tof = VL53L5CXSimulator(VL53L5CXConfig(seed=args.seed, frame_hz=sensor_hz))
    dt = float(model.opt.timestep)

    lt.sample_rangefinders(model, data)
    tof.update(reader.raw(data), sensor_period)
    print(f"rangefinder 更新: {sensor_hz:g} Hz（真实 VL53L5CX 约 {FRAME_HZ:g} Hz）")

    shm_path = Path(tempfile.gettempdir()) / f"live_tof_single_{os.getpid()}.bin"
    pub = lt.FramePublisher(shm_path)

    cmd = _terminal_cmd(str(shm_path), os.getpid())
    child = None
    if cmd is None:
        print(
            "未找到可用的终端模拟器。\n"
            f"请手动在另一个终端运行:\n  {sys.executable} {HERE / 'live_tof.py'} "
            f"--display {shm_path} --pid {os.getpid()}",
            file=sys.stderr,
        )
    else:
        child = subprocess.Popen(cmd, cwd=str(ROOT))
        if not pub.wait_ready():
            print("警告: 显示终端未就绪，数据仍会持续发布。", file=sys.stderr)

    sync_period = 1.0 / 60.0
    t0 = time.time()
    next_sync = 0.0
    last_fid = -1
    sensor_acc = 0.0

    try:
        with mj_viewer.launch_passive(model, data) as v:
            v.opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0
            show = 1 if args.show_rays else 0
            v.opt.geomgroup[4] = show
            v.opt.sitegroup[4] = show

            while v.is_running():
                if args.duration > 0 and time.time() - t0 >= args.duration:
                    break

                target = time.time() - t0
                for _ in range(16):
                    if data.time >= target:
                        break
                    mujoco.mj_step(model, data)
                    sensor_acc += dt
                    if sensor_acc >= sensor_period:
                        sensor_acc -= sensor_period
                        lt.sample_rangefinders(model, data)
                        tof.update(reader.raw(data), sensor_period)

                frame = tof.last_frame
                if frame.frame_id >= 0 and frame.frame_id != last_fid:
                    last_fid = frame.frame_id
                    pub.publish(frame)

                if args.points:
                    cloud.update(data, v.user_scn, cutoff=args.cutoff)

                v.sync()
                next_sync += sync_period
                sleep = next_sync - (time.time() - t0)
                if sleep > 0:
                    time.sleep(sleep)
                else:
                    next_sync = time.time() - t0
    except KeyboardInterrupt:
        pass
    finally:
        pub.close()
        shm_path.unlink(missing_ok=True)
        if child is not None:
            time.sleep(0.2)

    return 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="只加载 right_vl53l5cx_1（pcb1），查看器 + 终端显示 ToF",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--xml", type=Path, default=DEFAULT_XML, help="MuJoCo 场景文件")
    p.add_argument("--duration", type=float, default=0.0, help="运行秒数，0=一直运行")
    p.add_argument("--seed", type=int, default=0, help="噪声随机种子")
    p.add_argument("--points", action="store_true", default=True,
                   help="在命中处画点云小球（默认开启）")
    p.add_argument("--no-points", dest="points", action="store_false",
                   help="关闭点云小球")
    p.add_argument("--show-rays", action="store_true",
                   help="同时显示原始射线 capsule")
    p.add_argument("--cutoff", type=float, default=lt.RAY_LEN,
                   help="超过该距离(米)不画点")
    p.add_argument("--obstacles", "--box", dest="obstacles",
                   action="store_true",
                   help="在左臂 ToF 前方添加方块障碍")
    p.add_argument(
        "--sensor-hz",
        type=float,
        default=15.0,
        help="rangefinder 采样频率 (Hz)，对齐真实 VL53L5CX",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if not args.xml.is_file():
        print(f"XML not found: {args.xml}", file=sys.stderr)
        return 1
    return run_viewer(args)


if __name__ == "__main__":
    raise SystemExit(main())
