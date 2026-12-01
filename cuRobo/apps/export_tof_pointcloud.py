#!/usr/bin/env python3
"""从本仓库 MuJoCo 场景导出 VL53L5CX ToF 命中点云，供 cuRobo Mesh.from_pointcloud 使用。

用法（mujoco_w2 环境）::

    conda activate mujoco_w2
    cd ~/Desktop/fiveages_w2_mujoco
    python cuRobo/apps/export_tof_pointcloud.py --obstacles
    python cuRobo/apps/export_tof_pointcloud.py --obstacles --sensor all
    python cuRobo/apps/export_tof_pointcloud.py --obstacles -o cuRobo/data/tof_cloud.npy

输出:
  - *.npy   float32 [N, 3] 世界坐标命中点
  - *.npz  同名 xyz 文本（便于调试）
  - *_meta.npz  元数据（前缀、距离、姿态等）
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

CUROBO_DIR = Path(__file__).resolve().parents[1]   # .../cuRobo
REPO_ROOT = CUROBO_DIR.parent                       # .../fiveages_w2_mujoco
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "sensors" / "test"))
sys.path.insert(0, str(REPO_ROOT / "sensors"))

from live_tof import (  # noqa: E402
    CUTOFF_M,
    collect_processed_hits,
    discover_tof_prefixes,
    load_model,
    open_tof_pipeline,
    resolve_prefix,
    sample_rangefinders,
    step_tof_frames,
)

DEFAULT_XML = REPO_ROOT / "models" / "scene.xml"
DEFAULT_OUT = CUROBO_DIR / "data" / "tof_cloud.npy"


def collect_hits(model, data, prefixes, frames, cutoff: float = CUTOFF_M):
    """返回后处理命中 (points[N,3], distances[N], sensor_ids[N])。"""
    return collect_processed_hits(model, data, prefixes, frames, cutoff=cutoff)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="导出 MuJoCo ToF 命中点云给 cuRobo")
    p.add_argument("--xml", type=Path, default=DEFAULT_XML, help="场景 XML")
    p.add_argument(
        "--obstacles",
        "--box",
        dest="obstacles",
        action="store_true",
        help="注入左臂前方方块障碍（点云立刻有回波）",
    )
    p.add_argument(
        "--sensor",
        default="all",
        help="传感器下标/前缀，或 all（默认导出全部 ToF）",
    )
    p.add_argument("-o", "--output", type=Path, default=DEFAULT_OUT, help="输出 .npy 路径")
    p.add_argument("--cutoff", type=float, default=CUTOFF_M, help="超量程阈值 (m)")
    p.add_argument("--steps", type=int, default=1, help="导出前额外 mj_step 次数")
    return p.parse_args()


def main() -> int:
    import mujoco

    args = parse_args()
    xml = args.xml.expanduser().resolve()
    if not xml.is_file():
        print(f"找不到 XML: {xml}", file=sys.stderr)
        return 1

    model = load_model(xml, obstacles=args.obstacles)
    data = mujoco.MjData(model)

    all_prefixes = discover_tof_prefixes(model)
    if not all_prefixes:
        print("模型中未找到 VL53 rangefinder", file=sys.stderr)
        return 1

    sensor_arg = str(args.sensor).strip().lower()
    if sensor_arg in ("all", "*", "全部"):
        prefixes = all_prefixes
    else:
        prefix0, _ = resolve_prefix(model, args.sensor)
        prefixes = [prefix0]

    for _ in range(max(0, int(args.steps))):
        mujoco.mj_step(model, data)
    readers, sims = open_tof_pipeline(model, prefixes, seed=0, frame_hz=15.0)
    sample_rangefinders(model, data)
    frames = step_tof_frames(readers, sims, data, 1.0 / 15.0)

    points, distances, sensor_ids = collect_hits(
        model, data, prefixes, frames, cutoff=float(args.cutoff)
    )
    print(
        f"ToF 前缀 ({len(prefixes)}): "
        + ", ".join(f"{i}:{p}" for i, p in enumerate(prefixes))
    )
    print(f"命中点数: {len(points)}  (cutoff={args.cutoff:g} m, obstacles={args.obstacles})")
    if len(points) == 0:
        print(
            "警告: 无命中点。请加 --obstacles，或调整机械臂姿态后再导出。",
            file=sys.stderr,
        )

    out = args.output.expanduser().resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, points)

    xyz = out.with_suffix(".xyz")
    if len(points):
        np.savetxt(xyz, points, fmt="%.6f")
    else:
        xyz.write_text("")

    meta = out.with_name(out.stem + "_meta.npz")
    np.savez(
        meta,
        distances=distances,
        sensor_ids=sensor_ids,
        prefixes=np.asarray(prefixes),
        cutoff=np.float32(args.cutoff),
        obstacles=np.bool_(args.obstacles),
        xml=np.asarray(str(xml)),
        qpos=np.asarray(data.qpos, dtype=np.float64),
    )

    print(f"已写入: {out}")
    print(f"        {xyz}")
    print(f"        {meta}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
