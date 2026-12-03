#!/usr/bin/env python3
"""把 ToF 点云导入 cuRobo（Mesh.from_pointcloud），并用 ViserVisualizer 开网页可视化。

用法（cuRobo 环境）::

    source /home/guangyun/curobo/.venv/bin/activate
    cd ~/Desktop/fiveages_w2_mujoco
    python cuRobo/scripts/visualize_viser.py
    python cuRobo/scripts/visualize_viser.py --cloud cuRobo/data/tof_cloud.npy --port 8080

浏览器打开 http://localhost:8080 （或本机局域网 IP:端口）。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

CUROBO_DIR = Path(__file__).resolve().parents[1]
DEFAULT_CLOUD = CUROBO_DIR / "data" / "tof_cloud.npy"


def _color_by_height(points: np.ndarray) -> np.ndarray:
    """按 Z 高度上色，返回 uint8 [N,3]。"""
    if len(points) == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    z = points[:, 2]
    z0, z1 = float(z.min()), float(z.max())
    t = np.zeros_like(z) if z1 <= z0 else (z - z0) / (z1 - z0)
    # 蓝 -> 青 -> 黄 -> 红
    r = np.clip(1.5 * t - 0.25, 0, 1)
    g = np.clip(1.0 - 2.0 * np.abs(t - 0.5), 0, 1)
    b = np.clip(1.25 - 1.5 * t, 0, 1)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255).astype(np.uint8)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="cuRobo Mesh.from_pointcloud + Viser 网页可视化")
    p.add_argument("--cloud", type=Path, default=DEFAULT_CLOUD, help="点云 .npy [N,3]")
    p.add_argument("--pitch", type=float, default=0.02, help="体素边长 (m)，传给 from_pointcloud")
    p.add_argument(
        "--filter-close",
        type=float,
        default=0.0,
        help="过滤距原点近于该距离的点 (m)，0=关闭",
    )
    p.add_argument("--host", default="0.0.0.0", help="Viser 监听地址")
    p.add_argument("--port", type=int, default=8080, help="Viser 端口")
    p.add_argument(
        "--save-mesh",
        type=Path,
        default=None,
        help="可选：把重建 mesh 存成 .stl/.obj",
    )
    p.add_argument(
        "--no-raw-points",
        action="store_true",
        help="不显示原始点云，只显示重建 mesh",
    )
    p.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="自动退出秒数；0=一直运行直到 Ctrl+C",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    cloud_path = args.cloud.expanduser().resolve()
    if not cloud_path.is_file():
        print(
            f"找不到点云: {cloud_path}\n"
            "请先用 mujoco_w2 运行:\n"
            "  python cuRobo/scripts/export_tof_pointcloud.py --obstacles",
            file=sys.stderr,
        )
        return 1

    points = np.load(cloud_path).astype(np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        print(f"点云形状应为 [N,3]，实际 {points.shape}", file=sys.stderr)
        return 1
    print(f"加载点云: {cloud_path}  shape={points.shape}")

    try:
        import trimesh
        from curobo._src.geom.types import Mesh, SceneCfg
        from curobo.viewer import ViserVisualizer
    except ImportError as exc:
        print(
            f"无法导入 cuRobo/viser: {exc}\n"
            "请激活安装了 cuRobo 的环境，例如:\n"
            "  source /home/guangyun/curobo/.venv/bin/activate",
            file=sys.stderr,
        )
        return 1

    if len(points) == 0:
        print("点云为空，仍会启动空场景。", file=sys.stderr)

    mesh = Mesh.from_pointcloud(
        points,
        pitch=float(args.pitch),
        name="tof_obstacle",
        pose=[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        filter_close_points=float(args.filter_close),
    )
    # from_pointcloud 返回扁平 faces 列表；传给 trimesh 时需 reshape 成 [F,3]，
    # 且 process=False，避免顶点合并后索引错位（cuRobo 默认 get_trimesh_mesh 会踩坑）。
    verts = np.asarray(mesh.vertices, dtype=np.float64).reshape(-1, 3)
    faces = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3)
    mesh.faces = faces.reshape(-1).tolist()
    tm = trimesh.Trimesh(vertices=verts, faces=faces, process=False)
    if mesh.pose is not None:
        tm.apply_transform(mesh.get_transform_matrix())
    print(
        f"Mesh.from_pointcloud: pitch={args.pitch:g} m -> "
        f"vertices={len(verts)} faces={len(faces)}"
    )

    if args.save_mesh is not None:
        save_path = args.save_mesh.expanduser().resolve()
        save_path.parent.mkdir(parents=True, exist_ok=True)
        tm.export(str(save_path))
        print(f"已保存 mesh: {save_path}")

    # 不加载机械臂，只做世界障碍可视化网页
    viz = ViserVisualizer(
        content_path=None,
        add_robot_to_scene=False,
        connect_ip=str(args.host),
        connect_port=int(args.port),
        add_control_frames=False,
    )

    # 用修好的 trimesh 直接挂场景；同时保留 SceneCfg 供后续规划接口衔接
    _ = SceneCfg(mesh=[mesh])
    viz.add_mesh(tm, name="/obstacles/tof_obstacle/mesh")

    if not args.no_raw_points and len(points) > 0:
        colors = _color_by_height(points)
        viz.add_point_cloud(
            points.astype(np.float32),
            colors=colors,
            point_size=0.008,
            name="/tof/raw_points",
        )

    actual_port = int(viz._server.get_port())
    url_host = "localhost" if args.host in ("0.0.0.0", "::") else args.host
    if actual_port != int(args.port):
        print(f"端口 {args.port} 被占用，Viser 改用 {actual_port}")
    print(f"Viser 网页: http://{url_host}:{actual_port}")
    print("Ctrl+C 结束服务。")

    t0 = time.time()
    try:
        while True:
            if args.duration > 0 and (time.time() - t0) >= args.duration:
                break
            time.sleep(0.25)
    except KeyboardInterrupt:
        print("\n已停止。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
