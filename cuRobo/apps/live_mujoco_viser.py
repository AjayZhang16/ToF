#!/usr/bin/env python3
"""MuJoCo 仿真 + Viser 网页可视化（实时同步）。

单进程桥接：
  - MuJoCo 负责物理 / ToF rangefinder
  - Viser 负责浏览器里的机器人代理几何 + 点云
  - 可选：cuRobo Mesh.from_pointcloud 低频重建障碍 mesh

用法（推荐 mujoco_w2，已装 viser）::

    conda activate mujoco_w2
    cd ~/Desktop/fiveages_w2_mujoco
    python cuRobo/apps/live_mujoco_viser.py --obstacles
    python cuRobo/apps/live_mujoco_viser.py --obstacles --port 8080

浏览器打开终端打印的 URL。左侧 GUI 可拖左臂关节；点云随仿真刷新。
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

CUROBO_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = CUROBO_DIR.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "sensors" / "test"))
sys.path.insert(0, str(REPO_ROOT / "sensors"))

from live_tof import (  # noqa: E402
    CUTOFF_M,
    collect_processed_hits,
    discover_tof_prefixes,
    load_model,
    open_tof_pipeline,
    sample_rangefinders,
    set_sensors_enabled,
    step_tof_frames,
)

DEFAULT_XML = REPO_ROOT / "models" / "scene.xml"

# 左臂 7 轴：网页滑块控制
LEFT_ARM_JOINTS = [
    "left_joint1",
    "left_joint2",
    "left_joint3",
    "left_joint4",
    "left_joint5",
    "left_joint6",
    "left_joint7",
]


def mat_to_wxyz(mat9: np.ndarray) -> np.ndarray:
    """MuJoCo 3x3 / 9-vector 旋转矩阵 → wxyz。"""
    import mujoco

    quat = np.zeros(4, dtype=np.float64)
    mujoco.mju_mat2Quat(quat, np.asarray(mat9, dtype=np.float64).reshape(9))
    return quat


def color_by_distance(dists: np.ndarray) -> np.ndarray:
    """距离上色 → uint8 [N,3]。"""
    colors = np.zeros((len(dists), 3), dtype=np.uint8)
    for i, d in enumerate(dists):
        if d < 0.3:
            colors[i] = (255, 51, 51)
        elif d < 0.6:
            colors[i] = (255, 153, 26)
        elif d < 1.0:
            colors[i] = (255, 255, 51)
        elif d < 2.0:
            colors[i] = (51, 230, 77)
        elif d < 3.0:
            colors[i] = (51, 204, 255)
        else:
            colors[i] = (77, 102, 255)
    return colors


def collect_hits(model, data, prefixes, frames, cutoff: float = CUTOFF_M):
    """命中点 + 距离，使用 VL53L5CX 后处理帧。返回 (points[N,3], dists[N])."""
    points, dists, _ids = collect_processed_hits(
        model, data, prefixes, frames, cutoff=cutoff
    )
    return points, dists


def _rgba_u8(rgba: np.ndarray) -> tuple[int, int, int]:
    return (
        int(np.clip(rgba[0] * 255, 0, 255)),
        int(np.clip(rgba[1] * 255, 0, 255)),
        int(np.clip(rgba[2] * 255, 0, 255)),
    )


class CuroboSphereOverlay:
    """把 cuRobo 左臂规划碰撞球画到 Viser（世界系）。

    球心在 left_base_link 系，显示前用 MuJoCo 的 base 位姿变到世界系。
    需要已安装 curobo 的环境（推荐 /home/guangyun/curobo/.venv）。
    """

    def __init__(self, server, device: str = "cuda:0"):
        import torch
        from curobo._src.types.device_cfg import DeviceCfg
        from curobo.kinematics import Kinematics, KinematicsCfg
        from curobo.types import JointState

        sys.path.insert(0, str(CUROBO_DIR))
        from robot import left_arm_content_path

        self.torch = torch
        self.JointState = JointState
        self.joint_names = list(LEFT_ARM_JOINTS)
        if device.startswith("cuda") and not torch.cuda.is_available():
            device = "cpu"
        self.device = torch.device(device)
        kin_cfg = KinematicsCfg.from_content_path(
            left_arm_content_path(),
            device_cfg=DeviceCfg(device=self.device, dtype=torch.float32),
        )
        self.kin = Kinematics(kin_cfg)

        # 零位取半径，创建固定半径的 icosphere
        q0 = torch.zeros(1, len(self.joint_names), device=self.device)
        spheres = self.kin.get_robot_as_spheres(q0)[0]
        self.handles = []
        for i, s in enumerate(spheres):
            h = server.scene.add_icosphere(
                f"/curobo/spheres/{i}",
                radius=float(s.radius),
                color=(40, 200, 255),
                opacity=0.35,
            )
            self.handles.append(h)
        self.visible = True
        print(f"cuRobo 规划球: {len(self.handles)} 个（可在网页切换显示）")

    def set_visible(self, visible: bool) -> None:
        self.visible = bool(visible)
        for h in self.handles:
            h.visible = self.visible

    def sync(self, model, data) -> None:
        """按当前左臂 qpos 更新球心（世界系）。"""
        import mujoco

        if not self.visible:
            return

        q = np.zeros(len(self.joint_names), dtype=np.float32)
        for i, name in enumerate(self.joint_names):
            jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            q[i] = float(data.qpos[int(model.jnt_qposadr[jid])])

        q_t = self.torch.tensor(q, device=self.device, dtype=self.torch.float32).view(1, -1)
        spheres = self.kin.get_robot_as_spheres(q_t)[0]

        base_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_base_link")
        R_wb = data.xmat[base_id].reshape(3, 3)
        p_wb = data.xpos[base_id]

        for h, s in zip(self.handles, spheres):
            p_local = np.asarray(s.pose[:3], dtype=np.float64)
            p_world = R_wb @ p_local + p_wb
            h.position = p_world


class MujocoRobotProxy:
    """用 MuJoCo 碰撞体里的基础几何（box/sphere/capsule/cylinder）在 Viser 里画机器人。

    视觉 mesh 太重（数百万顶点），网页实时同步用轻量代理即可看到姿态。
    """

    def __init__(self, server, model, geom_group: int = 3):
        import mujoco

        self.handles: list[tuple[int, object]] = []
        self.model = model
        scene = server.scene

        for i in range(model.ngeom):
            if int(model.geom_group[i]) != geom_group:
                continue
            # 跳过 ToF 射线胶囊（group4）；这里只吃碰撞组
            gtype = int(model.geom_type[i])
            rgba = model.geom_rgba[i]
            color = _rgba_u8(rgba)
            size = model.geom_size[i]
            name = f"/robot/geom_{i}"
            handle = None

            if gtype == mujoco.mjtGeom.mjGEOM_BOX:
                dims = (float(2 * size[0]), float(2 * size[1]), float(2 * size[2]))
                handle = scene.add_box(
                    name, color=color, dimensions=dims, opacity=0.55
                )
            elif gtype == mujoco.mjtGeom.mjGEOM_SPHERE:
                handle = scene.add_icosphere(
                    name, radius=float(size[0]), color=color, opacity=0.55
                )
            elif gtype in (
                mujoco.mjtGeom.mjGEOM_CYLINDER,
                mujoco.mjtGeom.mjGEOM_CAPSULE,
            ):
                # capsule ≈ cylinder（半径 + 圆柱半长）
                radius = float(size[0])
                height = float(2 * size[1] + (2 * size[0] if gtype == mujoco.mjtGeom.mjGEOM_CAPSULE else 0.0))
                handle = scene.add_cylinder(
                    name, radius=radius, height=max(height, 1e-3), color=color, opacity=0.55
                )
            else:
                # mesh 等：用包围球示意
                r = float(model.geom_rbound[i])
                if r > 1e-4:
                    handle = scene.add_icosphere(
                        name, radius=r, color=(180, 180, 200), opacity=0.15
                    )

            if handle is not None:
                self.handles.append((i, handle))

        print(f"Viser 机器人代理几何: {len(self.handles)} 个（collision group={geom_group}）")

    def sync(self, data) -> None:
        for i, handle in self.handles:
            handle.position = np.asarray(data.geom_xpos[i], dtype=np.float64)
            handle.wxyz = mat_to_wxyz(data.geom_xmat[i])


def try_build_curobo_mesh(points: np.ndarray, pitch: float = 0.02):
    """若环境有 cuRobo，则 Mesh.from_pointcloud → trimesh；否则返回 None。"""
    if len(points) == 0:
        return None
    try:
        import trimesh
        from curobo._src.geom.types import Mesh
    except ImportError:
        return None

    mesh = Mesh.from_pointcloud(
        np.asarray(points, dtype=np.float64),
        pitch=pitch,
        name="tof_live",
        pose=[0, 0, 0, 1, 0, 0, 0],
    )
    verts = np.asarray(mesh.vertices, dtype=np.float64).reshape(-1, 3)
    faces = np.asarray(mesh.faces, dtype=np.int64).reshape(-1, 3)
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MuJoCo 仿真 + Viser 实时可视化")
    p.add_argument("--xml", type=Path, default=DEFAULT_XML)
    p.add_argument("--obstacles", "--box", dest="obstacles", action="store_true")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8080)
    p.add_argument("--sensor-hz", type=float, default=15.0)
    p.add_argument("--viz-hz", type=float, default=30.0, help="Viser 姿态/点云刷新上限")
    p.add_argument("--cutoff", type=float, default=CUTOFF_M)
    p.add_argument(
        "--mesh-hz",
        type=float,
        default=0.0,
        help="cuRobo Mesh.from_pointcloud 重建频率；0=关闭（仅点云）",
    )
    p.add_argument("--pitch", type=float, default=0.02, help="from_pointcloud 体素边长")
    p.add_argument("--duration", type=float, default=0.0, help="自动退出秒数；0=一直跑")
    p.add_argument(
        "--wave",
        action="store_true",
        help="左臂做正弦摆动演示（忽略滑块对摆动关节的写入优先级较低）",
    )
    p.add_argument(
        "--physics",
        action="store_true",
        help="启用 mj_step 动力学（默认运动学：滑块直接写 qpos + mj_forward）",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    try:
        import mujoco
        import viser
    except ImportError as exc:
        print(
            f"缺少依赖: {exc}\n请: conda activate mujoco_w2 && pip install viser",
            file=sys.stderr,
        )
        return 1

    xml = args.xml.expanduser().resolve()
    if not xml.is_file():
        print(f"找不到 XML: {xml}", file=sys.stderr)
        return 1

    model = load_model(xml, obstacles=args.obstacles)
    data = mujoco.MjData(model)
    prefixes = discover_tof_prefixes(model)
    if not prefixes:
        print("未找到 ToF rangefinder", file=sys.stderr)
        return 1
    print(f"ToF × {len(prefixes)}: {', '.join(prefixes)}")
    tof_readers, tof_sims = open_tof_pipeline(
        model, prefixes, seed=0, frame_hz=float(args.sensor_hz)
    )

    # 关节索引
    joint_meta: list[tuple[str, int, float, float]] = []
    for jn in LEFT_ARM_JOINTS:
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if jid < 0:
            print(f"警告: 无关节 {jn}", file=sys.stderr)
            continue
        qadr = int(model.jnt_qposadr[jid])
        lo, hi = map(float, model.jnt_range[jid])
        if lo >= hi:
            lo, hi = -np.pi, np.pi
        joint_meta.append((jn, qadr, lo, hi))

    server = viser.ViserServer(host=args.host, port=int(args.port))
    server.scene.add_grid("/ground", width=4.0, height=4.0)
    proxy = MujocoRobotProxy(server, model, geom_group=3)

    # 障碍物（若注入）用橙色框标一下根位置
    if args.obstacles:
        server.scene.add_frame(
            "/obstacles/tof_root",
            axes_length=0.12,
            axes_radius=0.006,
            position=(0.55, 0.72, 1.55),
        )

    # GUI：左臂关节
    sliders = {}
    with server.gui.add_folder("Left arm joints"):
        for jn, qadr, lo, hi in joint_meta:
            sliders[jn] = server.gui.add_slider(
                jn, min=lo, max=hi, step=0.01, initial_value=float(data.qpos[qadr])
            )

    status = server.gui.add_markdown("**status:** starting")
    show_points = server.gui.add_checkbox("Show ToF points", initial_value=True)
    show_spheres = server.gui.add_checkbox(
        "Show cuRobo spheres (规划球)", initial_value=True
    )
    toggle_spheres_btn = server.gui.add_button("Toggle cuRobo spheres")
    rebuild_btn = server.gui.add_button("Rebuild cuRobo mesh now")

    pc_handle = None
    mesh_handle = None
    want_rebuild = {"flag": False}
    sphere_overlay = None
    try:
        sphere_overlay = CuroboSphereOverlay(server)
    except Exception as exc:
        print(f"无法加载 cuRobo 规划球（需 curobo 环境）: {exc}", file=sys.stderr)
        show_spheres.disabled = True
        toggle_spheres_btn.disabled = True

    @rebuild_btn.on_click
    def _on_rebuild(_evt) -> None:
        want_rebuild["flag"] = True

    @toggle_spheres_btn.on_click
    def _on_toggle_spheres(_evt) -> None:
        show_spheres.value = not bool(show_spheres.value)

    # 首帧传感器
    set_sensors_enabled(model, True)
    mujoco.mj_forward(model, data)
    sample_rangefinders(model, data)
    tof_frames = step_tof_frames(
        tof_readers, tof_sims, data, 1.0 / max(float(args.sensor_hz), 1e-3)
    )
    set_sensors_enabled(model, False)
    proxy.sync(data)
    if sphere_overlay is not None:
        sphere_overlay.set_visible(bool(show_spheres.value))
        sphere_overlay.sync(model, data)

    sensor_period = 1.0 / max(args.sensor_hz, 1e-3)
    viz_period = 1.0 / max(args.viz_hz, 1e-3)
    mesh_period = (1.0 / args.mesh_hz) if args.mesh_hz > 0 else None
    dt = float(model.opt.timestep)

    actual_port = int(server.get_port())
    url_host = "localhost" if args.host in ("0.0.0.0", "::") else args.host
    print(f"Viser: http://{url_host}:{actual_port}")
    if sphere_overlay is not None:
        print("网页 GUI: 勾选/按钮可切换 cuRobo 规划球显示。")
    print("Ctrl+C 结束。")

    t0 = time.time()
    sensor_acc = 0.0
    next_viz = 0.0
    next_mesh = time.time() + (mesh_period or 1e9)
    last_n_pts = 0

    try:
        while True:
            now = time.time()
            if args.duration > 0 and (now - t0) >= args.duration:
                break

            # 从 GUI 写关节；可选正弦演示叠加在 joint2
            for jn, qadr, lo, hi in joint_meta:
                val = float(sliders[jn].value)
                if args.wave and jn == "left_joint2":
                    val = 0.4 * np.sin(2.0 * np.pi * 0.15 * (now - t0))
                    sliders[jn].value = float(np.clip(val, lo, hi))
                data.qpos[qadr] = np.clip(val, lo, hi)

            if args.physics:
                # 动力学：跟墙钟 mj_step（滑块值可能被物理改写，适合以后接控制器）
                target = now - t0
                while data.time < target:
                    mujoco.mj_step(model, data)
                    sensor_acc += dt
                    if sensor_acc >= sensor_period:
                        sensor_acc -= sensor_period
                        sample_rangefinders(model, data)
                        tof_frames = step_tof_frames(
                            tof_readers, tof_sims, data, sensor_period
                        )
            else:
                # 默认运动学：姿态完全由滑块决定，ToF 按墙钟频率采样
                mujoco.mj_forward(model, data)
                if now >= t0 + sensor_acc:
                    sample_rangefinders(model, data)
                    tof_frames = step_tof_frames(
                        tof_readers, tof_sims, data, sensor_period
                    )
                    sensor_acc += sensor_period
                data.time = now - t0

            if now >= next_viz:
                next_viz = now + viz_period
                if args.physics:
                    mujoco.mj_forward(model, data)
                proxy.sync(data)

                if sphere_overlay is not None:
                    want = bool(show_spheres.value)
                    if want != sphere_overlay.visible:
                        sphere_overlay.set_visible(want)
                    if want:
                        sphere_overlay.sync(model, data)

                points, dists = collect_hits(
                    model, data, prefixes, tof_frames, cutoff=float(args.cutoff)
                )
                last_n_pts = len(points)
                if show_points.value and len(points) > 0:
                    colors = color_by_distance(dists)
                    if pc_handle is None:
                        pc_handle = server.scene.add_point_cloud(
                            "/tof/points",
                            points=points,
                            colors=colors,
                            point_size=0.012,
                            point_shape="circle",
                        )
                    else:
                        pc_handle.points = points
                        pc_handle.colors = colors
                        pc_handle.visible = True
                elif pc_handle is not None:
                    pc_handle.visible = False

                sph_txt = (
                    f"on×{len(sphere_overlay.handles)}"
                    if sphere_overlay is not None and sphere_overlay.visible
                    else "off"
                )
                status.content = (
                    f"**t** = {data.time:.2f}s &nbsp;|&nbsp; "
                    f"**ToF hits** = {last_n_pts} &nbsp;|&nbsp; "
                    f"**sensor** = {args.sensor_hz:g} Hz &nbsp;|&nbsp; "
                    f"**curobo spheres** = {sph_txt}"
                )

            do_mesh = want_rebuild["flag"] or (mesh_period and now >= next_mesh)
            if do_mesh:
                want_rebuild["flag"] = False
                if mesh_period:
                    next_mesh = now + mesh_period
                points, _ = collect_hits(
                    model, data, prefixes, tof_frames, cutoff=float(args.cutoff)
                )
                tm = try_build_curobo_mesh(points, pitch=float(args.pitch))
                if tm is None:
                    status.content = (
                        f"**t** = {data.time:.2f}s | hits={last_n_pts} | "
                        "cuRobo 不可用或点云为空，跳过 mesh"
                    )
                else:
                    if mesh_handle is not None:
                        mesh_handle.remove()
                    mesh_handle = server.scene.add_mesh_trimesh(
                        "/tof/curobo_mesh", mesh=tm
                    )
                    print(
                        f"[mesh] from_pointcloud: V={len(tm.vertices)} F={len(tm.faces)}"
                    )

            time.sleep(0.001)
    except KeyboardInterrupt:
        print("\n已停止。")
    finally:
        server.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
