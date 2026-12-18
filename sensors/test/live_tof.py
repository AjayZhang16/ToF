#!/usr/bin/env python3
"""live_tof.py - 打开 MuJoCo 查看器，并另开一个终端实时显示 ToF 传感器数据。

用法:
  source ~/curobo/.venv/bin/activate
  cd ~/Desktop/fiveages_w2_mujoco
  python sensors/test/live_tof.py                 # 查看器 + 点云 + 独立终端显示
  python sensors/test/live_tof.py --scene obstacles  # ToF 方块障碍
  python sensors/test/live_tof.py --scene table      # 右手前桌子+水杯
  python sensors/test/live_tof.py --sensor 3      # 初始选中第 3 个 ToF
  python sensors/test/live_tof.py --show-rays     # 同时显示原始射线
  python sensors/test/live_tof.py --no-points     # 只看数据，不画点云
  # ToF 终端内按 0-8 / v数字 / p数字 切换查看与画球

运行后会同时出现:
  1) MuJoCo 查看器窗口 (被动模式，可在 Control 面板拖滑块)
     命中点用小圆球表示，类似三维点云；原始射线默认隐藏
  2) 一个新的终端窗口，15 Hz 刷新 8x8 测距网格

数据链路:
  物理 mj_step @ 1 kHz（默认关掉 sensor，很便宜）
      -> 每 1/15 s 打开 sensor + mj_forward   (与真实 VL53L5CX 15 Hz 对齐)
      -> data.sensordata
      -> VL53L5CXSimulator.update       (噪声 + ULD 状态码)
      -> 共享内存 / 点云小球 / 终端

MuJoCo rangefinder 返回值语义:
  -1.0       -> 射线没命中任何几何 (空旷)
  == cutoff  -> 命中距离 >= cutoff，被钳制到 cutoff (超量程)
  其他正值   -> 真实命中距离 (米)
"""
from __future__ import annotations

import argparse
import mmap
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent   # sensors/test/
SENSORS_DIR = HERE.parent                # sensors/
ROOT = SENSORS_DIR.parent                # 项目根目录
sys.path.insert(0, str(SENSORS_DIR))     # 让 vl53l5cx_model 可被导入
DEFAULT_XML = ROOT / "models" / "scene.xml"

from vl53l5cx_model import status_name

N = 8
PREFIX = "right_vl53_1_z"       # 右臂 pcb1；每只仍是 8×8
CUTOFF_M = 4.0


def discover_tof_prefixes(model) -> list[str]:
    """扫描模型里所有 VL53 风格 rangefinder 前缀（以 z00 结尾的名字去掉末尾 00）。"""
    import mujoco

    found: list[str] = []
    seen: set[str] = set()
    for i in range(model.nsensor):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_SENSOR, i)
        if not name or not name.endswith("z00"):
            continue
        if "vl53" not in name:
            continue
        prefix = name[:-2]  # left_vl53_z00 -> left_vl53_z
        if prefix not in seen:
            seen.add(prefix)
            found.append(prefix)
    return found


def resolve_prefix(model, sensor_arg: str | None) -> tuple[str, list[str]]:
    """解析 --sensor，返回 (终端用前缀, 全部前缀)。"""
    prefixes = discover_tof_prefixes(model)
    if not prefixes:
        raise RuntimeError("模型中未找到任何 VL53 rangefinder（*z00）")

    if sensor_arg is None:
        if PREFIX in prefixes:
            return PREFIX, prefixes
        return prefixes[0], prefixes

    s = str(sensor_arg).strip()
    # 数字下标
    if s.isdigit():
        idx = int(s)
        if idx < 0 or idx >= len(prefixes):
            raise RuntimeError(
                f"--sensor {idx} 超范围；共 {len(prefixes)} 个: "
                + ", ".join(f"{i}:{p}" for i, p in enumerate(prefixes))
            )
        return prefixes[idx], prefixes

    # 直接给前缀；允许省略末尾 z / 带或不带
    candidates = [s, s if s.endswith("z") else s + "z", s.rstrip("z") + "z"]
    for c in candidates:
        if c in prefixes:
            return c, prefixes
    raise RuntimeError(
        f"未知 --sensor {sensor_arg!r}；可选下标或前缀: "
        + ", ".join(f"{i}:{p}" for i, p in enumerate(prefixes))
    )

# ---- 共享内存布局 (两个进程共用) ----
OFF_SEQ = 0       # int32  帧序号（seqlock）
OFF_READY = 4     # int32  显示进程已就绪
OFF_FID = 8       # int32  帧号
OFF_TIME = 16     # float64 仿真时间
OFF_MM = 24       # int16[64]  距离 (毫米)
OFF_STATUS = 152  # uint8[64]  状态码
# 终端 → 查看器 的交互选择（显示进程写入）
OFF_VIEW_IDX = 220   # int32  终端显示哪个传感器
OFF_DRAW_IDX = 224   # int32  点云画哪个传感器（-1=全部关掉）
OFF_N_SENSORS = 228  # int32  传感器个数（查看器写入）
OFF_CTRL_SEQ = 232   # int32  选择变更计数（显示进程 +1）
BUF_SIZE = 256

# ---- ULD 状态码 (与 vl53l5cx_model 保持一致) ----
STATUS_VALID_SET = (5, 8, 9)   # VALID / VALID_LARGE_PULSE / VALID_NO_WRAP
STATUS_CLIPPED_NEAR = 10
STATUS_NO_TARGET = 11
STATUS_OUT_OF_BOUNDS = 13

RESET = "\x1b[0m"
BOLD = "\x1b[1m"
DIM = "\x1b[38;5;240m"
RED = "\x1b[38;5;196m"
ORANGE = "\x1b[38;5;208m"
YELLOW = "\x1b[38;5;220m"
GREEN = "\x1b[38;5;46m"
CYAN = "\x1b[38;5;51m"
BLUE = "\x1b[38;5;33m"
MAGENTA = "\x1b[38;5;201m"


# =====================================================================
# 渲染 (显示终端使用，不依赖 mujoco)
# =====================================================================
def _color(mm: float, status: int) -> str:
    """按距离上色，越近越红。"""
    if status == STATUS_CLIPPED_NEAR:
        return MAGENTA
    if mm < 300:
        return RED
    if mm < 600:
        return ORANGE
    if mm < 1000:
        return YELLOW
    if mm < 2000:
        return GREEN
    if mm < 3000:
        return CYAN
    return BLUE


def render_lines(
    mm: np.ndarray,
    status: np.ndarray,
    frame_id: int,
    timestamp: float,
    *,
    color: bool,
    fps: float,
    sensor_label: str = "ToF",
    view_idx: int = 0,
    draw_idx: int = 0,
    n_sensors: int = 1,
    help_line: str = "",
) -> list[str]:
    """把一帧 8x8 数据渲染成若干行文本。"""
    valid = np.isin(status, STATUS_VALID_SET)
    lines: list[str] = []

    title = (
        f"{BOLD}VL53L5CX [{view_idx}] {sensor_label}{RESET}"
        if color
        else f"VL53L5CX [{view_idx}] {sensor_label}"
    )
    head = (
        f"{title}  frame={frame_id:<5d} sim_t={timestamp:6.2f}s  "
        f"valid={int(valid.sum()):2d}/64"
    )
    if valid.any():
        idx = int(np.argmin(np.where(valid, mm, np.inf)))
        r, c = divmod(idx, N)
        head += f"  nearest=z{r}{c}:{mm[r, c]:.0f}mm"
    else:
        head += "  nearest=none"
    head += f"  fps={fps:4.1f}"
    lines.append(head)

    draw_txt = "off" if draw_idx < 0 else str(draw_idx)
    sel = (
        f" view={view_idx}/{max(0, n_sensors - 1)}  draw={draw_txt}  "
        f"(0-{max(0, n_sensors - 1)}=两者 v+数字=只看 p+数字=只画 [=上一个 ]=下一个)"
    )
    lines.append(f"{DIM}{sel}{RESET}" if color else sel)
    if help_line:
        lines.append(help_line)

    lines.append("        " + "".join(f"  c{c}  " for c in range(N)))

    for r in range(N):
        cells = []
        for c in range(N):
            s = int(status[r, c])
            if valid[r, c]:
                txt, col = f"{mm[r, c]:5.0f}", _color(float(mm[r, c]), s)
            elif s == STATUS_CLIPPED_NEAR:
                txt, col = " <20 ", MAGENTA
            elif s == STATUS_OUT_OF_BOUNDS:
                txt, col = f">{CUTOFF_M:.0f}m".rjust(5), DIM
            elif s == STATUS_NO_TARGET:
                txt, col = "   --", DIM
            else:
                txt, col = "  ???", DIM
            cells.append(f"{col}{txt}{RESET}" if color else txt)
        lines.append(f"   r{r}  " + " ".join(cells))

    uniq, counts = np.unique(status, return_counts=True)
    hist = ", ".join(f"{status_name(int(u))}={int(cnt)}" for u, cnt in zip(uniq, counts))
    lines.append(f" status: {hist}")
    return lines


def _stdin_key() -> str | None:
    """非阻塞读一个终端按键；无输入返回 None。"""
    if not sys.stdin.isatty():
        return None
    try:
        import select
    except ImportError:
        return None
    if not select.select([sys.stdin], [], [], 0)[0]:
        return None
    ch = sys.stdin.read(1)
    return ch if ch else None


def _draw(lines: list[str], prev_lines: int) -> int:
    """原地重绘：光标上移覆盖上一帧，避免刷屏。"""
    buf = []
    if prev_lines:
        buf.append(f"\x1b[{prev_lines}A")
    buf.append("\n".join(line + "\x1b[K" for line in lines) + "\n")
    sys.stdout.write("".join(buf))
    sys.stdout.flush()
    return len(lines)


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


# =====================================================================
# 显示终端 (--display)
# =====================================================================
def run_display(args: argparse.Namespace) -> int:
    path = Path(args.display)
    if not path.is_file():
        print(f"共享内存文件不存在: {path}", file=sys.stderr)
        return 1

    prefixes = [p for p in (args.prefixes or "").split(",") if p]
    if not prefixes:
        prefixes = [PREFIX]

    fd = os.open(path, os.O_RDWR)
    try:
        buf = mmap.mmap(fd, BUF_SIZE)
    finally:
        os.close(fd)

    mm_arr = np.frombuffer(buf, dtype=np.int16, count=N * N, offset=OFF_MM).reshape(N, N)
    st_arr = np.frombuffer(buf, dtype=np.uint8, count=N * N, offset=OFF_STATUS).reshape(N, N)

    n_sensors = len(prefixes)
    view_idx = int(np.clip(args.view_idx, 0, n_sensors - 1))
    draw_idx = int(args.draw_idx)
    if draw_idx >= n_sensors:
        draw_idx = n_sensors - 1
    mode = None  # None | "v" | "p"  等待数字的前缀模式
    ctrl_seq = struct.unpack_from("<i", buf, OFF_CTRL_SEQ)[0]

    def write_selection() -> None:
        nonlocal ctrl_seq
        ctrl_seq += 1
        struct.pack_into("<i", buf, OFF_VIEW_IDX, int(view_idx))
        struct.pack_into("<i", buf, OFF_DRAW_IDX, int(draw_idx))
        struct.pack_into("<i", buf, OFF_CTRL_SEQ, int(ctrl_seq))
        struct.pack_into("<i", buf, OFF_N_SENSORS, int(n_sensors))

    write_selection()
    struct.pack_into("<i", buf, OFF_READY, 1)

    # 终端进入 cbreak，便于单键交互
    old_term = None
    if sys.stdin.isatty():
        try:
            import termios
            import tty

            old_term = termios.tcgetattr(sys.stdin.fileno())
            tty.setcbreak(sys.stdin.fileno())
        except Exception:
            old_term = None

    color = (not args.no_color) and sys.stdout.isatty()
    poll = 1.0 / 60.0
    prev_lines = 0
    last_seq = -1
    drawn = 0
    last_draw = time.time()
    fps = 0.0
    status_hint = ""

    def handle_key(ch: str) -> None:
        nonlocal view_idx, draw_idx, mode, status_hint
        if ch in ("v", "V"):
            mode = "v"
            status_hint = f"{DIM}输入数字选择「查看」传感器 0-{n_sensors - 1}{RESET}" if color else ""
            return
        if ch in ("p", "P"):
            mode = "p"
            status_hint = f"{DIM}输入数字选择「画球」传感器 0-{n_sensors - 1}，或 - 关闭画球{RESET}" if color else ""
            return
        if ch in ("[", ","):
            view_idx = (view_idx - 1) % n_sensors
            draw_idx = view_idx
            mode = None
            write_selection()
            status_hint = ""
            return
        if ch in ("]", "."):
            view_idx = (view_idx + 1) % n_sensors
            draw_idx = view_idx
            mode = None
            write_selection()
            status_hint = ""
            return
        if ch == "-" and mode == "p":
            draw_idx = -1
            mode = None
            write_selection()
            status_hint = f"{DIM}已关闭点云画球{RESET}" if color else ""
            return
        if ch.isdigit():
            idx = int(ch)
            if idx >= n_sensors:
                status_hint = f"{DIM}无效下标 {idx}，只有 0-{n_sensors - 1}{RESET}" if color else ""
                mode = None
                return
            if mode == "v":
                view_idx = idx
            elif mode == "p":
                draw_idx = idx
            else:
                view_idx = idx
                draw_idx = idx
            mode = None
            write_selection()
            status_hint = ""
            return
        if ch in ("h", "H", "?"):
            status_hint = (
                f"{DIM}0-{n_sensors - 1}:查看+画球  v数字:只看  p数字:只画  "
                f"p-:关画球  [/]:上一个/下一个{RESET}"
                if color else ""
            )
            mode = None

    try:
        while _pid_alive(args.pid):
            ch = _stdin_key()
            if ch is not None:
                handle_key(ch)

            # seqlock 式读取: seq 为奇数表示写入中；前后不一致则重试
            seq1 = struct.unpack_from("<i", buf, OFF_SEQ)[0]
            if seq1 == last_seq or (seq1 & 1):
                time.sleep(poll)
                continue
            fid = struct.unpack_from("<i", buf, OFF_FID)[0]
            ts = struct.unpack_from("<d", buf, OFF_TIME)[0]
            mm = mm_arr.copy()
            st = st_arr.copy()
            seq2 = struct.unpack_from("<i", buf, OFF_SEQ)[0]
            if seq1 != seq2:
                continue
            last_seq = seq2

            now = time.time()
            fps = 1.0 / max(1e-6, now - last_draw) if drawn else 0.0
            last_draw = now

            label = prefixes[view_idx] if 0 <= view_idx < n_sensors else "?"
            lines = render_lines(
                mm, st, fid, ts,
                color=color, fps=fps,
                sensor_label=label,
                view_idx=view_idx,
                draw_idx=draw_idx,
                n_sensors=n_sensors,
                help_line=status_hint,
            )
            prev_lines = _draw(lines, prev_lines)
            drawn += 1
            time.sleep(poll)
    except KeyboardInterrupt:
        pass
    finally:
        if old_term is not None:
            try:
                import termios

                termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, old_term)
            except Exception:
                pass

    if prev_lines:
        print()
    print("MuJoCo 已退出，显示结束。")
    return 0


# =====================================================================
# 查看器进程 (默认)
# =====================================================================
class ToFReader:
    """按名字 left_vl53_zRC 建立 8x8 -> sensordata 索引映射。"""

    def __init__(self, model, prefix: str = PREFIX):
        import mujoco

        self.adr = np.full((N, N), -1, dtype=np.int32)
        missing = []
        for r in range(N):
            for c in range(N):
                name = f"{prefix}{r}{c}"
                sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
                if sid < 0:
                    missing.append(name)
                else:
                    self.adr[r, c] = int(model.sensor_adr[sid])
        if missing:
            raise RuntimeError(
                f"缺少 {len(missing)} 个 rangefinder，例如 {missing[0]}；"
                f"请检查 XML 的 <sensor> 段。"
            )

    def raw(self, data) -> np.ndarray:
        """8x8 原始距离 (米)；-1 = 无命中，==cutoff = 超量程被钳制。"""
        return data.sensordata[self.adr]


# ---- 右臂第一只 ToF 前方障碍物（可选）--------------------------------
# 零位时 right_vl53l5cx_1（pcb1）沿板面法线朝外。
# 墙放在该传感器前方 0.35 m，局部 +X 顺着出射方向，不规则的 -X 面朝向传感器。
# 用 MjSpec 运行时注入，不改 scene.xml，也不写临时文件。

# 三簇障碍，彼此拉开，避免挤成一团。
# 每簇 boxes: (geom_name, local_pos, half-size)

# 簇1：原 ToF 朝向侧（略精简）
_OBS_ROOT_POS = (0.10, -0.28, 1.96)
_OBS_ROOT_QUAT = (0.70056729, 0.044116553, -0.71081333, -0.044761773)
_OBS_BOXES = (
    ("tof_obs_wall",  (0.00,  0.00,  0.00), (0.05, 0.14, 0.18)),
    ("tof_obs_left",  (0.00,  0.22, -0.05), (0.045, 0.06, 0.10)),
    ("tof_obs_right", (0.00, -0.22, -0.05), (0.045, 0.06, 0.10)),
    ("tof_obs_ledge", (-0.10, 0.00, -0.10), (0.07, 0.09, 0.035)),
)

# 簇2 / 簇3：世界系散布（body_name, world_pos, world_quat_wxyz, boxes）
_OBS_EXTRA_CLUSTERS = (
    (
        "tof_obstacles_mid",
        # 挪到右臂右侧（+X / 更负 Y）
        (0.68, -0.72, 1.65),
        (1.0, 0.0, 0.0, 0.0),
        (
            # 粉色簇只留一块大立柱
            ("tof_obs_mid_post", (0.00, 0.00, 0.00), (0.06, 0.06, 0.18)),
        ),
    ),
    (
        "tof_obstacles_far",
        (0.25, -0.85, 1.50),
        (0.9239, 0.0, 0.3827, 0.0),
        (
            ("tof_obs_far_wall", (0.00, 0.00, 0.00), (0.04, 0.12, 0.14)),
            ("tof_obs_far_lip",  (-0.08, 0.00, 0.08), (0.05, 0.09, 0.03)),
            ("tof_obs_far_box",  (0.08, -0.12, -0.06), (0.05, 0.05, 0.05)),
        ),
    ),
)


def _add_obstacle_cluster(spec, body_name, pos, quat, boxes, rgba=None):
    import mujoco

    rgba = list(rgba or (0.85, 0.40, 0.15, 1.0))
    root = spec.worldbody.add_body(
        name=body_name,
        pos=list(pos),
        quat=list(quat),
    )
    for name, local_pos, size in boxes:
        root.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=list(size),
            pos=list(local_pos),
            rgba=rgba,
            contype=1,
            conaffinity=1,
        )
    return root


# 右手前方抓取桌：桌面约 z=1.08 m；与场景1 一致，相对最初沿 +X 平移 0.05m
_TABLE_CENTER = (0.55, -0.55, 0.0)
_TABLE_TOP_Z = 1.08
_TABLE_TOP_HALF = (0.38, 0.28, 0.02)  # 半尺寸 → 桌面 76×56×4 cm
_TABLE_LEG_HALF = (0.025, 0.025, 0.52)
# 桌子绕地面法向（世界 +Z）+90°（wxyz）；杯/障碍/杯槽不跟转
_TABLE_YAW_WXYZ = (0.70710678, 0.0, 0.0, 0.70710678)
# 杯槽挂在桌体下时用 −90°Z 抵消桌子 yaw，保持世界朝向/位置不变
_TABLE_YAW_INV_WXYZ = (0.70710678, 0.0, 0.0, -0.70710678)
_CUP_RADIUS = 0.028
_CUP_HALF_H = 0.065  # 圆柱半长；横放后轴线沿世界 +Y
# 横放托架：两侧挡滚动、两端挡轴向滑；浅壁竖直提起可脱出
_SLOT_CLEAR = 0.003
_SLOT_WALL_T = 0.006
_SLOT_HALF_H = 0.009  # 槽高 18mm


def _add_cup_slot(
    parent, *, top_z: float, table_hz: float, ox: float = 0.0, oy: float = 0.0
) -> None:
    """横放圆柱托架（轴沿 +Y）：±X 侧轨 + ±Y 端挡；ox/oy 相对桌心。"""
    import mujoco

    z = float(top_z) + float(table_hz) + float(_SLOT_HALF_H)
    half_t = 0.5 * float(_SLOT_WALL_T)
    half_h = float(_SLOT_HALF_H)
    side_x = float(_CUP_RADIUS) + float(_SLOT_CLEAR) + half_t
    side_half_y = float(_CUP_HALF_H) + 0.012
    end_y = float(_CUP_HALF_H) + float(_SLOT_CLEAR) + half_t
    end_half_x = float(_CUP_RADIUS) + 0.010
    rgba = [0.42, 0.30, 0.18, 1.0]
    fric = [1.5, 0.01, 0.0001]
    ox = float(ox)
    oy = float(oy)

    for i, sx in enumerate((side_x, -side_x)):
        parent.add_geom(
            name=f"table_cup_slot_side_{i}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[half_t, side_half_y, half_h],
            pos=[ox + sx, oy, z],
            rgba=rgba,
            contype=1,
            conaffinity=1,
            friction=fric,
        )
    for i, sy in enumerate((end_y, -end_y)):
        parent.add_geom(
            name=f"table_cup_slot_end_{i}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[end_half_x, half_t, half_h],
            pos=[ox, oy + sy, z],
            rgba=rgba,
            contype=1,
            conaffinity=1,
            friction=fric,
        )


def _add_table_cup_scene(spec):
    """右手前方：固定桌子（仅桌体绕 +Z +90°）+ 杯/障碍保持原世界位姿不动。"""
    import math

    import mujoco

    cx, cy, _ = _TABLE_CENTER
    top_z = float(_TABLE_TOP_Z)
    hx, hy, hz = _TABLE_TOP_HALF
    lx, ly, lz = _TABLE_LEG_HALF

    # 只旋转桌子本体；杯槽用子 body −90°Z 抵消，水杯/障碍世界位姿不变
    table = spec.worldbody.add_body(
        name="grasp_table",
        pos=[cx, cy, 0.0],
        quat=list(_TABLE_YAW_WXYZ),
    )
    table.add_geom(
        name="table_top",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[hx, hy, hz],
        pos=[0.0, 0.0, top_z],
        rgba=[0.55, 0.38, 0.22, 1.0],
        contype=1,
        conaffinity=1,
    )
    # 四腿：顶面下沿 → 地面
    leg_z = top_z - hz - lz
    for name, ox, oy in (
        ("table_leg_fl", hx - lx, hy - ly),
        ("table_leg_fr", hx - lx, -(hy - ly)),
        ("table_leg_bl", -(hx - lx), hy - ly),
        ("table_leg_br", -(hx - lx), -(hy - ly)),
    ):
        table.add_geom(
            name=name,
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[lx, ly, lz],
            pos=[ox, oy, leg_z],
            rgba=[0.35, 0.25, 0.15, 1.0],
            contype=1,
            conaffinity=1,
        )

    # 杯槽：相对桌体 −90°Z，世界朝向与转桌前一致；水杯仍钉原世界位姿
    cup_oy = -0.06
    slot_frame = table.add_body(
        name="table_cup_slot_frame",
        pos=[0.0, 0.0, 0.0],
        quat=list(_TABLE_YAW_INV_WXYZ),
    )
    _add_cup_slot(slot_frame, top_z=top_z, table_hz=hz, ox=0.0, oy=cup_oy)

    # 桌面可拖动障碍（freejoint）— 粉墙+蓝块合并为 L 形；世界位姿不随桌子旋转
    # body 默认位姿 = 场景1 粉墙；蓝块相对粉墙 RotX(180°) 并加长堵缝
    _obs_rgba = (0.90, 0.40, 0.65, 1.0)
    obs = spec.worldbody.add_body(
        name="table_obs_left",
        pos=[0.561, -0.416, 1.259],
        quat=[0.70710678, -0.70710678, 0.0, 0.0],
    )
    obs.add_freejoint(name="table_obs_left_free")
    obs.add_geom(
        name="table_obs_left_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.20, 0.15, 0.02],
        rgba=list(_obs_rgba),
        mass=1.4,
        contype=1,
        conaffinity=1,
    )
    obs.add_geom(
        name="table_obs_left_blue_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.045, 0.040, 0.095],
        pos=[0.004, -0.100, -0.095],
        quat=[0.0, 1.0, 0.0, 0.0],
        rgba=list(_obs_rgba),
        mass=0.5,
        contype=1,
        conaffinity=1,
    )

    # 场景3 用：原粉墙位的小正方蓝障（场景1 会停到远处）
    blue = spec.worldbody.add_body(
        name="table_obs_blue",
        pos=[0.561, -0.416, 1.259],
        quat=[0.70710678, -0.70710678, 0.0, 0.0],
    )
    blue.add_freejoint(name="table_obs_blue_free")
    blue.add_geom(
        name="table_obs_blue_geom",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.06, 0.06, 0.06],
        rgba=[0.20, 0.45, 0.95, 1.0],
        mass=0.4,
        contype=1,
        conaffinity=1,
    )

    # 横放绕 X −90°，圆柱轴沿世界 +Y；位置不随桌子旋转
    s2 = math.sqrt(0.5)
    cup_z = top_z + hz + _CUP_RADIUS + 0.002
    cup = spec.worldbody.add_body(
        name="cup",
        pos=[cx, cy + cup_oy, cup_z],
        quat=[s2, -s2, 0.0, 0.0],
    )
    cup.add_freejoint(name="cup_free")
    cup.add_geom(
        name="cup_body",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[_CUP_RADIUS, _CUP_HALF_H],
        rgba=[0.72, 0.86, 0.95, 1.0],
        mass=0.12,
        contype=1,
        conaffinity=1,
        friction=[1.2, 0.005, 0.0001],
    )
    cup.add_geom(
        name="cup_bottom",
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        size=[_CUP_RADIUS * 0.92, 0.006],
        pos=[0.0, 0.0, -(_CUP_HALF_H - 0.006)],
        rgba=[0.55, 0.70, 0.82, 1.0],
        mass=0.03,
        contype=1,
        conaffinity=1,
    )
    # 手指是运动学钉扎，闭合会“瞬移”进杯子把杯子挤飞；关闭手-杯接触，靠闩锁抓取
    for bname in (
        "right_tcp",
        "right_hand_flange",
        "right_hand_hand_base",
        "right_hand_thumb_metacarpals_base1",
        "right_hand_thumb_metacarpals_base2",
        "right_hand_thumb_metacarpals",
        "right_hand_thumb_proximal",
        "right_hand_thumb_distal",
        "right_hand_index_proximal",
        "right_hand_index_middle",
        "right_hand_index_distal",
        "right_hand_middle_proximal",
        "right_hand_middle_middle",
        "right_hand_middle_distal",
        "right_hand_ring_proximal",
        "right_hand_ring_middle",
        "right_hand_ring_distal",
        "right_hand_pinky_proximal",
        "right_hand_pinky_middle",
        "right_hand_pinky_distal",
    ):
        spec.add_exclude(bodyname1="cup", bodyname2=bname)
    return table, cup


def _inject_obstacle_clusters(spec):
    _add_obstacle_cluster(
        spec,
        "tof_obstacles",
        _OBS_ROOT_POS,
        _OBS_ROOT_QUAT,
        _OBS_BOXES,
    )
    palettes = (
        (0.85, 0.40, 0.15, 1.0),
        (0.75, 0.25, 0.55, 1.0),
        (0.25, 0.55, 0.75, 1.0),
        (0.55, 0.65, 0.20, 1.0),
        (0.90, 0.55, 0.20, 1.0),
    )
    for i, (name, pos, quat, boxes) in enumerate(_OBS_EXTRA_CLUSTERS):
        _add_obstacle_cluster(
            spec, name, pos, quat, boxes, rgba=palettes[(i + 1) % len(palettes)]
        )


def resolve_scene_mode(scene=None, obstacles: bool = False) -> str:
    """归一化场景名：none | obstacles | table。"""
    if scene is None or scene == "":
        return "obstacles" if obstacles else "none"
    name = str(scene).strip().lower()
    aliases = {
        "none": "none",
        "empty": "none",
        "off": "none",
        "obstacles": "obstacles",
        "obstacle": "obstacles",
        "box": "obstacles",
        "tof": "obstacles",
        "table": "table",
        "cup": "table",
        "grasp": "table",
        "table_cup": "table",
    }
    if name not in aliases:
        raise ValueError(
            f"未知场景 {scene!r}；可选: none / obstacles / table"
        )
    return aliases[name]


def load_model(xml: Path, obstacles: bool = False, scene=None):
    """加载场景。

    scene: none | obstacles | table（优先于 obstacles 布尔开关）。
    obstacles=True 等价于 scene='obstacles'（兼容旧参数）。
    """
    import mujoco

    mode = resolve_scene_mode(scene=scene, obstacles=obstacles)
    if mode == "none":
        return mujoco.MjModel.from_xml_path(str(xml))

    spec = mujoco.MjSpec.from_file(str(xml))
    if mode == "obstacles":
        _inject_obstacle_clusters(spec)
    elif mode == "table":
        _add_table_cup_scene(spec)
    else:
        raise ValueError(f"未实现的场景: {mode}")
    return spec.compile()


def set_sensors_enabled(model, enabled: bool) -> None:
    """开关 MuJoCo sensor 阶段（含全部 rangefinder）。"""
    import mujoco

    bit = int(mujoco.mjtDisableBit.mjDSBL_SENSOR)
    if enabled:
        model.opt.disableflags &= ~bit
    else:
        model.opt.disableflags |= bit


def open_tof_pipeline(model, prefixes: list[str], seed: int = 0, frame_hz: float = 15.0):
    """为每只 ToF 配一个 8×8 读取器和同一套 VL53L5CX 后处理。"""
    from vl53l5cx_model import VL53L5CXConfig, VL53L5CXSimulator

    readers = [ToFReader(model, prefix=p) for p in prefixes]
    simulators = [
        VL53L5CXSimulator(VL53L5CXConfig(seed=int(seed) + i, frame_hz=frame_hz))
        for i in range(len(prefixes))
    ]
    return readers, simulators


def step_tof_frames(readers, simulators, data, dt: float):
    """用当前 sensordata 推进每只传感器的后处理，返回与前缀对齐的帧。

    每个控制周期都要调用，用来累计 dt。未到 1/frame_hz 时返回旧帧，
    frame_id 不变。
    """
    return [
        sim.update(reader.raw(data), dt)
        for reader, sim in zip(readers, simulators)
    ]


def tof_update_due(simulators, dt: float) -> bool:
    """本拍再推进 dt 后，是否会有 ToF 产出新帧。"""
    return any(sim.update_due(dt) for sim in simulators)


def tof_frames_updated(frames, last_ids) -> bool:
    """相对上一拍记录的 frame_id，是否出现了新帧。"""
    ids = [int(getattr(f, "frame_id", -1)) for f in frames]
    if last_ids is None:
        return any(i >= 0 for i in ids)
    return ids != list(last_ids)


def collect_processed_hits(model, data, prefixes, frames, cutoff: float = CUTOFF_M):
    """按后处理帧的有效距离生成世界系命中点。

    无效 zone（NaN）和超量程不进入后续点云 / 障碍。
    返回 (points[N,3], dists[N], sensor_ids[N])。
    """
    import mujoco

    pts: list[list[float]] = []
    dists: list[float] = []
    sids: list[int] = []
    for si, (prefix, frame) in enumerate(zip(prefixes, frames)):
        if frame is None or int(frame.frame_id) < 0:
            continue
        dist_m = frame.distance_m()
        for r in range(N):
            for c in range(N):
                dist = float(dist_m[r, c])
                if not np.isfinite(dist) or dist < 0.0 or dist >= cutoff:
                    continue
                name = f"{prefix}{r}{c}"
                site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
                if site_id < 0:
                    continue
                p = data.site_xpos[site_id]
                u = data.site_xmat[site_id].reshape(3, 3)[:, 2]
                hit = p + u * dist
                pts.append([float(hit[0]), float(hit[1]), float(hit[2])])
                dists.append(dist)
                sids.append(si)
    if not pts:
        return (
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0,), dtype=np.int32),
        )
    return (
        np.asarray(pts, dtype=np.float32),
        np.asarray(dists, dtype=np.float32),
        np.asarray(sids, dtype=np.int32),
    )


def sample_rangefinders(model, data) -> None:
    """临时打开 sensor，mj_forward 更新 sensordata，再关掉。"""
    import mujoco

    set_sensors_enabled(model, True)
    mujoco.mj_forward(model, data)
    set_sensors_enabled(model, False)


# ---- 命中点(点云)渲染 -------------------------------------------------
# 直接用 rangefinder 的 sensordata 距离画球，不再二次 mj_ray。
# 命中点 = site_xpos + site_z * distance

POINT_RADIUS = 0.008        # 小球半径 (m)
RAY_LEN = 4.0               # 与 XML cutoff 一致；超过不画


def _point_color(dist_m: float) -> tuple[float, float, float, float]:
    """按距离上色，与终端里 live_tof 的配色保持一致。"""
    if dist_m < 0.3:
        return (1.0, 0.2, 0.2, 0.9)      # 红
    if dist_m < 0.6:
        return (1.0, 0.6, 0.1, 0.9)      # 橙
    if dist_m < 1.0:
        return (1.0, 1.0, 0.2, 0.9)      # 黄
    if dist_m < 2.0:
        return (0.2, 0.9, 0.3, 0.9)      # 绿
    if dist_m < 3.0:
        return (0.2, 0.8, 1.0, 0.9)      # 青
    return (0.3, 0.4, 1.0, 0.9)          # 蓝


class HitPointCloud:
    """把一个或多个 ToF 的命中点画进 viewer.user_scn。

    用 data.sensordata 的距离（MuJoCo 已在 mj_step 里算过），
    沿 site +Z 方向摆小球。无命中 (-1) / 超过 cutoff 的 zone 不画。
    """

    def __init__(
        self,
        model,
        prefixes: list[str] | str | None = None,
        ray_len: float = RAY_LEN,
    ):
        import mujoco

        self.mujoco = mujoco
        self.model = model
        self.ray_len = ray_len

        if prefixes is None:
            prefixes = [PREFIX]
        elif isinstance(prefixes, str):
            prefixes = [prefixes]
        self.prefixes = list(prefixes)

        # 每个前缀：site id + sensordata 地址
        self.site_ids: list[np.ndarray] = []
        self.sensor_adr: list[np.ndarray] = []
        for prefix in self.prefixes:
            sids = np.full((N, N), -1, dtype=np.int32)
            adrs = np.full((N, N), -1, dtype=np.int32)
            missing = []
            for r in range(N):
                for c in range(N):
                    name = f"{prefix}{r}{c}"
                    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, name)
                    sens = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
                    if sid < 0 or sens < 0:
                        missing.append(name)
                    else:
                        sids[r, c] = sid
                        adrs[r, c] = int(model.sensor_adr[sens])
            if missing:
                raise RuntimeError(
                    f"前缀 {prefix!r} 缺少 {len(missing)} 个 site/sensor，"
                    f"例如 {missing[0]}"
                )
            self.site_ids.append(sids)
            self.sensor_adr.append(adrs)

    def update(self, data, scene, cutoff: float = RAY_LEN, distances=None) -> int:
        """清空上一帧的点并重画小球。返回画出的点数。

        distances 是后处理得到的 8×8 米制距离（无效为 NaN）。
        不传时退回原始 sensordata。
        """
        mujoco = self.mujoco
        scene.ngeom = 0

        drawn = 0
        sd = data.sensordata
        for sids, adrs in zip(self.site_ids, self.sensor_adr):
            for r in range(N):
                for c in range(N):
                    sid = int(sids[r, c])
                    adr = int(adrs[r, c])
                    if sid < 0 or adr < 0:
                        continue

                    if distances is not None:
                        dist = float(distances[r, c])
                        if not np.isfinite(dist) or dist < 0.0 or dist >= cutoff:
                            continue
                    else:
                        dist = float(sd[adr])
                        # -1 = 无命中；==cutoff 多为钳制超量程，这里也不画
                        if dist < 0.0 or dist >= cutoff:
                            continue

                    p = data.site_xpos[sid]
                    u = data.site_xmat[sid].reshape(3, 3)[:, 2]
                    hit = p + u * dist

                    if scene.ngeom >= scene.maxgeom:
                        return drawn
                    geom = scene.geoms[scene.ngeom]
                    mujoco.mjv_initGeom(
                        geom,
                        mujoco.mjtGeom.mjGEOM_SPHERE,
                        np.array([POINT_RADIUS, 0.0, 0.0]),
                        np.asarray(hit, dtype=np.float64),
                        np.eye(3).flatten(),
                        np.array(_point_color(dist), dtype=np.float32),
                    )
                    scene.ngeom += 1
                    drawn += 1

        return drawn


class FramePublisher:
    """把帧写进共享内存；并读取终端进程写回的 view/draw 选择。"""

    def __init__(self, path: Path, n_sensors: int = 1, view_idx: int = 0, draw_idx: int = 0):
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
        try:
            os.ftruncate(fd, BUF_SIZE)
            self.buf = mmap.mmap(fd, BUF_SIZE)
        finally:
            os.close(fd)
        self.mm = np.frombuffer(self.buf, dtype=np.int16, count=N * N, offset=OFF_MM)
        self.st = np.frombuffer(self.buf, dtype=np.uint8, count=N * N, offset=OFF_STATUS)
        self.seq = 0
        self._ctrl_seq = -1
        struct.pack_into("<i", self.buf, OFF_N_SENSORS, int(n_sensors))
        struct.pack_into("<i", self.buf, OFF_VIEW_IDX, int(view_idx))
        struct.pack_into("<i", self.buf, OFF_DRAW_IDX, int(draw_idx))
        struct.pack_into("<i", self.buf, OFF_CTRL_SEQ, 0)

    def publish(self, frame) -> None:
        # seqlock 写: 先置奇数表示"写入中"，写完再置偶数
        self.seq += 1
        struct.pack_into("<i", self.buf, OFF_SEQ, self.seq)  # 奇数: 写入中
        self.mm[:] = np.rint(frame.distance_mm).astype(np.int16).reshape(-1)
        self.st[:] = frame.target_status.reshape(-1)
        struct.pack_into("<i", self.buf, OFF_FID, int(frame.frame_id))
        struct.pack_into("<d", self.buf, OFF_TIME, float(frame.timestamp_s))
        self.seq += 1
        struct.pack_into("<i", self.buf, OFF_SEQ, self.seq)  # 偶数: 完成

    def read_selection(self) -> tuple[int, int, bool]:
        """返回 (view_idx, draw_idx, changed)。"""
        ctrl = struct.unpack_from("<i", self.buf, OFF_CTRL_SEQ)[0]
        view = struct.unpack_from("<i", self.buf, OFF_VIEW_IDX)[0]
        draw = struct.unpack_from("<i", self.buf, OFF_DRAW_IDX)[0]
        changed = ctrl != self._ctrl_seq
        if changed:
            self._ctrl_seq = ctrl
        return view, draw, changed

    def wait_ready(self, timeout: float = 10.0) -> bool:
        deadline = time.time() + timeout
        while time.time() < deadline:
            if struct.unpack_from("<i", self.buf, OFF_READY)[0] == 1:
                return True
            time.sleep(0.05)
        return False

    def close(self) -> None:
        # numpy 视图持有 mmap 的导出指针，必须先释放再关闭
        self.mm = None
        self.st = None
        try:
            self.buf.close()
        except BufferError:
            pass


def _terminal_cmd(
    shm_path: str,
    parent_pid: int,
    prefixes: list[str],
    view_idx: int,
    draw_idx: int,
) -> list[str] | None:
    """挑选一个可用的终端模拟器来运行显示进程。"""
    script = str(Path(__file__).resolve())
    inner = [
        sys.executable, script,
        "--display", shm_path,
        "--pid", str(parent_pid),
        "--prefixes", ",".join(prefixes),
        "--view-idx", str(view_idx),
        "--draw-idx", str(draw_idx),
    ]

    if shutil.which("gnome-terminal"):
        return ["gnome-terminal", "--title=VL53L5CX ToF", "--"] + inner
    if shutil.which("konsole"):
        return ["konsole", "-p", "tabtitle=VL53L5CX ToF", "-e"] + inner
    if shutil.which("xfce4-terminal"):
        return ["xfce4-terminal", "-T", "VL53L5CX ToF", "-x"] + inner
    if shutil.which("x-terminal-emulator"):
        return ["x-terminal-emulator", "-T", "VL53L5CX ToF", "-e"] + inner
    if shutil.which("xterm"):
        return ["xterm", "-T", "VL53L5CX ToF", "-e"] + inner
    return None


def run_viewer(args: argparse.Namespace) -> int:
    try:
        import mujoco
        from mujoco import viewer as mj_viewer
    except ImportError as exc:
        print(f"无法加载 mujoco.viewer: {exc}", file=sys.stderr)
        return 1

    from vl53l5cx_model import FRAME_HZ, VL53L5CXConfig, VL53L5CXSimulator

    model = load_model(args.xml, obstacles=args.obstacles, scene=args.scene)
    data = mujoco.MjData(model)
    try:
        prefix0, all_prefixes = resolve_prefix(model, args.sensor)
    except RuntimeError as exc:
        print(exc, file=sys.stderr)
        return 1
    view_idx = all_prefixes.index(prefix0)
    draw_idx = view_idx
    print(
        f"发现 {len(all_prefixes)} 个 ToF: "
        + ", ".join(f"{i}:{p}" for i, p in enumerate(all_prefixes))
    )
    print(
        "终端按键: 数字=查看+画球  v数字=只看  p数字=只画  p-=关画球  [/]=切换\n"
        f"初始: view={view_idx} ({all_prefixes[view_idx]})  "
        f"draw={draw_idx} ({all_prefixes[draw_idx]})"
    )

    readers = [ToFReader(model, prefix=p) for p in all_prefixes]
    # 预建每个传感器的点云映射；运行时按 draw_idx 选用
    clouds = {
        i: HitPointCloud(model, prefixes=[p])
        for i, p in enumerate(all_prefixes)
    }
    sensor_hz = float(args.sensor_hz)
    if sensor_hz <= 0:
        print("--sensor-hz 必须 > 0", file=sys.stderr)
        return 1
    sensor_period = 1.0 / sensor_hz
    tofs = [
        VL53L5CXSimulator(VL53L5CXConfig(seed=args.seed + i, frame_hz=sensor_hz))
        for i in range(len(all_prefixes))
    ]
    dt = float(model.opt.timestep)

    # 首帧：算一次 rangefinder，之后默认关掉，按 sensor_hz 再开
    sample_rangefinders(model, data)
    for reader, tof in zip(readers, tofs):
        tof.update(reader.raw(data), sensor_period)
    print(f"rangefinder 更新: {sensor_hz:g} Hz（真实 VL53L5CX 约 {FRAME_HZ:g} Hz）")

    shm_path = Path(tempfile.gettempdir()) / f"live_tof_{os.getpid()}.bin"
    pub = FramePublisher(
        shm_path,
        n_sensors=len(all_prefixes),
        view_idx=view_idx,
        draw_idx=draw_idx,
    )

    cmd = _terminal_cmd(
        str(shm_path), os.getpid(), all_prefixes, view_idx, draw_idx
    )
    child = None
    if cmd is None:
        print(
            "未找到可用的终端模拟器（gnome-terminal / konsole / xfce4-terminal / xterm）。\n"
            f"请手动在另一个终端运行:\n  {sys.executable} {Path(__file__).resolve()} "
            f"--display {shm_path} --pid {os.getpid()} "
            f"--prefixes {','.join(all_prefixes)} "
            f"--view-idx {view_idx} --draw-idx {draw_idx}",
            file=sys.stderr,
        )
    else:
        child = subprocess.Popen(cmd, cwd=str(ROOT))
        if not pub.wait_ready():
            print("警告: 显示终端未就绪，数据仍会持续发布。", file=sys.stderr)

    # 以 ~60Hz 同步查看器，仿真时间跟随墙钟
    sync_period = 1.0 / 60.0
    t0 = time.time()
    next_sync = 0.0
    last_fid = -1
    last_view = view_idx
    sensor_acc = 0.0

    try:
        with mj_viewer.launch_passive(model, data) as v:
            # 黄线的真正来源是 MuJoCo 内置的 rangefinder 可视化
            # (mjVIS_RANGEFINDER)，与 XML 里的 capsule geom 无关。
            # 这里关掉它，改用命中点小球（见 HitPointCloud）。
            v.opt.flags[mujoco.mjtVisFlag.mjVIS_RANGEFINDER] = 0

            # XML 里射线 geom 和 sensor site 都在 group 4，一并隐藏。
            # --show-rays 时把它们打开，方便对照调试。
            show = 1 if args.show_rays else 0
            v.opt.geomgroup[4] = show
            v.opt.sitegroup[4] = show

            while v.is_running():
                if args.duration > 0 and time.time() - t0 >= args.duration:
                    break

                # 读终端交互选择
                view_idx, draw_idx, changed = pub.read_selection()
                view_idx = int(np.clip(view_idx, 0, len(all_prefixes) - 1))
                if draw_idx >= len(all_prefixes):
                    draw_idx = len(all_prefixes) - 1
                if changed and view_idx != last_view:
                    # 切换查看对象时立刻发一帧，避免等下一个 15Hz
                    pub.publish(tofs[view_idx].last_frame)
                    last_fid = tofs[view_idx].last_frame.frame_id
                    last_view = view_idx
                    print(
                        f"\n切换 view -> [{view_idx}] {all_prefixes[view_idx]}  "
                        f"draw -> {draw_idx if draw_idx >= 0 else 'off'}"
                    )

                target = time.time() - t0
                # 每帧最多追 16 个物理步再 sync。18 只 ToF 的射线较重，
                # 如果一直补步，被动查看器的 Control 滑条写不进模型。
                for _ in range(16):
                    if data.time >= target:
                        break
                    # 物理步进：sensor 已关掉，不含 18×64 条射线
                    mujoco.mj_step(model, data)
                    sensor_acc += dt
                    if sensor_acc >= sensor_period:
                        sensor_acc -= sensor_period
                        sample_rangefinders(model, data)
                        for reader, tof in zip(readers, tofs):
                            tof.update(reader.raw(data), sensor_period)

                frame = tofs[view_idx].last_frame
                if frame.frame_id >= 0 and (
                    frame.frame_id != last_fid or view_idx != last_view
                ):
                    last_fid = frame.frame_id
                    last_view = view_idx
                    pub.publish(frame)

                # 只画选中的传感器；draw_idx < 0 关闭
                if args.points and draw_idx >= 0:
                    # 球用原始射线距离，不加后处理噪声；噪声只进终端数字。
                    clouds[draw_idx].update(data, v.user_scn, cutoff=args.cutoff)
                else:
                    v.user_scn.ngeom = 0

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
            time.sleep(0.2)  # 给显示进程一点时间检测父进程退出

    return 0


# =====================================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="打开 MuJoCo 查看器，并另开终端显示 VL53L5CX 8x8 ToF 数据",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--xml", type=Path, default=DEFAULT_XML, help="MuJoCo 场景文件")
    p.add_argument("--duration", type=float, default=0.0, help="运行秒数，0=一直运行")
    p.add_argument("--seed", type=int, default=0, help="噪声随机种子")
    p.add_argument("--points", action="store_true", default=True,
                   help="在命中处画点云小球（默认开启）")
    p.add_argument("--no-points", dest="points", action="store_false",
                   help="关闭点云小球（不显示小球）")
    p.add_argument("--show-rays", action="store_true",
                   help="同时显示原始射线 capsule（默认隐藏）")
    p.add_argument("--cutoff", type=float, default=RAY_LEN,
                   help="超过该距离(米)不画点，与 XML cutoff 一致")
    p.add_argument(
        "--scene",
        choices=("none", "obstacles", "table"),
        default=None,
        help="附加场景：none / obstacles / table（右手前桌子+水杯）",
    )
    p.add_argument("--obstacles", "--box", dest="obstacles",
                   action="store_true",
                   help="等价于 --scene obstacles（兼容旧参数）")
    p.add_argument(
        "--sensor",
        default=None,
        help="初始传感器：下标 0..N-1 或前缀（默认 right_vl53_1_z）；运行中可在终端切换",
    )
    p.add_argument(
        "--sensor-hz",
        type=float,
        default=15.0,
        help="rangefinder 采样频率 (Hz)，对齐真实 VL53L5CX；物理步仍按 XML timestep",
    )
    p.add_argument("--display", default=None, help=argparse.SUPPRESS)
    p.add_argument("--pid", type=int, default=None, help=argparse.SUPPRESS)
    p.add_argument("--hz", type=float, default=15.0, help=argparse.SUPPRESS)
    p.add_argument("--no-color", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--prefixes", default="", help=argparse.SUPPRESS)
    p.add_argument("--view-idx", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--draw-idx", type=int, default=0, help=argparse.SUPPRESS)
    return p.parse_args()


def main() -> int:
    args = parse_args()
    if args.display is not None:
        if args.pid is None:
            print("--display 需要配合 --pid 使用", file=sys.stderr)
            return 1
        return run_display(args)

    if not args.xml.is_file():
        print(f"XML not found: {args.xml}", file=sys.stderr)
        return 1
    return run_viewer(args)


if __name__ == "__main__":
    raise SystemExit(main())
