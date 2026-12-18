#!/usr/bin/env python3
"""兼容入口：启动统一 Live Shell（默认选中场景1）。

推荐::

    python cuRobo/apps/live_shell/main.py --scene table --obs-repr cluster
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
APPS_DIR = HERE.parent
CUROBO_DIR = APPS_DIR.parent
SHELL_DIR = APPS_DIR / "live_shell"
for _p in (SHELL_DIR, APPS_DIR, CUROBO_DIR):
    sys.path.insert(0, str(_p))


def main() -> int:
    from live_shell.main import main as shell_main

    # 若用户未指定 --demo，默认 grasp；其余参数原样传入
    argv = list(sys.argv[1:])
    if not any(a == "--demo" or a.startswith("--demo=") for a in argv):
        argv = ["--demo", "grasp", *argv]
    return shell_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
