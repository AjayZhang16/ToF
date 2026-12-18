#!/usr/bin/env python3
"""兼容入口：转到 live_shell 并初始选中 nullspace_custom。"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CUROBO = HERE.parents[1]
APPS = CUROBO / "apps"
sys.path[:0] = [str(APPS / "live_shell"), str(APPS), str(CUROBO), str(CUROBO / "lib")]


def main() -> int:
    from live_shell.main import main as shell_main

    argv = list(sys.argv[1:])
    if not any(a == "--demo" or a.startswith("--demo=") for a in argv):
        argv = ["--demo", "nullspace_custom", *argv]
    return shell_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
