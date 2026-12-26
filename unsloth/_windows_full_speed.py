# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Windows gives a process without a visible window the slow cores: ask for the fast ones, here and in data workers.

UNSLOTH_WIN_NO_POWER_THROTTLE=0 opts out."""

import importlib
import importlib.util
import sys
from pathlib import Path

_MARK = "_unsloth_full_speed"


def _cover_workers(package, ask):
    """A worker never inherits it. `multiprocess` is the copy of multiprocessing that datasets' map() uses."""
    try:
        popen = importlib.import_module(package + ".popen_spawn_win32").Popen
    except ImportError:
        return
    start = popen.__init__
    if getattr(start, _MARK, False):
        return

    def start_at_full_speed(self, process_obj):
        start(self, process_obj)
        ask(self)

    setattr(start_at_full_speed, _MARK, True)
    popen.__init__ = start_at_full_speed


def _load_helper():
    """By its path: `import studio` would run a user's own studio.py."""
    path = Path(__file__).resolve().parents[1] / "studio" / "backend" / "utils" / "windows_power.py"
    spec = importlib.util.spec_from_file_location("_unsloth_windows_power", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.full_speed_without_window


def install():
    if sys.platform != "win32":
        return
    try:
        ask = _load_helper()
    except Exception:  # an install without Studio's files
        return
    ask()
    for package in ("multiprocessing", "multiprocess"):
        _cover_workers(package, ask)
