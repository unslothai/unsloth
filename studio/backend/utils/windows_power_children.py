# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Full speed for what a Popen child starts, one level down behind a shell or venv launcher, found by polling."""

import os
import threading
import time
from typing import Callable

from utils.windows_power import SWITCH, full_speed_without_window

_FIRST_LOOK_S = 0.2
_LOOK_EVERY_S = 1.0


def _follow(pid: int, alive: Callable[[], bool]) -> None:
    from utils.process_lifetime import collect_descendants

    seen = set()
    pause = _FIRST_LOOK_S
    while True:
        time.sleep(pause)
        if not alive():
            return
        pause = _LOOK_EVERY_S
        try:
            for child in collect_descendants(pid):
                if child not in seen:
                    seen.add(child)
                    full_speed_without_window(child[0])
        except Exception:  # noqa: BLE001 -- a slower child is better than a failed tool
            return


def follow_children(process) -> None:
    if os.name != "nt" or os.environ.get(SWITCH, "").strip().lower() in ("0", "off", "false", "no"):
        return
    threading.Thread(
        target = _follow,
        args = (process.pid, lambda: process.poll() is None),
        daemon = True,
        name = "windows-full-speed",
    ).start()
