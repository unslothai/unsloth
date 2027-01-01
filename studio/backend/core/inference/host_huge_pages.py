# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import sys
import threading
import time
from typing import Callable, Optional

from loggers import get_logger

logger = get_logger(__name__)

_LOOK_EVERY_S = 0.25
_OFF_FOR_S = 60.0
# Failures count against the pages found, not the clock: the counter can stand still for 16 s while the kernel searches.
_FAILED_AT_LEAST = 16
_PAGES_PER_FAILURE = 4

_lock = threading.Lock()
_looked = 0.0
_since: Optional[tuple[float, int, int]] = None
_off_until = 0.0


def _counters() -> Optional[tuple[int, int]]:
    try:
        with open("/proc/vmstat", encoding = "ascii") as f:
            seen = dict(line.split()[:2] for line in f)
        return int(seen["compact_fail"]), int(seen["thp_fault_alloc"])
    except (OSError, ValueError, KeyError):
        return None


def wanted(clock: Callable[[], float] = time.monotonic) -> bool:
    global _looked, _since, _off_until
    if not sys.platform.startswith("linux"):
        return True
    with _lock:
        now = clock()
        if now < _off_until:
            return False
        if _since is not None and now - _looked < _LOOK_EVERY_S:
            return True
        _looked, counters = now, _counters()
        if counters is None:
            return True
        if _since is None or now - _since[0] > _OFF_FOR_S:
            _since = (now, *counters)
            return True
        failed, given = counters[0] - _since[1], counters[1] - _since[2]
        if failed < _FAILED_AT_LEAST:
            return True
        if given >= failed * _PAGES_PER_FAILURE:
            _since = (now, *counters)
            return True
        _since, _off_until = None, now + _OFF_FOR_S
    logger.info(
        "host memory: RAM is fragmented (%d searches for large pages failed, %d pages found), weights use normal pages",
        failed,
        given,
    )
    return False
