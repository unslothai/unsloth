# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Linux: stops asking for 2 MiB pages while the kernel cannot make them. In fragmented RAM each one costs a failed search,
which slowed page-locking from 1341 to 193 MiB/s and to 4 MiB/s in the worst case."""

from __future__ import annotations

import sys
import threading
import time
from typing import Callable, Optional

from loggers import get_logger

logger = get_logger(__name__)

_LOOK_EVERY_S = 0.25
_OFF_FOR_S = 60.0
# Failed searches per second in the whole PC: 50 to 960 where page-locking crawled, none in RAM with room.
_FAILED_PER_S = 20.0

_lock = threading.Lock()
_seen: Optional[tuple[float, int]] = None
_off_until = 0.0


def _failed_searches() -> Optional[int]:
    try:
        with open("/proc/vmstat", encoding = "ascii") as f:
            return next(
                (int(line.split()[1]) for line in f if line.startswith("compact_fail ")), None
            )
    except (OSError, ValueError, IndexError):
        return None


def wanted(clock: Callable[[], float] = time.monotonic) -> bool:
    """Asked before each buffer: what the buffers before it cost shows here."""
    global _seen, _off_until
    if not sys.platform.startswith("linux"):
        return True
    with _lock:
        now = clock()
        if now < _off_until:
            return False
        if _seen is not None and now - _seen[0] < _LOOK_EVERY_S:
            return True
        failed = _failed_searches()
        before, _seen = _seen, None if failed is None else (now, failed)
        if failed is None or before is None:
            return True
        rate = (failed - before[1]) / (now - before[0])
        if rate < _FAILED_PER_S:
            return True
        _seen, _off_until = None, now + _OFF_FOR_S
    logger.info(
        "host memory: RAM is fragmented (%.0f failed searches for large pages per second), weights use normal pages",
        rate,
    )
    return False
