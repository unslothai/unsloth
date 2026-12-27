# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Linux: stops numpy requesting huge pages while GPU-locked weights fill RAM, as page faults then stall."""

from __future__ import annotations

import logging
import os
import sys
import threading
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

NUMPY_HUGE_PAGES_ENV = "UNSLOTH_DIFFUSION_NUMPY_HUGE_PAGES_AUTO"
_NUMPY_ENV = "NUMPY_MADVISE_HUGEPAGE"
# Shares of available RAM.
_OFF_BELOW = 0.35
_ON_ABOVE = 0.45

_LOCK = threading.Lock()
_previous: Optional[bool] = None


def _setter() -> Optional[Callable[[bool], Any]]:
    try:
        from numpy._core import multiarray
    except ImportError:
        from numpy.core import multiarray
    return getattr(multiarray, "_set_madvise_hugepage", None)


def _available_share() -> Optional[float]:
    from utils.host_memory import system_available_mib, system_total_mib
    available, total = system_available_mib(), system_total_mib()
    return available / total if available is not None and total else None


def enough_free_ram() -> bool:
    """Below this share the kernel has to move other pages before it finds a large one."""
    share = _available_share()
    return share is not None and share >= _OFF_BELOW


def refresh() -> bool:
    global _previous
    if not sys.platform.startswith("linux") or os.environ.get(_NUMPY_ENV, "").strip():
        return False
    try:
        with _LOCK:
            auto = os.environ.get(NUMPY_HUGE_PAGES_ENV, "").strip().lower()
            share = 1.0 if auto in ("0", "off", "false", "no") else _available_share()
            if share is None:
                return _previous is not None
            if _previous is None and share < _OFF_BELOW:
                setter = _setter()
                if setter is None:
                    return False
                _previous = bool(setter(False))
                logger.info(
                    "host memory: %.0f%% of the RAM is available, numpy arrays use normal pages",
                    share * 100,
                )
            elif _previous is not None and share > _ON_ABOVE:
                _setter()(_previous)
                _previous = None
            return _previous is not None
    except Exception:  # noqa: BLE001 - only a speed setting
        return False
