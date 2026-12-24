# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""No huge page requests from numpy while page-locked weights hold most of the RAM (Linux).

numpy asks for huge pages (``MADV_HUGEPAGE``) for every array of 4 MiB or more. With no free 2 MiB block left, the
kernel compacts memory inside each page fault, and pages a GPU driver locked cannot be moved: it scans them all and
fails, once per 2 MiB. Arrays then use normal pages, so nothing waits; the bytes in them are the same."""

from __future__ import annotations

import logging
import os
import sys
import threading
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

# "0" leaves numpy's setting alone. A NUMPY_MADVISE_HUGEPAGE set by the user is always kept.
NUMPY_HUGE_PAGES_ENV = "UNSLOTH_DIFFUSION_NUMPY_HUGE_PAGES_AUTO"
_NUMPY_ENV = "NUMPY_MADVISE_HUGEPAGE"
# Share of the RAM still available. Measured with 51 GB: huge pages halve a 50 MB array's time from 59% up, break even
# at 39%, cost 2-3x at 20% and 8-14x at 2-10%.
_OFF_BELOW = 0.35
_ON_ABOVE = 0.45

_LOCK = threading.Lock()
# What numpy had before this module turned it off; None while numpy's own setting is in place.
_previous: Optional[bool] = None


def _setter() -> Optional[Callable[[bool], Any]]:
    try:
        from numpy._core import multiarray
    except ImportError:  # numpy 1.x
        from numpy.core import multiarray
    return getattr(multiarray, "_set_madvise_hugepage", None)


def _available_share() -> Optional[float]:
    from utils.host_memory import system_available_mib, system_total_mib
    available, total = system_available_mib(), system_total_mib()
    return available / total if available is not None and total else None


def refresh() -> bool:
    """Match numpy's huge page requests to the RAM left now; whether they are held off. Never raises."""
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
