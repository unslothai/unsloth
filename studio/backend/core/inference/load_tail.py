# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A load still works after it published its model and holds that model in its local variables.

An unload in that time empties the device cache in vain: the memory comes back to the cache only when the load returns.
"""

from __future__ import annotations

import functools
import threading
from typing import Any, Callable

WAIT_S = 30.0
_THREAD = threading.local()


def ends_with_the_load(load: Callable[..., Any]) -> Callable[..., Any]:
    """Innermost decorator of a load: here its local variables are gone."""

    @functools.wraps(load)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        outer = getattr(_THREAD, "tail", None)
        tail = _THREAD.tail = threading.Event()
        try:
            return load(*args, **kwargs)
        finally:
            _THREAD.tail = outer
            tail.set()

    return wrapped


def published(backend: Any) -> None:
    backend._load_tail = getattr(_THREAD, "tail", None)


def wait_until_over(backend: Any, logger: Any = None) -> None:
    """Call it before the device cache is emptied, and before dropping anything the tail may still start."""
    tail = getattr(backend, "_load_tail", None)
    if tail is None or tail is getattr(_THREAD, "tail", None):
        return
    backend._load_tail = None
    if not tail.wait(WAIT_S) and logger is not None:
        logger.warning(
            "diffusion.unload: the finished load still holds the model after %.0f s; its memory may stay reserved",
            WAIT_S,
        )
