# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""CPython's full (generation 2) collection, run once the server is idle after a load or a compile.

A diffusion load, and a render that compiled, leave millions of new long-lived objects. Left to its thresholds,
CPython runs a full collection once they pass 25% of the heap, on whichever later render that lands: about 0.45 s on
the render thread for Qwen-Image-2.1, one steady render 8 to 12 images after the load. Here the load and the compiled
render only arm a collection; ``HeapSettleMiddleware`` runs it shortly after a response has been delivered, when no
generation is running or queued, so no render and no response waits on it. A steady back-to-back stream never goes
idle: the collection stays owed and CPython runs its own one as before. No torch import here."""

from __future__ import annotations

import os
import sys
import threading
import weakref
from typing import Any, Callable, Optional

# "=0" leaves CPython's full collections where its own thresholds put them.
SETTLE_GC_ENV = "UNSLOTH_DIFFUSION_SETTLE_GC"

_LOCK = threading.Lock()
# [armed, running]: a collection is owed / a settle thread is live.
_STATE: list = [False, False]
# torch._dynamo's unique graph count at the last collection; None until the first one.
_SETTLED_GRAPHS: list = [None]
# Weak references to predicates that report a generation (or load) running or queued.
_BUSY: list = []
_logger: list = [None]
# Seconds between a delivered response and the idle check: the event loop writes the response's last buffered bytes
# first (a collection holds the GIL), and a client's immediate follow-up request reaches the queue, deferring it.
FLUSH_DELAY_S = 0.25


def _off() -> bool:
    import gc
    value = (os.environ.get(SETTLE_GC_ENV) or "").strip().lower()
    return value in ("0", "off", "false", "no") or not gc.isenabled()


def _dynamo_graph_count() -> int:
    utils = sys.modules.get("torch._dynamo.utils")  # never imports torch
    try:
        return int(utils.counters["stats"]["unique_graphs"]) if utils is not None else 0
    except Exception:  # noqa: BLE001
        return 0


def register_busy(check: Callable[[], bool]) -> None:
    """A bound method (held weakly) or function returning True while a generation or load runs or waits."""
    ref = weakref.WeakMethod(check) if hasattr(check, "__self__") else (lambda: check)
    with _LOCK:
        _BUSY.append(ref)


def _busy() -> bool:
    for ref in list(_BUSY):
        check = ref()
        if check is None:
            continue
        try:
            if check():
                return True
        except Exception:  # noqa: BLE001 - unknown state: do not collect now
            return True
    return False


def arm_after_load(logger: Any = None) -> bool:
    """The load built a heap's worth of objects: owe one collection, run once idle."""
    if _off():
        return False
    with _LOCK:
        _STATE[0] = True
        _logger[0] = logger
    return True


def arm_if_compiled(logger: Any = None) -> bool:
    """After a render: owe one collection when torch.compile built a graph since the last one (the first compiled
    render, a background compile, a new shape). A no-op for every other render and before any load armed."""
    if _SETTLED_GRAPHS[0] is None or _dynamo_graph_count() == _SETTLED_GRAPHS[0] or _off():
        return False
    with _LOCK:
        _STATE[0] = True
        _logger[0] = logger
    return True


def armed() -> bool:
    return bool(_STATE[0])


def settle_if_idle() -> bool:
    """Run the owed collection unless a generation or load is running or queued; then it stays owed and the next
    delivered response retries."""
    import gc
    import time

    if not _STATE[0]:
        return False
    if _off():
        with _LOCK:
            _STATE[0] = False
        return False
    if _busy():
        return False
    with _LOCK:
        if not _STATE[0]:
            return False
        _STATE[0] = False
        logger = _logger[0]
    began = time.perf_counter()
    freed = gc.collect()
    _SETTLED_GRAPHS[0] = _dynamo_graph_count()
    if logger is not None:
        try:
            logger.info(
                "diffusion.memory: full Python GC while idle (%d unreachable, %.0f ms)",
                freed,
                (time.perf_counter() - began) * 1000,
            )
        except Exception:  # noqa: BLE001
            pass
    return True


def _run() -> None:
    import time
    try:
        if FLUSH_DELAY_S > 0:
            time.sleep(FLUSH_DELAY_S)
        settle_if_idle()
    except Exception:  # noqa: BLE001 - a collection never breaks the server
        pass
    finally:
        with _LOCK:
            _STATE[1] = False


def schedule_settle() -> Optional[threading.Thread]:
    """Start one settle thread when a collection is owed and none is running."""
    with _LOCK:
        if not _STATE[0] or _STATE[1]:
            return None
        _STATE[1] = True
    thread = threading.Thread(target = _run, name = "unsloth-gc-settle", daemon = True)
    try:
        thread.start()
    except Exception:  # noqa: BLE001
        with _LOCK:
            _STATE[1] = False
        return None
    return thread


class HeapSettleMiddleware:
    """After an HTTP response has been delivered, run an owed collection off the request path."""

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        try:
            await self.app(scope, receive, send)
        finally:
            if _STATE[0]:
                schedule_settle()
