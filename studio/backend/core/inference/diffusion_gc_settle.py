# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Full (gen 2) GC once the server is idle after a diffusion load or compile, not on a later render (~0.45 s)."""

from __future__ import annotations

import functools
import os
import sys
import threading
import weakref
from contextlib import contextmanager
from typing import Any, Callable, Iterator, Optional

SETTLE_GC_ENV = "UNSLOTH_DIFFUSION_SETTLE_GC"

_LOCK = threading.Lock()
_STATE: list = [False, False]
_SETTLED_GRAPHS: list = [None]
_BUSY: list = []
_logger: list = [None]
# A GC holds the GIL: quiet time lets the response flush and a follow-up request arrive first.
FLUSH_DELAY_S = 0.25
_WORK: list = [0, 0.0]
_LIGHT_METHODS = frozenset({"GET", "HEAD", "OPTIONS"})
# Paths whose requests are subscriptions rather than foreground work: a stream that
# stays open for a client's lifetime must not hold the work count (and with it the
# settle and every idle check) hostage. Registered by the app, not hardcoded here.
_WORK_EXEMPT_PATHS: list = []
# Called with True when a non-GET request starts, False when one ends (diffusion_batch_idle_race preempts on it).
_WORK_LISTENERS: list = []


def _off() -> bool:
    import gc
    value = (os.environ.get(SETTLE_GC_ENV) or "").strip().lower()
    return value in ("0", "off", "false", "no") or not gc.isenabled()


HOLD_GC_ENV = "UNSLOTH_DIFFUSION_HOLD_GC"
# A load and its first picture build about a million long-lived objects, so Python runs several full collections there.
# Each stops every thread for 0.1 to 0.3 s and frees next to nothing. The idle collection above does it once instead.
# Generations 0 and 1 keep running: only the third threshold moves (CPython 3.11 to 3.13; 3.14.0 to 3.14.4 ignore it).
# No gc.freeze(): it also pins live models in a cycle, and load_pipeline's own closure cells, so they never free.
HOLD_THRESHOLD = 1_000_000
HOLD_LIMIT_S = 300.0
_HOLD: list = [0, None, None]  # holders, the threshold to give back, the time limit's timer
_FIRST_RENDER: list = [False]


def _hold_off() -> bool:
    import gc
    value = (os.environ.get(HOLD_GC_ENV) or "").strip().lower()
    return value in ("0", "off", "false", "no") or not gc.isenabled()


def _give_threshold_back_locked() -> None:
    import gc

    saved, timer = _HOLD[1:]
    _HOLD[1:] = None, None
    if timer is not None:
        timer.cancel()
    current = gc.get_threshold()
    if saved is not None and current[2] == HOLD_THRESHOLD:  # else something changed it meanwhile
        gc.set_threshold(*current[:2], saved)


def _hold_limit(box: list) -> None:
    with _LOCK:
        if _HOLD[2] is box[0]:  # a later hold has its own timer
            _give_threshold_back_locked()


def _start_limit_locked() -> bool:
    box: list = []
    try:
        timer = threading.Timer(HOLD_LIMIT_S, _hold_limit, (box,))
        timer.daemon = True
        box.append(timer)
        timer.start()
    except Exception:  # noqa: BLE001 - no thread to end it: do not begin
        return False
    if _HOLD[2] is not None:
        _HOLD[2].cancel()
    _HOLD[2] = timer
    return True


@contextmanager
def hold_full_gc() -> Iterator[None]:
    """No automatic full collection while the block runs, nor after it until the idle collection has run: the one owed
    by then would stop the next picture instead. HOLD_LIMIT_S at most (a slow download, a hung load, no idle moment).
    Process-wide, so holders are counted; an explicit gc.collect() works as always."""
    import gc

    with _LOCK:
        _HOLD[0] += 1
        current = gc.get_threshold()
        if _HOLD[0] == 1 and not _hold_off() and current[0]:
            if (
                _HOLD[1] is not None and current[2] == HOLD_THRESHOLD
            ):  # held for the idle collection
                _start_limit_locked()
            elif 0 < current[2] < HOLD_THRESHOLD and _start_limit_locked():
                _HOLD[1] = current[2]
                gc.set_threshold(*current[:2], HOLD_THRESHOLD)
    try:
        yield
    finally:
        with _LOCK:
            _HOLD[0] -= 1
            if _HOLD[0] == 0 and _HOLD[1] is not None:
                if _off():
                    _give_threshold_back_locked()
                else:
                    _STATE[0] = True
        schedule_settle()  # a client that polls nothing sends no request that would


def quiet_load_request(begin: Callable) -> Callable:
    """The request that starts a load: a video's checks already import most of the stack there."""

    @functools.wraps(begin)
    def beginning(*args: Any, **kwargs: Any) -> Any:
        with hold_full_gc():
            return begin(*args, **kwargs)

    return beginning


def quiet_load(load: Callable) -> Callable:
    """A backend's load worker without automatic full collections; the next render is the model's first."""

    @functools.wraps(load)
    def loading(*args: Any, **kwargs: Any) -> Any:
        with hold_full_gc():
            try:
                return load(*args, **kwargs)
            finally:
                _FIRST_RENDER[0] = True

    return loading


def quiet_first_render(generate: Callable) -> Callable:
    """The first render after a load (it traces and compiles) without automatic full collections."""

    @functools.wraps(generate)
    def rendering(*args: Any, **kwargs: Any) -> Any:
        if not _FIRST_RENDER[0]:
            return generate(*args, **kwargs)
        _FIRST_RENDER[0] = False
        with hold_full_gc():
            return generate(*args, **kwargs)

    return rendering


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
    if _off():
        return False
    with _LOCK:
        _STATE[0] = True
        _logger[0] = logger
    return True


def arm_if_compiled(logger: Any = None) -> bool:
    """Owe a collection if torch.compile built a graph since the last collection; a no-op until one has run."""
    if _SETTLED_GRAPHS[0] is None or _dynamo_graph_count() == _SETTLED_GRAPHS[0] or _off():
        return False
    with _LOCK:
        _STATE[0] = True
        _logger[0] = logger
    return True


def armed() -> bool:
    return bool(_STATE[0])


def settle_if_idle() -> bool:
    import gc
    import time

    if not _STATE[0]:
        return False
    if _off():
        with _LOCK:
            _STATE[0] = False
            if _HOLD[0] == 0:
                _give_threshold_back_locked()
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
    with _LOCK:
        if _HOLD[0] == 0:
            _give_threshold_back_locked()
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


def add_work_listener(listener: Callable[[bool], None]) -> None:
    with _LOCK:
        if listener not in _WORK_LISTENERS:
            _WORK_LISTENERS.append(listener)


def register_work_exempt_path(path: str) -> None:
    """Exempt one exact request path from foreground-work accounting (see _WORK_EXEMPT_PATHS)."""
    with _LOCK:
        if path not in _WORK_EXEMPT_PATHS:
            _WORK_EXEMPT_PATHS.append(path)


def work_in_flight() -> int:
    """Non-GET requests in flight now."""
    with _LOCK:
        return int(_WORK[0])


def _notify_work(begin: bool) -> None:
    for listener in list(_WORK_LISTENERS):
        try:
            listener(begin)
        except Exception:  # noqa: BLE001 - a listener never fails a request
            pass


def _work_begin() -> None:
    import time
    with _LOCK:
        _WORK[0] += 1
        _WORK[1] = time.monotonic()
    _notify_work(True)


def _work_end() -> None:
    import time
    with _LOCK:
        _WORK[0] = max(0, _WORK[0] - 1)
        _WORK[1] = time.monotonic()
    _notify_work(False)


def _wait_for_quiet() -> None:
    """A delay timed from the scheduling request (often a poll) is not enough: wait for the last non-GET request."""
    import time

    if FLUSH_DELAY_S > 0:
        time.sleep(FLUSH_DELAY_S)
    while _STATE[0]:
        with _LOCK:
            in_flight, last = _WORK[0], _WORK[1]
        wait = FLUSH_DELAY_S if in_flight else FLUSH_DELAY_S - (time.monotonic() - last)
        if wait <= 0:
            return
        time.sleep(wait)


def _run() -> None:
    try:
        _wait_for_quiet()
        settle_if_idle()
    except Exception:  # noqa: BLE001
        pass
    finally:
        with _LOCK:
            _STATE[1] = False


def schedule_settle() -> Optional[threading.Thread]:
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
    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        # Under `--root-path /x`, uvicorn keeps the prefix in `path` (the same quirk
        # main.py's body-limit middleware strips for); match exemptions on the route
        # path the router sees, or a prefixed watch stream silently counts as work.
        path = str(scope.get("path") or "")
        root_path = str(scope.get("root_path") or "")
        if root_path and path.startswith(root_path):
            path = path[len(root_path) :] or "/"
        work = (
            str(scope.get("method") or "GET").upper() not in _LIGHT_METHODS
            and path not in _WORK_EXEMPT_PATHS
        )
        if work:
            _work_begin()
        try:
            await self.app(scope, receive, send)
        finally:
            if work:
                _work_end()
            if _STATE[0]:
                schedule_settle()
