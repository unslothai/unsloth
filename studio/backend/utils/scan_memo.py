# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import functools
import inspect
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Hashable, Iterator, Optional, TypeVar

_T = TypeVar("_T")

# to_thread copies the context, so scan threads share the dict.
_scope: ContextVar[Optional[dict]] = ContextVar("studio_scan_memo", default = None)
# Marks an ended scope so outliving tasks or threads stop using it.
_CLOSED = object()
_STARTED = object()
_ASKED = object()
# Stops a same-scope retry reusing old roots.
_generation = 0
# What scans that overlap have read from disk, with the time it was read at: {key: (time, value)}.
_shared: dict = {}
_open_scopes = 0
_shared_lock = threading.Lock()


def invalidate_scan_memos() -> None:
    global _generation
    _generation += 1
    _shared.clear()


def scan_asked() -> tuple[int, int]:
    return time.time_ns(), time.perf_counter_ns()


@contextmanager
def scan_memo(*, fresh: bool = False, asked: Optional[tuple[int, int]] = None) -> Iterator[None]:
    """fresh: for a task that outlives its caller, whose inherited scope would close mid-scan."""
    current = _scope.get()
    if not fresh and current is not None and _CLOSED not in current:
        yield
        return
    global _open_scopes
    memo: dict = dict(zip((_STARTED, _ASKED), asked or scan_asked()))
    token = _scope.set(memo)
    with _shared_lock:
        _open_scopes += 1
    try:
        yield
    finally:
        memo[_CLOSED] = True
        _scope.reset(token)
        with _shared_lock:
            _open_scopes -= 1
            if not _open_scopes:
                _shared.clear()


def scan_memo_active() -> bool:
    memo = _scope.get()
    return memo is not None and _CLOSED not in memo


def scan_started_ns() -> Optional[int]:
    memo = _scope.get()
    return None if memo is None or _CLOSED in memo else memo[_STARTED]


def remembered(key: Hashable) -> Any:
    memo = _scope.get()
    return None if memo is None or _CLOSED in memo else memo.get((_generation, key))


def memoized(key: Hashable, compute: Callable[[], _T]) -> _T:
    memo = _scope.get()
    if memo is None or _CLOSED in memo:
        return compute()
    key = (_generation, key)
    try:
        return memo[key]
    except KeyError:
        pass
    value = compute()
    memo[key] = value
    return value


def read_from_disk(key: Hashable, read: Callable[[], _T]) -> _T:
    """``memoized``, also with the scans of other requests: a lookup made after this one was asked is new enough."""
    memo = _scope.get()
    if memo is None or _CLOSED in memo:
        return read()

    def shared() -> _T:
        generation, now = _generation, time.perf_counter_ns()
        found = _shared.get((generation, key))
        if found is None or found[0] < memo[_ASKED]:
            found = _shared[(generation, key)] = (now, read())
        return found[1]

    return memoized(key, shared)


def in_scan_memo(fn: Callable[..., Any]) -> Callable[..., Any]:
    if inspect.iscoroutinefunction(fn):

        @functools.wraps(fn)
        async def run_async(*args, **kwargs):
            with scan_memo():
                return await fn(*args, **kwargs)

        return run_async

    @functools.wraps(fn)
    def run(*args, **kwargs):
        with scan_memo():
            return fn(*args, **kwargs)

    return run
