# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import functools
import inspect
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
# Stops a same-scope retry reusing old roots.
_generation = 0


def invalidate_scan_memos() -> None:
    global _generation
    _generation += 1


@contextmanager
def scan_memo(*, fresh: bool = False) -> Iterator[None]:
    """fresh: for a task that outlives its caller, whose inherited scope would close mid-scan."""
    current = _scope.get()
    if not fresh and current is not None and _CLOSED not in current:
        yield
        return
    memo: dict = {_STARTED: time.time_ns()}
    token = _scope.set(memo)
    try:
        yield
    finally:
        memo[_CLOSED] = True
        _scope.reset(token)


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
