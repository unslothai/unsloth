# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Compile Triton kernels ahead of their first launch, on threads: Triton compiles outside the GIL."""

from __future__ import annotations

import contextlib
import threading
import time
import types
from functools import partial
from typing import Any, Callable, Optional

_LOCAL = threading.local()


class CheckStopped(BaseException):
    """Raised at a ``stop_point`` for a request. Not an ``Exception``: the checks read that as a failed kernel."""


class KernelsFirst(CheckStopped):
    """Carries ``jobs``, the kernels the check launches next, to compile without the render lock."""

    def __init__(self, jobs: dict) -> None:
        super().__init__()
        self.jobs = jobs


@contextlib.contextmanager
def stoppable(stopped: Callable[[], bool]):
    """Once ``stopped()``, this thread's checks raise ``CheckStopped`` at a ``stop_point``; yields the longest gap."""
    _LOCAL.stopped, seen = stopped, {"longest": 0.0}
    _LOCAL.seen, _LOCAL.last = seen, time.perf_counter()
    try:
        yield seen
    finally:
        seen["longest"] = max(seen["longest"], time.perf_counter() - _LOCAL.last)
        _LOCAL.stopped = None


def current_stop() -> Optional[Callable[[], bool]]:
    return getattr(_LOCAL, "stopped", None)


def stop_point() -> None:
    """Between two kernels of a check, never inside a CUDA graph capture."""
    stopped = current_stop()
    if stopped is None:
        return
    now = time.perf_counter()
    _LOCAL.seen["longest"] = max(_LOCAL.seen["longest"], now - _LOCAL.last)
    _LOCAL.last = now
    if stopped():
        raise CheckStopped


class _BuildOnly:
    def __init__(self, kernel: Any) -> None:
        self._kernel = kernel

    def __getitem__(self, grid: tuple) -> Callable:
        return partial(self._kernel.warmup, grid = grid)


def compile_only(launch: Callable, kernels: Any) -> Callable:
    """A copy of ``launch`` whose ``_kernels()`` only compile: it builds the same binary, runs nothing and returns no
    data. A copy, because the source of ``launch`` is hashed into the keys of stored and shipped race results."""
    built = types.SimpleNamespace(
        **{k: _BuildOnly(v) if hasattr(v, "warmup") else v for k, v in vars(kernels).items()}
    )
    names = {**launch.__globals__, "_kernels": lambda: built}
    return types.FunctionType(launch.__code__, names, launch.__name__, launch.__defaults__)
