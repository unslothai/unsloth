# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""torch.compile workers that end early while RAM is short. PyTorch's helper imports this file: keep it light."""

from __future__ import annotations

import contextlib
import gc
import importlib
import os
import time
from importlib.machinery import PathFinder
from typing import Any

from torch._inductor.compile_worker.subproc_pool import SubprocPickler, SubprocPool

PRELOAD_ENV = "UNSLOTH_DIFFUSION_COMPILE_WORKERS_PRELOAD"
IDLE_ENV = "UNSLOTH_DIFFUSION_COMPILE_WORKERS_IDLE_S"
_IDLE_S = 3.0
# Imports only: a compile in the helper would set PyTorch's torch_key before the helper's own main() does, which ends it.
_PRELOAD = (
    "torch._inductor.runtime.triton_heuristics",
    "torch._inductor.runtime.triton_helpers",
    "torch._inductor.heuristics.triton_codegen.pointwise",
    "torch._inductor.heuristics.triton_codegen.reduction",
    "triton.compiler.code_generator",
)


class PreloadedPickler(SubprocPickler):
    """Only PyTorch's helper process calls __init__, before it forks the workers."""

    def __init__(self) -> None:
        for name in _PRELOAD:
            # What fails here is imported by each worker, as without this file: an error would end every compile.
            with contextlib.suppress(BaseException):
                importlib.import_module(name)
        # A collection in a worker writes to every object it inherited: its own copy of 75 MB.
        with contextlib.suppress(Exception):
            gc.collect()
            gc.freeze()


class PreloadedPrefetchFixPickler(PreloadedPickler):
    """Ours replaces the pickler that brings diffusion_triton_prefetch's fix to the workers."""

    def __init__(self) -> None:
        with contextlib.suppress(BaseException):
            from .diffusion_triton_prefetch import fix_triton_sm8x_8bit_prefetch
            fix_triton_sm8x_8bit_prefetch()
        super().__init__()


def _pickler_class() -> type:
    from .diffusion_triton_prefetch import _TRITON_PREFETCH_SENTINEL
    covered = getattr(SubprocPool.__init__, _TRITON_PREFETCH_SENTINEL, False)
    return PreloadedPrefetchFixPickler if covered else PreloadedPickler


def _preload_enabled() -> bool:
    raw = (os.environ.get(PRELOAD_ENV) or "").strip().lower()
    return raw not in ("0", "false", "no", "off")


def _idle_seconds() -> float:
    raw = (os.environ.get(IDLE_ENV) or "").strip()
    try:
        return max(0.0, float(raw)) if raw else _IDLE_S
    except ValueError:
        return _IDLE_S


def _helper_finds_this_file() -> bool:
    """The helper process ends, and every compile fails, when it cannot import the pickler's module."""
    try:
        import torch._inductor.compile_worker as helper
        from torch._inductor.utils import python_subprocess_env

        path = [os.path.dirname(helper.__file__ or helper.__path__[0])]
        path += python_subprocess_env()["PYTHONPATH"].split(os.pathsep)
        top = __name__.partition(".")[0]
        spec = PathFinder.find_spec(top, path)
        here = os.path.realpath(__file__)
        for _ in __name__.split(".")[1:]:
            here = os.path.dirname(here)
        return spec is not None and os.path.realpath(os.path.dirname(spec.origin)) == here
    except Exception:  # noqa: BLE001
        return False


def ram_is_short() -> bool:
    try:
        from . import diffusion_memory as dm
        from .diffusion_small_host import host_reserve_mib

        mapped = sum(dm._mapped_denoiser_mib(pipe) for pipe in tuple(dm.PLACED_PIPES))
        free = dm._host_memory_after_writing_mib(mapped)
        return free is not None and free < host_reserve_mib(dm._host_ram_capacity_mib())
    except Exception:  # noqa: BLE001
        return False


class WorkerPool(SubprocPool):
    def __init__(
        self,
        nprocs: int,
        pickler: Any = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        if pickler is None and _preload_enabled() and _helper_finds_this_file():
            cls = _pickler_class()
            pickler = cls.__new__(cls)
        if pickler is not None or args:
            args = (pickler, *args)
        super().__init__(nprocs, *args, **kwargs)
        # Not through quiesce_async_compile_time: Inductor's cache key has it, every stored kernel would be lost.
        timer, idle = getattr(self, "timer", None), _idle_seconds()
        self._torch_idle_s = getattr(timer, "duration", 0)
        if 0 < idle < self._torch_idle_s and callable(getattr(timer, "call", None)):
            timer.duration, timer.sleep_time, timer.call = idle, idle / 2, self._end_when_short

    def _end_when_short(self) -> None:
        timer = self.timer
        look = self._look = object()
        step = timer.duration
        left = self._torch_idle_s - step
        while self._look is look and timer.last_called is None and not timer.exit:
            busy = getattr(self, "pending_jobs", None) or getattr(self, "pending_futures", None)
            if not busy and (left <= 0 or ram_is_short()):
                # Asking for the RAM takes time: a job sent meanwhile would run beside the next workers.
                if timer.last_called is not None or self._look is not look or timer.exit:
                    return
                with contextlib.suppress(RuntimeError, OSError):
                    self.quiesce()
                return
            pause = step if busy else min(step, max(left, 0))
            time.sleep(pause)
            left -= pause
            step = step if busy else 2 * step


def install() -> bool:
    from torch._inductor import async_compile
    if async_compile.SubprocPool is SubprocPool and not async_compile._pool_set:
        async_compile.SubprocPool = WorkerPool
    return async_compile.SubprocPool is WorkerPool
