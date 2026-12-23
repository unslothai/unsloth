# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""ROCm: a failed image load reports its error first and releases its memory after, before the next load plans.

On a short host (RX 7900 XTX, 15 GB) a group offload setup OOM leaves ~12 GB of pinned host memory behind. The inline
cleanup (gc, device sync, empty_cache) ran before the error was stamped and never freed the pinned host cache: the sync
waited 2-7 min while that memory swapped back in, and the server kept it after the failure. Here the error is stamped
first, then gc, the pinned host cache and the device cache are released in that order (the sync then takes seconds),
and the next load waits for that release before it plans. ``UNSLOTH_DIFFUSION_ROCM_DEFERRED_FAILURE_CLEANUP=0`` keeps
the inline cleanup."""

from __future__ import annotations

import contextvars
import gc
import os
import sys
import threading
import time
import traceback
from typing import Any, Callable, Optional

DEFERRED_FAILURE_CLEANUP_ENV = "UNSLOTH_DIFFUSION_ROCM_DEFERRED_FAILURE_CLEANUP"

# True inside a load whose caller (``_run_load``) stamps the error before it releases the memory.
_DEFERRED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "unsloth_diffusion_deferred_failure_cleanup", default = False
)
# Clear while a failed load's memory is being released; the next load waits on it.
_IDLE = threading.Event()
_IDLE.set()


def wanted() -> bool:
    """ROCm torch with the switch on (an unimported torch, CUDA, MPS and CPU keep the inline cleanup)."""
    if (os.environ.get(DEFERRED_FAILURE_CLEANUP_ENV) or "").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    torch = sys.modules.get("torch")
    if torch is None:
        return False
    try:
        from .rocm_bf16 import is_rocm_torch
        return bool(is_rocm_torch(torch) and torch.cuda.is_available())
    except Exception:  # noqa: BLE001 - unreadable: the inline cleanup, as before
        return False


def request() -> contextvars.Token:
    """``_run_load``, around the load: its failure handler stamps the error, then calls ``release``."""
    return _DEFERRED.set(True)


def reset(token: contextvars.Token) -> None:
    _DEFERRED.reset(token)


def deferred() -> bool:
    """Inside a requesting load on ROCm (read lazily: torch may first import during the load)."""
    return _DEFERRED.get() and wanted()


def begin() -> None:
    """Before the error is stamped: a load the client starts on seeing it must wait for ``release``."""
    _IDLE.clear()


def release(clear_gpu_cache: Callable[[], None], logger: Any = None) -> None:
    """gc, then the pinned host cache and allocator pages, then the device cache (its sync no longer waits on the
    pinned pages swapping back in). Always marks the release done."""
    t0 = time.monotonic()
    try:
        gc.collect()
        from .diffusion_memory import reclaim_host_memory, release_pinned_host_memory

        release_pinned_host_memory()
        reclaim_host_memory(logger = logger)
        clear_gpu_cache()
    except Exception as exc:  # noqa: BLE001 - a cleanup never raises over the reported error
        if logger is not None:
            logger.warning("diffusion.load_failed: memory release after the failure raised %r", exc)
    finally:
        _IDLE.set()
        if logger is not None:
            logger.info(
                "diffusion.load_failed: released the failed load's memory in %.1f s after reporting the error",
                time.monotonic() - t0,
            )


# A release stuck past this never blocks the next load for good (the 7900 XTX release took 2-3 min).
WAIT_IDLE_TIMEOUT_S = 900.0


def wait_idle(logger: Any = None, timeout: Optional[float] = WAIT_IDLE_TIMEOUT_S) -> bool:
    """Called before a load plans: wait for a failed load's release still running. True once idle."""
    if _IDLE.is_set():
        return True
    if logger is not None:
        logger.info("diffusion.load: waiting for the previous failed load to release its memory")
    idle = _IDLE.wait(timeout)
    if not idle and logger is not None:
        logger.warning(
            "diffusion.load: the previous failed load still releases its memory; loading anyway"
        )
    return idle


def clear_exception_frames(exc: BaseException) -> None:
    """Release failed-call locals while preserving traceback locations."""
    errors, seen = [exc], set()
    while errors:
        error = errors.pop()
        if id(error) in seen:
            continue
        seen.add(id(error))
        traceback.clear_frames(error.__traceback__)
        errors.extend(cause for cause in (error.__cause__, error.__context__) if cause is not None)


def drop_tracebacks(exc: BaseException) -> None:
    """For a stopped call whose error nobody traces: lets go of all it held. ``clear_exception_frames`` empties the
    frames' variables, but what their inner functions captured (the pipeline) stays reachable through the traceback
    until the error is gone, which is after the last collection: 16.4 GB stayed on the card after Unload during a
    Qwen-Image-2.1 int8 picture (Strix Halo)."""
    errors, seen = [exc], set()
    while errors:
        error = errors.pop()
        if id(error) in seen:
            continue
        seen.add(id(error))
        error.__traceback__ = None
        errors.extend(cause for cause in (error.__cause__, error.__context__) if cause is not None)
