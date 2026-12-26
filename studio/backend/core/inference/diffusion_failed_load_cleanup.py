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

_DEFERRED: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "unsloth_diffusion_deferred_failure_cleanup", default = False
)
_IDLE = threading.Event()
_IDLE.set()


def wanted() -> bool:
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
    return _DEFERRED.set(True)


def reset(token: contextvars.Token) -> None:
    _DEFERRED.reset(token)


def deferred() -> bool:
    return _DEFERRED.get() and wanted()


def begin() -> None:
    """Before the error is stamped: a load the client starts on seeing it must wait for ``release``."""
    _IDLE.clear()


def release(clear_gpu_cache: Callable[[], None], logger: Any = None) -> None:
    """The device cache goes last, so its sync does not stall."""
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


WAIT_IDLE_TIMEOUT_S = 900.0


def wait_idle(logger: Any = None, timeout: Optional[float] = WAIT_IDLE_TIMEOUT_S) -> bool:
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
    errors, seen = [exc], set()
    while errors:
        error = errors.pop()
        if id(error) in seen:
            continue
        seen.add(id(error))
        traceback.clear_frames(error.__traceback__)
        errors.extend(cause for cause in (error.__cause__, error.__context__) if cause is not None)


def forget_exception_frames(exc: BaseException) -> None:
    """Drops tracebacks, so log them first."""
    from .diffusion_vae_oom import drop_tracebacks

    clear_exception_frames(exc)
    drop_tracebacks(exc)
