# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows ROCm: unsynced GPU work at exit hangs HIP detach."""

from __future__ import annotations

import atexit
import os
import sys
import threading
from typing import Any, Optional

DRAIN_TIMEOUT_S = 15.0


def _hip_torch() -> Optional[Any]:
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    try:
        if not getattr(torch.version, "hip", None):
            return None
        if not torch.cuda.is_initialized():
            return None
    except Exception:  # noqa: BLE001 - a half-imported torch has nothing to drain
        return None
    return torch


def _synchronize_all(torch: Any) -> None:
    for index in range(torch.cuda.device_count()):
        torch.cuda.synchronize(index)


def _terminate_current_process(status: int) -> None:
    import ctypes

    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.TerminateProcess.argtypes = [ctypes.c_void_p, ctypes.c_uint]
    kernel32.TerminateProcess(kernel32.GetCurrentProcess(), status & 0xFFFFFFFF)


def drain_gpu_before_exit(status: int = 0, timeout: float = DRAIN_TIMEOUT_S) -> bool:
    if sys.platform != "win32":
        return True
    torch = _hip_torch()
    if torch is None:
        return True
    errors: list[BaseException] = []

    def _run() -> None:
        try:
            _synchronize_all(torch)
        except BaseException as exc:  # noqa: BLE001 - a failed sync still ends the wait
            errors.append(exc)

    worker = threading.Thread(target = _run, name = "unsloth-exit-gpu-drain", daemon = True)
    worker.start()
    worker.join(timeout)
    if worker.is_alive() or errors:
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:  # noqa: BLE001
                pass
        _terminate_current_process(status)
    return True


def end_child_on_windows_rocm(status: int = 0) -> None:
    """Last line of a child that used the GPU: a faulted HIP context can hang the ordinary exit. No-op elsewhere."""
    if sys.platform != "win32" or _hip_torch() is None:
        return
    # CPython's exit order; multiprocessing's exit function flushes the child's queues.
    threading._shutdown()
    atexit._run_exitfuncs()
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:  # noqa: BLE001
            pass
    drain_gpu_before_exit(status)
    os._exit(status)
