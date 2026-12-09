# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Windows ROCm: a process exiting with unsynchronized GPU work spins forever in the HIP runtime's DLL detach.
Synchronizing first, or ``TerminateProcess`` (which skips DLL detach), lets it exit."""

from __future__ import annotations

import sys
import threading
from typing import Any, Optional

DRAIN_TIMEOUT_S = 15.0


def _hip_torch() -> Optional[Any]:
    """Never imports or initializes torch."""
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
    """A device that does not drain within ``timeout``, or fails, would hang ``os._exit`` too: terminate instead."""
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
