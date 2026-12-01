# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Drain the GPU queues before ``os._exit`` on Windows ROCm.

A Windows ROCm process (torch 2.11 + ROCm 7.14, gfx1151) that exits with GPU work never synchronized, e.g. a
render that raised or was cancelled mid-forward, never terminates: ``ExitProcess`` stops every other thread, then
the HIP runtime's DLL detach spins one core forever while the process keeps its memory (34 GB measured on AMD CI,
5 of 7 such exits). One ``torch.cuda.synchronize()`` first lets it exit at once (2 of 2), as does
``TerminateProcess`` (4 of 4), which skips the DLL detach. Linux and CUDA are untouched."""

from __future__ import annotations

import sys
import threading
from typing import Any, Optional

DRAIN_TIMEOUT_S = 15.0


def _hip_torch() -> Optional[Any]:
    """The already imported ROCm torch with a live HIP context, else None (never imports or initializes torch)."""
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
    """Synchronize every HIP device before an ``os._exit`` on Windows; True when the exit may proceed.

    A device that does not drain within ``timeout`` (a hung kernel) would hang ``os._exit`` the same way, so the
    process is terminated with ``status`` instead. No-op off Windows, without ROCm torch, or before any HIP use."""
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
        # A device that cannot drain (or reports an error) leaves work the DLL detach would spin on.
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:  # noqa: BLE001
                pass
        _terminate_current_process(status)
    return True
