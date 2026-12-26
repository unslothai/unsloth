# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Integrated-GPU memory counts against Windows' commit limit, which CUDA's free bytes ignore."""

import functools
import os
import sys

__all__ = ["return_cached_memory", "spare_gpu_bytes"]

_KEEP_FREE = 4 << 30
# One batch of a new length took 10.6 GiB more here (Qwen3.5-4B, 2 x 2048 tokens).
_RETURN_BELOW = _KEEP_FREE + (12 << 30)
_WORTH_RETURNING = 1 << 30


@functools.lru_cache(maxsize = None)
def _charged_to_windows(device):
    if (
        sys.platform != "win32"
        or os.environ.get("UNSLOTH_WINDOWS_COMMIT_LIMIT", "1").strip() == "0"
    ):
        return False
    try:
        import torch

        if getattr(torch.version, "hip", None):
            return False
        index = device if device is None or isinstance(device, int) else torch.device(device).index
        index = torch.cuda.current_device() if index is None else index
        return bool(getattr(torch.cuda.get_device_properties(index), "is_integrated", 0))
    except Exception:
        return False


def _windows_can_allocate():
    """ullAvailPageFile: bytes that Windows still lets programs allocate, RAM and page file together."""
    import ctypes

    class Status(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
            (name, ctypes.c_ulonglong)
            for name in (
                "ullTotalPhys",
                "ullAvailPhys",
                "ullTotalPageFile",
                "ullAvailPageFile",
                "ullTotalVirtual",
                "ullAvailVirtual",
                "ullAvailExtendedVirtual",
            )
        ]

    status = Status()
    status.dwLength = ctypes.sizeof(status)
    if not ctypes.WinDLL("kernel32").GlobalMemoryStatusEx(ctypes.byref(status)):
        raise OSError("GlobalMemoryStatusEx failed")
    return int(status.ullAvailPageFile)


def spare_gpu_bytes(
    free,
    device = None,
    cached = False,
):
    """Caps `free` at Windows' allowance; `cached` adds torch's granted unused blocks. Speed-only: loads may exceed it."""
    if sys.platform != "win32" or not _charged_to_windows(device):
        return free
    try:
        limit = _windows_can_allocate() - _KEEP_FREE
        if cached:
            import torch
            limit += torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
        return max(0, min(int(free), limit))
    except Exception:
        return free


def return_cached_memory(device = None):
    if not _charged_to_windows(device):
        return False
    try:
        import torch

        if _windows_can_allocate() >= _RETURN_BELOW:
            return False
        if (
            torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)
            < _WORTH_RETURNING
        ):
            return False
        torch.cuda.empty_cache()
        return True
    except Exception:
        return False
