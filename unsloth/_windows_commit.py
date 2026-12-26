# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""RTX Spark on Windows: CUDA calls 112 GB of a 128 GB laptop free, but every byte on the GPU counts against what Windows
lets all programs together allocate (RAM without the GPU's part, plus the page file; about 59 GB at idle). Memory that
Unsloth takes only for speed stays below that. UNSLOTH_WINDOWS_COMMIT_LIMIT=0 switches this off."""

import functools
import os
import sys

__all__ = ["return_cached_memory", "spare_gpu_bytes"]

_KEEP_FREE = 4 << 30  # for Windows and the other programs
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
    """`free` bytes of GPU memory, or fewer where Windows allows fewer. `cached`: `free` also holds the unused blocks of
    torch's allocator, which Windows has granted already. Only for memory that buys speed: a model may still load past
    this limit, because Windows can enlarge its page file."""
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
    """Before a training batch: torch keeps the blocks of every batch length it has seen (38 GiB reserved for 15 GiB in
    use), which Windows counts too. When Windows runs short, the unused ones go back to it. True if they did."""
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
