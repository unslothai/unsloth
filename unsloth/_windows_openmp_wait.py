# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Intel's OpenMP, which PyTorch for Windows uses, lets every CPU thread spin for 200 ms after shared work. Preparing
pictures is such work: once a batch is enough to keep all cores busy through a GPU training, which then launches its
kernels later. Only batches get the short wait, and only where the steps themselves compute nothing in RAM."""

import contextlib
import ctypes
import functools
import os
import sys

STATS = {"switches": 0}
WAIT_MS = 1  # not 0: shared work in quick succession finds its threads awake


@functools.lru_cache(maxsize = 1)
def _openmp():
    """The library PyTorch loaded, or None. KMP_BLOCKTIME or OMP_WAIT_POLICY: the user's own wait stays."""
    if sys.platform != "win32" or "KMP_BLOCKTIME" in os.environ or "OMP_WAIT_POLICY" in os.environ:
        return None
    import torch

    if not torch.cuda.is_available() or torch.version.hip is not None:
        return None
    kernel32 = ctypes.WinDLL("kernel32")
    kernel32.GetModuleHandleW.restype = ctypes.c_void_p
    kernel32.GetModuleHandleW.argtypes = [ctypes.c_wchar_p]
    handle = kernel32.GetModuleHandleW("libiomp5md.dll")
    return ctypes.CDLL("libiomp5md.dll", handle = handle) if handle else None


@contextlib.contextmanager
def short_openmp_wait():
    """For the work shared inside, and only by this thread: OpenMP keeps the wait per calling thread."""
    before = None
    try:
        openmp = _openmp()
        if openmp is not None:
            before = openmp.kmp_get_blocktime()
            openmp.kmp_set_blocktime(WAIT_MS)
            STATS["switches"] += 1
    except (OSError, AttributeError):
        pass
    try:
        yield
    finally:
        if before is not None:
            openmp.kmp_set_blocktime(before)
