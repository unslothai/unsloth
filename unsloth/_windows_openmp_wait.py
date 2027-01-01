# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Intel's OpenMP, which PyTorch for Windows uses, lets every CPU thread spin for 200 ms after shared work. A GPU
training that shares a little work once a batch, as pictures do, then keeps all cores busy and launches kernels later."""

import contextlib
import ctypes
import os
import sys

WAIT_MS = 1  # not 0: shared work in quick succession finds its threads awake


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
    """OpenMP keeps the wait per calling thread, so each thread that shares work during a training enters this."""
    before = None
    try:
        openmp = _openmp()
        if openmp is not None:
            before = openmp.kmp_get_blocktime()
            openmp.kmp_set_blocktime(WAIT_MS)
    except (OSError, AttributeError):
        pass
    try:
        yield
    finally:
        if before is not None:
            openmp.kmp_set_blocktime(before)
