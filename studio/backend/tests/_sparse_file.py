# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os


def _extend_sparse_windows(handle, size: int) -> None:
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error = True)
    kernel32.DeviceIoControl.argtypes = [
        wintypes.HANDLE,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.c_void_p,
    ]
    kernel32.SetFilePointerEx.argtypes = [
        wintypes.HANDLE,
        ctypes.c_longlong,
        ctypes.c_void_p,
        wintypes.DWORD,
    ]
    kernel32.SetEndOfFile.argtypes = [wintypes.HANDLE]
    fsctl_set_sparse = 0x000900C4
    file_begin = 0

    handle.flush()
    position = handle.tell()
    native = wintypes.HANDLE(msvcrt.get_osfhandle(handle.fileno()))
    returned = wintypes.DWORD(0)
    # SetEndOfFile on a sparse file allocates nothing, so mark it sparse first.
    if not kernel32.DeviceIoControl(
        native, fsctl_set_sparse, None, 0, None, 0, ctypes.byref(returned), None
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    if not kernel32.SetFilePointerEx(native, size, None, file_begin) or not kernel32.SetEndOfFile(
        native
    ):
        raise ctypes.WinError(ctypes.get_last_error())
    handle.seek(position)


def extend_sparse(handle, size: int) -> None:
    if os.name == "nt":
        _extend_sparse_windows(handle, size)
    else:
        handle.truncate(size)
