# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Write capacity for assets a user asks to download."""

from __future__ import annotations

import ctypes
import os
import shutil
import sys
from functools import lru_cache


_CF_NUMBER_SINT64_TYPE = 4


@lru_cache(maxsize = 1)
def _core_foundation():
    cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    ptr = ctypes.c_void_p
    cf.CFURLCreateFromFileSystemRepresentation.argtypes = [
        ptr,
        ctypes.c_char_p,
        ctypes.c_long,
        ctypes.c_bool,
    ]
    cf.CFURLCreateFromFileSystemRepresentation.restype = ptr
    cf.CFURLCopyResourcePropertyForKey.argtypes = [ptr, ptr, ctypes.POINTER(ptr), ptr]
    cf.CFURLCopyResourcePropertyForKey.restype = ctypes.c_bool
    cf.CFGetTypeID.argtypes = [ptr]
    cf.CFGetTypeID.restype = ctypes.c_ulong
    cf.CFNumberGetTypeID.argtypes = []
    cf.CFNumberGetTypeID.restype = ctypes.c_ulong
    cf.CFNumberGetValue.argtypes = [ptr, ctypes.c_long, ptr]
    cf.CFNumberGetValue.restype = ctypes.c_bool
    cf.CFRelease.argtypes = [ptr]
    cf.CFRelease.restype = None
    key = ptr.in_dll(cf, "kCFURLVolumeAvailableCapacityForImportantUsageKey")
    return cf, key


def _macos_download_capacity(path: str | os.PathLike[str]) -> int | None:
    try:
        cf, key = _core_foundation()
    except (OSError, AttributeError, ValueError):
        return None

    encoded_path = os.fsencode(os.path.realpath(path))
    url = cf.CFURLCreateFromFileSystemRepresentation(None, encoded_path, len(encoded_path), True)
    if not url:
        return None

    value = ctypes.c_void_p()
    try:
        if not cf.CFURLCopyResourcePropertyForKey(url, key, ctypes.byref(value), None) or not value:
            return None
        if cf.CFGetTypeID(value) != cf.CFNumberGetTypeID():
            return None
        capacity = ctypes.c_int64()
        if cf.CFNumberGetValue(value, _CF_NUMBER_SINT64_TYPE, ctypes.byref(capacity)):
            return capacity.value if capacity.value >= 0 else None
        return None
    finally:
        if value:
            cf.CFRelease(value)
        cf.CFRelease(url)


def download_free_bytes(path: str | os.PathLike[str]) -> int:
    """Include space macOS can reclaim for a user-requested download, on the destination volume."""
    free = shutil.disk_usage(path).free
    if sys.platform == "darwin":
        try:
            capacity = _macos_download_capacity(path)
        except Exception:
            return free
        if capacity is not None:
            # Non-APFS volumes (e.g. exFAT, FAT32) can report 0 for important-usage capacity.
            return max(free, capacity)
    return free
