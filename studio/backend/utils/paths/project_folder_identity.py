# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import ctypes
import os
import struct
import sys
from functools import lru_cache


_ATTR_CMN_RETURNED_ATTRS = 0x80000000
_ATTR_VOL_INFO = 0x80000000
_ATTR_VOL_UUID = 0x00040000
_ATTR_VOL_FSTYPENAME = 0x00100000

# Length, returned attribute masks, volume UUID, and filesystem name reference.
_VOLUME_RESULT = struct.Struct("=I5I16siI")
_FSTYPENAME_REFERENCE_OFFSET = _VOLUME_RESULT.size - 8


class _AttrList(ctypes.Structure):
    _fields_ = [
        ("bitmapcount", ctypes.c_uint16),
        ("reserved", ctypes.c_uint16),
        ("commonattr", ctypes.c_uint32),
        ("volattr", ctypes.c_uint32),
        ("dirattr", ctypes.c_uint32),
        ("fileattr", ctypes.c_uint32),
        ("forkattr", ctypes.c_uint32),
    ]


@lru_cache(1)
def _fgetattrlist():
    function = ctypes.CDLL(None).fgetattrlist
    function.argtypes = (
        ctypes.c_int,
        ctypes.POINTER(_AttrList),
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_ulong,
    )
    function.restype = ctypes.c_int
    return function


def _apfs_volume_uuid(fd: int) -> bytes | None:
    requested = _ATTR_VOL_UUID | _ATTR_VOL_FSTYPENAME
    attrs = _AttrList(5, 0, _ATTR_CMN_RETURNED_ATTRS, _ATTR_VOL_INFO | requested, 0, 0, 0)
    result = ctypes.create_string_buffer(256)
    if _fgetattrlist()(fd, ctypes.byref(attrs), result, len(result), 0) != 0:
        return None
    length, _, volume_mask, _, _, _, uuid, name_offset, name_length = _VOLUME_RESULT.unpack_from(
        result
    )
    name_start = _FSTYPENAME_REFERENCE_OFFSET + name_offset
    name_end = name_start + name_length
    if (
        volume_mask & requested != requested
        or not any(uuid)
        or not (_VOLUME_RESULT.size <= name_start <= name_end <= length <= len(result))
        or result[name_start:name_end] != b"apfs\0"
    ):
        return None
    return uuid


def project_working_folder_apfs_identity(path: str, device_inode: tuple[int, int]) -> str | None:
    if sys.platform != "darwin":
        return None
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            st = os.fstat(fd)
            if (st.st_dev, st.st_ino) != device_inode:
                return None
            uuid = _apfs_volume_uuid(fd)
            if uuid is not None:
                return f"apfs:{uuid.hex()}:{st.st_ino}:{st.st_birthtime.hex()}"
        finally:
            os.close(fd)
    except (AttributeError, OSError):
        return None
    return None


def _linux_folder_identity(path: str, device_inode: tuple[int, int]) -> str | None:
    if not sys.platform.startswith("linux"):
        return None
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            st = os.fstat(fd)
            if (st.st_dev, st.st_ino) != device_inode:
                return None
            # ext4 and Btrfs derive this from the filesystem UUID (Btrfs adds the subvolume).
            fsid = os.fstatvfs(fd).f_fsid
        finally:
            os.close(fd)
    except (AttributeError, OSError):
        return None
    return f"fsid:{fsid:x}:{st.st_ino}" if fsid else None


def project_working_folder_stable_identity(path: str, device_inode: tuple[int, int]) -> str | None:
    return project_working_folder_apfs_identity(path, device_inode) or _linux_folder_identity(
        path, device_inode
    )
