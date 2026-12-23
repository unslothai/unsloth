# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Read a mapped weight from its file instead of through the mapping, on Windows.

Windows takes about 0.1 s per GiB of touched pages to unmap a file, and the last tensor of a checkpoint unmaps it while
it holds the interpreter lock: 0.6 to 0.9 s of a load after each large file went to the card. Pages nobody touched cost
nothing. Only bytes that are still the file's are read this way; anything else is copied out of the mapping."""

from __future__ import annotations

import os
import sys
import threading
from bisect import bisect_right
from typing import Any, Iterable, NamedTuple, Optional

MAPPED_FILE_READ_ENV = "UNSLOTH_DIFFUSION_MAPPED_FILE_READ"
_PAGE = 4096
_SAMPLE_BYTES = 64
# A mapping split into more pieces than this was written all over: not worth a walk.
_MAX_REGIONS = 4096
_MEM_COMMIT = 0x1000
_MEM_MAPPED = 0x40000
# PAGE_READONLY, PAGE_WRITECOPY: a page written since turns to PAGE_READWRITE.
_UNWRITTEN = (0x02, 0x08)


class Mapping(NamedTuple):
    base: int
    size: int
    path: str
    written: list  # sorted [start, end) addresses that are no longer the file's


def mapped_file_read_enabled() -> bool:
    raw = (os.environ.get(MAPPED_FILE_READ_ENV) or "").strip().lower()
    return sys.platform == "win32" and raw not in ("0", "off", "false", "no")


def _kernel32() -> Any:
    import ctypes

    class Region(ctypes.Structure):
        _fields_ = [
            ("BaseAddress", ctypes.c_void_p),
            ("AllocationBase", ctypes.c_void_p),
            ("AllocationProtect", ctypes.c_ulong),
            ("PartitionId", ctypes.c_ushort),
            ("RegionSize", ctypes.c_size_t),
            ("State", ctypes.c_ulong),
            ("Protect", ctypes.c_ulong),
            ("Type", ctypes.c_ulong),
        ]

    lib = ctypes.WinDLL("kernel32", use_last_error = True)
    lib.VirtualQuery.argtypes = (ctypes.c_void_p, ctypes.POINTER(Region), ctypes.c_size_t)
    lib.VirtualQuery.restype = ctypes.c_size_t
    lib.GetCurrentProcess.restype = ctypes.c_void_p
    lib.K32GetMappedFileNameW.argtypes = (
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_wchar_p,
        ctypes.c_ulong,
    )
    lib.K32GetMappedFileNameW.restype = ctypes.c_ulong
    return lib, Region


def _windows_mapping(address: int) -> Optional[Mapping]:
    """The file mapping ``address`` lies in, or None: heap memory, or a view this cannot vouch for."""
    import ctypes

    lib, region_type = _kernel32()
    region = region_type()

    def query(at: int) -> bool:
        return bool(lib.VirtualQuery(at, ctypes.byref(region), ctypes.sizeof(region)))

    if not query(address) or region.Type != _MEM_MAPPED:
        return None
    base = at = int(region.AllocationBase)
    written: list = []
    for _ in range(_MAX_REGIONS):
        if not query(at) or region.AllocationBase != base:
            break
        if region.State != _MEM_COMMIT:
            return None
        end = at + int(region.RegionSize)
        if region.Protect not in _UNWRITTEN:
            written.append((at, end))
        at = end
    else:
        return None
    name = ctypes.create_unicode_buffer(32768)
    if not lib.K32GetMappedFileNameW(lib.GetCurrentProcess(), base, name, len(name)):
        return None
    # A device path (\Device\HarddiskVolume3\...), which a plain open() only takes behind this prefix.
    return Mapping(base, at - base, "\\\\?\\GLOBALROOT" + name.value, written)


class MappedFileReader:
    """``fill(view, address, size)`` puts the file's bytes behind ``address`` into ``view``; False: copy them as before.
    The mappings are looked at once, so make one right before the copies and close it after them."""

    def __init__(self, sources: Iterable[Any]) -> None:
        self._maps: list[Mapping] = []
        self._local = threading.local()
        self._lock = threading.Lock()
        self._files: list = []
        self.read_bytes = 0
        for tensor in sources:
            address = int(tensor.data_ptr())
            if self._find(address) is None:
                found = _windows_mapping(address)
                if found is not None:
                    self._maps.append(found)
                    self._maps.sort()

    def __bool__(self) -> bool:
        return bool(self._maps)

    def _find(self, address: int) -> Optional[Mapping]:
        at = bisect_right([m.base for m in self._maps], address) - 1
        found = self._maps[at] if at >= 0 else None
        return found if found is not None and address < found.base + found.size else None

    def holds(self, tensor: Any) -> bool:
        return self._find(int(tensor.data_ptr())) is not None

    def _file(self, mapping: Mapping) -> Any:
        # One handle per thread: reads on one synchronous handle wait for each other.
        mine = self._local.__dict__.setdefault("files", {})
        if mapping.path not in mine:
            handle = open(mapping.path, "rb", buffering = 0)  # noqa: SIM115 - closed in close()
            with self._lock:
                self._files.append(handle)
            # Mapped as a whole, so an address is a file offset.
            whole = -(-os.fstat(handle.fileno()).st_size // _PAGE) * _PAGE == mapping.size
            mine[mapping.path] = handle if whole else None
        return mine[mapping.path]

    def fill(self, view: memoryview, address: int, size: int) -> bool:
        import ctypes
        try:
            mapping = self._find(address)
            if (
                mapping is None
                or address + size > mapping.base + mapping.size
                or any(start < address + size and address < end for start, end in mapping.written)
            ):
                return False
            handle = self._file(mapping)
            if handle is None:
                return False
            handle.seek(address - mapping.base)
            got = 0
            while got < size:
                read = handle.readinto(view[got:size])
                if not read:
                    return False
                got += read
            # The path may lead to another file by now: the mapping has the last word.
            edge = min(_SAMPLE_BYTES, size)
            for at in (0, size - edge):
                if view[at : at + edge] != ctypes.string_at(address + at, edge):
                    return False
            with self._lock:
                self.read_bytes += size
            return True
        except Exception:  # noqa: BLE001 - the copy out of the mapping works without any of this
            return False

    def close(self) -> None:
        with self._lock:
            files, self._files = self._files, []
            self._maps = []
        for handle in files:
            handle.close()


def mapped_file_reader(sources: Iterable[Any]) -> Optional[MappedFileReader]:
    """A reader when one of ``sources`` lies in a mapped file, else None (also when off, or not on Windows)."""
    if not mapped_file_read_enabled():
        return None
    try:
        return MappedFileReader(sources) or None
    except Exception:  # noqa: BLE001 - the copies work without it
        return None
