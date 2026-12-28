# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Unmapping touched pages on Windows is slow and holds the GIL."""

from __future__ import annotations

import contextlib
import os
import sys
import threading
from bisect import bisect_right
from typing import Any, Iterable, Iterator, NamedTuple, Optional

MAPPED_FILE_READ_ENV = "UNSLOTH_DIFFUSION_MAPPED_FILE_READ"
_PAGE = 4096
_SAMPLE_BYTES = 64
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
    # A device path, which open() takes only behind this prefix.
    return Mapping(base, at - base, "\\\\?\\GLOBALROOT" + name.value, written)


class MappedFileReader:
    """Mappings are scanned once: create right before the copies, close after."""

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
        # One handle per thread: reads on one synchronous handle serialize.
        mine = self._local.__dict__.setdefault("files", {})
        if mapping.path not in mine:
            handle = open(mapping.path, "rb", buffering = 0)  # noqa: SIM115 - closed in close()
            with self._lock:
                self._files.append(handle)
            whole = -(-os.fstat(handle.fileno()).st_size // _PAGE) * _PAGE == mapping.size
            mine[mapping.path] = handle if whole else None
        return mine[mapping.path]

    def fill(self, view: memoryview, address: int, size: int) -> bool:
        import ctypes

        from .diffusion_fast_load import read_exactly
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
            read_exactly(handle, address - mapping.base, view[:size])
            # The path may lead to another file by now.
            edge = min(_SAMPLE_BYTES, size)
            for at in (0, size - edge):
                if view[at : at + edge] != ctypes.string_at(address + at, edge):
                    return False
            with self._lock:
                self.read_bytes += size
            return True
        except Exception:  # the copy out of the mapping still works
            return False

    def close(self) -> None:
        with self._lock:
            files, self._files = self._files, []
            self._maps = []
        for handle in files:
            handle.close()


def _host_slots(modules: Iterable[Any]) -> Iterable[tuple[dict, str, Any]]:
    """(table, name, tensor) of every plain weight and buffer that is still in RAM."""
    import torch
    for module in modules:
        if not isinstance(module, torch.nn.Module):
            continue
        for sub in module.modules():
            for table in (sub._parameters, sub._buffers):
                for name, tensor in list(table.items()):
                    if (
                        type(tensor) in (torch.Tensor, torch.nn.Parameter)
                        and tensor.device.type == "cpu"
                        and tensor.layout == torch.strided
                    ):
                        yield table, name, tensor


def _file_bytes(path: str, writable: bool = False) -> Any:
    """The whole file as a uint8 tensor. Windows promises memory only for a writable (private) view."""
    import mmap
    import warnings

    import torch

    with open(path, "rb") as handle:
        view = mmap.mmap(
            handle.fileno(), 0, access = mmap.ACCESS_COPY if writable else mmap.ACCESS_READ
        )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # "not writable": put back below before anything may write
        return torch.frombuffer(view, dtype = torch.uint8)


def _like(whole: Any, offset: int, tensor: Any) -> Any:
    size = tensor.numel() * tensor.element_size()
    return whole[offset : offset + size].view(tensor.dtype).view(tensor.shape)


@contextlib.contextmanager
def read_only_file_views(modules: Iterable[Any]) -> Iterator[int]:
    """While the weights are copied to the card: a private file view keeps its whole size promised, beside the copy."""
    modules = list(modules)
    places = _to_read_only(modules)
    try:
        yield len(places)
    finally:
        _to_writable(modules, places)


def _put(table: dict, name: str, tensor: Any, view: Any) -> None:
    import torch
    if isinstance(tensor, torch.nn.Parameter):
        tensor.data = view
    else:  # a buffer cut from the file holds the private view through its base
        table[name] = view


def _to_read_only(modules: list) -> dict[int, tuple[str, int]]:
    """{address of the new view: (path, offset)}. No name of this frame may outlive it: each would hold a mapping."""
    import torch

    maps: list[Mapping] = []
    files: dict[str, Any] = {}
    made: dict[tuple, Any] = {}
    places: dict[int, tuple[str, int]] = {}
    with torch.no_grad():
        for table, name, tensor in _host_slots(modules):
            try:
                key = (int(tensor.data_ptr()), tensor.dtype, tuple(tensor.shape))
                if key[0] in places:
                    continue  # a shared weight, seen before
                if key not in made:
                    found = _read_only_view(tensor, maps, files)
                    if found is None:
                        continue
                    made[key] = found[0]
                    places[int(found[0].data_ptr())] = found[1:]
                _put(table, name, tensor, made[key])
            except Exception:  # noqa: BLE001 - this weight keeps its private view
                continue
    return places


def _to_writable(modules: list, places: dict[int, tuple[str, int]]) -> None:
    """Weights that were not copied may be written to again."""
    import torch

    files: dict[str, Any] = {}
    made: dict[tuple, Any] = {}
    with torch.no_grad():
        for table, name, tensor in _host_slots(modules):
            address = int(tensor.data_ptr())
            if address not in places:
                continue
            path, offset = places[address]
            if path not in files:
                files[path] = _file_bytes(path, writable = True)
            key = (address, tensor.dtype, tuple(tensor.shape))
            if key not in made:
                made[key] = _like(files[path], offset, tensor)
            _put(table, name, tensor, made[key])


def _read_only_view(tensor: Any, maps: list, files: dict) -> Optional[tuple[Any, str, int]]:
    import torch

    size = tensor.numel() * tensor.element_size()
    if not size or not tensor.is_contiguous():
        return None
    address = int(tensor.data_ptr())
    found = next((m for m in maps if m.base <= address < m.base + m.size), None)
    if found is None:
        found = _windows_mapping(address)
        if found is None:
            return None
        maps.append(found)
    offset = address - found.base
    if any(start < address + size and address < end for start, end in found.written):
        return None
    if found.path not in files:
        files[found.path] = _file_bytes(found.path)
    whole = files[found.path]
    if -(-whole.numel() // _PAGE) * _PAGE != found.size or offset % tensor.element_size():
        return None
    view = _like(whole, offset, tensor)
    old = tensor.detach().reshape(-1).view(torch.uint8)
    new = view.reshape(-1).view(torch.uint8)
    edge = min(_SAMPLE_BYTES, size)
    if not (torch.equal(old[:edge], new[:edge]) and torch.equal(old[-edge:], new[-edge:])):
        return None  # the path leads to another file by now
    return view, found.path, offset


class _LinuxFileMappings:
    """Which tensors lie in a mapped file, by address: their memory may differ from the file (private changes)."""

    def __init__(self) -> None:
        self._maps: list[tuple[int, int]] = []
        with open("/proc/self/maps", encoding = "utf-8", errors = "replace") as lines:
            for line in lines:
                fields = line.split(None, 5)
                if len(fields) == 6 and fields[4] != "0":
                    start, end = fields[0].split("-")
                    self._maps.append((int(start, 16), int(end, 16)))
        self._maps.sort()

    def holds(self, tensor: Any) -> bool:
        address = int(tensor.data_ptr())
        at = bisect_right(self._maps, (address, sys.maxsize)) - 1
        return at >= 0 and address < self._maps[at][1]

    def close(self) -> None:
        self._maps = []


def file_mappings(sources: Iterable[Any]) -> Any:
    if not sys.platform.startswith("linux"):
        return mapped_file_reader(sources)
    try:
        return _LinuxFileMappings()
    except Exception:
        return None


def mapped_file_reader(sources: Iterable[Any]) -> Optional[MappedFileReader]:
    if not mapped_file_read_enabled():
        return None
    try:
        return MappedFileReader(sources) or None
    except Exception:  # noqa: BLE001 - the copies work without it
        return None
