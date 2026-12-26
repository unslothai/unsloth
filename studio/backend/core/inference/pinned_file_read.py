# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Plain reads of a cold mapped weight's file instead of page faults: 460 to 516 MiB/s against 115 to 128 on an LTX-2.5 GGUF."""

from __future__ import annotations

import contextlib
import os
import sys
import threading
import time
from typing import Any, Iterable, Iterator, Optional

PIN_FILE_READ_ENV = "UNSLOTH_DIFFUSION_PIN_FILE_READ"
_BLOCK_BYTES = 8 << 20
_MIN_BYTES = 256 << 10
_DIRECT_ALIGN = 4096
_LOOK_BYTES = 1 << 20
# Above this the copy out of the mapping stays: NVMe faults with 8 threads are as fast as plain reads.
_FAST_ENOUGH_BPS = 1 << 30
# 0 = the copy out of the mapping, else plain reads by that many threads at once.
_WAYS = (0, 1, 4)
_PROBE_BYTES = 256 << 20
_PROBE_S = 1.5
_GAIN = 1.1
_MEASURE_AGAIN = 3


def pin_file_read_enabled() -> bool:
    raw = (os.environ.get(PIN_FILE_READ_ENV) or "").strip().lower()
    if raw in ("0", "off", "false", "no") or not sys.platform.startswith("linux"):
        return False
    import torch

    from .rocm_bf16 import is_rocm_torch

    return not is_rocm_torch(torch)


class _Pace:
    """Picks the way to read a cold file and keeps watching it: ``with pace.turn() as way`` runs one read, ``pace.count`` its bytes."""

    def __init__(
        self,
        ways: tuple = _WAYS,
        clock: Any = time.perf_counter,
    ) -> None:
        self._cond = threading.Condition()
        self._clock = clock
        self._ways = ways
        self._left = list(ways[1:])
        self._again = _MEASURE_AGAIN
        self.way = ways[0]
        self.rates: dict = {}
        self._active = 0
        self._draining = False
        self._bytes = 0
        self._busy = 0.0
        self._began = 0.0

    @contextlib.contextmanager
    def turn(self) -> Iterator[int]:
        with self._cond:
            while self._draining or (self.way and self._active >= self.way):
                self._cond.wait()
            if not self._active:
                self._began = self._clock()
            self._active += 1
            way = self.way
        try:
            yield way
        finally:
            with self._cond:
                self._active -= 1
                if not self._active:
                    self._busy += self._clock() - self._began
                    if self._draining:
                        self._next()
                self._cond.notify_all()

    def count(self, nbytes: int) -> None:
        with self._cond:
            self._bytes += nbytes
            if self._draining:
                return
            busy = self._busy + self._clock() - self._began
            if not self._settled:
                self._draining = self._bytes >= _PROBE_BYTES or busy >= _PROBE_S
            elif self._bytes >= 2 * _PROBE_BYTES or busy >= 2 * _PROBE_S:
                rate = self._bytes / max(busy, 1e-6)
                if self._again and rate < min(self.rates[self.way] / 2, _FAST_ENOUGH_BPS):
                    self._again -= 1
                    self.rates = {}
                    self._left = [way for way in self._ways if way != self.way]
                    self._draining = True
                else:
                    self._bytes, self._busy, self._began = 0, 0.0, self._clock()

    @property
    def _settled(self) -> bool:
        return not self._left and self.way in self.rates

    @property
    def keeps_mapping(self) -> bool:
        return not self.way and self._settled

    def _next(self) -> None:
        rate = self.rates[self.way] = self._bytes / max(self._busy, 1e-6)
        if self.way == 0 and rate >= _FAST_ENOUGH_BPS:
            self._left = []
        if self._left:
            self.way = self._left.pop(0)
        else:
            best = max(self.rates, key = self.rates.get)
            # the first way measured keeps its place unless another is clearly faster
            first = next(iter(self.rates))
            self.way = best if self.rates[best] > self.rates[first] * _GAIN else first
        self._draining, self._bytes, self._busy = False, 0, 0.0

    def __str__(self) -> str:
        names = {0: "mapped"}
        rates = ", ".join(
            "%s %d MiB/s" % (names.get(way, f"{way} at once"), rate / 2**20)
            for way, rate in self.rates.items()
        )
        return f"{rates}; measured again {_MEASURE_AGAIN - self._again} times"


class PinnedFileReader:
    """``fill(dst, src)`` puts the file's bytes of mapped ``src`` into ``dst``, or returns False. The mappings are read once: build it after the weights are in place and drop it before they go."""

    def __init__(self, pace: Optional[_Pace] = None) -> None:
        import ctypes

        from .diffusion_fast_load import _mincore
        from .rocm_shared_mapping import _dirty_ranges, _private_file_maps

        self._maps = _private_file_maps()
        self._pagemap: Optional[int] = None
        self._dirty: Optional[list] = None
        self._local = threading.local()
        self._lock = threading.Lock()
        self._files: list = []
        self.pace = pace or _Pace()
        self._vector = ctypes.c_ubyte * 1
        self._page = os.sysconf("SC_PAGE_SIZE")
        self._mincore = _mincore()
        self.read_bytes = 0
        if self._maps:
            try:
                self._pagemap = os.open("/proc/self/pagemap", os.O_RDONLY)
            except OSError:
                # tools.py makes pagemap unreadable; smaps then says which mappings were written.
                self._dirty = _dirty_ranges()

    def look_again(self) -> None:
        """Before a round of ``fill_direct``: without pagemap, which mappings were written is only as new as this."""
        from .rocm_shared_mapping import _dirty_ranges
        if self._maps and self._pagemap is None:
            self._dirty = _dirty_ranges()

    def _source(self, src: Any) -> Optional[tuple]:
        from .rocm_shared_mapping import _find

        if src.device.type != "cpu" or not src.is_contiguous() or src.is_conj() or src.is_neg():
            return None
        size = int(src.numel()) * int(src.element_size())
        start = int(src.data_ptr())
        entry = _find(self._maps, start, start + size) if size >= _MIN_BYTES else None
        if entry is None:
            return None
        low, _high, offset, path, inode = entry
        return start, size, offset + start - low, path, inode

    def _unwritten(self, start: int, size: int) -> bool:
        from .rocm_shared_mapping import _overlaps, _pages_clean
        if self._pagemap is not None:
            return _pages_clean(self._pagemap, start, start + size)
        return self._dirty is not None and not _overlaps(self._dirty, start, start + size)

    def _missing(self, start: int, size: int) -> int:
        """About how many bytes are not cached: one page per MiB is asked, as every page would cost a warm start a tenth of its copy."""
        vector = self._vector()
        asked = missing = 0
        for at in range(start, start + size, _LOOK_BYTES):
            if self._mincore(at & -self._page, 1, vector) != 0:
                return 0
            asked += 1
            missing += not vector[0] & 1
        return size * missing // asked

    def _file(
        self,
        path: str,
        inode: int,
        flags: int = 0,
    ) -> Optional[Any]:
        # One handle per thread: the kernel's read-ahead follows a handle, not a reader.
        mine = getattr(self._local, "files", None)
        if mine is None:
            mine = self._local.files = {}
        key = (path, flags) if flags else path
        if key not in mine:
            mine[key] = None
            handle = open(  # noqa: SIM115 - closed in close()
                path, "rb", buffering = 0, opener = lambda name, mode: os.open(name, mode | flags)
            )
            with self._lock:
                self._files.append(handle)
            # replaced on disk since it was mapped: the mapping is the only true copy
            mine[key] = handle if os.fstat(handle.fileno()).st_ino == inode else None
        return mine[key]

    def fill(self, dst: Any, src: Any) -> bool:
        if not self._maps:
            return False
        try:
            found = self._source(src)
            missing = self._missing(*found[:2]) if found is not None else 0
            if not missing or not self._unwritten(*found[:2]):
                return False
            start, size, offset, path, inode = found
            handle = self._file(path, inode)
            if handle is None:
                return False
            import torch

            from .diffusion_fast_load import read_exactly

            target = dst.reshape(-1).view(torch.uint8)
            source = src.reshape(-1).view(torch.uint8)
            if target.numel() != size:
                return False
            with self.pace.turn() as way:
                if not way:
                    target.copy_(source)
                    self.pace.count(missing)
                    return True
                view = memoryview(target.numpy())
                for at in range(0, size, _BLOCK_BYTES):
                    want = min(_BLOCK_BYTES, size - at)
                    if not self._missing(start + at, want):
                        target[at : at + want].copy_(source[at : at + want])
                        continue
                    read_exactly(handle, offset + at, view[at : at + want])
                    # smaps was read once: only the bytes themselves show a write since then
                    if self._pagemap is None and not torch.equal(
                        target[at : at + want], source[at : at + want]
                    ):
                        return False
                    self.pace.count(want)
                    with self._lock:
                        self.read_bytes += want
            return self._pagemap is None or self._unwritten(start, size)
        except Exception:  # noqa: BLE001 - the copy out of the mapping works without any of this
            return False

    def reads_direct(self, src: Any) -> bool:
        """Whether the file system of ``src``'s file takes reads past the page cache."""
        import mmap

        found = self._source(src)
        if found is None:
            return False
        with contextlib.closing(mmap.mmap(-1, _DIRECT_ALIGN)) as page, memoryview(page) as view:
            _start, _size, offset, path, inode = found
            return self._read_direct(path, inode, offset & -_DIRECT_ALIGN, view, 1)

    def _read_direct(self, path: str, inode: int, offset: int, view: memoryview, need: int) -> bool:
        try:
            handle = self._file(path, inode, os.O_DIRECT)
            if handle is None:
                return False
            handle.seek(offset)
            return (handle.readinto(view) or 0) >= need
        except OSError:  # a file system without direct reads
            return False

    def fill_direct(self, room: Any, src: Any) -> Optional[int]:
        """``fill`` past the page cache, for weights that do not stay in it. ``room``: page-aligned, two pages longer
        than ``src``. Returns where in ``room`` the bytes start, None for the copy out of the mapping."""
        try:
            found = self._source(src)
            missing = self._missing(*found[:2]) if found is not None else 0
            if not missing or not self._unwritten(*found[:2]):
                return None
            from .diffusion_fast_load import read_exactly

            start, size, offset, path, inode = found
            skip = offset % _DIRECT_ALIGN
            whole = -(-(skip + size) // _DIRECT_ALIGN) * _DIRECT_ALIGN
            with self.pace.turn() as way:
                if not way:
                    room[:size].copy_(src)
                    self.pace.count(missing)
                    return 0
                view = memoryview(room.numpy())
                if not self._read_direct(path, inode, offset - skip, view[:whole], skip + size):
                    handle = self._file(path, inode)
                    if handle is None:
                        return None
                    read_exactly(handle, offset, view[skip : skip + size])
                self.pace.count(size)
                with self._lock:
                    self.read_bytes += size
            # Comparing as fill does would fault every page in: without pagemap ``look_again`` has to do.
            return skip if self._pagemap is None or self._unwritten(start, size) else None
        except Exception:  # noqa: BLE001 - the copy out of the mapping works without any of this
            return None

    def mapped(self, src: Any) -> bool:
        return self._source(src) is not None

    def wants(self, src: Any) -> bool:
        if not self._maps or self.pace.keeps_mapping:
            return False
        try:
            found = self._source(src)
            return found is not None and self._missing(*found[:2]) > 0
        except Exception:  # noqa: BLE001 - unknown: the copy
            return False

    def copy(self, src: Any) -> Optional[Any]:
        import torch

        if not self.wants(src):
            return None
        out = torch.empty(src.shape, dtype = src.dtype)
        return out if self.fill(out, src) else None

    def close_files(self) -> None:
        """Once the threads that read have ended: their handles, which no later thread takes over."""
        with self._lock:
            files, self._files = self._files, []
            self._local = threading.local()
        for handle in files:
            handle.close()

    def close(self) -> None:
        self.close_files()
        with self._lock:
            pagemap, self._pagemap = self._pagemap, None
            self._maps = []
        if pagemap is not None:
            os.close(pagemap)


def pinned_file_reader(
    sources: Iterable[Any], pace: Optional[_Pace] = None
) -> Optional[PinnedFileReader]:
    if not pin_file_read_enabled():
        return None
    reader = None
    try:
        from .diffusion_pinned_arena import _plain_leaves
        reader = PinnedFileReader(pace)
        if any(reader._source(leaf) for src in sources for leaf in _plain_leaves(src)):
            return reader
    except Exception:  # noqa: BLE001 - the copies work without it
        pass
    if reader is not None:
        reader.close()
    return None
