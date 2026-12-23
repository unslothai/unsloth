# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Fill the page-locked copy of a mapped weight with plain reads of its file instead of page faults.

Copying out of a file mapping reads a cold disk one fault at a time: an LTX-2.5 GGUF came in at 115 to 128 MiB/s from
a disk that gives one plain reader 460 to 516. Only bytes that are still the file's are read this way; a weight that was
written since it was mapped, one that is already in the page cache, or anything unknown is copied as before."""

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
_LOOK_BYTES = 1 << 20
# Above this the copy out of the mapping stays: 8 threads faulting an NVMe disk are as fast as plain reads or faster.
_FAST_ENOUGH_BPS = 1 << 30
# 0 = the copy out of the mapping, else plain reads by so many threads at once: one is best on a disk that seeks or is
# throttled, more on a network disk. Each is measured over this much, the fastest one reads the rest.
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
    """Picks the way to read a cold file. ``with pace.turn() as way`` runs one read; ``pace.count`` its bytes. Only time in
    which something is read counts, and a way ends its measurement with every read that began in it. The chosen one is
    watched: a disk can be fast for the part it has just read and slow for the rest."""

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
    """``fill(dst, src)`` puts the file's bytes of the mapped host tensor ``src`` into ``dst``; False: copy it as before.
    The mappings are read once, so make one after the weights are in place and keep it no longer than they are."""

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

    def _source(self, src: Any) -> Optional[tuple]:
        """``(address, bytes, file offset, path, inode)`` of a contiguous tensor that lies in one file mapping."""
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
        """About how many bytes are not in the page cache. One page of every MiB is asked: every page would cost a warm
        start a tenth of its copy, and a wrong guess only picks the slower way."""
        vector = self._vector()
        asked = missing = 0
        for at in range(start, start + size, _LOOK_BYTES):
            if self._mincore(at & -self._page, 1, vector) != 0:
                return 0  # unknown: the copy
            asked += 1
            missing += not vector[0] & 1
        return size * missing // asked

    def _file(self, path: str, inode: int) -> Optional[Any]:
        # One handle per thread: the kernel's read-ahead follows a handle, not a reader.
        mine = getattr(self._local, "files", None)
        if mine is None:
            mine = self._local.files = {}
        if path not in mine:
            handle = open(path, "rb", buffering = 0)  # noqa: SIM115 - closed in close()
            with self._lock:
                self._files.append(handle)
            # replaced on disk since it was mapped: the mapping is the only true copy
            mine[path] = handle if os.fstat(handle.fileno()).st_ino == inode else None
        return mine[path]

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

    def wants(self, src: Any) -> bool:
        """Whether ``src`` is cold and this disk is better read from the file."""
        if not self._maps or self.pace.keeps_mapping:
            return False
        try:
            found = self._source(src)
            return found is not None and self._missing(*found[:2]) > 0
        except Exception:  # noqa: BLE001 - unknown: the copy
            return False

    def copy(self, src: Any) -> Optional[Any]:
        """A plain host copy of ``src``, or None: copy it as before."""
        import torch

        if not self.wants(src):
            return None
        out = torch.empty(src.shape, dtype = src.dtype)
        return out if self.fill(out, src) else None

    def close(self) -> None:
        with self._lock:
            files, self._files = self._files, []
            pagemap, self._pagemap = self._pagemap, None
            self._maps = []
        for handle in files:
            handle.close()
        if pagemap is not None:
            os.close(pagemap)


def pinned_file_reader(
    sources: Iterable[Any], pace: Optional[_Pace] = None
) -> Optional[PinnedFileReader]:
    """A reader when one of ``sources`` lies in a mapped file, else None (also when off, or not on Linux). ``pace``: what
    an earlier one learned about the disk."""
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
