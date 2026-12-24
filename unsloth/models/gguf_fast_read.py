# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Read GGUF tensors with several threads: transformers' own copy faults a memory map in page by page, ~0.5 GB/s.

A hard disk or a network drive may prefer one thread, so the first pieces of a file system are timed both ways. Small
tensors, anything unusual and any failed read take the stock copy. UNSLOTH_GGUF_PARALLEL_READ=0 turns it off."""

import functools
import mmap
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait

import numpy as np
import torch

__all__ = ["install_parallel_gguf_reads", "read_mapped_bytes"]

_BLOCK = 4 << 20
_MIN_BYTES = 2 * _BLOCK
_SAMPLE = 64
_THREADS = 8
_PIECE = 32 << 20  # read with one thread count, and timed
_TRIAL_BYTES = 64 << 20  # per thread count, before the choice
_TRIAL_EVERY = 8 << 30
_LOCK = threading.Lock()
_POOL = []
_CHOICES = {}  # file system -> _ThreadChoice


def _enabled():
    value = os.environ.get("UNSLOTH_GGUF_PARALLEL_READ", "1").strip().lower()
    return value not in ("0", "off", "false", "no")


def _pool():
    with _LOCK:
        if not _POOL or _POOL[0] != os.getpid():  # a forked child has no threads
            threads = max(2, min(_THREADS, os.cpu_count() or 1))
            _POOL[:] = [os.getpid(), ThreadPoolExecutor(threads, "unsloth_gguf_read")]
        return _POOL[1]


class _ThreadChoice:
    """1 or `threads` readers, whichever read this file system faster lately."""

    def __init__(self, threads):
        self.threads = threads
        self._start_trial()

    def _start_trial(self):
        self.best, self.since = None, 0
        self.seen = {self.threads: [0, 0.0], 1: [0, 0.0]}

    def next(self):
        return self.best or min(self.seen, key = lambda n: self.seen[n][0])

    def record(self, threads, nbytes, seconds):
        with _LOCK:
            if self.best is not None:
                self.since += nbytes
                if self.since >= _TRIAL_EVERY:
                    self._start_trial()
                return
            total = self.seen[threads]
            total[0] += nbytes
            total[1] += seconds
            if min(n for n, _ in self.seen.values()) >= _TRIAL_BYTES:
                one, many = (
                    self.seen[n][0] / max(self.seen[n][1], 1e-9) for n in (1, self.threads)
                )
                self.best = 1 if one > many else self.threads


def _choice_for(path):
    device = os.stat(path).st_dev
    with _LOCK:
        if device not in _CHOICES:
            _CHOICES[device] = _ThreadChoice(max(2, min(_THREADS, os.cpu_count() or 1)))
        return _CHOICES[device]


def _address(array):
    return array.__array_interface__["data"][0]


def _file_range(view):
    """(path, offset) of a contiguous uint8 slice of a memory mapped file, else None."""
    if not isinstance(view, np.memmap) or view.dtype != np.uint8 or view.ndim != 1:
        return None
    if view.size and view.strides != (1,):
        return None
    root = view
    while isinstance(root.base, np.ndarray):
        root = root.base
    if not isinstance(root, np.memmap) or not isinstance(root.base, mmap.mmap):
        return None
    if root.mode != "r":  # a private map may hold edits the file lacks
        return None
    path = getattr(root, "filename", None)
    return None if path is None else (path, int(root.offset) + _address(view) - _address(root))


def read_mapped_bytes(view):
    """A new uint8 tensor with the bytes of `view`, or None when it should be copied the stock way."""
    try:
        return _read_mapped_bytes(view)
    except Exception:
        return None


def _read_mapped_bytes(view):
    where = _file_range(view)
    size = 0 if where is None else int(view.size)
    if size < _MIN_BYTES:
        return None
    path, start = where
    out = torch.empty(size, dtype = torch.uint8)
    array = out.numpy()
    target = memoryview(array)
    choice = _choice_for(path)
    for begin in range(0, size, _PIECE):
        piece = target[begin : begin + _PIECE]
        threads = choice.next()
        started = time.perf_counter()
        _read_piece(path, start + begin, piece, threads)
        choice.record(threads, len(piece), time.perf_counter() - started)
        if not _same_samples(array, view, begin, begin + len(piece)):
            return None
    return out


def _same_samples(array, view, begin, end):
    """Whether the path still names the mapped file: it may have been replaced since."""
    return all(
        np.array_equal(array[at : at + _SAMPLE], view[at : at + _SAMPLE])
        for at in (*range(begin, end, _BLOCK), end - _SAMPLE)
    )


def _read_block(path, offset, target):
    done = 0
    with open(path, "rb", buffering = 0) as file:
        file.seek(offset)
        while done < len(target):
            count = file.readinto(target[done:])
            if not count:
                raise EOFError(f"{path} ends early")
            done += count


def _read_piece(path, offset, target, threads):
    if threads == 1:
        return _read_block(path, offset, target)
    reads = [
        _pool().submit(_read_block, path, offset + begin, target[begin : begin + _BLOCK])
        for begin in range(0, len(target), _BLOCK)
    ]
    wait(reads)  # none may still write into the buffer when it is dropped
    for read in reads:
        read.result()


def install_parallel_gguf_reads(reader_module):
    """Patch transformers' LazyGgufTensor (>= 5.18). Idempotent; returns whether it is installed."""
    tensor_class = getattr(reader_module, "LazyGgufTensor", None)
    dtypes = getattr(reader_module, "_TORCH_DTYPE", None)
    original = getattr(tensor_class, "__getitem__", None)
    if original is None or not isinstance(dtypes, dict):
        return False
    if getattr(original, "_unsloth_parallel_read", False):
        return True

    @functools.wraps(original)
    def __getitem__(self, index):
        raw = read_mapped_bytes(self.data) if index is Ellipsis and _enabled() else None
        if raw is None:
            return original(self, index)
        if self.ggml_type in dtypes:
            raw = raw.view(dtypes[self.ggml_type])
        return raw.reshape(self.shape)

    __getitem__._unsloth_parallel_read = True
    tensor_class.__getitem__ = __getitem__
    return True
