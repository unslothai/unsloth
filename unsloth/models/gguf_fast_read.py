# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Read GGUF tensors with several threads.

transformers copies each tensor out of a memory map on one thread, which faults the file in page by page: about 0.5 GB/s
on an NVMe drive that reads 8 GB/s, also when the file is already cached. Here the same bytes are read into a new buffer
in blocks by a few threads. Small tensors and anything unusual take the stock copy, and so does any failed read.
UNSLOTH_GGUF_PARALLEL_READ=0 turns it off."""

import functools
import mmap
import os
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

__all__ = ["install_parallel_gguf_reads", "read_mapped_bytes"]

_BLOCK = 4 << 20
_MIN_BYTES = 2 * _BLOCK
_THREADS = 8
_LOCK = threading.Lock()
_POOL = []


def _enabled():
    value = os.environ.get("UNSLOTH_GGUF_PARALLEL_READ", "1").strip().lower()
    return value not in ("0", "off", "false", "no")


def _pool():
    with _LOCK:
        if not _POOL or _POOL[0] != os.getpid():  # a forked child has no threads
            threads = min(_THREADS, os.cpu_count() or 1)
            _POOL[:] = [os.getpid(), ThreadPoolExecutor(threads, "unsloth_gguf_read")]
        return _POOL[1]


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
    path = getattr(root, "filename", None)
    return None if path is None else (path, int(root.offset) + _address(view) - _address(root))


def read_mapped_bytes(view):
    """A new uint8 tensor with the bytes of `view`, or None when it should be copied the stock way."""
    size = int(view.size)
    where = _file_range(view) if size >= _MIN_BYTES else None
    if where is None:
        return None
    path, start = where
    out = torch.empty(size, dtype = torch.uint8)
    target = memoryview(out.numpy())

    def read(begin):
        end = min(begin + _BLOCK, size)
        with open(path, "rb", buffering = 0) as file:
            file.seek(start + begin)
            while begin < end:
                count = file.readinto(target[begin:end])
                if not count:
                    raise EOFError(f"{path} ends early")
                begin += count

    try:
        for _ in _pool().map(read, range(0, size, _BLOCK)):
            pass
    except (OSError, EOFError, RuntimeError):
        return None
    return out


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
        raw = read_mapped_bytes(self.data) if _enabled() else None
        if raw is None:
            return original(self, index)
        if self.ggml_type in dtypes:
            raw = raw.view(dtypes[self.ggml_type])
        return raw.reshape(self.shape)

    __getitem__._unsloth_parallel_read = True
    tensor_class.__getitem__ = __getitem__
    return True
