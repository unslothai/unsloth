# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GGUF weights on Windows: read by several threads, as copying them out of a mapping takes one thread 0.5 s per GB."""

from __future__ import annotations

import os
import sys
import threading
import time
from typing import Any, Iterable, Optional

from loggers import get_logger

GGUF_READ_THREADS_ENV = "UNSLOTH_DIFFUSION_GGUF_READ_THREADS"
_CHUNK_BYTES = 8 << 20
_MAX_THREADS = 8
_MAX_SET_THREADS = 64
_STOP_POLL_S = 0.05

logger = get_logger(__name__)


def read_threads(path: Any) -> int:
    """0: the reader's own copies. Hard disks, USB and network drives get one thread: several would seek."""
    if sys.platform != "win32":
        return 0
    raw = (os.environ.get(GGUF_READ_THREADS_ENV) or "").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return 0
    if raw.isdecimal():
        return min(_MAX_SET_THREADS, int(raw))
    from .page_read_ahead import _drive_is_fast

    return min(_MAX_THREADS, os.cpu_count() or 1) if _drive_is_fast(os.path.realpath(path)) else 1


def _address(array: Any) -> int:
    return int(array.__array_interface__["data"][0])


def _jobs(reader: Any, tensors: list, arrays: list) -> list[tuple[int, memoryview]]:
    import numpy as np

    base = _address(reader.data)
    jobs = []
    for tensor, array in zip(tensors, arrays):
        start = _address(tensor.data) - base
        view = memoryview(array.reshape(-1).view(np.uint8))
        at = 0
        while at < len(view):
            size = min(_CHUNK_BYTES - (start + at) % _CHUNK_BYTES, len(view) - at)
            jobs.append((start + at, view[at : at + size]))
            at += size
    jobs.sort(key = lambda job: job[0])
    return jobs


def _read(path: str, jobs: Iterable, before_each: Any) -> None:
    from .diffusion_fast_load import read_exactly
    with open(path, "rb", buffering = 0) as handle:
        for offset, view in jobs:
            if before_each():
                return
            read_exactly(handle, offset, view)


def _read_on(threads: int, path: str, jobs: list) -> None:
    from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait

    from .diffusion_load_stop import raise_if_load_stopped

    if threads == 1:
        return _read(path, jobs, raise_if_load_stopped)
    ended = threading.Event()
    todo = iter(jobs)  # shared: each thread takes the next chunk
    with ThreadPoolExecutor(threads, thread_name_prefix = "unsloth-gguf-read") as pool:
        try:
            running = {pool.submit(_read, path, todo, ended.is_set) for _ in range(threads)}
            while running:
                done, running = wait(running, timeout = _STOP_POLL_S, return_when = FIRST_EXCEPTION)
                for future in done:
                    future.result()
                raise_if_load_stopped()
        finally:
            ended.set()


def read_arrays(
    path: Any,
    reader: Any,
    tensors: Optional[list] = None,
) -> Optional[list]:
    """An owned array per tensor of the reader, equal to ``tensor.data.copy()``; None: copy them yourself."""
    import numpy as np

    threads = read_threads(path)
    if not threads:
        return None
    path = str(path)
    tensors = list(reader.tensors if tensors is None else tensors)
    start = time.perf_counter()
    arrays = [np.empty(tensor.data.shape, dtype = tensor.data.dtype) for tensor in tensors]
    jobs = _jobs(reader, tensors, arrays)
    threads = max(1, min(threads, len(jobs)))
    _read_on(threads, path, jobs)
    logger.info(
        "diffusion.gguf: %.1f GiB of %s read into RAM in %.1f s on %d thread(s)",
        sum(array.nbytes for array in arrays) / 2**30,
        os.path.basename(path),
        time.perf_counter() - start,
        threads,
    )
    return arrays
