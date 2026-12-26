# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Parallel text encoder, denoiser and VAE fetch."""

from __future__ import annotations

import contextvars
import os
import threading
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from typing import Callable, Optional, Sequence, TypeVar

T = TypeVar("T")

WORKERS_ENV = "UNSLOTH_DIFFUSION_DOWNLOAD_WORKERS"
DEFAULT_WORKERS = 3
MAX_WORKERS = 8
_POLL_SECONDS = 0.2


def _requested_workers() -> tuple[int, bool]:
    raw = (os.environ.get(WORKERS_ENV) or "").strip()
    if raw:
        try:
            value = int(raw)
        except ValueError:
            value = 0
        if value >= 1:
            return min(value, MAX_WORKERS), True
    return DEFAULT_WORKERS, False


def download_workers(n_files: int) -> int:
    if n_files <= 1:
        return 1
    workers, explicit = _requested_workers()
    workers = min(workers, n_files)
    if workers > 1 and not explicit:
        try:
            from utils.hf_cache_settings import get_hf_cache_paths
            from utils.hf_xet_fallback import xet_parallel_workers
            workers = xet_parallel_workers(workers, str(get_hf_cache_paths().hub_cache))
        except Exception:  # noqa: BLE001 - a RAM probe must not break a load; serial is today's path
            workers = 1
    return max(1, workers)


def run_downloads(
    tasks: Sequence[Callable[[threading.Event], T]],
    *,
    cancel: threading.Event,
    cancelled: Callable[[], BaseException],
    workers: Optional[int] = None,
) -> list[T]:
    if workers is None:
        workers = download_workers(len(tasks))
    if workers <= 1 or len(tasks) <= 1:
        results: list[T] = []
        for task in tasks:
            if cancel.is_set():
                raise cancelled()
            results.append(task(cancel))
        return results

    # Its own event, so an error stops siblings without marking the load cancelled.
    stop = threading.Event()
    lock = threading.Lock()
    errors: list[BaseException] = []

    def _guarded(task: Callable[[threading.Event], T]) -> T:
        if stop.is_set() or cancel.is_set():
            raise cancelled()
        try:
            return task(stop)
        except BaseException as exc:
            with lock:
                if not stop.is_set():
                    errors.append(exc)
                stop.set()
            raise

    pool = ThreadPoolExecutor(
        max_workers = min(workers, len(tasks)), thread_name_prefix = "diffusion-download"
    )
    futures = []
    try:
        # ContextVars such as the account must follow each download.
        futures = [pool.submit(contextvars.copy_context().run, _guarded, task) for task in tasks]
        pending = set(futures)
        while pending and not stop.is_set():
            if cancel.is_set():
                stop.set()
                break
            _done, pending = wait(pending, timeout = _POLL_SECONDS, return_when = FIRST_EXCEPTION)
    finally:
        if stop.is_set() or any(not f.done() for f in futures):
            stop.set()
            for future in futures:
                future.cancel()
        # Once this returns, nothing of this load may still write the cache.
        pool.shutdown(wait = True)
    if errors:
        raise errors[0]
    if any(f.cancelled() or f.exception() is not None for f in futures):
        raise cancelled()
    return [future.result() for future in futures]
