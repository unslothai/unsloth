# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Bounded parallel fetch of the files one image load needs (denoiser, text encoders, VAE, configs).

Each file is still one download (its own Xet / HTTP child under the shared fallback); a few run side by side so a
small file is not queued behind a multi-GB encoder and per-connection caps overlap. ``UNSLOTH_DIFFUSION_DOWNLOAD_WORKERS``
sets the count; ``1`` is the serial loop."""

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
# How often the waiting thread forwards the load's cancel to the running downloads.
_POLL_SECONDS = 0.2


def _requested_workers() -> tuple[int, bool]:
    """(count, set by the user); junk or < 1 falls back to the default."""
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
    """Concurrent downloads for ``n_files``. The default is also held to what free RAM fits: every worker's full Xet
    buffer plus the zoo's Xet RAM floor (``xet_parallel_workers``); an explicit env value is taken as asked."""
    if n_files <= 1:
        return 1
    workers, explicit = _requested_workers()
    workers = min(workers, n_files)
    if workers > 1 and not explicit:
        try:
            from utils.hf_cache_settings import get_hf_cache_paths
            from utils.hf_xet_fallback import xet_parallel_workers

            # The cache root the files land in: the zoo sizes the buffer against its free disk too.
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
    """Runs ``tasks`` (each takes the cancel event to hand its download) and returns their results in order.

    ``workers <= 1`` is the serial loop: ``cancel`` checked before each task, the first error raised. In parallel each
    task checks the cancel event before it starts; the first error (or the load's cancel) cancels queued tasks and
    stops running ones through their event, every task is waited for, then that same exception is raised."""
    if workers is None:
        workers = download_workers(len(tasks))
    if workers <= 1 or len(tasks) <= 1:
        results: list[T] = []
        for task in tasks:
            if cancel.is_set():
                raise cancelled()
            results.append(task(cancel))
        return results

    # Its own event, so an error can stop sibling downloads without marking the load cancelled.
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
                # The first failure is the cause; what fails after the stop is its echo.
                if not stop.is_set():
                    errors.append(exc)
                # Set here, not by the waiting thread: this worker must not start a queued file first.
                stop.set()
            raise

    pool = ThreadPoolExecutor(
        max_workers = min(workers, len(tasks)), thread_name_prefix = "diffusion-download"
    )
    futures = []
    try:
        # One context copy per task: the account and other ContextVars follow each download onto its thread.
        futures = [pool.submit(contextvars.copy_context().run, _guarded, task) for task in tasks]
        pending = set(futures)
        while pending and not stop.is_set():
            if cancel.is_set():
                stop.set()
                break
            _done, pending = wait(pending, timeout = _POLL_SECONDS, return_when = FIRST_EXCEPTION)
    finally:
        if stop.is_set() or any(not f.done() for f in futures):
            # An error, the load's cancel, or this thread interrupted: queued files never start, running ones stop.
            stop.set()
            for future in futures:
                future.cancel()
        # Wait out running downloads: once this returns, nothing of this load is still writing the cache.
        pool.shutdown(wait = True)
    if errors:
        raise errors[0]
    if any(f.cancelled() or f.exception() is not None for f in futures):
        raise cancelled()
    return [future.result() for future in futures]
