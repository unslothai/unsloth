# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Hashes a downloaded GGUF model in the background, so its first load need not read it all."""

from __future__ import annotations

import os
import sys
import threading
from collections import deque
from typing import Optional

from loggers import get_logger

logger = get_logger(__name__)

_lock = threading.Lock()


class _Job:
    def __init__(self, repo_id: str, variant: str, hub_cache: Optional[str]) -> None:
        self.repo_id = repo_id
        self.variant = variant
        self.hub_cache = hub_cache
        self.stop = threading.Event()
        self.ended = threading.Event()


_jobs: deque[_Job] = deque()  # the first one is being read


def digest_download_soon(repo_id: str, variant: Optional[str], hub_cache: Optional[str]) -> None:
    # "@" names the files of an image or audio page, which load_model never checks.
    if not repo_id or not variant or variant.startswith("@"):
        return
    with _lock:
        _jobs.append(_Job(repo_id, variant, hub_cache))
        if len(_jobs) > 1:
            return
    try:
        threading.Thread(target = _work, name = "download-digests", daemon = True).start()
    except RuntimeError:
        with _lock:
            _jobs.clear()


def stop_digests(
    repo_id: Optional[str] = None,
    variant: Optional[str] = None,
    wait: bool = True,
) -> None:
    """Windows cannot remove a folder while a file in it is open, so wait for the block being read."""
    with _lock:
        jobs = [
            job
            for job in _jobs
            if (repo_id is None or job.repo_id.lower() == repo_id.strip().lower())
            and (not variant or job.variant.lower() == variant.strip().lower())
        ]
        for job in jobs:
            job.stop.set()
        running = _jobs[0] if _jobs and _jobs[0] in jobs else None
    if wait and running is not None and os.name == "nt":
        running.ended.wait(1)


def _work() -> None:
    while True:
        with _lock:
            if not _jobs:
                return
            job = _jobs[0]
        try:
            _digest(job)
        except Exception as exc:  # noqa: BLE001 - the load hashes what is missing here
            logger.debug("could not hash %s [%s]: %s", job.repo_id, job.variant, exc)
        finally:
            with _lock:
                _jobs.popleft()
            job.ended.set()


def _busy() -> bool:
    """A chat, training, a model load or an image or video job goes first. Only asks modules already imported."""
    from core.inference import page_read_ahead

    if page_read_ahead._busy():
        return True
    media = sys.modules.get("core.inference.diffusion_gc_settle")
    return media is not None and (media.work_in_flight() > 0 or media._busy())


def _digest(job: _Job) -> None:
    from core.inference.page_read_ahead import _lowest_priority
    from hub.utils.download_manifest import expected_path_is_safe, read_manifest
    from hub.utils.snapshot_reuse import digest_in_background, digest_kind, repo_cache_dir

    if job.stop.is_set():
        return
    record = read_manifest("model", job.repo_id, job.variant, hub_cache = job.hub_cache)
    if record is None or not record.commit_hash:
        return
    _lowest_priority()  # of this thread
    snapshot = repo_cache_dir("model", job.repo_id, job.hub_cache) / "snapshots"
    for item in record.expected_files:
        if (
            digest_kind(item.sha256) == "sha256"
            and ".gguf" in item.path.lower()
            and expected_path_is_safe(item.path)
        ):
            digest_in_background(snapshot / record.commit_hash / item.path, job.stop.is_set, _busy)
