# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import contextlib
import os
import sys
import threading
import time
from typing import Any, Optional

from core.inference.gpu_arbiter import DIFFUSION, VIDEO, release_if
from loggers import get_logger

logger = get_logger(__name__)


class _Tracker:
    def __init__(self, owner: str) -> None:
        self.owner = owner
        self._lock = threading.Lock()
        # Held across the idle check AND the unload, so a request cannot start in between.
        self.gate = threading.Lock()
        self._inflight = 0
        self._pending = 0
        self._last_active = time.monotonic()
        self.seen: Any = None
        self.was_busy = False
        self.completed: Any = None
        # Work ran since the pool was last emptied.
        self.pool_used = False

    def note_pending(self) -> None:
        with self._lock:
            self._pending += 1

    def note_unpending(self) -> None:
        with self._lock:
            self._pending = max(0, self._pending - 1)

    def note_start(self) -> None:
        with self._lock:
            self._pending = max(0, self._pending - 1)
            self._inflight += 1
            self.pool_used = True

    def note_end(self, *, counted: bool = True) -> None:
        with self._lock:
            self._inflight = max(0, self._inflight - 1)
            if counted:
                self._last_active = time.monotonic()

    def note_activity(self) -> None:
        with self._lock:
            self._last_active = time.monotonic()

    def outstanding(self, *, count_pending: bool = True) -> int:
        with self._lock:
            return self._inflight + (self._pending if count_pending else 0)

    def is_idle(self, ttl_seconds: float) -> bool:
        with self._lock:
            return (
                self._inflight == 0
                and self._pending == 0
                and (time.monotonic() - self._last_active) >= ttl_seconds
            )


_TRACKERS = {DIFFUSION: _Tracker(DIFFUSION), VIDEO: _Tracker(VIDEO)}

_LOAD_ORIGINS: dict[str, tuple[tuple[str, str, str], bool]] = {}
_LOAD_ORIGINS_GUARD = threading.Lock()


def _origin_key(
    target: Optional[str],
    variant: Optional[str],
    partition: Optional[str] = None,
) -> tuple[str, str, str]:
    """The variant is in the key: a user Q4 and an API Q8 from one repo share a path."""
    text = str(target or "").strip()
    key = os.path.normcase(text) if os.path.isabs(text) else text.lower()
    return (key, str(variant or "").strip().lower(), str(partition or "").strip().lower())


def note_load_origin(
    owner: str,
    target: Optional[str],
    variant: Optional[str] = None,
    partition: Optional[str] = None,
    *,
    user_action: bool,
) -> None:
    """An API load keeps the user's mark on a shared key: a failed load leaves that model resident."""
    key = _origin_key(target, variant, partition)
    with _LOAD_ORIGINS_GUARD:
        previous = _LOAD_ORIGINS.get(owner)
        if not user_action and previous is not None and previous[0] == key and previous[1]:
            return
        _LOAD_ORIGINS[owner] = (key, user_action)


def loaded_by_user_action(
    owner: str,
    resident: Optional[str] = None,
    variant: Optional[str] = None,
    partition: Optional[str] = None,
) -> bool:
    with _LOAD_ORIGINS_GUARD:
        entry = _LOAD_ORIGINS.get(owner)
    if entry is None:
        return True
    key, user_action = entry
    if resident is not None and key[0] and key != _origin_key(resident, variant, partition):
        return True
    return user_action


def other_request_count(
    owner: str,
    *,
    current_request_counted: bool = False,
    count_pending: bool = True,
) -> int:
    """Excludes the caller's own request, or a drain inside it would wait forever."""
    total = _TRACKERS[owner].outstanding(count_pending = count_pending)
    return max(0, total - 1) if current_request_counted else total


# Exact mounted paths only: unauthenticated 404s must not count.
_TRACKED_PATHS = {
    "/api/inference/images/generate": DIFFUSION,
    "/api/inference/images/load": DIFFUSION,
    "/api/inference/images/peer-models/load": DIFFUSION,
    "/api/inference/video/generate": VIDEO,
    "/api/inference/video/load": VIDEO,
    "/api/inference/images/generations": DIFFUSION,
    "/v1/images/generations": DIFFUSION,
    "/api/inference/images/edits": DIFFUSION,
    "/v1/images/edits": DIFFUSION,
    "/api/inference/videos": VIDEO,
    "/v1/videos": VIDEO,
}


def owner_for_path(path: str) -> Optional[str]:
    return _TRACKED_PATHS.get(path)


@contextlib.asynccontextmanager
async def admission_gate(owner: str):
    """Parks new media requests so a swap cannot cancel work admitted midway."""
    async with _gate(_TRACKERS[owner]):
        yield


@contextlib.asynccontextmanager
async def _gate(tracker: _Tracker):
    # Polling keeps the loop free and cancellation-safe.
    while not tracker.gate.acquire(blocking = False):
        await asyncio.sleep(0.02)
    try:
        yield
    finally:
        tracker.gate.release()


async def begin_request(owner: str) -> None:
    tracker = _TRACKERS[owner]
    tracker.note_pending()
    started = False
    try:
        async with _gate(tracker):
            tracker.note_start()
            started = True
    finally:
        if not started:
            tracker.note_unpending()


def end_request(owner: str, *, counted: bool = True) -> None:
    """counted=False: rejected before the backend, so no activity is stamped."""
    _TRACKERS[owner].note_end(counted = counted)


def _diffusion_engine() -> Any:
    # Avoids importing torch.
    if (
        "core.inference.diffusion" not in sys.modules
        and "core.inference.sd_cpp_backend" not in sys.modules
    ):
        return None
    from core.inference.diffusion_engine_router import (
        ENGINE_DIFFUSERS,
        active_engine_name,
        get_active_diffusion_engine,
    )

    # The router imports sd_cpp_backend, so check the selected engine's module.
    if active_engine_name() == ENGINE_DIFFUSERS and "core.inference.diffusion" not in sys.modules:
        return None
    return get_active_diffusion_engine()


def _video_engine() -> Any:
    if "core.inference.video" not in sys.modules:
        return None
    from core.inference.video import get_video_backend
    return get_video_backend()


_ENGINES = {DIFFUSION: _diffusion_engine, VIDEO: _video_engine}


def engine_if_imported(owner: str) -> Any:
    return _ENGINES[owner]()


def _completed_token(progress: dict[str, Any]) -> Optional[tuple[Any, ...]]:
    phase = progress.get("phase")
    if progress.get("active") or phase not in ("completed", "failed"):
        return None
    video = progress.get("video")
    return (
        phase,
        (video or {}).get("id") if isinstance(video, dict) else None,
        progress.get("error"),
    )


def _probe(backend: Any) -> tuple[bool, Optional[tuple[Any, ...]]]:
    loading = bool(backend.loading_repo_ids())
    progress = backend.generate_progress() or {}
    return loading or bool(progress.get("active")), _completed_token(progress)


# Load-time fields only; speed_optims moves mid-life.
_IDENTITY_FIELDS = (
    "repo_id",
    "base_repo",
    "model_kind",
    "gguf_variant",
    "h3_task",
    "transformer_quant",
    "text_encoder_quant",
)


def _identity(status: dict[str, Any]) -> Optional[tuple[Any, ...]]:
    if not status.get("loaded"):
        return None
    return tuple(status.get(field) for field in _IDENTITY_FIELDS)


async def _tick(tracker: _Tracker, ttl: float) -> None:
    backend = _ENGINES[tracker.owner]()
    if backend is None:
        return
    async with _gate(tracker):
        status = await asyncio.to_thread(backend.status)
        identity = _identity(status)
        busy, completed = await asyncio.to_thread(_probe, backend)
        finished = completed is not None and completed != tracker.completed
        tracker.completed = completed
        if busy:
            tracker.note_activity()
            tracker.seen = identity
            tracker.was_busy = True
            return
        if tracker.was_busy or finished:
            tracker.was_busy = False
            tracker.seen = identity
            tracker.note_activity()
            return
        if identity != tracker.seen:
            # Loads bypass the request middleware, so a new identity counts as activity.
            tracker.seen = identity
            if identity is not None:
                tracker.note_activity()
            return
        if identity is None or not tracker.is_idle(ttl):
            return
        # Re-read: a residency veto may be applied mid-step.
        ttl = await asyncio.to_thread(_effective_ttl)
        if ttl <= 0 or not tracker.is_idle(ttl):
            return
        if await asyncio.to_thread(
            _user_pinned,
            tracker.owner,
            status.get("repo_id"),
            status.get("gguf_variant"),
            status.get("h3_task"),
        ):
            return
        # A request may register _pending during an off-loop setting read.
        if not tracker.is_idle(ttl):
            return
        await asyncio.to_thread(backend.unload)
        # A load re-registered meanwhile keeps its ownership.
        await asyncio.to_thread(
            release_if,
            tracker.owner,
            lambda: not backend.loading_repo_ids() and not backend.status().get("loaded"),
        )
        tracker.seen = None
        logger.info("Idle auto-unload: freed the %s model after %ss idle", tracker.owner, ttl)


def _effective_ttl() -> float:
    from utils.openai_auto_switch_settings import get_media_auto_unload_idle_seconds
    return float(get_media_auto_unload_idle_seconds())


def _user_pinned(
    owner: str, resident: Optional[str], variant: Optional[str], partition: Optional[str]
) -> bool:
    from utils.openai_auto_switch_settings import get_auto_unload_api_only
    return get_auto_unload_api_only() and loaded_by_user_action(owner, resident, variant, partition)


POOL_QUIET_S = 60.0


def _empty_idle_mps_pool(emptied: bool = False) -> bool:
    """PyTorch keeps what the largest picture needed. On a Mac that is memory of every program.

    ``emptied``: the low-memory step has just emptied the pool."""
    torch = sys.modules.get("torch")
    trackers = list(_TRACKERS.values())
    if sys.platform != "darwin" or torch is None or not any(t.pool_used for t in trackers):
        return False
    from core.inference import diffusion_gc_settle

    segment = sys.modules.get("core.inference.diffusion_segment")
    segmenter = getattr(segment, "_segmenter", None)
    # The mask finder shares the pool: emptying waits for the GPU, which can abort a copy running beside it.
    locks = [t.gate for t in trackers] + ([segmenter._run_lock] if segmenter is not None else [])
    held: list = []

    def _take(wanted: list) -> bool:
        for lock in wanted:
            if not lock.acquire(blocking = False):
                return False
            held.append(lock)
        return True

    try:
        if not _take(locks):
            return False
        if diffusion_gc_settle._busy():
            # A clip renders after its request has ended.
            for tracker in trackers:
                tracker.note_activity()
            return False
        if not all(t.is_idle(POOL_QUIET_S) for t in trackers):
            return False
        # After _busy(), which reads these locks. A cache write copies under them long after the request.
        if not _take(diffusion_gc_settle.render_locks()):
            return False
        for tracker in trackers:
            tracker.pool_used = False
        if emptied or not torch.backends.mps.is_available():
            return False
        from core.inference.diffusion_vae_oom import _empty_cache

        before, began = torch.mps.driver_allocated_memory(), time.perf_counter()
        _empty_cache(torch.device("mps"))
        logger.info(
            "Idle: gave back %.1f GiB that PyTorch kept (%.0f ms)",
            (before - torch.mps.driver_allocated_memory()) / 1024**3,
            (time.perf_counter() - began) * 1000,
        )
        return True
    finally:
        for lock in held:
            lock.release()


async def idle_unload_step() -> None:
    freed = 0
    dense = sys.modules.get("core.inference.diffusion_gguf_dense_cache")
    if dense is not None:
        try:
            freed = await asyncio.to_thread(dense.release_if_tight, "free memory is low")
        except Exception as exc:  # noqa: BLE001
            logger.debug("video dense weight release failed: %s", exc)
    try:
        await asyncio.to_thread(_empty_idle_mps_pool, bool(freed))
    except Exception as exc:  # noqa: BLE001
        logger.debug("idle MPS pool release failed: %s", exc)
    ttl = await asyncio.to_thread(_effective_ttl)
    if ttl <= 0:
        return
    for tracker in _TRACKERS.values():
        try:
            await _tick(tracker, ttl)
        except Exception as exc:
            logger.debug("idle media unload (%s) failed: %s", tracker.owner, exc)
