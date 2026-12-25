# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Cloud clips, a few at a time per account beside the local queue. What was ordered is kept on disk, so a restart
goes on following it; what was still waiting is never ordered by a restart."""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from core.inference import hosted_videos
from core.inference.hosted_videos import HostedVideoError, HostedVideoModel, Order, Unreachable
from core.inference.video_families import VIDEO_CANCELLED_MSG
from loggers import get_logger

logger = get_logger(__name__)

MAX_WAITING = 16
MAX_RUNNING = 3
_KEPT_OUTCOMES = 20
_FIRST_POLL_S, _LAST_POLL_S = 4.0, 15.0
# Generous, as the clip is paid for: a laptop can lose its network for a while.
_OUT_OF_REACH_S = 60 * 60
_LONGEST_S = 2 * 60 * 60
_READ_TRIES = 4
_STORE = "cloud_clips.json"
_store_lock = threading.Lock()


class TrackFull(Exception):
    pass


def _conditioning(order: Order) -> str:
    return "fl2va" if order.last_frame else "i2va" if order.first_frame else "t2va"


@dataclass(eq = False)
class HostedVideoJob:
    id: str
    account_id: str
    # None: kept from before a restart for a model this version no longer offers.
    spec: Optional[HostedVideoModel]
    order: Order
    provider: str
    generator: str
    connect: Callable[[], Awaitable[Any]]
    created_at: float = field(default_factory = time.time)
    # Where the account's unfinished clips are kept; None keeps nothing.
    folder: Optional[Path] = None
    request_id: Optional[str] = None
    conditioning: str = ""
    handle: Any = None
    # The order is on its way or was taken: from here on it may cost money.
    ordering: bool = False
    # Studio is closing: the clip stays on disk for the next start.
    leaving: bool = False
    client: Any = field(default = None, repr = False)
    phase: str = "queued"
    percent: Optional[int] = None
    error: Optional[str] = None
    video: Optional[dict[str, Any]] = None
    started: bool = False
    ended: bool = False
    turn: asyncio.Event = field(default_factory = asyncio.Event, repr = False)
    stop: asyncio.Event = field(default_factory = asyncio.Event, repr = False)
    task: Optional[asyncio.Task] = field(default = None, repr = False)

    def __post_init__(self) -> None:
        self.conditioning = self.conditioning or _conditioning(self.order)

    def progress(self) -> dict[str, Any]:
        percent = 100 if self.phase == "completed" else self.percent
        return {
            "active": not self.ended,
            "phase": self.phase,
            "step": percent or 0,
            "total": 0 if percent is None else 100,
            "total_steps": 0 if percent is None else 100,
            "fraction": (percent or 0) / 100,
            "video": self.video,
            "error": self.error,
            "video_id": self.id,
            "provider": self.provider,
            "can_cancel": not self.ordering
            or self.spec is None
            or hosted_videos.can_cancel(self.spec),
        }

    def record(self) -> dict[str, Any]:
        order = self.order
        return {
            "id": self.id,
            "state": "ordered"
            if self.handle is not None
            else "ordering"
            if self.ordering
            else "waiting",
            "handle": self.handle,
            "api": self.spec.api if self.spec else "",
            "model": self.spec.id if self.spec else "",
            "provider": self.provider,
            "generator": self.generator,
            "request_id": self.request_id,
            "created_at": self.created_at,
            "conditioning": self.conditioning,
            "order": {
                "prompt": order.prompt,
                "duration": order.duration,
                "ratio": order.ratio,
                "choices": dict(order.choices),
                "negative_prompt": order.negative_prompt,
                "seed": order.seed,
            },
        }


_jobs: dict[str, list[HostedVideoJob]] = {}


def _open(account_id: str) -> list[HostedVideoJob]:
    return [job for job in list(_jobs.get(account_id, ())) if not job.ended]


def running(account_id: str) -> list[HostedVideoJob]:
    return [job for job in _open(account_id) if job.started]


def waiting(account_id: str) -> list[HostedVideoJob]:
    return [job for job in _open(account_id) if not job.started]


def get(account_id: str, video_id: str) -> Optional[HostedVideoJob]:
    return next((job for job in list(_jobs.get(account_id, ())) if job.id == video_id), None)


def by_request(account_id: str, request_id: str) -> Optional[HostedVideoJob]:
    return next((j for j in list(_jobs.get(account_id, ())) if j.request_id == request_id), None)


def _keep_record(job: HostedVideoJob) -> bool:
    """Write the account's unfinished clips to disk. False when that failed."""
    if job.folder is None:
        return True
    path = job.folder / _STORE
    try:
        with _store_lock:
            records = [
                other.record()
                for other in list(_jobs.get(job.account_id, ()))
                if other.leaving or not other.ended
            ]
            if records:
                from utils.image_files import atomic_write_bytes
                atomic_write_bytes(
                    path, json.dumps(records).encode("utf-8"), prefix = ".cloud-clips-"
                )
            else:
                path.unlink(missing_ok = True)
        return True
    except OSError as exc:
        logger.warning("video.cloud_record_failed: %s", type(exc).__name__)
        return False


def _records(folder: Path) -> list[Any]:
    path = folder / _STORE
    try:
        found = json.loads(path.read_bytes())
        if isinstance(found, list):
            return found
    except FileNotFoundError:
        return []
    except (OSError, ValueError, RecursionError):
        pass
    # Set aside rather than overwritten: it may name clips that were paid for.
    logger.warning("video.cloud_records_unreadable")
    try:
        os.replace(path, path.with_name(f"{_STORE}.unreadable"))
    except OSError:
        pass
    return []


def resume(
    account_id: str, folder: Path, connect: Callable[[str], Callable[[], Awaitable[Any]]]
) -> int:
    """Follow again what the last run had ordered. Call on the event loop, with the account bound."""
    known, followed, read = {job.id for job in _jobs.get(account_id, ())}, 0, []
    for record in _records(folder):
        try:
            given = record["order"]
            job = HostedVideoJob(
                id = str(record["id"]),
                account_id = account_id,
                spec = hosted_videos.known_model(record["api"], record["model"]),
                order = Order(
                    prompt = str(given["prompt"]),
                    duration = int(given["duration"]),
                    ratio = str(given["ratio"]),
                    choices = dict(given["choices"]),
                    negative_prompt = given.get("negative_prompt"),
                    seed = given.get("seed"),
                ),
                provider = str(record["provider"]),
                generator = str(record["generator"]),
                connect = connect(str(record["generator"])),
                created_at = float(record["created_at"]),
                request_id = record.get("request_id"),
                conditioning = str(record["conditioning"]),
                handle = record.get("handle"),
                ordering = record["state"] != "waiting",
                started = True,
            )
        except (KeyError, TypeError, ValueError, AttributeError):
            logger.warning("video.cloud_record_skipped")
            continue
        if job.id in known:
            continue
        _jobs.setdefault(account_id, []).append(job)
        read.append(job)
        if job.handle is not None and job.spec is not None:
            job.phase = "rendering"
            job.turn.set()
            job.task = asyncio.create_task(_run(job))
            followed += 1
        elif job.ordering:
            _end(job, "failed", error = _interrupted(job))
        else:
            _end(
                job,
                "failed",
                error = "Studio restarted before this clip was ordered, so nothing was charged. Create it again.",
            )
    # Only now, so no write drops a clip that was not read yet.
    for job in read:
        job.folder = folder
    if read:
        _keep_record(read[0])
    return followed


def _interrupted(job: HostedVideoJob) -> str:
    if job.handle is None:
        return (
            f"Studio closed while it was ordering this clip. {job.provider} may have taken the order and charged "
            "you: look in your account there before creating it again."
        )
    return f"This version cannot follow this clip any more. {_at_provider(job)}"


def _at_provider(job: HostedVideoJob) -> str:
    return f"It may still be in your {job.provider} account."


def add(job: HostedVideoJob) -> int:
    """0 when it starts now, else its place. Call on the event loop."""
    ahead = waiting(job.account_id)
    if len(ahead) >= MAX_WAITING:
        raise TrackFull(
            f"{MAX_WAITING} cloud clips are already waiting; create this one once some have started."
        )
    _jobs.setdefault(job.account_id, []).append(job)
    job.task = asyncio.create_task(_run(job))
    _start_next(job.account_id)
    _keep_record(job)
    return 0 if job.started else len(ahead) + 1


def cancel(account_id: str, video_id: Optional[str] = None) -> Optional[bool]:
    """None: no such clip here. False: too late, a finished clip is paid for and is saved."""
    job = get(account_id, video_id) if video_id else next(iter(running(account_id)), None)
    if job is None:
        return None
    if job.ended or job.phase in ("downloading", "saving"):
        return False
    job.stop.set()
    if not job.started:
        _end(job, "failed", error = VIDEO_CANCELLED_MSG)
    return True


def stop_account(account_id: str) -> bool:
    """From a worker thread, before the account's folders move or its access ends. True while a finished clip is
    being saved: ask again."""
    task = next((job.task for job in _open(account_id) if job.task is not None), None)
    if task is None:
        return False
    loop = task.get_loop()
    if not loop.is_running():
        _jobs.pop(account_id, None)
        return False
    return asyncio.run_coroutine_threadsafe(_stop_all(account_id), loop).result(timeout = 10)


_detached: set[asyncio.Task] = set()


async def _stop_all(account_id: str) -> bool:
    saving = False
    # The waiting ones first, so none takes a place freed here.
    for job in [*waiting(account_id), *running(account_id)]:
        if job.phase == "saving":
            saving = True
            continue
        _end(job, "failed", error = VIDEO_CANCELLED_MSG)
        job.folder = None
        if job.task is not None:
            job.task.cancel()
        if job.client is not None and job.handle is not None and job.spec is not None:
            stop = asyncio.create_task(hosted_videos.cancel(job.client, job.spec, job.handle))
            _detached.add(stop)
            stop.add_done_callback(_detached.discard)
    return saving


def forget(account_id: str, video_id: Optional[str]) -> None:
    kept = _jobs.get(account_id)
    if kept is not None:
        kept[:] = [j for j in kept if not j.ended or (video_id is not None and j.id != video_id)]


def _start_next(account_id: str) -> None:
    for job in waiting(account_id)[: max(0, MAX_RUNNING - len(running(account_id)))]:
        job.started = True
        job.phase = "submitting"
        job.turn.set()


def _end(
    job: HostedVideoJob,
    phase: str,
    *,
    video: Optional[dict[str, Any]] = None,
    error: Optional[str] = None,
) -> None:
    if job.ended:
        return
    job.phase, job.video, job.error, job.ended = phase, video, error, True
    job.order = Order(job.order.prompt, job.order.duration, job.order.ratio, job.order.choices)
    kept = _jobs.get(job.account_id, [])
    old = [other for other in kept if other.ended][:-_KEPT_OUTCOMES]
    kept[:] = [other for other in kept if other.leaving or other not in old]
    if not job.leaving:
        _start_next(job.account_id)
        _keep_record(job)


async def _run(job: HostedVideoJob) -> None:
    try:
        turn, stop = asyncio.create_task(job.turn.wait()), asyncio.create_task(job.stop.wait())
        try:
            await asyncio.wait({turn, stop}, return_when = asyncio.FIRST_COMPLETED)
        finally:
            turn.cancel()
            stop.cancel()
        if job.ended:
            return
        _end(job, "completed", video = await _make(job))
    except HostedVideoError as exc:
        _end(job, "failed", error = str(exc))
    except Exception as exc:  # noqa: BLE001 -- its text can name the request, so only the type is logged
        logger.error("video.cloud_failed: %s %s", job.spec.id, type(exc).__name__)
        _end(job, "failed", error = "The clip could not be made or saved.")
    except BaseException:
        job.leaving = not job.ended
        raise
    finally:
        _end(job, "failed", error = "Studio stopped before the clip was done.")


def _may_charge(job: HostedVideoJob, reason: str) -> HostedVideoError:
    return HostedVideoError(f"{reason} {job.provider} may still finish it and charge you.")


async def _pause(job: HostedVideoJob, seconds: float) -> None:
    try:
        await asyncio.wait_for(job.stop.wait(), seconds)
    except asyncio.TimeoutError:
        pass


async def _make(job: HostedVideoJob) -> dict[str, Any]:
    report = None
    if job.handle is None:
        client = job.client = await job.connect()
        if job.stop.is_set():
            raise HostedVideoError(VIDEO_CANCELLED_MSG)
        # On disk before the order and again with its handle, so a clip that was paid for is always accounted for.
        job.ordering = True
        if not _keep_record(job):
            job.ordering = False
            raise HostedVideoError(
                "Studio could not save what it needs to follow this clip, so it was not ordered. "
                "Check the free disk space."
            )
        # Not interrupted by a stop: only its answer says which job to stop.
        job.handle, report = await hosted_videos.submit(client, job.spec, job.order)
        _keep_record(job)
        job.phase = "queued"
    else:
        from core.inference import video_gallery

        # Saved by the last run, which closed before it could cross the clip off.
        if (done := await asyncio.to_thread(video_gallery.get_record, job.id)) is not None:
            return done
        try:
            client = job.client = await job.connect()
        except HostedVideoError as exc:
            raise HostedVideoError(f"{exc} {_at_provider(job)}") from None
    handle = job.handle
    started = reached = time.monotonic()
    wait = _FIRST_POLL_S
    while report is None or not report.done:
        if not job.stop.is_set():
            await _pause(job, wait)
        if job.stop.is_set():
            if await hosted_videos.cancel(client, job.spec, handle):
                raise HostedVideoError(VIDEO_CANCELLED_MSG)
            raise HostedVideoError(
                f"Studio stopped following this clip but could not stop it at {job.provider}, "
                "which may still finish it and charge you."
            )
        wait = min(_LAST_POLL_S, wait * 1.5)
        now = time.monotonic()
        try:
            report = await hosted_videos.poll(client, job.spec, handle)
            reached = now
            if not report.done:
                job.phase, job.percent = report.phase, report.progress
        except Unreachable as exc:
            if now - reached > _OUT_OF_REACH_S:
                raise _may_charge(job, f"Studio lost track of this clip: {exc}") from None
        if now - started > _LONGEST_S and (report is None or not report.done):
            raise _may_charge(job, "This clip took more than two hours, so Studio stopped waiting.")
    job.phase, job.percent = "downloading", None
    return await _keep(job, client, handle, report)


async def _keep(job: HostedVideoJob, client: Any, handle: Any, report: Any) -> dict[str, Any]:
    from core.inference import video_gallery

    full_disk = (
        f"{job.provider} made this clip, but Studio could not save it. Check the free disk space. "
        f"{_at_provider(job)}"
    )
    try:
        fd, name = tempfile.mkstemp(prefix = "unsloth-cloud-", suffix = ".mp4")
    except OSError:
        raise HostedVideoError(full_disk) from None
    os.close(fd)
    path = Path(name)
    try:
        began, wait, unreadable = time.monotonic(), _FIRST_POLL_S, 0
        while True:
            try:
                await hosted_videos.fetch(client, job.spec, report, path)
                facts = await asyncio.to_thread(hosted_videos.probe, path)
                break
            except OSError:
                raise HostedVideoError(full_disk) from None
            except (Unreachable, ValueError) as exc:
                unreadable += not isinstance(exc, Unreachable)
                if unreadable >= _READ_TRIES or time.monotonic() - began > _OUT_OF_REACH_S:
                    raise HostedVideoError(
                        f"{job.provider} made this clip, but Studio could not download it: {exc} "
                        f"{_at_provider(job)}"
                    ) from None
            await asyncio.sleep(wait)
            wait = min(_LAST_POLL_S, wait * 1.5)
            try:
                # A link can expire; asking again gives a fresh one.
                again = await hosted_videos.poll(client, job.spec, handle)
                report = again if again.done else report
            except HostedVideoError:
                pass
        job.phase = "saving"
        order = job.order
        meta = {
            "prompt": order.prompt,
            "negative_prompt": order.negative_prompt,
            **facts,
            "steps": None,
            "guidance": None,
            "seed": order.seed,
            "conditioning": job.conditioning,
            "model": job.spec.label,
            "model_kind": "connection",
            "provider": job.provider,
            "generator": job.generator,
            "aspect_ratio": order.ratio,
            "connection_options": dict(order.choices),
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        }
        try:
            return await asyncio.to_thread(video_gallery.save, path, meta, job.id)
        except OSError:
            raise HostedVideoError(full_disk) from None
    finally:
        path.unlink(missing_ok = True)
