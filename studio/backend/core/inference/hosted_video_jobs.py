# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Ordered clips are kept on disk and followed after a restart; one still waiting is never ordered by a restart."""

from __future__ import annotations

import asyncio
import errno
import hashlib
import json
import os
import tempfile
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Awaitable, BinaryIO, Callable, Optional

from core.inference import hosted_videos
from core.inference.hosted_videos import HostedVideoError, HostedVideoModel, Order, Unreachable
from core.inference.video_families import VIDEO_CANCELLED_MSG
from loggers import get_logger

logger = get_logger(__name__)

MAX_WAITING = 16
MAX_RUNNING = 3
_KEPT_OUTCOMES = 20
_FIRST_POLL_S, _LAST_POLL_S = 4.0, 15.0
_OUT_OF_REACH_S = 60 * 60
_LONGEST_S = 2 * 60 * 60
_READ_TRIES = _STOP_TRIES = 4
# On Windows the clock also counts the hours a computer sleeps, which are no hours of waiting.
_LONGEST_GAP_S = 3 * 60
_HELD_S = 7 * 24 * 60 * 60
# One file per clip, so writing one can never drop another that was not read yet.
_STORE = "cloud_clips"


class TrackFull(Exception):
    pass


class Held(HostedVideoError):
    """Paid for but not fetched: its record stays, so the next start asks for it again."""


def _conditioning(order: Order) -> str:
    return "fl2va" if order.last_frame else "i2va" if order.first_frame else "t2va"


@dataclass(eq = False)
class HostedVideoJob:
    id: str
    account_id: str
    spec: Optional[HostedVideoModel]
    order: Order
    provider: str
    generator: str
    connect: Callable[[], Awaitable[Any]]
    created_at: float = field(default_factory = time.time)
    folder: Optional[Path] = None
    request_id: Optional[str] = None
    conditioning: str = ""
    handle: Any = None
    ordering: bool = False
    leaving: bool = False
    client: Any = field(default = None, repr = False)
    phase: str = "queued"
    percent: Optional[int] = None
    error: Optional[str] = None
    video: Optional[dict[str, Any]] = None
    started: bool = False
    ended: bool = False
    held: bool = False
    told: bool = False
    # Stopped too late: the provider cannot stop it any more and charges for it, so it is still followed and saved.
    late: bool = False
    lock: Optional[BinaryIO] = field(default = None, repr = False)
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
            "can_fetch_again": self.held,
            "can_cancel": self._can_stop() and not self.late,
            "stopped_late": self.late,
        }

    def _can_stop(self) -> bool:
        return not self.ordering or self.spec is None or hosted_videos.can_cancel(self.spec)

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
            "late": self.late,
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
_read: set[str] = set()


def _open(account_id: str) -> list[HostedVideoJob]:
    return [job for job in list(_jobs.get(account_id, ())) if not job.ended]


def running(account_id: str) -> list[HostedVideoJob]:
    return [job for job in _open(account_id) if job.started]


def followed(account_id: str) -> Optional[HostedVideoJob]:
    """The clip a page without an id asks about: not one it has already let go."""
    return next((job for job in running(account_id) if not job.late), None)


def waiting(account_id: str) -> list[HostedVideoJob]:
    return [job for job in _open(account_id) if not job.started]


def get(account_id: str, video_id: str) -> Optional[HostedVideoJob]:
    return next((job for job in list(_jobs.get(account_id, ())) if job.id == video_id), None)


def by_request(account_id: str, request_id: str) -> Optional[HostedVideoJob]:
    return next((j for j in list(_jobs.get(account_id, ())) if j.request_id == request_id), None)


def clip_id(account_id: str, request_id: str) -> str:
    """The same for the same request, so its saved clip is known even after a restart."""
    return hashlib.sha256(f"{account_id}:{request_id}".encode()).hexdigest()[:32]


def add_saved(job: HostedVideoJob, video: dict[str, Any]) -> None:
    """A clip that was asked for again after it was saved: its page reads that outcome, nothing is ordered."""
    job.started = job.told = job.ended = True
    job.phase, job.video = "completed", video
    _jobs.setdefault(job.account_id, []).append(job)


def failed_unseen(account_id: str) -> list[HostedVideoJob]:
    """Clips that failed while no page followed them, so the next page can still say what became of them."""
    return [
        job
        for job in list(_jobs.get(account_id, ()))
        if job.ended and job.phase == "failed" and not job.told
    ]


def _claim(path: Path) -> Optional[BinaryIO]:
    """Held while the clip is followed. None: another Studio on this folder follows it."""
    handle = open(path.with_suffix(".lock"), "a+b")
    try:
        if os.name == "nt":
            import msvcrt
            handle.seek(0)
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        # A network folder may have no locks at all; only a taken one is refused.
        if exc.errno in (errno.EAGAIN, errno.EACCES, errno.EDEADLK):
            handle.close()
            return None
    return handle


def _release(job: HostedVideoJob) -> None:
    lock, job.lock = job.lock, None
    if lock is not None:
        lock.close()
        try:
            os.unlink(lock.name)
        except OSError:
            pass


def _keep_record(job: HostedVideoJob) -> bool:
    if job.folder is None:
        return True
    path = job.folder / _STORE / f"{job.id}.json"
    try:
        if job.ended and not (job.leaving or job.held):
            path.unlink(missing_ok = True)
            return True
        from utils.image_files import atomic_write_bytes

        path.parent.mkdir(exist_ok = True)
        if job.lock is None and not job.ended:
            job.lock = _claim(path)
        atomic_write_bytes(path, json.dumps(job.record()).encode("utf-8"), prefix = ".cloud-clip-")
        return True
    except OSError as exc:
        logger.warning("video.cloud_record_failed: %s", type(exc).__name__)
        return False


def _record(path: Path) -> Any:
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return None
    except (OSError, ValueError, RecursionError):
        # Set aside, not deleted: it may name a clip that was paid for.
        logger.warning("video.cloud_record_unreadable")
        try:
            os.replace(path, path.with_suffix(".unreadable"))
        except OSError:
            pass
        return None


def resume(
    account_id: str, folder: Path, connect: Callable[[str], Callable[[], Awaitable[Any]]]
) -> int:
    """Follow again what the last run had ordered. Call on the event loop, with the account bound."""
    _read.add(account_id)
    known, followed = {job.id for job in _jobs.get(account_id, ())}, 0
    for path in sorted((folder / _STORE).glob("*.json")):
        if path.stem in known:
            continue
        try:
            lock = _claim(path)
        except OSError:
            lock = None
        if lock is None:
            continue
        job = _resumed(account_id, path, connect)
        if job is None:
            lock.close()
            continue
        job.folder, job.lock = folder, lock
        _jobs.setdefault(account_id, []).append(job)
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
    return followed


def _resumed(
    account_id: str, path: Path, connect: Callable[[str], Callable[[], Awaitable[Any]]]
) -> Optional[HostedVideoJob]:
    record = _record(path)
    if record is None:
        return None
    try:
        given = record["order"]
        return HostedVideoJob(
            id = path.stem,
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
            late = record.get("late") is True,
            started = True,
        )
    except (KeyError, TypeError, ValueError, AttributeError):
        logger.warning("video.cloud_record_skipped")
        return None


async def before_exit(seconds: float) -> None:
    """Only the provider's answer to an order names its clip, so closing waits a moment for it."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and any(
        job.ordering and job.handle is None and not job.ended
        for jobs in list(_jobs.values())
        for job in list(jobs)
    ):
        await asyncio.sleep(0.05)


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
    """None: no such clip here. False: too late, it is paid for and is saved."""
    job = get(account_id, video_id) if video_id else followed(account_id)
    if job is None:
        return None
    if job.ended or job.phase in ("downloading", "saving"):
        return False
    if not job._can_stop():
        _too_late(job)
        return True
    job.stop.set()
    if not job.started:
        _end(job, "failed", error = VIDEO_CANCELLED_MSG)
    return True


def _too_late(job: HostedVideoJob) -> None:
    job.late = True
    job.stop.clear()
    _keep_record(job)
    _start_next(job.account_id)


def fetch_again(account_id: str, video_id: str) -> bool:
    """Follow a paid clip again that could not be fetched, as a restart does: nothing is ordered. On the event loop."""
    job = get(account_id, video_id)
    if job is None or not (job.held or not job.ended):
        return False
    if job.held:
        if job.folder is not None:
            try:
                job.lock = _claim(job.folder / _STORE / f"{job.id}.json")
            except OSError:
                pass
            if job.lock is None:
                return False
        job.held = job.told = job.ended = False
        job.phase, job.percent, job.error = "rendering", None, None
        job.stop.clear()
        job.task = asyncio.create_task(_run(job))
    return True


def stop_account(account_id: str, keep: bool = False) -> bool:
    """From a worker thread. True while a finished clip is being saved: ask again. ``keep``: the account may
    come back, so what its provider goes on making is left on record for then."""
    task = next((job.task for job in _open(account_id) if job.task is not None), None)
    if task is None:
        return False
    loop = task.get_loop()
    if not loop.is_running():
        _jobs.pop(account_id, None)
        return False
    return asyncio.run_coroutine_threadsafe(_stop_all(account_id, keep), loop).result(timeout = 10)


_detached: set[asyncio.Task] = set()


async def _stop_all(account_id: str, keep: bool) -> bool:
    saving = False
    if keep:
        _read.discard(account_id)
    # The waiting ones first, so none takes a place freed here.
    for job in [*waiting(account_id), *running(account_id)]:
        if job.phase == "saving":
            saving = True
            continue
        stoppable = job.handle is not None and job.spec and hosted_videos.can_cancel(job.spec)
        if keep and job.ordering and job.task is not None and not stoppable:
            job.task.cancel()
            _jobs[account_id].remove(job)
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
    going = sum(not job.late for job in running(account_id))
    for job in waiting(account_id)[: max(0, MAX_RUNNING - going)]:
        job.started = True
        job.phase = "submitting"
        job.turn.set()


def _end(
    job: HostedVideoJob,
    phase: str,
    *,
    video: Optional[dict[str, Any]] = None,
    error: Optional[str] = None,
    held: bool = False,
) -> None:
    if job.ended:
        return
    job.held = held and time.time() - job.created_at < _HELD_S
    job.told = error == VIDEO_CANCELLED_MSG
    job.phase, job.video, job.error, job.ended = phase, video, error, True
    job.order = replace(job.order, first_frame = None, last_frame = None)
    kept = _jobs.get(job.account_id, [])
    old = [other for other in kept if other.ended][:-_KEPT_OUTCOMES]
    kept[:] = [other for other in kept if other.leaving or other not in old]
    if not job.leaving:
        _start_next(job.account_id)
        _keep_record(job)
    _release(job)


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
        _end(job, "failed", error = str(exc), held = isinstance(exc, Held))
    except Exception as exc:  # noqa: BLE001 -- its text can name the request, so only the type is logged
        logger.error("video.cloud_failed: %s %s", job.spec.id, type(exc).__name__)
        text = "The clip could not be made or saved."
        if job.handle is not None:
            text = f"{text} {_AFTER_RESTART}"
        elif job.ordering:
            text = str(_may_charge(job, text))
        _end(job, "failed", error = text, held = job.handle is not None)
    except BaseException:
        job.leaving = not job.ended
        raise
    finally:
        _end(job, "failed", error = "Studio stopped before the clip was done.")


_AFTER_RESTART = "Try again or restart Studio: it asks for the clip again."


def _may_charge(job: HostedVideoJob, reason: str) -> HostedVideoError:
    return HostedVideoError(f"{reason} {job.provider} may still finish it and charge you.")


def _lost(job: HostedVideoJob, reason: str) -> Held:
    return Held(f"{_may_charge(job, reason)} {_AFTER_RESTART}")


async def _poll(job: HostedVideoJob) -> Any:
    try:
        return await hosted_videos.poll(job.client, job.spec, job.handle)
    except Unreachable as exc:
        if exc.status in (401, 403):
            # The key was replaced since the order.
            try:
                job.client = await job.connect()
            except HostedVideoError:
                pass
        raise


async def _pause(job: HostedVideoJob, seconds: float) -> None:
    try:
        await asyncio.wait_for(job.stop.wait(), seconds)
    except asyncio.TimeoutError:
        pass


async def _make(job: HostedVideoJob) -> dict[str, Any]:
    report = None
    if job.handle is None:
        job.client = await job.connect()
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
        job.handle, report = await hosted_videos.submit(job.client, job.spec, job.order)
        _keep_record(job)
        job.phase = "queued"
    else:
        from core.inference import video_gallery
        if (done := await asyncio.to_thread(video_gallery.get_record, job.id)) is not None:
            return done
        try:
            job.client = await job.connect()
        except HostedVideoError as exc:
            raise Held(f"{exc} {_at_provider(job)}") from None
    waited = unreached = 0.0
    last, wait, stops = time.monotonic(), _FIRST_POLL_S, 0
    while report is None or not report.done:
        if stops:
            await asyncio.sleep(wait)
        elif not job.stop.is_set():
            await _pause(job, wait)
        if job.stop.is_set():
            if await hosted_videos.cancel(job.client, job.spec, job.handle):
                raise HostedVideoError(VIDEO_CANCELLED_MSG)
            stops += 1
        wait = min(_LAST_POLL_S, wait * 1.5)
        now = time.monotonic()
        gap, last = min(now - last, _LONGEST_GAP_S), now
        waited += gap
        try:
            # Also after a stop came too late: a clip that is done by now is paid for, so it is kept.
            report = await _poll(job)
            unreached = 0.0
            if not report.done:
                job.phase, job.percent = report.phase, report.progress
        except Unreachable as exc:
            unreached += gap
            if unreached > _OUT_OF_REACH_S:
                raise _lost(job, f"Studio lost track of this clip: {exc}") from None
        if report is not None and report.done:
            break
        if stops >= _STOP_TRIES or (stops and not hosted_videos.can_cancel(job.spec)):
            _too_late(job)
            stops = 0
        if waited > _LONGEST_S:
            raise _lost(job, "This clip took more than two hours, so Studio stopped waiting.")
    job.phase, job.percent = "downloading", None
    return await _keep(job, report)


async def _keep(job: HostedVideoJob, report: Any) -> dict[str, Any]:
    from core.inference import video_gallery

    full_disk = (
        f"{job.provider} made this clip, but Studio could not save it. Check the free disk space, "
        "then try again or restart Studio: it fetches the clip again."
    )
    try:
        fd, name = tempfile.mkstemp(prefix = "unsloth-cloud-", suffix = ".mp4")
    except OSError:
        raise Held(full_disk) from None
    os.close(fd)
    path = Path(name)
    try:
        began, wait, unreadable = time.monotonic(), _FIRST_POLL_S, 0
        while True:
            try:
                await hosted_videos.fetch(job.client, job.spec, report, path)
                facts = await asyncio.to_thread(hosted_videos.probe, path)
                break
            except OSError:
                raise Held(full_disk) from None
            except (HostedVideoError, ValueError) as exc:
                unreadable += not isinstance(exc, Unreachable)
                if unreadable >= _READ_TRIES or time.monotonic() - began > _OUT_OF_REACH_S:
                    raise Held(
                        f"{job.provider} made this clip, but Studio could not download it: {exc} {_AFTER_RESTART}"
                    ) from None
            await asyncio.sleep(wait)
            wait = min(_LAST_POLL_S, wait * 1.5)
            try:
                again = await _poll(job)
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
            raise Held(full_disk) from None
    finally:
        path.unlink(missing_ok = True)
