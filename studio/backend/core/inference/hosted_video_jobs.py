# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Cloud clips, one at a time per account beside the local queue. In process: not followed after a restart."""

from __future__ import annotations

import asyncio
import os
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Awaitable, Callable, Optional

from core.inference import hosted_videos
from core.inference.hosted_videos import HostedVideoError, HostedVideoModel, Order, Unreachable
from core.inference.video_families import VIDEO_CANCELLED_MSG
from loggers import get_logger

logger = get_logger(__name__)

MAX_WAITING = 10
_KEPT_OUTCOMES = 20
_FIRST_POLL_S, _LAST_POLL_S = 4.0, 15.0
_OUT_OF_REACH_S = 10 * 60
_LONGEST_S = 2 * 60 * 60


class TrackFull(Exception):
    pass


@dataclass(eq = False)
class HostedVideoJob:
    id: str
    account_id: str
    spec: HostedVideoModel
    order: Order
    provider: str
    generator: str
    connect: Callable[[], Awaitable[Any]]
    created_at: float = field(default_factory = time.time)
    phase: str = "queued"
    percent: Optional[int] = None
    error: Optional[str] = None
    video: Optional[dict[str, Any]] = None
    started: bool = False
    ended: bool = False
    turn: asyncio.Event = field(default_factory = asyncio.Event, repr = False)
    stop: asyncio.Event = field(default_factory = asyncio.Event, repr = False)
    task: Optional[asyncio.Task] = field(default = None, repr = False)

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
        }


_jobs: dict[str, list[HostedVideoJob]] = {}


def _open(account_id: str) -> list[HostedVideoJob]:
    return [job for job in list(_jobs.get(account_id, ())) if not job.ended]


def running(account_id: str) -> Optional[HostedVideoJob]:
    return next((job for job in _open(account_id) if job.started), None)


def waiting(account_id: str) -> list[HostedVideoJob]:
    return [job for job in _open(account_id) if not job.started]


def get(account_id: str, video_id: str) -> Optional[HostedVideoJob]:
    return next((job for job in list(_jobs.get(account_id, ())) if job.id == video_id), None)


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
    return 0 if job.started else len(ahead) + 1


def cancel(account_id: str, video_id: Optional[str] = None) -> Optional[bool]:
    """None: no such clip here. False: too late, a finished clip is paid for and is saved."""
    job = get(account_id, video_id) if video_id else running(account_id)
    if job is None:
        return None
    if job.ended or job.phase in ("downloading", "saving"):
        return False
    job.stop.set()
    if not job.started:
        _end(job, "failed", error = VIDEO_CANCELLED_MSG)
    return True


def forget(account_id: str, video_id: Optional[str]) -> None:
    kept = _jobs.get(account_id)
    if kept is not None:
        kept[:] = [j for j in kept if not j.ended or (video_id is not None and j.id != video_id)]


def _start_next(account_id: str) -> None:
    if running(account_id) is None and (line := waiting(account_id)):
        line[0].started = True
        line[0].phase = "submitting"
        line[0].turn.set()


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
    kept[:] = [other for other in kept if other not in old]
    _start_next(job.account_id)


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
    client = await job.connect()
    if job.stop.is_set():
        raise HostedVideoError(VIDEO_CANCELLED_MSG)
    # Not interrupted by a stop: only its answer says which job to stop.
    handle, report = await hosted_videos.submit(client, job.spec, job.order)
    started = reached = time.monotonic()
    job.phase, wait = "queued", _FIRST_POLL_S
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

    fd, name = tempfile.mkstemp(prefix = "unsloth-cloud-", suffix = ".mp4")
    os.close(fd)
    path = Path(name)
    try:
        began, wait = time.monotonic(), _FIRST_POLL_S
        while True:
            try:
                await hosted_videos.fetch(client, job.spec, report, path)
                facts = await asyncio.to_thread(hosted_videos.probe, path)
                break
            except (Unreachable, ValueError) as exc:
                if time.monotonic() - began > _OUT_OF_REACH_S:
                    raise HostedVideoError(
                        f"{job.provider} made this clip, but Studio could not download it: {exc} "
                        "It may still be in your account there."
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
            "conditioning": "fl2va"
            if order.last_frame
            else "i2va"
            if order.first_frame
            else "t2va",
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
            raise HostedVideoError(
                f"{job.provider} made this clip, but Studio could not save it. Check the free disk space."
            ) from None
    finally:
        path.unlink(missing_ok = True)
