# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""In-process image queue on the event loop (no lock): one job at a time, or two where the loaded model gives each of
two cards a whole picture. Lost on server restart; each account sees and edits only its own jobs."""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Optional

from core.inference.generation_ticket import GenerationTicket
from core.inference.video_queue import FairOrder
from loggers import get_logger

logger = get_logger(__name__)

QUEUED = "queued"
RUNNING = "running"
DONE = "done"
FAILED = "failed"
CANCELLED = "cancelled"
FINISHED = (DONE, FAILED, CANCELLED)

# Requests can carry base64 source images, so neither list grows without bound.
MAX_QUEUED_PER_ACCOUNT = 100
MAX_FINISHED_PER_ACCOUNT = 20

TURNS_ENV = "UNSLOTH_IMAGE_QUEUE_TURNS"


def _turns_on() -> bool:
    return os.environ.get(TURNS_ENV, "").strip() != "0"


def _account_of(job: "ImageJob") -> str:
    return job.account_id


class JobCancelled(Exception):
    """The running job was stopped."""


class QueueFull(Exception):
    pass


@dataclass
class ImageJob:
    id: str
    account_id: str
    account: Any
    request: Any
    # The resident model when the job was queued; a job never runs on another one.
    load: Any = None
    status: str = QUEUED
    created_at: float = field(default_factory = time.time)
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    error: Optional[str] = None
    image_ids: list[str] = field(default_factory = list)
    seed_used: Optional[int] = None
    cancel_requested: bool = False
    # Stops this job's render only, queued behind another or running; never whichever render holds the engine.
    ticket: GenerationTicket = field(default_factory = GenerationTicket)
    # Shared by two jobs started together (image_request_batching.Pair); None = this job renders alone.
    pair: Any = None


class ImageGenerationQueue:
    def __init__(
        self,
        runner: Callable[[ImageJob], Awaitable[list[str]]],
        wait_idle: Optional[Callable[[], Awaitable[bool]]] = None,
        pairs: Optional[Callable[[ImageJob, ImageJob], Awaitable[Any]]] = None,
    ) -> None:
        """``wait_idle`` answers whether another render had to end first. ``pairs(first, second)`` returns the pair both
        jobs share when they may render at once, else None."""
        self._runner = runner
        self._wait_idle = wait_idle
        self._pairs = pairs
        self._jobs: list[ImageJob] = []
        self._turns = FairOrder()
        self._worker: Optional[asyncio.Task] = None
        self.loop: Optional[asyncio.AbstractEventLoop] = None

    def jobs(self, account_id: str) -> list[ImageJob]:
        return [job for job in self._jobs if job.account_id == account_id]

    def get(self, account_id: str, job_id: str) -> Optional[ImageJob]:
        return next((job for job in self.jobs(account_id) if job.id == job_id), None)

    def enqueue(
        self,
        account,
        request,
        load = None,
    ) -> ImageJob:
        account_id = account.account_id
        if (
            sum(1 for job in self.jobs(account_id) if job.status == QUEUED)
            >= MAX_QUEUED_PER_ACCOUNT
        ):
            raise QueueFull(f"The image queue is full ({MAX_QUEUED_PER_ACCOUNT} jobs).")
        job = ImageJob(
            id = uuid.uuid4().hex[:12],
            account_id = account_id,
            account = account,
            request = request,
            load = load,
        )
        self._turns.joined(account_id, [j for j in self._jobs if j.status == QUEUED], _account_of)
        self._jobs.append(job)
        self._ensure_worker()
        return job

    def cancel(self, account_id: str, job_id: str) -> Optional[ImageJob]:
        """A queued job is cancelled here; a running one has its own render stopped and ends when that unwinds."""
        job = self.get(account_id, job_id)
        if job is None:
            return None
        if job.status == QUEUED:
            self._finish(job, CANCELLED)
        elif job.status == RUNNING:
            job.cancel_requested = True
            job.ticket.stop()
        return job

    def move(self, account_id: str, job_id: str, index: int) -> Optional[ImageJob]:
        """Move a queued job to ``index`` among this account's queued jobs, clamped to the ends."""
        mine = [job for job in self.jobs(account_id) if job.status == QUEUED]
        job = next((j for j in mine if j.id == job_id), None)
        if job is None:
            return None
        mine.remove(job)
        index = max(0, min(index, len(mine)))
        self._jobs.remove(job)
        if index < len(mine):
            self._jobs.insert(self._jobs.index(mine[index]), job)
        elif mine:
            self._jobs.insert(self._jobs.index(mine[-1]) + 1, job)
        else:
            self._jobs.append(job)
        return job

    def retire(self, account_id: str) -> None:
        """A disabled or deleted account: nothing of its waits, its running render stops."""
        for job in self.jobs(account_id):
            self.cancel(account_id, job.id)

    def clear(self, account_id: str) -> int:
        """Drop this account's queued and finished jobs; a running job is left to finish."""
        removed = 0
        for job in self.jobs(account_id):
            if job.status == RUNNING:
                continue
            self._jobs.remove(job)
            removed += 1
        return removed

    def position(self, job: ImageJob) -> Optional[int]:
        if job.status != QUEUED:
            return None
        queued = [j for j in self.jobs(job.account_id) if j.status == QUEUED]
        return queued.index(job)

    def _finish(
        self,
        job: ImageJob,
        status: str,
        error: Optional[str] = None,
    ) -> None:
        job.status = status
        job.error = error
        job.finished_at = time.time()
        # Finished jobs move behind everything still pending, newest last, and the oldest fall off.
        self._jobs.remove(job)
        self._jobs.append(job)
        finished = [j for j in self.jobs(job.account_id) if j.status in FINISHED]
        for stale in finished[:-MAX_FINISHED_PER_ACCOUNT]:
            self._jobs.remove(stale)

    def pending_count(self) -> int:
        """Every account's running and waiting jobs."""
        return sum(1 for job in self._jobs if job.status not in FINISHED)

    def waiting(self) -> list[ImageJob]:
        queued = [job for job in self._jobs if job.status == QUEUED]
        if len({job.account_id for job in queued}) < 2 or not _turns_on():
            return queued
        return self._turns.order(queued, _account_of)

    def direct_goes_first(self, account_id: str) -> bool:
        """Direct runs go first: before this account's own jobs always, another's only while its turn is older."""
        head = self._next()
        return (
            head is None
            or head.account_id == account_id
            or not _turns_on()
            or self._turns.before(account_id, head.account_id)
        )

    def direct_started(self, account_id: str) -> None:
        self._turns.started(account_id)

    def direct_must_wait(self, account_id: str) -> bool:
        if self._worker is None or self._worker.done():
            return False  # nothing would ever finish the job it waits for
        return not self.direct_goes_first(account_id) or (
            _turns_on()
            and any(j.status == RUNNING and j.account_id != account_id for j in self._jobs)
        )

    def _next(self) -> Optional[ImageJob]:
        return next(iter(self.waiting()), None)

    def _next_two(self) -> list[ImageJob]:
        return self.waiting()[:2]

    def _ensure_worker(self) -> None:
        if self._worker is None or self._worker.done():
            self.loop = asyncio.get_running_loop()
            self._worker = self.loop.create_task(self._drain())

    async def _drain(self) -> None:
        # A picture of a pair takes longer than one alone: nobody waits longer for the first picture on an idle engine.
        first = True
        while True:
            if self._next() is None:
                return
            if self._wait_idle is not None and await self._wait_idle():
                first = False
            # Re-read: the head may have been cancelled or reordered while a direct run finished.
            heads = self._next_two()
            if self._pairs is not None and len(heads) == 2 and not first:
                try:
                    pair = await self._pairs(*heads)
                except Exception as exc:  # noqa: BLE001 -- no answer: one at a time
                    logger.debug("image_queue.pair_check_failed: %s", exc)
                    pair = None
                if self._next_two() != heads:
                    continue  # stopped or moved while asking
                if pair is not None:
                    for job in heads:
                        job.pair = pair
                        self._start(job)
                    await asyncio.gather(*(self._run(job) for job in heads))
                    continue
            if not heads:
                return
            first = False
            self._start(heads[0])
            await self._run(heads[0])

    def _start(self, job: ImageJob) -> None:
        job.status = RUNNING
        job.started_at = time.time()
        self._turns.started(job.account_id)

    async def _run(self, job: ImageJob) -> None:
        try:
            job.image_ids = list(await self._runner(job))
        except JobCancelled:
            self._finish(job, CANCELLED)
        except asyncio.CancelledError:
            self._finish(job, CANCELLED)
            raise
        except Exception as exc:  # noqa: BLE001 -- one bad job must not stop the queue
            logger.warning("image_queue.job_failed: %s", exc)
            self._finish(
                job,
                CANCELLED if job.cancel_requested else FAILED,
                str(exc) or type(exc).__name__,
            )
        else:
            self._finish(job, DONE)
