# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""In-process queue on the event loop, so no lock; jobs are lost on server restart."""

from __future__ import annotations

import asyncio
import copy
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
_UPLOADED = (
    "init_image",
    "mask_image",
    "source_image",
    "reference_images",
    "localized_edit",
    "controlnet",
)

TURNS_ENV = "UNSLOTH_IMAGE_QUEUE_TURNS"


def _turns_on() -> bool:
    return os.environ.get(TURNS_ENV, "").strip() != "0"


def _account_of(job: "ImageJob") -> str:
    return job.account_id


def _without_uploads(request: Any) -> Any:
    """A copy, as the render's thread may still read the request; the list of jobs shows none of these."""
    held = [name for name in _UPLOADED if getattr(request, name, None) is not None]
    if held:
        request = copy.copy(request)
        for name in held:
            setattr(request, name, None)
    return request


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
    # Stops this job's render only, never whichever render holds the engine.
    ticket: GenerationTicket = field(default_factory = GenerationTicket)
    pair: Any = None


class ImageGenerationQueue:
    def __init__(
        self,
        runner: Callable[[ImageJob], Awaitable[list[str]]],
        wait_idle: Optional[Callable[[], Awaitable[bool]]] = None,
        pairs: Optional[Callable[[ImageJob, ImageJob], Awaitable[Any]]] = None,
    ) -> None:
        """``wait_idle`` answers whether another render had to end first."""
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
        for job in self.jobs(account_id):
            self.cancel(account_id, job.id)

    def clear(self, account_id: str) -> int:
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
        job.request = _without_uploads(job.request)
        self._jobs.remove(job)
        self._jobs.append(job)
        finished = [j for j in self.jobs(job.account_id) if j.status in FINISHED]
        for stale in finished[:-MAX_FINISHED_PER_ACCOUNT]:
            self._jobs.remove(stale)

    def holds(self, *statuses: str) -> bool:
        return any(job.status in statuses for job in list(self._jobs))

    def waiting(self) -> list[ImageJob]:
        """Queued jobs in run order; iterates over a copy, as a render's thread calls this too."""
        queued = [job for job in list(self._jobs) if job.status == QUEUED]
        if len({job.account_id for job in queued}) < 2 or not _turns_on():
            return queued
        return self._turns.order(queued, _account_of)

    def direct_goes_first(self, account_id: str) -> bool:
        """Direct runs go before this account's own jobs always, another's only while its turn is older."""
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
        # On an idle engine the first job renders alone, as a pair would delay its picture.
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
                    continue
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
