# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import contextlib
import weakref
from typing import Any, Optional

from fastapi import HTTPException

from core.training.account_jobs import (
    account_is_active,
    job_accounts,
    scheduled_training_fence,
)
from core.training.schedules import request_from_payload
from loggers import get_logger
from storage import training_schedules_db as db
from utils.account_context import AccountContext, arun_as, run_as

logger = get_logger(__name__)

# Longest sleep: asyncio's clock stops while a computer sleeps, so a start due meanwhile runs at most this late.
_POLL_SECONDS = 30.0
_MIN_SLEEP_SECONDS = 1.0
_STOP_GRACE_SECONDS = 5.0
_SETTLE_ATTEMPTS = 3
_SETTLE_RETRY_SECONDS = 1.0
_ERROR_TEXT_LIMIT = 500
_ACCOUNT_INACTIVE_ERROR = "The account is no longer active, so the scheduled run did not start."

_schedulers: "weakref.WeakSet[TrainingScheduleScheduler]" = weakref.WeakSet()


def retire_account_training_schedules(account: AccountContext) -> None:
    # job_accounts() already drops a retired account; its studio.db refuses writes, so drop owed settlements.
    for scheduler in list(_schedulers):
        scheduler.forget_account(account.account_id)
        scheduler.wake()


def _start_request_id(schedule_id: str) -> str:
    return f"schedule-{schedule_id}"


def _error_text(message: Any) -> str:
    if isinstance(message, dict) and isinstance(message.get("message"), str):
        message = message["message"]
    text = str(message or "").strip() or "Training could not be started."
    return text if len(text) <= _ERROR_TEXT_LIMIT else f"{text[:_ERROR_TEXT_LIMIT]}…"


async def _account_inactive(account: AccountContext) -> bool:
    return not await asyncio.to_thread(account_is_active, account)


def _inactive_account_result() -> tuple[str, Optional[str], Optional[str]]:
    return db.MISSED, None, _ACCOUNT_INACTIVE_ERROR


class TrainingScheduleScheduler:
    def __init__(self, app: Any) -> None:
        _schedulers.add(self)
        self.app = app
        self._task: Optional[asyncio.Task] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        # Made in start(): an asyncio.Event is bound to its loop, and a second lifespan may run on another.
        self._wake: Optional[asyncio.Event] = None
        self._stopping = False
        self._last_account: Optional[str] = None
        self._due: Optional[int] = None
        self._reconciled: set[str] = set()
        # Claims still owed a terminal write; retried, never released, so a run cannot start twice.
        self._pending_settlements: dict[
            str, tuple[AccountContext, str, Optional[str], Optional[str]]
        ] = {}

    def start(self) -> None:
        if self._task is not None:
            return
        self._stopping = False
        self._loop = asyncio.get_running_loop()
        self._wake = asyncio.Event()
        self._task = asyncio.create_task(self._run_loop(), name = "training-schedule-scheduler")

    async def stop(self) -> None:
        self._stopping = True
        self.wake()
        task, self._task = self._task, None
        if task is None:
            return
        done, _ = await asyncio.wait({task}, timeout = _STOP_GRACE_SECONDS)
        if not done:
            task.cancel()
            await asyncio.wait({task}, timeout = _STOP_GRACE_SECONDS)

    def wake(self) -> None:
        loop, event = self._loop, self._wake
        if loop is None or event is None or loop.is_closed():
            return
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(event.set)

    async def _run_loop(self) -> None:
        while not self._stopping:
            # Cleared before looking, so a wake that lands while this pass runs is not lost.
            self._wake.clear()
            try:
                await self._retry_settlements()
                claimed = await asyncio.to_thread(self._claim)
                if claimed is not None:
                    account, schedule = claimed
                    if self._stopping:
                        await asyncio.to_thread(self._release, account, schedule)
                        return
                    await arun_as(account, self._execute(account, schedule))
                    continue
                delay = _POLL_SECONDS
                if self._due is not None:
                    delay = min(delay, max(_MIN_SLEEP_SECONDS, (self._due - db.now_ms()) / 1000))
                if self._pending_settlements:
                    delay = min(delay, _SETTLE_RETRY_SECONDS)
            except asyncio.CancelledError:
                raise
            except Exception:
                # Never escape the loop: that would stop every scheduled start for the life of the process.
                logger.exception("training_schedules.loop_iteration_failed")
                delay = 5.0
            if self._stopping:
                return
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._wake.wait(), timeout = delay)

    def _accounts(self) -> list[AccountContext]:
        accounts = job_accounts()
        for index, account in enumerate(accounts):
            if account.account_id == self._last_account:
                return accounts[index + 1 :] + accounts[: index + 1]
        return accounts

    def _claim(self) -> Optional[tuple[AccountContext, dict]]:
        now = db.now_ms()
        self._due = None
        accounts = self._accounts()
        self._reconciled &= {account.account_id for account in accounts}
        for account in accounts:
            if self._stopping:
                return None
            if account.account_id not in self._reconciled:
                try:
                    run_as(account, db.reconcile_startup, now)
                    self._reconciled.add(account.account_id)
                except Exception:
                    logger.exception("training_schedules.reconcile_failed_for_account")
                    continue
            try:
                schedule, due = run_as(account, db.poll, now)
            except Exception:
                logger.exception("training_schedules.claim_failed_for_account")
                continue
            if schedule is not None:
                if self._stopping:
                    self._release(account, schedule)
                    return None
                self._last_account = account.account_id
                return account, schedule
            if due is not None and (self._due is None or due < self._due):
                self._due = due
        return None

    def _release(self, account: AccountContext, schedule: dict) -> None:
        try:
            run_as(account, db.release_claim, schedule["id"])
        except Exception:
            logger.exception("training_schedules.release_failed")

    async def _execute(self, account: AccountContext, schedule: dict) -> None:
        schedule_id = schedule["id"]
        try:
            try:
                status, job_id, error = await self._start(account, schedule_id)
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001 - the claim still has to be settled
                logger.exception("training_schedules.execute_failed", schedule = schedule_id)
                status, job_id, error = db.FAILED, None, _error_text(exc)
            await self._settle(account, schedule_id, status, job_id = job_id, error = error)
        except asyncio.CancelledError:
            # Shutdown is not a failure: release the claim unless the worker already spawned.
            if await asyncio.to_thread(self._training_active, _start_request_id(schedule_id)):
                await self._settle(account, schedule_id, db.STARTED)
            else:
                await asyncio.to_thread(db.release_claim, schedule_id)
            raise

    async def _start(
        self, account: AccountContext, schedule_id: str
    ) -> tuple[str, Optional[str], Optional[str]]:
        if await _account_inactive(account):
            return _inactive_account_result()
        payload = await asyncio.to_thread(db.get_payload, schedule_id)
        if payload is None:
            return (
                db.FAILED,
                None,
                "The saved training configuration could not be read. Schedule the run again.",
            )
        try:
            request = request_from_payload(payload)
            # Tags the spawn, so a shutdown can tell this start from any other active run.
            request.start_request_id = _start_request_id(schedule_id)
        except ValueError:
            logger.warning("training_schedules.invalid_payload", schedule = schedule_id)
            return (
                db.FAILED,
                None,
                "The saved training configuration is no longer valid. Schedule the run again.",
            )

        from routes.training import start_training

        if await _account_inactive(account):
            return _inactive_account_result()
        try:
            with scheduled_training_fence(account):
                response = await start_training(
                    request,
                    current_subject = account.username,
                    via_api_key = False,
                )
        except HTTPException as exc:
            if await _account_inactive(account):
                return _inactive_account_result()
            return db.FAILED, None, _error_text(exc.detail)
        except Exception as exc:  # noqa: BLE001 - the schedule records the failure
            logger.exception("training_schedules.start_failed", schedule = schedule_id)
            if await _account_inactive(account):
                return _inactive_account_result()
            return db.FAILED, None, _error_text(exc)
        if response.status == "error":
            if await _account_inactive(account):
                return _inactive_account_result()
            # An error reply's job_id is whichever run already holds the backend, not this one.
            return db.FAILED, None, _error_text(response.message)
        return db.STARTED, response.job_id or None, None

    @staticmethod
    def _training_active(start_request_id: str) -> bool:
        try:
            from core.training import get_training_backend
            backend = get_training_backend()
            return backend.current_start_request_id == start_request_id and bool(
                backend.is_training_active()
            )
        except Exception:
            return False

    @staticmethod
    async def _write_settlement(
        account: AccountContext,
        schedule_id: str,
        status: str,
        job_id: Optional[str],
        error: Optional[str],
    ) -> bool:
        return await asyncio.to_thread(
            run_as,
            account,
            db.finish_claim,
            schedule_id,
            status,
            job_id = job_id,
            error = error,
        )

    def forget_account(self, account_id: str) -> None:
        for schedule_id, settlement in list(self._pending_settlements.items()):
            if settlement[0].account_id == account_id:
                self._pending_settlements.pop(schedule_id, None)

    async def _retry_settlements(self) -> None:
        for schedule_id, settlement in list(self._pending_settlements.items()):
            if self._stopping:
                return
            account, status, job_id, error = settlement
            try:
                await self._write_settlement(account, schedule_id, status, job_id, error)
            except Exception:
                logger.exception("training_schedules.finish_retry_failed", schedule = schedule_id)
                if await _account_inactive(account):
                    self._pending_settlements.pop(schedule_id, None)
            else:
                self._pending_settlements.pop(schedule_id, None)

    async def _settle(
        self,
        account: AccountContext,
        schedule_id: str,
        status: str,
        *,
        job_id: Optional[str] = None,
        error: Optional[str] = None,
    ) -> None:
        settlement = (account, status, job_id, error)
        for attempt in range(_SETTLE_ATTEMPTS):
            try:
                await self._write_settlement(account, schedule_id, status, job_id, error)
                self._pending_settlements.pop(schedule_id, None)
                return
            except Exception:
                logger.exception("training_schedules.finish_failed", schedule = schedule_id)
            if await _account_inactive(account):
                return
            if attempt + 1 < _SETTLE_ATTEMPTS:
                await asyncio.sleep(_SETTLE_RETRY_SECONDS)
        self._pending_settlements[schedule_id] = settlement
        logger.error("training_schedules.finish_retry_pending", schedule = schedule_id)
