# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Claw turns, live in the Claw window: each attempt is mirrored into a Studio chat generation run,
which Studio's chat view already follows (reasoning, text, tool and approval cards), and the claw
writes the reply into the run's assistant row when the turn ends."""

from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Callable, Optional

from loggers import get_logger

from storage import chat_generation_runs_db as runs_db

logger = get_logger(__name__)

RUN_PREFIX = "claw-"
FLUSH_S = 0.05
TOUCH_EVERY_S = 30.0
CANCEL_CHECK_S = 1.0


class RunMirror:
    def __init__(
        self,
        run_id: str,
        worker_token: str,
        thread_id: str,
        assistant_message_id: str,
        on_cancel: Callable[[], None],
    ) -> None:
        self.run_id = run_id
        self.thread_id = thread_id
        self.assistant_message_id = assistant_message_id
        self._token = worker_token
        self._on_cancel = on_cancel
        self._pending: list[tuple] = []
        self._closed = False
        self._task: Optional[asyncio.Task] = None

    @classmethod
    async def open(
        cls,
        *,
        thread_id: str,
        user_message_id: str,
        owner_subject: str,
        kind: str,
        origins: list[str],
        model: Optional[str],
        session_id: Optional[str],
        on_cancel: Callable[[], None],
    ) -> "RunMirror":
        run_id = f"{RUN_PREFIX}{uuid.uuid4().hex}"
        assistant_id = str(uuid.uuid4())
        payload = {
            "model": model or "",
            "messages": [],
            "session_id": session_id,
            # Read by the window: it follows this run but never saves its content.
            "contentWriter": "server",
            "claw": {"kind": kind, "origins": origins},
        }

        def create() -> str:
            try:
                runs_db.create_run(
                    run_id = run_id,
                    owner_subject = owner_subject,
                    thread_id = thread_id,
                    user_message_id = user_message_id,
                    assistant_message_id = assistant_id,
                    request_payload = payload,
                )
            except runs_db.ChatGenerationConflictError:
                # A claw run an earlier attempt could not close still holds the thread.
                for run in runs_db.list_active(thread_id):
                    if str(run["id"]).startswith(RUN_PREFIX):
                        runs_db.discard_server_run(run["id"], error = "Superseded.")
                runs_db.create_run(
                    run_id = run_id,
                    owner_subject = owner_subject,
                    thread_id = thread_id,
                    user_message_id = user_message_id,
                    assistant_message_id = assistant_id,
                    request_payload = payload,
                )
            token = runs_db.get_worker_token(run_id)
            runs_db.mark_running(run_id, token)
            return token

        token = await asyncio.to_thread(create)
        mirror = cls(run_id, token, thread_id, assistant_id, on_cancel)
        mirror._task = asyncio.create_task(mirror._keepalive(), name = f"claw-mirror-{run_id}")
        return mirror

    def feed(self, event: dict) -> None:
        """One stream event, copied now: the collector changes the dict after this."""
        if not self._closed:
            self._pending.append(("chunk", json.loads(json.dumps(event)), runs_db.now_ms()))

    async def _flush(self) -> None:
        if not self._pending:
            return
        batch, self._pending = self._pending, []
        try:
            await asyncio.to_thread(runs_db.append_events, self.run_id, self._token, batch)
        except Exception:
            logger.exception("claw: could not write the live run %s", self.run_id)

    async def _keepalive(self) -> None:
        """Write events as they come, keep the run's lease while tools or approvals wait, and turn
        the window's Stop on the run into a stop of the turn."""
        touched = checked = time.monotonic()
        cancelled = False
        while not self._closed:
            await asyncio.sleep(FLUSH_S)
            await self._flush()
            now = time.monotonic()
            if now - touched >= TOUCH_EVERY_S:
                touched = now
                await asyncio.to_thread(runs_db.touch_progress, self.run_id)
            if not cancelled and now - checked >= CANCEL_CHECK_S:
                checked = now
                state = await asyncio.to_thread(runs_db.get_run_state, self.run_id)
                if state and state["status"] in ("cancelling", "cancelled"):
                    cancelled = True
                    self._on_cancel()

    async def _close(self) -> None:
        self._closed = True
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions = True)
            self._task = None
        await self._flush()

    async def settle(
        self,
        status: str,
        parts: list[dict],
        metadata: dict,
        finish_reason: Optional[str] = None,
        error: Optional[str] = None,
    ) -> None:
        await self._close()
        await asyncio.to_thread(
            runs_db.settle_server_run,
            self.run_id,
            worker_token = self._token,
            status = status,
            content = parts,
            metadata = metadata,
            finish_reason = finish_reason,
            error = error,
        )

    async def discard(self, error: str) -> None:
        """A failed attempt: no reply stays behind (a retry opens a new run)."""
        await self._close()
        await asyncio.to_thread(runs_db.discard_server_run, self.run_id, error = error)

    def discard_now(self, error: str) -> None:
        """discard, from a task that is shutting down and must not await."""
        self._closed = True
        if self._task is not None:
            self._task.cancel()
        try:
            runs_db.discard_server_run(self.run_id, error = error)
        except Exception:
            logger.exception("claw: could not discard the live run %s", self.run_id)

    @staticmethod
    def sweep_orphans() -> int:
        """At claw start: the empty replies of runs a restart cut off. Their messages are answered
        again, with new runs."""
        count = 0
        for run_id in runs_db.list_server_runs(RUN_PREFIX):
            count += int(runs_db.discard_server_run(run_id, error = "Unsloth restarted."))
        return count
