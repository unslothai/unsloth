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
        # Tool cards as the window's follower names them (see _card_ids): one record per card,
        # [backend id, seq of its first tool_start, seq of its latest one].
        self._cards: list[list] = []
        self._open_cards: dict[str, list] = {}
        self._seq_for: dict[int, tuple[list, int]] = {}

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
        if self._closed:
            return
        payload = json.loads(json.dumps(event))
        self._pending.append(("chunk", payload, runs_db.now_ms()))
        tool = payload if isinstance(payload.get("type"), str) else payload.get("_toolEvent")
        if not isinstance(tool, dict) or not tool.get("tool_name"):
            return
        backend = str(tool.get("tool_call_id") or "")
        if tool.get("type") == "tool_start":
            card = self._open_cards.get(backend) if backend else None
            if card is None:
                card = [backend, None, None]
                self._cards.append(card)
                if backend:
                    self._open_cards[backend] = card
                self._seq_for[id(payload)] = (card, 1)
            else:
                self._seq_for[id(payload)] = (card, 2)
        elif tool.get("type") == "tool_end" and backend:
            self._open_cards.pop(backend, None)

    async def _flush(self) -> None:
        if not self._pending:
            return
        batch, self._pending = self._pending, []
        try:
            seqs = await asyncio.to_thread(runs_db.append_events, self.run_id, self._token, batch)
        except Exception:
            logger.exception("claw: could not write the live run %s", self.run_id)
            return
        for (_kind, payload, _at), seq in zip(batch, seqs):
            known = self._seq_for.pop(id(payload), None)
            if known is not None:
                card, slot = known
                if slot == 1:
                    card[1] = card[2] = seq
                else:
                    card[2] = seq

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
        parts, renamed = self._card_ids(parts)
        await asyncio.to_thread(
            runs_db.settle_server_run,
            self.run_id,
            worker_token = self._token,
            status = status,
            content = parts,
            metadata = _renamed_ledgers(metadata, renamed),
            finish_reason = finish_reason,
            error = error,
        )

    def _card_ids(self, parts: list[dict]) -> tuple[list[dict], dict[str, str]]:
        """The reply's tool calls under the ids the window's follower gave their cards
        ("<backend id>:<run>:<seq of the first tool_start>"), as Chat saves a followed run: the
        view then reads the saved reply as the one it showed, not as other cards beside it.
        Also returns {old id: new id}."""
        calls = [
            part for part in parts if isinstance(part, dict) and part.get("type") == "tool-call"
        ]
        if len(calls) != len(self._cards) or any(card[1] is None for card in self._cards):
            return parts, {}
        named, renamed = {}, {}
        for part, (backend, first, latest) in zip(calls, self._cards):
            new_id = f"{backend or 'tool'}:{self.run_id}:{first}"
            renamed[str(part.get("toolCallId"))] = new_id
            named[id(part)] = {
                **part,
                "toolCallId": new_id,
                "backendToolCallId": backend,
                "generationToolCallId": f"{self.run_id}:{latest}",
            }
        return [named.get(id(part), part) for part in parts], renamed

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


def _renamed_ledgers(metadata: dict, renamed: dict[str, str]) -> dict:
    """Provider replay data keyed by tool call (OpenAI reasoning items) under the new ids."""
    if not renamed:
        return metadata
    out = dict(metadata)
    for key, value in metadata.items():
        if isinstance(value, dict) and isinstance(value.get("byToolCall"), dict):
            out[key] = {
                **value,
                "byToolCall": {renamed.get(k, k): v for k, v in value["byToolCall"].items()},
            }
    return out
