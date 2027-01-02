# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from typing import TYPE_CHECKING, Any, Optional

from core.claw import memory_view, prompt, store, workspace

if TYPE_CHECKING:
    from core.claw.service import ClawService
    from core.claw.tools import ClawContext

THREAD_STATE_KEY = "thread_id"
THREAD_OWNER_KEY = "thread_owner"
USAGE_PREFIX = "usage:"
LAST_INBOUND_KEY = "last_inbound_ms"
DELIVERIES_KEY = "pending_deliveries"
_deliveries_lock = threading.Lock()


def save_message(
    thread_id: str,
    message_id: str,
    parent_id: Optional[str],
    role: str,
    text: str,
    claw: dict,
    created_at: int,
) -> None:
    from storage import studio_db
    studio_db.sync_chat_messages(
        thread_id,
        [
            {
                "id": message_id,
                "threadId": thread_id,
                "parentId": parent_id,
                "role": role,
                "content": [{"type": "text", "text": text}],
                "metadata": {"claw": claw},
                "createdAt": created_at,
            }
        ],
        return_rows = False,
    )


def add_note(thread_id: str, message_id: str, kind: str, note: str) -> None:
    """Saved with the owner's message, so that every later prompt repeats it unchanged."""
    from storage import studio_db

    row = studio_db.get_chat_message(thread_id, message_id)
    if row is None:
        return
    claw = dict((row.get("metadata") or {}).get("claw") or {})
    notes = dict(claw.get("notes") or {})
    notes[kind] = "\n".join(part for part in (notes.get(kind), note) if part)
    metadata = {**(row.get("metadata") or {}), "claw": {**claw, "notes": notes}}
    studio_db.sync_chat_messages(thread_id, [{**row, "metadata": metadata}], return_rows = False)


class Conversation:
    def __init__(self, claw: "ClawService") -> None:
        self.claw = claw

    def owner_key(self) -> Any:
        telegram = self.claw.config.get("telegram") or {}
        return telegram.get("owner_user_id")

    def ensure_thread(self) -> str:
        from core.claw.history import SINCE_KEY
        from storage import studio_db

        thread_id = store.get_state(THREAD_STATE_KEY)
        # Another Telegram account never inherits conversations (search tools could read them back).
        stored, current = store.get_state(THREAD_OWNER_KEY), self.owner_key()
        if thread_id and studio_db.get_chat_thread(thread_id):
            if stored is None or current is None or stored == current:
                if stored is None and current is not None:
                    store.set_state(THREAD_OWNER_KEY, current)
                return thread_id
        if stored is not None and current is not None and stored != current:
            store.set_state(SINCE_KEY, store.now_ms())
        return self.new_thread()

    def new_thread(self) -> str:
        from storage import studio_db

        thread_id = str(uuid.uuid4())
        now = store.now_ms()
        project_id = store.get_state(workspace.PROJECT_STATE_KEY)
        studio_db.upsert_chat_thread(
            {
                "id": thread_id,
                "title": f"Agent {time.strftime('%Y-%m-%d %H:%M')}",
                "modelType": "base",
                "modelId": self.claw.config.get("model") or "claw",
                "createdAt": now,
                "updatedAt": now,
                "projectId": project_id,
                "archived": False,
            }
        )
        store.set_state(THREAD_STATE_KEY, thread_id)
        store.set_state(THREAD_OWNER_KEY, self.owner_key())
        return thread_id

    def turn_thread(self, thread_id: Optional[str]) -> str:
        from storage import studio_db
        if thread_id and studio_db.get_chat_thread(thread_id):
            return thread_id
        return self.ensure_thread()

    def save_user_message(self, inbound: dict, thread_id: str) -> bool:
        from storage import studio_db

        if studio_db.get_chat_message(thread_id, inbound["id"]) is not None:
            return False
        previous = store.get_state(LAST_INBOUND_KEY)
        prefix = prompt.time_prefix(inbound["sentAt"], self.claw.timezone, previous)
        store.set_state(LAST_INBOUND_KEY, inbound["sentAt"])
        body = inbound["text"].strip()
        notes = [f["note"] for f in inbound["files"] if f.get("note")]
        if inbound.get("replyTo") and inbound["replyTo"].get("text"):
            body = f'(Replying to: "{inbound["replyTo"]["text"]}")\n{body}'.strip()
        model_text = "\n\n".join(part for part in [body, *notes] if part)
        replaced = (inbound.get("replyTo") or {}).get("replaces")
        replaced = studio_db.get_chat_message(thread_id, replaced) if replaced else None
        save_message(
            thread_id,
            inbound["id"],
            replaced["parentId"] if replaced else self.branch_leaf(thread_id),
            "user",
            inbound["text"] or "(file)",
            {
                "prefix": prefix,
                "modelText": model_text,
                "inboundId": inbound["id"],
                "channel": inbound.get("channel") or "telegram",
                "files": inbound["files"],
            },
            max(store.now_ms(), inbound["createdAt"]),
        )
        return True

    @staticmethod
    def queue_deliveries(items: list[dict]) -> None:
        with _deliveries_lock:
            store.set_state(DELIVERIES_KEY, [*store.get_state(DELIVERIES_KEY, []), *items])

    async def drain_deliveries(self) -> None:
        """Between turns only: a report written beside a reply in flight would fork the branch."""
        items = await asyncio.to_thread(store.get_state, DELIVERIES_KEY, [])
        if not items:
            return
        thread_id = await asyncio.to_thread(self.ensure_thread)
        for item in items:
            await asyncio.to_thread(self.write_delivery, thread_id, item)
            self.claw.emit(
                "delivery",
                thread_id = thread_id,
                kind = item.get("kind"),
                job = item.get("job"),
                job_kind = item.get("jobKind"),
                text = item.get("text", "")[:300],
                telegram = bool(item.get("telegram")),
            )
        await asyncio.to_thread(_drop_written, [item.get("id") for item in items])

    def write_delivery(self, thread_id: str, item: dict) -> None:
        from storage import studio_db

        message_id = str(uuid.UUID(hex = item["id"]))
        if studio_db.get_chat_message(thread_id, message_id) is not None:
            return
        delivery = {key: item.get(key) for key in ("kind", "job", "jobKind", "at", "telegram")}
        save_message(
            thread_id,
            message_id,
            self.branch_leaf(thread_id),
            "assistant",
            item.get("text") or "",
            {"delivery": delivery, "files": item.get("files") or []},
            max(store.now_ms(), int(item.get("at") or 0)),
        )

    @staticmethod
    def branch_leaf(thread_id: str) -> Optional[str]:
        from core.scheduled_tasks.scheduler import _shown_branch
        from storage import studio_db

        branch = _shown_branch(studio_db.list_chat_message_links(thread_id))
        return branch[-1]["id"] if branch else None

    async def count_tokens(self, body: dict, context: "ClawContext") -> tuple[Optional[int], Any]:
        from fastapi import HTTPException

        from core.claw import tools as claw_tools
        from loggers import get_logger
        from models.inference import ChatCountTokensRequest
        from routes.inference import chat_count_tokens

        logger = get_logger(__name__)
        token = claw_tools.activate(context)
        try:
            result = await chat_count_tokens(
                ChatCountTokensRequest.model_validate(body),
                current_subject = self.claw.owner_subject,
                request = self.claw.models.internal_request("/api/inference/chat/count_tokens"),
                via_api_key = False,
            )
        except HTTPException as exc:
            logger.info("claw: token count refused (%s): %s", exc.status_code, exc.detail)
            return exc.status_code, exc.detail
        except Exception as exc:
            logger.warning("claw: token count failed: %s", exc)
            return None, str(exc)
        finally:
            claw_tools.deactivate(token)
        try:
            return result.status_code, json.loads(bytes(result.body))
        except ValueError:
            return result.status_code, None

    async def context_report(self) -> str:
        from core.claw.models import is_connection

        claw = self.claw
        state = await claw.models.model_state()
        window = state.get("context")
        thread_id = await asyncio.to_thread(self.ensure_thread)
        context = claw.context("chat")
        files = await asyncio.to_thread(memory_view.held, thread_id, window)
        system = await asyncio.to_thread(claw.system_prompt, "chat", context, None, window, files)
        history = await asyncio.to_thread(prompt.history_messages, thread_id, window = window)
        messages = [{"role": "system", "content": system}, *history]
        if len(messages) == 1:
            messages.append({"role": "user", "content": "."})
        body = {
            "model": state.get("model") or "",
            "messages": messages,
            "thread_id": thread_id,
            "session_id": workspace.session_id(),
            "context_overflow": "truncate_oldest",
            "breakdown": True,
            **claw.tool_fields("chat", bool(state.get("vision")), context = context),
            **({"studio_tool_history": True} if prompt.has_tool_history(history) else {}),
        }
        for key in (
            "run_tools_locally",
            "background_tool_calls",
            "nudge_tool_calls",
            "image_generator",
        ):
            body.pop(key, None)
        counted, code = None, None
        turn_active = claw.lane.turn_active
        # Only the provider can count for a connection, and no local model may be loaded to ask.
        connected = is_connection(state.get("model") or "")
        if state.get("ready") and not turn_active and not connected:
            code, counted = await self.count_tokens(body, context)
        turns = sum(
            1
            for message in history
            if message.get("role") in ("user", "assistant") and not message.get("tool_calls")
        )
        if code == 200 and isinstance(counted, dict) and counted.get("input_tokens"):
            total = int(counted["input_tokens"])
            lines = [f"Context: {_k(total)} of {_k(window)} tokens{_share(total, window)}"]
            parts = (
                counted.get("breakdown") if isinstance(counted.get("breakdown"), dict) else counted
            )
            labels = (
                ("system", "System prompt (persona, memory, rules)"),
                ("tools", "Tool definitions"),
                ("messages", "Conversation"),
            )
            for key, label in labels:
                value = parts.get(key)
                if isinstance(value, (int, float)):
                    suffix = ""
                    if key == "tools" and isinstance(parts.get("tool_names"), list):
                        suffix = f" ({len(parts['tool_names'])} tools)"
                    if key == "messages":
                        suffix = f" ({turns} messages since /new)"
                    lines.append(f"  {label}: {_k(int(value))}{suffix}")
            return "\n".join(lines)
        last = await asyncio.to_thread(store.get_state, USAGE_PREFIX + thread_id)
        if isinstance(last, dict) and last.get("tokens"):
            said = f"Context after the last reply: {_k(last['tokens'])}"
            if connected:
                of = f" of {_k(window)}" if window else ""
                share = _share(last["tokens"], window)
                return f"{said}{of} tokens{share}. {turns} messages since /new."
            refusal = str(counted).rstrip(".") if isinstance(counted, str) else ""
            why = (
                "a reply is in progress"
                if turn_active
                else f"Unsloth could not count it now: {refusal}"
                if refusal
                else "it could not be counted right now"
            )
            return (
                f"{said} of {_k(window)} tokens"
                f"{_share(last['tokens'], window)} ({why}). {turns} messages since /new."
            )
        size = f" Model window: {_k(window)} tokens." if window else ""
        return f"No reply in this conversation yet.{size}"


def _drop_written(ids: list) -> None:
    written = set(ids)
    with _deliveries_lock:
        store.set_state(
            DELIVERIES_KEY,
            [item for item in store.get_state(DELIVERIES_KEY, []) if item.get("id") not in written],
        )


def _k(value: Optional[int]) -> str:
    if not value:
        return "?"
    return f"{value / 1000:.1f}k" if value >= 1000 else str(value)


def _share(used: int, window: Optional[int]) -> str:
    return f" ({used * 100 // window}%)" if window else ""
