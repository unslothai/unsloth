# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""What happened in a conversation, for the Activity tab."""

from __future__ import annotations

import json
from typing import Any, Optional

from core.claw import store
from core.claw.prompt import _text_of

CHAT_DONE_KEY = "chat_done"
TEXT_CHARS = 400
MAX_STEPS = 200


def _claw(metadata: Any) -> dict:
    meta = metadata.get("claw") if isinstance(metadata, dict) else None
    return meta if isinstance(meta, dict) else {}


def _reply(content: Any) -> str:
    """The last text alone: what comes before a tool call is only what it was about to do."""
    parts = content if isinstance(content, list) else [content]
    for part in reversed(parts):
        text = _text_of(part if isinstance(part, str) else [part])
        if text:
            return text[:TEXT_CHARS]
    return ""


def latest(thread_id: str) -> dict:
    from storage.studio_db import get_connection

    query = (
        "SELECT created_at, content_json, metadata_json FROM chat_messages"
        " WHERE thread_id = ? AND role = ? ORDER BY created_at DESC, id DESC LIMIT ?"
    )
    conn = get_connection()
    try:
        asked = conn.execute(query, (thread_id, "user", 1)).fetchone()
        replies = conn.execute(query, (thread_id, "assistant", 5)).fetchall()
    finally:
        conn.close()
    text = None
    for row in replies:
        try:
            meta = _claw(json.loads(row["metadata_json"] or "{}"))
            content = json.loads(row["content_json"] or "[]")
        except ValueError:
            continue
        if not meta.get("delivery") and (text := _reply(content) or None):
            break
    return {"reply": text, "asked_at": asked["created_at"] if asked else None}


def mark(thread_id: str, done: bool) -> None:
    if done:
        store.set_state(CHAT_DONE_KEY, {"id": thread_id, "at": store.now_ms()})
    else:
        store.delete_state(CHAT_DONE_KEY)


def is_done(thread_id: str, current: Optional[str], asked_at: Optional[int]) -> bool:
    """Every past conversation is over; the current one is until the owner writes again."""
    if thread_id != current:
        return True
    marked = store.get_state(CHAT_DONE_KEY) or {}
    return marked.get("id") == thread_id and marked.get("at", 0) >= (asked_at or 0)


def _tool(part: dict) -> dict:
    args, seen = part.get("args"), part.get("provenance")
    return {
        "type": "tool-call",
        "toolName": part.get("toolName") or "",
        "args": {"path": args["path"]} if isinstance(args, dict) and "path" in args else {},
        "provenance": {"mcp_server": seen["mcp_server"]}
        if isinstance(seen, dict) and "mcp_server" in seen
        else None,
    }


def steps(thread_id: str) -> list[dict]:
    from core.scheduled_tasks.scheduler import _shown_branch
    from storage import studio_db

    found: list[dict] = []
    for message in _shown_branch(studio_db.list_chat_messages(thread_id)):
        meta, content = _claw(message.get("metadata")), message.get("content")
        job = meta.get("delivery") if isinstance(meta.get("delivery"), dict) else None
        asked = message.get("role") == "user"
        # A job can report while the reply is still being written.
        step = next((s for s in reversed(found) if s["job"] is None), None)
        if asked or job is not None or step is None:
            step = {
                "id": message["id"],
                "at": message.get("createdAt"),
                "ask": _text_of(content)[:TEXT_CHARS] if asked else None,
                "job": None if job is None else job.get("job") or job.get("jobKind") or "job",
                "job_kind": None if job is None else job.get("jobKind"),
                "failed": False,
                "reply": None,
                "tools": [],
                "files": [],
            }
            found.append(step)
        if asked:
            continue
        step["reply"] = _reply(content) or step["reply"]
        # The other alert says that a job works again.
        if job is not None and job.get("kind") == "alert":
            step["failed"] = not (step["reply"] or "").endswith("is working again.")
        parts = content if isinstance(content, list) else []
        step["tools"] += [
            _tool(p) for p in parts if isinstance(p, dict) and p.get("type") == "tool-call"
        ]
        step["files"] += [
            {key: file.get(key) for key in ("id", "name", "mime")}
            for file in meta.get("files") or []
            if isinstance(file, dict) and file.get("id") and file.get("name")
        ]
    return found[-MAX_STEPS:]
