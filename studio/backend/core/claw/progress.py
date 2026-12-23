# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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
    parts = content if isinstance(content, list) else [content]
    for part in reversed(parts):
        text = _text_of(part if isinstance(part, str) else [part])
        if text:
            return text[:TEXT_CHARS]
    return ""


def latest(thread_id: str) -> dict:
    from storage import studio_db
    with studio_db.connection() as conn:
        return _latest(conn, [thread_id])[thread_id]


def _latest(conn, thread_ids: list[str]) -> dict[str, dict]:
    from storage.studio_db import edge_chat_messages

    asked = edge_chat_messages(conn, thread_ids, "user", 1)
    found = {
        i: {"reply": None, "asked_at": rows[0]["created_at"] if rows else None}
        for i, rows in asked.items()
    }
    left = thread_ids
    # Most conversations end with a reply; only those that do not are read further back.
    for count in (1, 5):
        replies = edge_chat_messages(conn, left, "assistant", count)
        for thread_id, rows in replies.items():
            found[thread_id]["reply"] = next(filter(None, map(_replied, rows)), None)
        left = [i for i, rows in replies.items() if rows and found[i]["reply"] is None]
    return found


def _replied(row: Any) -> str:
    try:
        meta = _claw(json.loads(row["metadata_json"] or "{}"))
        content = json.loads(row["content_json"] or "[]")
    except ValueError:
        return ""
    return "" if meta.get("delivery") else _reply(content)


def views(threads: list[dict], current: Optional[str]) -> list[dict]:
    from core.claw import titles
    from storage import studio_db

    named = {thread["id"]: titles.titled(thread.get("title")) for thread in threads}
    with studio_db.connection() as conn:
        last = _latest(conn, list(named))
        openings = titles.openings(conn, [i for i, is_named in named.items() if not is_named])
    return [
        {
            "thread_id": thread["id"],
            "title": thread.get("title"),
            "titled": named[thread["id"]],
            "opening": openings.get(thread["id"]),
            "created_at": thread.get("createdAt"),
            "updated_at": thread.get("updatedAt"),
            "reply": last[thread["id"]]["reply"],
            "done": is_done(thread["id"], current, last[thread["id"]]["asked_at"]),
        }
        for thread in threads
    ]


def mark(thread_id: str, done: bool) -> None:
    if done:
        store.set_state(CHAT_DONE_KEY, {"id": thread_id, "at": store.now_ms()})
    else:
        store.delete_state(CHAT_DONE_KEY)


def is_done(thread_id: str, current: Optional[str], asked_at: Optional[int]) -> bool:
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
