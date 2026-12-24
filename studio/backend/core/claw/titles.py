# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import json
import re
from typing import Any, Callable, Optional

_PLACEHOLDER = re.compile(r"(?:Claw|Agent) \d{4}-\d{2}-\d{2} \d{2}:\d{2}")
_CHAT_PLACEHOLDER = "New Chat"
OPENING_CHARS = 1000


def titled(title: Optional[str]) -> bool:
    return bool(title) and title != _CHAT_PLACEHOLDER and not _PLACEHOLDER.fullmatch(title)


def _text(content_json: Optional[str]) -> str:
    try:
        content: Any = json.loads(content_json or "[]")
    except ValueError:
        return ""
    if isinstance(content, str):
        return content.strip()[:OPENING_CHARS]
    parts = content if isinstance(content, list) else []
    text = "".join(
        str(part.get("text") or "")
        for part in parts
        if isinstance(part, dict) and part.get("type") == "text"
    )
    return text.strip()[:OPENING_CHARS]


def openings(conn, thread_ids: list[str]) -> dict[str, Optional[str]]:
    from storage.studio_db import edge_chat_messages
    found = edge_chat_messages(conn, thread_ids, "user", 1, newest = False)
    return {
        thread_id: (_text(rows[0]["content_json"]) or None) if rows else None
        for thread_id, rows in found.items()
    }


def matchers(query: str) -> tuple[Callable[[Any], bool], Callable[[Any], bool]]:
    """Whether a thread's title, and one message's stored content, hold every word of ``query``."""
    from core.claw.prompt import _text_of

    words = query.casefold().split()
    stored = [json.dumps(word, ensure_ascii = False)[1:-1] for word in words]

    def title(value: Any) -> bool:
        return titled(value) and all(word in value.casefold() for word in words)

    def content(value: Any) -> bool:
        raw = str(value or "")
        # Cheap refusal before the parse; it cannot judge text stored with \\u escapes.
        if "\\u" not in raw and not all(word in raw.casefold() for word in stored):
            return False
        try:
            text = _text_of(json.loads(raw)).casefold()
        except ValueError:
            return False
        return all(word in text for word in words)

    return title, content


def opening(thread_id: str) -> dict:
    from storage.studio_db import get_connection

    conn = get_connection()
    try:
        first = conn.execute(
            "SELECT id, created_at, content_json FROM chat_messages"
            " WHERE thread_id = ? AND role = 'user' ORDER BY created_at, id LIMIT 1",
            (thread_id,),
        ).fetchone()
        if first is None:
            return {"user": None, "assistant": None}
        replies = conn.execute(
            "SELECT content_json, metadata_json FROM chat_messages"
            " WHERE thread_id = ? AND role = 'assistant' AND (created_at, id) > (?, ?)"
            " ORDER BY created_at, id LIMIT 20",
            (thread_id, first["created_at"], first["id"]),
        ).fetchall()
    finally:
        conn.close()
    assistant = None
    for row in replies:
        try:
            meta = json.loads(row["metadata_json"] or "{}") or {}
        except ValueError:
            meta = {}
        if isinstance(meta, dict) and (meta.get("claw") or {}).get("delivery"):
            continue
        assistant = _text(row["content_json"])
        break
    return {"user": _text(first["content_json"]) or None, "assistant": assistant}
