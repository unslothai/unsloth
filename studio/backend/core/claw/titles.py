# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Conversation titles. The window names a conversation with Chat's title logic after a turn
(frontend features/claw/conversation-title.ts) and stores it as the thread's title; until then the
thread keeps the title it was created with, and the menu shows its first message, as Chat's
fallback title does."""

from __future__ import annotations

import json
import re
from typing import Any, Optional

# What Conversation.new_thread names a conversation, and Chat's own name for an untitled chat.
_PLACEHOLDER = re.compile(r"Claw \d{4}-\d{2}-\d{2} \d{2}:\d{2}")
_CHAT_PLACEHOLDER = "New Chat"
# Enough for Chat's fallback (the first line, 120 characters) and for the excerpt its title
# request sends (256 characters of the message, 384 of the reply).
OPENING_CHARS = 1000


def titled(title: Optional[str]) -> bool:
    return bool(title) and title != _CHAT_PLACEHOLDER and not _PLACEHOLDER.fullmatch(title)


def _text(content_json: Optional[str]) -> str:
    """The text parts joined, as Chat reads a message for its title."""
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


def opening(thread_id: str) -> dict:
    """The conversation's first owner message and the first reply after it (a job's report written
    into the conversation is not a reply), read without loading the whole conversation."""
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
