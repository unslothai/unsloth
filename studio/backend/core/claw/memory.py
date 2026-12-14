# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Handoff notes: a conversation left with /new gets one short note in HISTORY.md, so the next
conversation knows what was going on. Within a conversation Studio compacts the context, as in
Chat, and the conversation itself stays in Studio. Durable facts reach USER.md and MEMORY.md only
through the agent's own edits or the owner's, never from a summary.

The note is a separate request, never a chat message, so the owner never sees it.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone as dt_timezone
from typing import Optional
from zoneinfo import ZoneInfo

from core.claw import workspace

_TURN_CHARS = 2000
# Five notes of this size fill what the chat prompt shows of HISTORY.md.
NOTE_CHARS = 400

INSTRUCTIONS = f"""You write a handoff note between two conversations of a personal assistant. Below is the end of a conversation between the owner and the assistant.

In one to three sentences, at most {NOTE_CHARS} characters, say what the conversation was about, what was decided and what is still open or in progress, with the names, numbers and file paths needed to pick it up. Write only the note."""


def _stamp(ms: Optional[int], tz: str) -> str:
    try:
        zone = ZoneInfo(tz)
    except Exception:
        zone = ZoneInfo("UTC")
    moment = datetime.fromtimestamp((ms or 0) / 1000, tz = dt_timezone.utc).astimezone(zone)
    return moment.strftime("%Y-%m-%d %H:%M")


def _line(message: dict, tz: str) -> str:
    from core.claw.prompt import _text_of, _tools_note, user_text

    if message.get("role") == "user":
        text, label = user_text(message), "OWNER"
    elif message.get("role") == "assistant":
        text = _text_of(message.get("content"))
        note = _tools_note(message.get("content"))
        # Not the bracketed form: a note that copied it would reach the chat prompt.
        label = f"ASSISTANT (ran {note[len('[tools used: '):-1]})" if note else "ASSISTANT"
    else:
        return ""
    if not text:
        return ""
    if len(text) > _TURN_CHARS:
        text = text[:_TURN_CHARS] + " [...]"
    return f"[{_stamp(message.get('createdAt'), tz)}] {label}: {text}"


def transcript(messages: list[dict], tz: str, max_chars: int) -> str:
    """The newest messages whose transcript fits in `max_chars`: where the conversation ended up."""
    lines: list[str] = []
    size = 0
    for message in reversed(messages):
        line = _line(message, tz)
        if not line:
            continue
        if lines and size + len(line) > max_chars:
            lines.append("[...]")
            break
        lines.append(line)
        size += len(line) + 2
    return "\n\n".join(reversed(lines))


def build_request(text: str) -> list[dict]:
    return [
        {"role": "system", "content": INSTRUCTIONS},
        {"role": "user", "content": "CONVERSATION:\n" + text},
    ]


def note_entry(output: str, first_ms: Optional[int], last_ms: Optional[int], tz: str) -> str:
    """The model's note as a dated HISTORY.md entry, or "" when it wrote nothing usable."""
    note = " ".join(re.sub(r"<think>.*?</think>", "", output or "", flags = re.DOTALL).split())
    note = re.sub(r"^(handoff note|note)\s*:\s*", "", note, flags = re.IGNORECASE)
    if len(note) > NOTE_CHARS:
        # Whole sentences: a cut one reads as complete and wrong.
        cut = note[:NOTE_CHARS]
        note = cut[: cut.rfind(". ") + 1] or cut
    if not note:
        return ""
    span = _stamp(first_ms, tz)
    if last_ms and _stamp(last_ms, tz)[:10] != span[:10]:
        span += f" to {_stamp(last_ms, tz)}"
    return f"[{span}] {note}"


def recent_history(max_chars: int = 2000) -> str:
    """HISTORY.md's notes, for the chat system prompt."""
    return "\n".join(workspace.history_entries()[-workspace.HISTORY_KEEP :])[-max_chars:]
