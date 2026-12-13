# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Memory: what leaves the model's view, a conversation left with /new or the turns Studio compacted
away, is folded into HISTORY.md and its new facts into MEMORY.md, which every chat prompt shows.

Runs as separate requests, never as chat messages, so the owner never sees them. Plain-text output
with two labelled sections parses reliably even from small local models.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone as dt_timezone
from typing import Optional
from zoneinfo import ZoneInfo

from core.claw import workspace

_TURN_CHARS = 2000

INSTRUCTIONS = """You maintain the long-term memory of a personal assistant. Below is part of a conversation between the owner and the assistant, and the assistant's current memory file.

Write exactly two sections and nothing else:

HISTORY: one to three sentences summarizing what happened in this part of the conversation, with names, numbers and file paths someone could search for later.

FACTS:
- one line per durable fact about the owner, their preferences or their projects that is NOT already in the memory file
- write "- none" if there is nothing new

Do not include passing small talk or one-off details."""


def _stamp(ms: Optional[int], tz: str) -> str:
    try:
        zone = ZoneInfo(tz)
    except Exception:
        zone = ZoneInfo("UTC")
    moment = datetime.fromtimestamp((ms or 0) / 1000, tz = dt_timezone.utc).astimezone(zone)
    return moment.strftime("%Y-%m-%d %H:%M")


def unfolded(branch: list[dict], boundary_id: Optional[str]) -> list[dict]:
    """The messages after the boundary: the part of the conversation not in memory yet."""
    ids = [message["id"] for message in branch]
    return branch[ids.index(boundary_id) + 1 :] if boundary_id in ids else branch


def _line(message: dict, tz: str) -> str:
    from core.claw.prompt import _text_of, _tools_note, user_text

    if message.get("role") == "user":
        text, label = user_text(message), "OWNER"
    elif message.get("role") == "assistant":
        text = _text_of(message.get("content"))
        note = _tools_note(message.get("content"))
        # Not the bracketed form: a summary that copied it would reach the chat prompt.
        label = f"ASSISTANT (ran {note[len('[tools used: '):-1]})" if note else "ASSISTANT"
    else:
        return ""
    if not text:
        return ""
    if len(text) > _TURN_CHARS:
        text = text[:_TURN_CHARS] + " [...]"
    return f"[{_stamp(message.get('createdAt'), tz)}] {label}: {text}"


def slices(messages: list[dict], tz: str, max_chars: int) -> list[tuple[list[dict], str]]:
    """The messages in order, cut into slices whose transcripts fit in `max_chars`, each with its
    transcript: one summary request per slice, so a long conversation is read in full."""
    out: list[tuple[list[dict], str]] = []
    group: list[dict] = []
    lines: list[str] = []
    size = 0
    for message in messages:
        line = _line(message, tz)
        if line and lines and size + len(line) > max_chars:
            out.append((group, "\n\n".join(lines)))
            group, lines, size = [], [], 0
        group.append(message)
        if line:
            lines.append(line)
            size += len(line) + 2
    if group:
        out.append((group, "\n\n".join(lines)))
    return out


def parse_output(text: str) -> tuple[str, list[str]]:
    text = re.sub(r"<think>.*?</think>", "", text or "", flags = re.DOTALL).strip()
    history_match = re.search(
        r"HISTORY\s*:\s*(.*?)(?:\n\s*FACTS\s*:|\Z)", text, flags = re.DOTALL | re.IGNORECASE
    )
    facts_match = re.search(r"FACTS\s*:\s*(.*)\Z", text, flags = re.DOTALL | re.IGNORECASE)
    history = (history_match.group(1) if history_match else text).strip()
    history = " ".join(history.split())[:1200]
    facts: list[str] = []
    if facts_match:
        for line in facts_match.group(1).splitlines():
            line = line.strip().lstrip("-*•").strip()
            if not line or line.lower().rstrip(".") in ("none", "nothing new", "n/a"):
                continue
            # Whole: a cut fact reads as complete and wrong. MEMORY_CAP bounds the file.
            facts.append(" ".join(line.split()))
    return history, facts[:12]


def build_request(transcript: str) -> list[dict]:
    memory_text = workspace.read_capped(
        workspace.home() / workspace.MEMORY_FILE, workspace.MEMORY_CAP
    )
    return [
        {"role": "system", "content": INSTRUCTIONS},
        {
            "role": "user",
            "content": f"CURRENT MEMORY FILE:\n{memory_text or '(empty)'}\n\nCONVERSATION:\n"
            + transcript,
        },
    ]


def apply(
    history: str, facts: list[str], first_ms: Optional[int], last_ms: Optional[int], tz: str
) -> tuple[int, int]:
    """Write the results; returns how many facts were new and how many did not fit."""
    span = _stamp(first_ms, tz)
    if last_ms and _stamp(last_ms, tz)[:10] != span[:10]:
        span += f" to {_stamp(last_ms, tz)}"
    if history:
        workspace.append_history(f"[{span}] {history}")
    results = [workspace.remember(fact) for fact in facts]
    return results.count("added"), results.count("full")


def recent_history(limit: int = 5, max_chars: int = 2000) -> str:
    """The last few HISTORY.md entries, for the chat system prompt."""
    path = workspace.home() / workspace.HISTORY_FILE
    try:
        text = path.read_text(encoding = "utf-8")
    except OSError:
        return ""
    entries = [
        block.strip() for block in re.split(r"\n\s*\n", text) if block.strip().startswith("[")
    ]
    joined = "\n".join(entries[-limit:])
    return joined[-max_chars:]
