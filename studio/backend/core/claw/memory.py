# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Memory consolidation: fold older chat turns into HISTORY.md and new facts into MEMORY.md.

Runs as a separate request, never as a chat message, so the owner never sees it. Plain-text output
with two labelled sections parses reliably even from small local models.
"""

from __future__ import annotations

import re
from datetime import datetime, timezone as dt_timezone
from typing import Optional
from zoneinfo import ZoneInfo

from core.claw import workspace

KEEP_TAIL_MESSAGES = 6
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


def split_for_consolidation(
    branch: list[dict],
    boundary_id: Optional[str],
    keep_tail: int = KEEP_TAIL_MESSAGES,
) -> tuple[list[dict], Optional[str]]:
    """Messages to fold (after the boundary, before the last `keep_tail`, which the next turn
    still shows) and the new boundary id. A conversation left with /new keeps no tail."""
    if boundary_id:
        ids = [message["id"] for message in branch]
        if boundary_id in ids:
            branch = branch[ids.index(boundary_id) + 1 :]
    if not branch or len(branch) <= keep_tail:
        return [], None
    fold = branch[: len(branch) - keep_tail]
    # Cut before a user message so the kept tail opens on the owner.
    while fold and len(fold) < len(branch) and branch[len(fold)].get("role") != "user":
        fold = fold[:-1]
    if not fold:
        return [], None
    return fold, fold[-1]["id"]


def transcript(messages: list[dict], tz: str, max_chars: int) -> str:
    from core.claw.prompt import _text_of, _tools_note, user_text

    lines = []
    for message in messages:
        role = message.get("role")
        if role == "user":
            text = user_text(message)
            label = "OWNER"
        elif role == "assistant":
            text = _text_of(message.get("content"))
            note = _tools_note(message.get("content"))
            # Not the bracketed form: a summary that copied it would reach the chat prompt.
            label = f"ASSISTANT (ran {note[len('[tools used: '):-1]})" if note else "ASSISTANT"
        else:
            continue
        if not text:
            continue
        if len(text) > _TURN_CHARS:
            text = text[:_TURN_CHARS] + " [...]"
        lines.append(f"[{_stamp(message.get('createdAt'), tz)}] {label}: {text}")
    joined = "\n\n".join(lines)
    if len(joined) > max_chars:
        joined = "[...]\n" + joined[-max_chars:]
    return joined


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
            facts.append(" ".join(line.split())[:300])
    return history, facts[:12]


def build_request(messages: list[dict], tz: str, max_chars: int) -> list[dict]:
    memory_text = workspace.read_capped(
        workspace.home() / workspace.MEMORY_FILE, workspace.MEMORY_CAP
    )
    return [
        {"role": "system", "content": INSTRUCTIONS},
        {
            "role": "user",
            "content": f"CURRENT MEMORY FILE:\n{memory_text or '(empty)'}\n\nCONVERSATION:\n"
            + transcript(messages, tz, max_chars),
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
