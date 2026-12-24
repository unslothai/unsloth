# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Keeps passage numbers unique across a chat's searches, so an answer's [3] names one passage."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any
from xml.sax.saxutils import quoteattr

# Beside the passages, as small models pass over the same request in the system prompt.
CITE_REMINDER = "\n\n(End each sentence that uses a passage with that passage's id in square brackets, like [{example}].)"

_HEADER = re.compile(r'^<chunk id="(\d+)" source=', re.MULTILINE)


def last_citation(conversation: Sequence[Mapping[str, Any]]) -> int:
    """The highest passage number among the document searches in ``conversation``, 0 when there are none."""
    highest = 0
    for message in conversation:
        content = message.get("content")
        # Not by tool name, which a replayed result may lack.
        if message.get("role") == "tool" and isinstance(content, str) and _HEADER.match(content):
            highest = max([highest, *(int(n) for n in _HEADER.findall(content))])
    return highest


def cite_reminder(sources: Sequence[Mapping[str, Any]]) -> str:
    first = next((source["citationId"] for source in sources if source.get("citationId")), None)
    return CITE_REMINDER.format(example = first) if first else ""


def renumber(text: str, sources: list[dict], after: int) -> str:
    """Moves the passages of one search past ``after``, in ``sources`` and in the model's ``text``."""
    if after <= 0:
        return text
    parts, at = [], 0
    for source in sources:
        number = source.get("citationId")
        if not isinstance(number, int):
            continue
        source["citationId"] = number + after
        header = f'<chunk id="{number}" source={quoteattr(source.get("filename") or "unknown")}'
        found = text.find(header, at)
        # A result cut to fit the context can end before its last passages.
        if found < 0:
            continue
        parts += [text[at:found], f'<chunk id="{number + after}"']
        at = found + len(f'<chunk id="{number}"')
        # Step over the passage itself, which may quote markup like this.
        body = text.find("\n", at) + 1
        end = body + len(source.get("text") or "")
        if text[body:end] == (source.get("text") or ""):
            parts.append(text[at:end])
            at = end
    return "".join(parts) + text[at:]
