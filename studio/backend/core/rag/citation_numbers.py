# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Passage numbers stay unique across a chat."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

# Small models pass over this in the system prompt.
CITE_REMINDER = "\n\n(End each sentence that uses a passage with the source marker 【source:{example}】, replacing the number with the passage id. Keep ordinary bracketed numbers unchanged.)"

_HEADER = re.compile(r'^<chunk id="(\d{1,6})" source=', re.MULTILINE)
_REMOVED = re.compile(r"(?:\A|\n</chunk>\n\n)Passage (\d{1,6}) was removed\.")


def without_removed_passages(text: str, removed: set[int]) -> str:
    from core.inference.tool_call_parser import RAG_STALE_SEARCH_NUDGE

    headers = list(_HEADER.finditer(text))
    if not any(int(h[1]) in removed for h in headers):
        return text
    body = text.removesuffix(RAG_STALE_SEARCH_NUDGE)
    reminder = CITE_REMINDER.format(example = headers[0][1])
    passages = body.removesuffix(reminder)
    # A result clipped to the remaining context can lack the final closing tag.
    ends = [h.start() for h in headers[1:]] + [len(passages)]
    kept = [
        passages[h.start() : end].rstrip()
        for h, end in zip(headers, ends)
        if int(h[1]) not in removed
    ]
    highest = max(int(h[1]) for h in headers)
    if highest in removed:
        kept.append(f"Passage {highest} was removed.")
    result = text[: headers[0].start()] + "\n\n".join(kept)
    if body.endswith(reminder) and (first := _HEADER.search(result)):
        result += CITE_REMINDER.format(example = first[1])
    return result + text[len(body) :]


def last_citation(conversation: Sequence[Mapping[str, Any]]) -> int:
    from core.inference.tool_call_parser import RAG_SEARCH_TOOLS
    from core.inference.tools import _DOCUMENT_MOVED_NOTE

    highest = 0
    for message in conversation:
        content = message.get("content")
        # A replayed result may lack its tool's name.
        if message.get("name") and message["name"] not in RAG_SEARCH_TOOLS:
            continue
        if message.get("role") == "tool" and isinstance(content, str):
            if _HEADER.match(content) or content.startswith(_DOCUMENT_MOVED_NOTE):
                highest = max([highest, *(int(n) for n in _HEADER.findall(content))])
            if " was removed." in content and (removed := _REMOVED.search(content)):
                highest = max(highest, int(removed[1]))
    return highest


def cite_reminder(sources: Sequence[Mapping[str, Any]]) -> str:
    first = next((source["citationId"] for source in sources if source.get("citationId")), None)
    return CITE_REMINDER.format(example = first) if first else ""


def first_citation(text: str) -> int:
    header = _HEADER.match(text)
    return int(header[1]) if header else 1


def renumber(
    text: str,
    sources: Sequence[dict],
    after: int,
    *,
    resent: int = 0,
    first: int = 1,
) -> str:
    """Passages' own ``<chunk`` tags are escaped."""

    def moved(number: int) -> int:
        return number + first - 1 if number <= resent else number - resent + after

    for source in sources:
        if isinstance(source.get("citationId"), int):
            source["citationId"] = moved(source["citationId"])
    return _HEADER.sub(lambda m: f'<chunk id="{moved(int(m[1]))}" source=', text)
