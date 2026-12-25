# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Keeps passage numbers unique across a chat's searches, so an answer's [3] names one passage."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import Any

# Beside the passages, as small models pass over the same request in the system prompt.
CITE_REMINDER = "\n\n(End each sentence that uses a passage with that passage's id in square brackets, like [{example}].)"

_HEADER = re.compile(r'^<chunk id="(\d+)" source=', re.MULTILINE)


def last_citation(conversation: Sequence[Mapping[str, Any]]) -> int:
    from core.inference.tools import _DOCUMENT_MOVED_NOTE

    highest = 0
    for message in conversation:
        content = message.get("content")
        # Not by tool name, which a replayed result may lack.
        if message.get("role") == "tool" and isinstance(content, str):
            if _HEADER.match(content) or content.startswith(_DOCUMENT_MOVED_NOTE):
                highest = max([highest, *(int(n) for n in _HEADER.findall(content))])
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
    """Numbers passages from after + 1, but the leading ``resent`` ones as before, from ``first``.
    Rendered passages have their own ``<chunk`` tags escaped, so every header here is a real one."""

    def moved(number: int) -> int:
        return number + first - 1 if number <= resent else number - resent + after

    for source in sources:
        if isinstance(source.get("citationId"), int):
            source["citationId"] = moved(source["citationId"])
    return _HEADER.sub(lambda m: f'<chunk id="{moved(int(m[1]))}" source=', text)
