# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import os
import re

from core.inference.context_window import (
    _without_named_lines,
    estimate_messages_tokens_dense,
    goes_on_from_notes,
    newest_users_group,
    window_groups,
)
from core.inference.mcp_images import _is_image_turn_note
from utils.current_date_prompt_settings import strip_current_date_update_note

INSTRUCTION_MIN_CHARS = int(os.environ.get("ROLLING_INSTRUCTION_MIN_CHARS", "80"))
PIN_GROUPS = int(os.environ.get("ROLLING_INSTRUCTION_PIN_GROUPS", "0"))
PIN_MAX_TOKENS = int(os.environ.get("ROLLING_INSTRUCTION_PIN_MAX_TOKENS", "1024"))
# Cap the pin at this share of the prompt budget, so it stays a minority on small models too.
PIN_MAX_FRACTION = float(os.environ.get("ROLLING_INSTRUCTION_PIN_MAX_FRACTION", "0.10"))

_CONTINUATIONS = frozenset(
    {
        "continue",
        "continue please",
        "carry on",
        "go on",
        "go ahead",
        "keep going",
        "proceed",
        "next",
        "more",
        "yes",
        "y",
        "yeah",
        "yep",
        "ok",
        "okay",
        "k",
        "sure",
        "no",
        "n",
        "nope",
        "thanks",
        "thank you",
        "ta",
        "done",
        "good",
        "great",
        "fine",
        "please continue",
        "please carry on",
        "resume",
        "and",
        "then",
    }
)
# Keyboards autocorrect "..." to U+2026.
_PUNCTUATION = re.compile(r"[\s\.,!\?;:\-–—\u2025\u2026]+")

# Enough words that the text cannot be one of the above, found without reading all of it.
_MANY_WORDS = re.compile(
    r"[^\s\.,!\?;:\-–—\u2025\u2026]+(?:[\s\.,!\?;:\-–—\u2025\u2026]+[^\s\.,!\?;:\-–—\u2025\u2026]+){%d}"
    % max(len(phrase.split()) for phrase in _CONTINUATIONS)
)

# Words that cannot name a request's subject. Negation left out, as in store._ARCHIVE_STOPWORDS.
_FUNCTION_WORDS = frozenset(
    """
a about all also am an and another any anything are as at be been being both but by can
could did do does doing each either else even ever for from get give had has have he her
here him his how i if in into is it its just like me mine my of on once one only or other
our ours out over please same she should so some someone something still such than that
the their theirs them then there these they thing things this those to too us was we were
what when where which while who whom whose why will with would you your yours
""".split()
)

UNSPACED = (
    "\u0e00-\u0eff\u1000-\u109f\u1780-\u17ff\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af"
)
LATIN = "A-Za-z\u00c0-\u00d6\u00d8-\u00f6\u00f8-\u02c1\u1e00-\u1eff"


def _text_of(message: dict) -> str:
    # The date note and named lines would pad a short turn past the bar.
    content = _without_named_lines(message.get("content"))
    if isinstance(content, str):
        return strip_current_date_update_note(content)
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                # Studio's lines beside a tool's pictures hold file names, not the user's words.
                if not _is_image_turn_note(part["text"]):
                    parts.append(part["text"])
        return strip_current_date_update_note("\n".join(parts))
    return ""


def _has_non_text_part(message: dict) -> bool:
    """A one-word message with an image is a real request."""
    content = message.get("content")
    if not isinstance(content, list):
        return False
    return any(
        isinstance(part, dict) and part.get("type") not in (None, "text") for part in content
    )


def is_substantive(message: dict, *, min_chars: int = INSTRUCTION_MIN_CHARS) -> bool:
    if message.get("role") != "user" or goes_on_from_notes(message):
        return False
    if _has_non_text_part(message):
        return True
    text = _text_of(message).strip()
    if len(text) < min_chars:
        return False
    if _MANY_WORDS.search(text):
        return True
    normalised = _PUNCTUATION.sub(" ", text.lower()).strip()
    return normalised not in _CONTINUATIONS


def last_substantive_instruction(
    messages: list[dict],
    *,
    min_chars: int = INSTRUCTION_MIN_CHARS,
    skip_latest: bool = True,
) -> str | None:
    """skip_latest exists because the newest user message is too thin to search with."""
    users = [m for m in messages if m.get("role") == "user"]
    if skip_latest and users:
        users = users[:-1]
    for message in reversed(users):
        if is_substantive(message, min_chars = min_chars):
            text = _text_of(message).strip()
            if text:
                return text
    return None


def is_thin_query(text: str, *, min_chars: int = INSTRUCTION_MIN_CHARS) -> bool:
    """Thin means it names nothing searchable, not that it is short."""
    stripped = (text or "").strip()
    if not stripped:
        return True
    if len(stripped) >= min_chars:
        return False
    normalised = _PUNCTUATION.sub(" ", stripped.lower()).strip()
    if normalised in _CONTINUATIONS:
        return True
    words = normalised.split()
    if not words:
        return True
    return all(word in _FUNCTION_WORDS or word in _CONTINUATIONS for word in words)


def _protected_cost(turns: list[list[dict]], index: int) -> int:
    return estimate_messages_tokens_dense(turns[index])


def pinned_instruction_ids(
    messages: list[dict],
    *,
    groups: int = PIN_GROUPS,
    min_chars: int = INSTRUCTION_MIN_CHARS,
    max_tokens: int = PIN_MAX_TOKENS,
    prompt_target: int | None = None,
) -> set[int]:
    """Instructions over max_tokens are skipped whole."""
    if groups <= 0 or not messages:
        return set()
    ceiling = max_tokens
    if prompt_target:
        ceiling = min(ceiling, int(prompt_target * PIN_MAX_FRACTION))
    if ceiling <= 0:
        return set()

    turns = window_groups(messages)
    # The window already protects the newest user group.
    newest_user = newest_users_group(turns)

    pinned: set[int] = set()
    spent = 0
    taken = 0
    for index in range(len(turns) - 1, -1, -1):
        if taken >= groups:
            break
        if index == newest_user:
            continue
        group = turns[index]
        head = group[0]
        if not is_substantive(head, min_chars = min_chars):
            continue
        cost = _protected_cost(turns, index)
        if spent + cost > ceiling:
            continue
        pinned.add(id(head))
        spent += cost
        taken += 1
    return pinned
