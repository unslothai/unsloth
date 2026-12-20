# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Name-gated ``call:`` checks for the incremental stream strips.

On by default; ``UNSLOTH_STUDIO_STREAM_CALL_NAME=0`` restores the previous checks. It is also off when any
kill switch whose narrowing it reuses is off (``UNSLOTH_STUDIO_STREAM_SCAN_FAST``, ``..._XML_PREFIX``,
``..._NONCALL_MARKERS``, ``..._FUNCTION_CLOSE``).

1. ``_StreamingDisplayStrip._has_sentinel_fast`` only marks a turn on ``call: NAME {`` when ``NAME`` is
   promotable or blocked-execution under ``enabled_tool_names``. ``_strip_gemma_wrapperless_calls`` keeps any
   other name as prose, so a Rust or TS ``call: Foo {`` no longer forces a full strip on every later token.
   A match still ending at the buffer end stays pending, so a name split across tokens is still seen.
2. ``_StreamTagMentions._clean`` applies the same narrow non-call filters the sentinel scans already use
   (``<function`` + word, ``</functions>``, ``<thinking>``, ``<｜end``, unpromotable ``[ARGS]`` and ``call:``),
   so ordinary prose after a backticked tag mention no longer exhausts the 16-miss budget.
"""

from __future__ import annotations

import logging
import os
import re

from core.tool_healing import _markerless_blocked_execution, _markerless_promotable

logger = logging.getLogger(__name__)

STREAM_CALL_NAME = all(
    os.environ.get(f"UNSLOTH_STUDIO_STREAM_{flag}", "1").strip() != "0"
    for flag in ("SCAN_FAST", "XML_PREFIX", "NONCALL_MARKERS", "FUNCTION_CLOSE", "CALL_NAME")
)

_GEMMA_NAMED_CALL_RE = re.compile(r"call(?<!\wcall)\s*:\s*(?:([\w.\-]+)\s*(?=\{|\Z)|\Z)")
_GEMMA_TAIL_RE = re.compile(r"(?<!\w)c(?:a(?:l(?:l\s*)?)?)?\Z")
_MENTION_CALL_RE = re.compile(r"call(?<!\wcall)(?:\s*:\s*(?:([\w.\-]+)\s*(?=\{|\Z)|\Z)|\s*\Z)")
_MENTION_XML_TOOL_CALL_RE = re.compile(r"<tool_call(?=>|\|>)")
_MENTION_WORD_ARGS_RE = re.compile(r"(?<=[\w-])\[ARGS\]")

_MENTION_EXACT_LITERALS = (
    "<|tool_call",
    "[TOOL_CALLS]",
    "[/TOOL_CALLS]",
    "<|python_tag|>",
    "<|content_invoke_tool_json|>",
    "<minimax:tool_call>",
    "<seed:tool_call>",
    "<｜tool",
    "<think>",
    "</think>",
    "[THINK]",
    "[/THINK]",
    "</tool_call>",
    "</function>",
    "</param",
    "\ue000",
)

_logged_engaged = False


def _log_engaged_once() -> None:
    global _logged_engaged
    if not _logged_engaged:
        _logged_engaged = True
        logger.debug(
            "Studio stream call-name filter: kept an unpromotable call: on the incremental scan"
        )


def _name_can_affect_gemma_strip(name: str, enabled_tool_names) -> bool:
    return _markerless_promotable(name, enabled_tool_names) or _markerless_blocked_execution(
        name, enabled_tool_names
    )


def display_gemma_call_hit(text: str, gemma_from: int, enabled_tool_names) -> tuple[bool, int]:
    """Return ``(matched_real_or_blocked_call, next_gemma_from)`` for ``_StreamingDisplayStrip``."""
    pos = gemma_from
    m = _GEMMA_NAMED_CALL_RE.search(text, pos)
    while m is not None:
        if m.end() == len(text):
            return False, m.start()
        name = m.group(1)
        if name and _name_can_affect_gemma_strip(name, enabled_tool_names):
            return True, pos
        _log_engaged_once()
        pos = m.end()
        m = _GEMMA_NAMED_CALL_RE.search(text, pos)
    tail = _GEMMA_TAIL_RE.search(text, max(pos, len(text.rstrip()) - 4))
    return False, (tail.start() if tail is not None else len(text))


def mention_clean_fast(
    text: str, start: int, enabled_tool_names, *, overlap: int, function_pos, args_may_promote
) -> tuple[bool, int]:
    """Return ``(is_clean, next_resume)`` for ``_StreamTagMentions._clean``."""
    if any(text.find(s, start) >= 0 for s in _MENTION_EXACT_LITERALS):
        return False, -1
    if _MENTION_XML_TOOL_CALL_RE.search(text, start) is not None:
        return False, -1
    if function_pos(text, start) >= 0:
        return False, -1
    for m in _MENTION_WORD_ARGS_RE.finditer(text, start):
        if args_may_promote(m.start(), text, enabled_tool_names):
            return False, -1

    pos = start
    pending_call = -1
    m = _MENTION_CALL_RE.search(text, pos)
    while m is not None:
        if m.end() == len(text):
            pending_call = m.start()
            break
        name = m.group(1)
        if name and _name_can_affect_gemma_strip(name, enabled_tool_names):
            return False, -1
        _log_engaged_once()
        pos = m.end()
        m = _MENTION_CALL_RE.search(text, pos)

    if pending_call < 0:
        tail = _GEMMA_TAIL_RE.search(text, max(pos, len(text.rstrip()) - 4))
        if tail is not None:
            pending_call = tail.start()

    next_resume = max(start, len(text) - overlap)
    if pending_call >= 0:
        next_resume = min(next_resume, pending_call)
    return True, next_resume
