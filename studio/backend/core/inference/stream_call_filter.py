# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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

STREAM_PIPE_CALLS = os.environ.get("UNSLOTH_STUDIO_STREAM_PIPE_CALLS", "1").strip() != "0"

# Only streams led by literal DeepSeek output tags or Granite's pipe tag.
# Any other angle tag, bracket signal, bare Gemma call or mask ends this shortcut.
_PIPE_TEXT = ("<｜tool▁output", "<|tool_call|>")
_PIPE_OTHER = re.compile(r"<(?!｜tool▁output|\|tool_call\|>)|\[/?[TA]|call(?<!\wcall)|\ue000")


def pipe_text_until(checked: int, text: str) -> int:
    """Return the clean prefix length, or -1 to stay on the ordinary strip path."""
    if not checked and not text.startswith(_PIPE_TEXT):
        return 0 if any(tag.startswith(text) for tag in _PIPE_TEXT) else -1
    # Three characters cover a split 'call'. An incomplete pipe tag keeps
    # its own start in range and takes the normal strip until disambiguated.
    match = _PIPE_OTHER.search(text, max(0, checked - 3))
    if match is None:
        return len(text)
    at = match.start()
    if len(text) - at < 13 and any(tag.startswith(text[at:]) for tag in _PIPE_TEXT):
        return at
    return -1


_GEMMA_NAMED_CALL_RE = re.compile(r"call(?<!\wcall)\s*:\s*(?:([\w.\-]+)\s*(?=\{|\Z)|\Z)")
_GEMMA_TAIL_RE = re.compile(r"(?<!\w)c(?:a(?:l(?:l\s*)?)?)?\Z")
_MENTION_CALL_RE = re.compile(r"call(?<!\wcall)(?:\s*:\s*(?:([\w.\-]+)\s*(?=\{|\Z)|\Z)|\s*\Z)")
_MENTION_XML_TOOL_CALL_RE = re.compile(r"<tool_call(?=>|\|>)")
_MENTION_WORD_ARGS_RE = re.compile(r"(?<=[\w-])\[ARGS\]")
# Every opener ``tool_healing._tool_call_markup_spans`` can start a call span at.
_SETTLED_OPENER_RE = re.compile(
    r"<tool_call[>|]|<\|tool_call|<function=|\[/?TOOL_CALLS\]|[\w-]\[ARGS\]|<minimax:tool_call>"
)
# Each ``mention_clean_fast`` check needs one of these substrings in the slice; add one here for a new check.
_MENTION_TRIGGER_CHARS = ("<", "[", "\ue000", "call")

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


def _scan_calls(pattern, text: str, pos: int, enabled_tool_names) -> tuple[bool, int, int]:
    """``(hit, pending_start or -1, pos)``; a match ending at the buffer end may still grow a name."""
    m = pattern.search(text, pos)
    while m is not None:
        if m.end() == len(text):
            return False, m.start(), pos
        name = m.group(1)
        if name and _name_can_affect_gemma_strip(name, enabled_tool_names):
            return True, -1, pos
        _log_engaged_once()
        pos = m.end()
        m = pattern.search(text, pos)
    tail = _GEMMA_TAIL_RE.search(text, max(pos, len(text.rstrip()) - 4))
    return False, (tail.start() if tail is not None else -1), pos


def display_gemma_call_hit(text: str, gemma_from: int, enabled_tool_names) -> tuple[bool, int]:
    hit, pending, pos = _scan_calls(_GEMMA_NAMED_CALL_RE, text, gemma_from, enabled_tool_names)
    if hit:
        return True, pos
    return False, (pending if pending >= 0 else len(text))


def mention_clean_fast(
    text: str, start: int, enabled_tool_names, *, overlap: int, function_pos
) -> tuple[bool, int]:
    if start >= 0 and len(text) - start <= 4 * overlap:
        # Bounded tail with no trigger char: clean, and a partial trailing ``call`` stays inside the overlap.
        tail = text[start:]
        if not any(c in tail for c in _MENTION_TRIGGER_CHARS):
            return True, max(start, len(text) - overlap)
    if any(text.find(s, start) >= 0 for s in _MENTION_EXACT_LITERALS):
        return False, -1
    if _MENTION_XML_TOOL_CALL_RE.search(text, start) is not None:
        return False, -1
    if function_pos(text, start) >= 0:
        return False, -1
    # Any NAME[ARGS] counts, promotable or not: the full strip reads it as a call span and strips mentions inside.
    if _MENTION_WORD_ARGS_RE.search(text, start) is not None:
        return False, -1

    hit, pending_call, _ = _scan_calls(_MENTION_CALL_RE, text, start, enabled_tool_names)
    if hit:
        return False, -1
    next_resume = max(start, len(text) - overlap)
    if pending_call >= 0:
        next_resume = min(next_resume, pending_call)
    return True, next_resume


class MentionFloor:
    """Lines before ``floor`` are settled (no call opener once mentions are blanked), so later spans stay put; an opener sets ``usable`` False."""

    __slots__ = ("floor", "usable", "spans", "settled_spans", "settled_end")

    def __init__(self):
        self.floor = 0
        self.usable = True
        self.spans = []
        self.settled_spans = False
        self.settled_end = 0

    def advance(self, text: str, resume: int) -> None:
        if not self.usable:
            return
        new_floor = text.rfind("\n", self.floor, resume) + 1
        if new_floor <= self.floor:
            return
        parts, prev = [], self.floor
        keep = []
        for lo, hi in self.spans:
            if lo >= new_floor:
                keep.append((lo, hi))
                continue
            parts.append(text[prev:lo])
            parts.append(" " * (hi - lo))
            prev = hi
            self.settled_spans = True
            self.settled_end = hi
        if prev < new_floor:
            parts.append(text[prev:new_floor])
        if _SETTLED_OPENER_RE.search("".join(parts)) is not None:
            self.usable = False
            return
        self.spans = keep
        self.floor = new_floor
