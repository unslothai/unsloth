# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A tool call the window cut off: it never runs, and nothing the model wrote in it is lost.

The turn stays an ordinary tool exchange. The call keeps how it began, and its result says that it
did not run, where the whole text is saved, how that text ends, and how much a reply can hold now.
"""

from __future__ import annotations

import json
import re
from collections import deque
from typing import NamedTuple, Optional

_HEAD_CHARS = 240
_TAIL_CHARS = 480
_TAIL_LINES = 8
# A save is worth a file only when the two ends shown do not already cover it.
_WHOLE_CHARS = 640
_NOT_RUN = (
    "This call did not run: the context window was full before it was completely written, so it "
    "was cut off."
)
_SIBLING = (
    "This call did not run: another call in the same reply was cut off when the context window "
    "was full."
)
_DANGLING_ESCAPE = re.compile(r"\\(?:u[0-9a-fA-F]{0,3})?\Z")


class CutTurn(NamedTuple):
    calls: list[dict]
    results: list[dict]


def _without_dangling_escape(raw: str) -> str:
    end = _DANGLING_ESCAPE.search(raw)
    if end and (end.start() - len(raw[: end.start()].rstrip("\\"))) % 2 == 0:
        return raw[: end.start()]
    return raw


def _parsed(raw: str) -> Optional[dict]:
    from core.inference.tool_loop_controller import _repair_json_value
    value = _repair_json_value(_without_dangling_escape(raw))
    return value if isinstance(value, dict) else None


def _strings(value) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        value = list(value.values())
    return [text for item in value for text in _strings(item)] if isinstance(value, list) else []


def written(raw: str) -> str:
    """What the model was writing: the one long value when a single one makes up the call, as a
    command, a script or a file's content does, else the arguments as they stand."""
    longest = max(_strings(_parsed(raw)), key = len, default = "")
    return longest if 2 * len(longest) >= len(raw) else raw


def _opening(raw: str) -> str:
    """How the call began, as arguments that parse: a template cannot render any others."""
    from core.inference.tool_loop_controller import _unreadable_arguments_summary

    for size in range(_HEAD_CHARS, 0, -8):
        value = _parsed(raw[:size])
        if value is not None:
            return json.dumps(value, ensure_ascii = False)
    return json.dumps(_unreadable_arguments_summary(raw))


def _tail(text: str) -> str:
    lines = text[-_TAIL_CHARS:].split("\n")
    if len(text) > _TAIL_CHARS and len(lines) > 1:
        lines = lines[1:]
    return "\n".join(lines[-_TAIL_LINES:])


def thought_tail(thought: str, limit: int) -> str:
    """The end of a thought, from the start of a word."""
    thought = thought.strip()
    if len(thought) <= limit:
        return thought
    tail = thought[-limit:]
    return tail[re.match(r"\S*\s*", tail).end() :] or tail


def open_thought(thought: str, *, written: int, spent: int, prompt_tokens: int, window: int) -> str:
    """What stays of a thought the window cut, for the model to go on from: its end, as long as half
    the room the thought had. ``written`` characters of it, the last ones, took ``spent`` tokens."""
    per_token = max(1, written) / max(1, spent)
    taken_up = int((len(thought) - written) / per_token)
    room = window - max(0, prompt_tokens - taken_up)
    return thought_tail(thought, int(max(room, window // 4) // 2 * per_token))


def _result(raw: str, save, room_chars: int) -> str:
    text = written(raw)
    parts = [_NOT_RUN]
    if len(text) > _WHOLE_CHARS:
        path, complete = save(text)
        lines = text.count("\n") + 1
        size = f"{len(text):,} characters" + (f", {lines:,} lines" if lines > 1 else "")
        saved = f" is saved to {path}. It" if path and complete else ""
        parts.append(f"The text written so far ({size}){saved} ends with:\n{_tail(text)}")
    else:
        parts.append(f"The text written so far:\n{text}")
    if room_chars > 0:
        parts.append(
            f"The conversation is compacted now: one reply has room for about {room_chars:,} "
            "characters, reasoning included."
        )
    return "\n\n".join(parts)


def cut_turn(
    calls: list[dict],
    *,
    save,
    room_chars: int = 0,
) -> CutTurn:
    """The calls of a cut reply and their results. Only the last one was still being written, but
    none of them ran."""
    from core.inference.tool_loop_controller import redact_studio_credentials

    kept, results = [], []
    for position, call in enumerate(calls, 1):
        function = call.get("function") or {}
        name = str(function.get("name") or "")
        raw = function.get("arguments")
        raw = raw if isinstance(raw, str) else json.dumps(raw or {}, ensure_ascii = False)
        last = position == len(calls)
        whole = None if last else _parsed(raw)
        shown = _opening(raw) if whole is None else json.dumps(whole, ensure_ascii = False)
        entry = {
            "type": "function",
            "function": {"name": name, "arguments": redact_studio_credentials(shown)},
        }
        result = {
            "role": "tool",
            "name": name,
            "content": redact_studio_credentials(
                _result(raw, save, room_chars) if last else _SIBLING
            ),
        }
        if call.get("id"):
            entry["id"] = result["tool_call_id"] = call["id"]
        kept.append(entry)
        results.append(result)
    return CutTurn(kept, results)


class ReplyRoom:
    """Tokens to keep free for the reply once the window has cut one off in this request.

    The usual share is a quarter of the window. After a cut it follows the size of the last two
    replies, up to half the window, and falls back when they get short again."""

    def __init__(self, window: int):
        self.window = window or 0
        self._sizes: deque = deque(maxlen = 2)
        self._cut = False

    def replied(
        self,
        tokens: int,
        cut: bool = False,
    ) -> None:
        self._cut = self._cut or cut
        self._sizes.append(max(0, tokens) * (2 if cut else 1.25))

    @property
    def tokens(self) -> int:
        usual = self.window // 4
        if not self._cut or not self._sizes:
            return usual
        return max(usual, min(self.window // 2, int(max(self._sizes))))

    def percent(self, asked: Optional[int]) -> Optional[int]:
        """The share of the window a prompt may fill, as the "Auto-compact at" setting has it."""
        if self.window <= 1 or self.tokens <= self.window // 4:
            return asked
        ours = 100 * (self.window - self.tokens) // self.window
        return min(asked, ours) if asked else ours
