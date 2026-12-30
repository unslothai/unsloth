# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Withholds a nudged reply that only says again what the user has already been shown."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from core.inference.tool_call_parser import _REPEAT_TRAIL_PUNCT, _normalize_for_repeat

# Not "yes": after "No, I'll keep it." it is a different answer.
_ACKNOWLEDGEMENTS = frozenset(
    {"sure", "ok", "okay", "understood", "certainly", "absolutely", "alright"}
)
_CLOSING_MARKS = "\"'`)]}*_’”"


def repeat_words(text: str) -> list[str]:
    return _normalize_for_repeat(text).split()


def _said(words: list[str]) -> list[str]:
    start = 0
    while start < len(words) and words[start] in _ACKNOWLEDGEMENTS:
        start += 1
    return words[start:]


class RepeatGate:
    """Holds text only while it can still be the end of `shown`; anything new is let through."""

    def __init__(self, shown: str) -> None:
        words = repeat_words(shown)
        self._shown = _said(words)
        # Sentence starts in the first half only. Mid-sentence, "use the red wire" also ends
        # "don't use the red wire"; a short tail can be the answer: "Is it 4 or 5?" then "5".
        before = shown.split()[len(words) - len(self._shown) :][: len(self._shown) // 2]
        self._starts = [0] + [
            i
            for i, word in enumerate(before, 1)
            if word.rstrip(_CLOSING_MARKS).endswith((".", "!", "?", "…"))
        ]
        self._held: list[str] = []
        self._text = ""
        self._open = not self._shown
        self.repeated = False

    def _matches(self, *, whole: bool) -> bool:
        words = repeat_words(self._text)
        said = _said(words)
        if not said:
            return not whole
        # An opening mark can stream before its word: " (" then "final".
        last = said[-1] if said[-1].strip(_REPEAT_TRAIL_PUNCT) else ""
        for start in self._starts:
            rest = self._shown[start:]
            if whole:
                if said == rest:
                    return True
            elif (
                len(said) <= len(rest)
                and said[:-1] == rest[: len(said) - 1]
                and rest[len(said) - 1].startswith(last)
            ):
                return True
        # The last word may still be growing into an acknowledgement.
        growing = not whole and len(said) == 1
        return growing and any(word.startswith(said[0]) for word in _ACKNOWLEDGEMENTS)

    def _release(self) -> list[str]:
        self._open = True
        held, self._held = self._held, []
        return held

    def feed(self, line: str) -> list[str]:
        if self._open:
            return [line]
        try:
            payload = json.loads(line[5:]) if line.startswith("data:") else None
        except ValueError:
            payload = None
        if not isinstance(payload, dict):
            return [line]
        if payload.get("error"):
            return [*self._release(), line]
        choices = payload.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices else None
        if not isinstance(choice, dict):
            return [line]
        delta = choice.get("delta") if isinstance(choice.get("delta"), dict) else {}
        content = delta.get("content")
        if (
            delta.get("tool_calls")
            or delta.get("extra_content")
            or payload.get("_toolEvent")
            or not isinstance(content, (str, type(None)))
            or choice.get("finish_reason") in ("length", "content_filter", "tool_calls")
        ):
            return [*self._release(), line]
        if content:
            self._text += content
            if not self._matches(whole = False):
                return [*self._release(), line]
        elif not (self._held and choice.get("finish_reason")):
            return [line]
        # The finish waits with the text, so a released reply still ends after its words.
        self._held.append(line)
        return []

    def finish(self) -> list[str]:
        if self._open or not self._text.strip():
            return self._release()
        self.repeated = self._matches(whole = True)
        if not self.repeated:
            return self._release()
        # Some servers put usage on the finish chunk, so that one goes on without its text.
        ends = []
        for line in self._held:
            payload = json.loads(line[5:])
            if payload.get("usage") or payload["choices"][0].get("finish_reason"):
                payload["choices"][0]["delta"] = {}
                ends.append("data: " + json.dumps(payload))
        self._held = []
        return ends

    async def stream(self, lines: AsyncIterator[str]) -> AsyncIterator[str]:
        try:
            async for line in lines:
                for out in self.feed(line):
                    yield out
            for out in self.finish():
                yield out
        finally:
            aclose = getattr(lines, "aclose", None)
            if aclose is not None:
                await aclose()
