# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Withholds a nudged reply that only says again what the user has already been shown."""

from __future__ import annotations

import json
import re
import time
from collections.abc import AsyncIterator

from core.inference.tool_stream_exec import TOOL_HEARTBEAT_INTERVAL_S

# Not "yes": after "No, I'll keep it." it is a different answer.
_ACKNOWLEDGEMENTS = ("sure", "ok", "okay", "understood", "certainly", "absolutely", "alright")
_LEADING = re.compile(rf"(?i)\s*(?:(?:{'|'.join(_ACKNOWLEDGEMENTS)})\b[,.!]*\s*)*")
_NEXT_SENTENCE = re.compile(r"[.!?…][\"'`)\]}*_’”]*\s+")


def _said(text: str) -> str:
    said = text[_LEADING.match(text).end() :]
    # "Sure, here it is" repeats "Here it is".
    return said[:1].lower() + said[1:]


class RepeatGate:
    """Holds text only while it can still be the end of `shown`; anything new is let through."""

    def __init__(self, shown: str) -> None:
        said = _said(shown.rstrip())
        # Mid-sentence, "use the red wire" also ends "don't use the red wire". A short tail can
        # be the answer itself: "Is it 4 or 5?" then "5".
        self._endings = [said] + [
            _said(said[sentence.end() :])
            for sentence in _NEXT_SENTENCE.finditer(said)
            if 2 * len(said[sentence.end() :].split()) >= len(said.split())
        ]
        self._held: list[str] = []
        self._text = ""
        self._open = not said
        self.repeated = False

    def _matches(self, *, whole: bool) -> bool:
        said = _said(self._text)
        if whole:
            return bool(said) and said.rstrip() in self._endings
        return any(ending.startswith(said.rstrip()) for ending in self._endings) or any(
            word.startswith(said.lower()) for word in _ACKNOWLEDGEMENTS
        )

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
        # Usage counts are cumulative, so an older one must not arrive after a newer one.
        if not isinstance(payload.get("usage"), dict):
            self._held.append(line)
            return []
        usage = "data: " + json.dumps({**payload, "choices": []})
        del payload["usage"]
        payload.pop("timings", None)
        self._held.append("data: " + json.dumps(payload))
        return [usage]

    def finish(self) -> list[str]:
        if self._open or not self._text.strip():
            return self._release()
        self.repeated = self._matches(whole = True)
        if not self.repeated:
            return self._release()
        ends = []
        for line in self._held:
            payload = json.loads(line[5:])
            if payload["choices"][0].get("finish_reason"):
                payload["choices"][0]["delta"] = {}
                ends.append("data: " + json.dumps(payload))
        self._held = []
        return ends

    async def stream(self, lines: AsyncIterator[str]) -> AsyncIterator[str]:
        last_sent = time.monotonic()
        try:
            async for line in lines:
                for out in self.feed(line):
                    yield out
                now = time.monotonic()
                if not self._held:
                    last_sent = now
                # Quick tunnels drop a stream that stays silent for about 100 seconds.
                elif now - last_sent >= TOOL_HEARTBEAT_INTERVAL_S:
                    last_sent = now
                    yield ": keep-alive"
            for out in self.finish():
                yield out
        finally:
            aclose = getattr(lines, "aclose", None)
            if aclose is not None:
                await aclose()
