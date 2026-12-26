# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import logging
import math
import os
from typing import Optional

logger = logging.getLogger(__name__)

MIN_FRAGMENT_LENGTH = 400

_REPEAT_WINDOW = 60

_MIN_REPEAT_COUNT = 5

_DOMINANCE_RATIO = 0.5

_MAX_TRACKED_WINDOWS = 100_000

# Characters of one exact cycle in a row before a reply counts as an endless loop.
THOUGHT_LOOP_CHARS = 32_768
ANSWER_LOOP_CHARS = 262_144

_LOOP_PROBE = 64

_LOOP_CHECK_EVERY = 1_024

_LOOP_MIN_COPIES = 4

_OFF = frozenset({"0", "false", "no", "off"})


def ends_in_cycle(text: str, limit: int) -> bool:
    """The last ``limit`` characters are one exact cycle, seen at least _LOOP_MIN_COPIES times."""
    size = len(text)
    longest = limit // _LOOP_MIN_COPIES
    if size < limit or text.rfind(text[-_LOOP_PROBE:], size - longest - _LOOP_PROBE, size - 1) < 0:
        return False
    # A probe as long as the longest cycle: a shorter one also matches a phrase repeated inside the cycle.
    # Reversed because str.rfind is quadratic on near repeats and str.find is not.
    tail = text[size - 2 * longest :][::-1]
    period = tail.find(tail[:longest], 1)
    # Every character equals the one a period before it, so the first period of the run is free.
    return period > 0 and text.endswith(text[size - limit : size - period])


class LoopDetector:
    """Trips when a stream writes ``limit`` characters of one exact cycle. Costs microseconds per 1,024 characters."""

    def __init__(self, limit: int):
        self.limit = limit
        self._tail = ""
        self._new: list[str] = []
        self._pending = 0

    def feed(self, text: str) -> bool:
        self._new.append(text)
        self._pending += len(text)
        if self._pending < _LOOP_CHECK_EVERY:
            return False
        self._tail = (self._tail + "".join(self._new))[-self.limit :]
        self._new.clear()
        self._pending = 0
        return ends_in_cycle(self._tail, self.limit)


class ReplyLoopGuard:
    """One reply's thought and answer. An answer may repeat a line on request, so its limit is far higher."""

    def __init__(self):
        on = os.environ.get("UNSLOTH_STOP_LOOPS", "1").strip().lower() not in _OFF
        self._thought = LoopDetector(THOUGHT_LOOP_CHARS) if on else None
        self._answer = LoopDetector(ANSWER_LOOP_CHARS) if on else None

    def trips(self, thought: Optional[str], answer: Optional[str]) -> bool:
        for detector, text in ((self._thought, thought), (self._answer, answer)):
            if detector is not None and text and detector.feed(text):
                logger.warning(
                    "The model repeated the same text for %d characters; ending the reply "
                    "(UNSLOTH_STOP_LOOPS=0 lets it run)",
                    detector.limit,
                )
                return True
        return False


def is_repetition_dominated(text: str) -> bool:
    if not isinstance(text, str):
        return False
    length = len(text)
    if length < MIN_FRAGMENT_LENGTH:
        return False
    if ends_in_cycle(text, THOUGHT_LOOP_CHARS):
        return True
    if _line_repetition_dominated(text, length):
        return True
    needed = max(_MIN_REPEAT_COUNT, math.ceil(length * _DOMINANCE_RATIO / _REPEAT_WINDOW))
    # Keyed by hash: storing slices takes far too much memory.
    counts: dict[int, int] = {}
    # Overlapping windows of one short run would trip the threshold falsely.
    covered_to: dict[int, int] = {}
    # Guards against counting a hash collision as a repeat.
    first_at: dict[int, int] = {}
    for index in range(length - _REPEAT_WINDOW + 1):
        key = hash(text[index : index + _REPEAT_WINDOW])
        if index < covered_to.get(key, 0):
            continue
        first = first_at.get(key)
        if first is None:
            if len(first_at) >= _MAX_TRACKED_WINDOWS:
                continue
            first_at[key] = index
        elif text[first : first + _REPEAT_WINDOW] != text[index : index + _REPEAT_WINDOW]:
            continue
        seen = counts.get(key, 0) + 1
        if seen >= needed:
            return True
        counts[key] = seen
        covered_to[key] = index + _REPEAT_WINDOW
    return False


def _line_repetition_dominated(text: str, length: int) -> bool:
    counts: dict[str, int] = {}
    for line in text.splitlines():
        normalised = line.strip()
        if not normalised:
            continue
        counts[normalised] = counts.get(normalised, 0) + 1
    return any(
        seen >= _MIN_REPEAT_COUNT and seen * len(line) >= length * _DOMINANCE_RATIO
        for line, seen in counts.items()
    )
