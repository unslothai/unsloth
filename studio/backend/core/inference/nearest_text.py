# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Where a file comes nearest to a text it does not hold, for an edit written from memory."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from typing import NamedTuple, Optional

_TOKEN = re.compile(r"\w+|[^\w\s]")
# A name says more about a place than a bracket does.
_WORD, _SIGN = 3, 1
# Below this likeness the nearest place is a chance hit.
_ALIKE = 0.5
_SEARCHED_CHARS = 1_000_000


class Nearest(NamedTuple):
    first: int
    last: int
    text: str


def _weight(token: str) -> int:
    return _WORD if token[0].isalnum() or token[0] == "_" else _SIGN


def _likeness(shared: float, wanted: float, held: float) -> float:
    """What is missing from a place counts more than what it has besides."""
    return shared / (0.75 * wanted + 0.25 * held)


def _place(lines: list[Counter], want: Counter, size: int) -> int:
    """The first of the ``size`` lines most like ``want``. A token on few lines of the file tells its
    places apart and one on many does not, so each counts by how rare it is."""
    lines_with: Counter = Counter()
    for line in lines:
        lines_with.update(line.keys())
    rare = {
        token: _weight(token) * math.log(1 + len(lines) / count)
        for token, count in lines_with.items()
    }
    wanted = sum(rare.get(token, 0) * count for token, count in want.items())
    # One window slides over the file, and only the line that enters and the one that leaves count.
    have: dict[str, int] = defaultdict(int)
    shared = held = best = 0.0
    at = 0
    for end in range(len(lines)):
        for line, step in ((end, 1), (end - size, -1)):
            if line < 0:
                continue
            for token, count in lines[line].items():
                before = min(want[token], have[token])
                have[token] += step * count
                shared += rare[token] * (min(want[token], have[token]) - before)
                held += rare[token] * step * count
        if end >= size - 1 and shared > 0 and (score := _likeness(shared, wanted, held)) > best:
            best, at = score, end - size + 1
    return at


def nearest_text(
    text: str,
    wanted: str,
    limit: int = 2000,
) -> Optional[Nearest]:
    """The lines of ``text`` most like ``wanted`` and one more on each side, counted from 1. Lines
    that do not fit ``limit`` characters begin where they stop being what was wanted. None when
    nothing is like it."""
    want = Counter(_TOKEN.findall(wanted))
    if not want or limit <= 0 or len(text) > _SEARCHED_CHARS:
        return None
    lines = text.split("\n")
    wanted_lines = wanted.strip("\n").split("\n")
    size = min(len(wanted_lines), len(lines))
    tokens = [Counter(_TOKEN.findall(line)) for line in lines]
    at = _place(tokens, want, size)
    have: Counter = Counter()
    for line in tokens[at : at + size]:
        have.update(line)
    weights = [
        sum(_weight(token) * count for token, count in each.items())
        for each in (have & want, want, have)
    ]
    if _likeness(*weights) < _ALIKE:
        return None
    first, last = max(0, at - 1), min(len(lines), at + size + 1)
    if len("\n".join(lines[first:last])) > limit:
        known = set(wanted_lines)
        differs = next((n for n in range(at, last) if lines[n] not in known), at)
        first = max(0, differs - 1)
        if len("\n".join(lines[first : differs + 1])) > limit:
            first = differs
        room, end = limit, first
        while end < last and (room := room - len(lines[end]) - 1) >= 0:
            end += 1
        last = end
    if first == last:
        return None
    return Nearest(first + 1, last, "\n".join(lines[first:last]))
