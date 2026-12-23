# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""What the part of a tool result that did not fit says about the request.

A page longer than its room used to be shown from the top and nothing else, so in a small window the
model saw the introduction and answered from that. Exact passages from the rest, with where they are,
cost little and say whether, and where, to read on.
"""

from __future__ import annotations

import math
import re
from collections import Counter

from core.inference.turn_record import _URL, _blocks, _words

MAX_CHARS = 2000
# Of the room a cut result has, when there is none beside it.
SHARE = 0.25
_LEAST_CHARS = 60
_SCAN_CHARS = 400_000
_REQUEST_CHARS = 8000
_MAX_ITEMS = 24
# What separates the things one request asks for.
_ITEMS = re.compile(r"[,;\n、，；]|[.?!。？！](?=\s|$)|\b(?:and|or|then)\b", re.IGNORECASE)
# BM25's usual saturation, with less weight on length: passages are short already.
_K1, _B = 1.2, 0.4
# What two words of the request side by side are worth next to the rarer of the two.
_PAIR = 0.5
_ENDINGS = ("ing", "ed", "er", "or", "ion", "ly", "e")
_ASKING = frozenset(
    "who what when where which why how whose whom did do does is are was were many much".split()
)


def _terms(text: str) -> list[str]:
    from core.inference.instruction_pin import _FUNCTION_WORDS

    terms = []
    for word, _, _ in _words(text):
        if word in _FUNCTION_WORDS or word in _ASKING:
            continue
        ending = next((e for e in _ENDINGS if len(word) > len(e) + 3 and word.endswith(e)), "")
        terms.append(word[: len(word) - len(ending)])
    return terms


def matches(text: str, begin: int, request: str, chars: int) -> list[tuple[int, str]]:
    """(character, passage) for the passages of ``text`` from ``begin`` on that say more about
    ``request``, or about one of the things it lists, than anything before ``begin`` does. In the
    order they appear, at most ``chars`` long together."""
    request = _URL.sub(" ", request)[:_REQUEST_CHARS]
    asked = [_terms(part) for part in _ITEMS.split(request)][:_MAX_ITEMS]
    asked = [item for item in ([_terms(request)] if len(asked) < 2 else asked) if item]
    if not asked or chars < _LEAST_CHARS:
        return []
    words = frozenset(term for item in asked for term in item)
    pairs = {pair for item in asked for pair in zip(item, item[1:])}
    passages, seen = [], set()
    for offset, lead, passage in _blocks(text[: begin + _SCAN_CHARS]):
        if passage in seen:
            continue
        seen.add(passage)
        above, own = _terms(lead), _terms(passage)
        found = Counter(term for term in (*above, *own) if term in words)
        close = pairs & set(zip(own, own[1:]))
        passages.append((offset, lead, passage, len(own), found, close))
    held = Counter(term for passage in passages for term in passage[4])
    count = len(passages)
    rare = {term: math.log(1 + (count - n + 0.5) / (n + 0.5)) for term, n in held.items()}
    usual = sum(passage[3] for passage in passages) / max(1, count) or 1

    def score(item: frozenset, near: frozenset, passage: tuple) -> float:
        _, _, _, length, found, close = passage
        flat = _K1 * (1 - _B + _B * length / usual)
        total = sum(rare[t] * n * (_K1 + 1) / (n + flat) for t, n in found.items() if t in item)
        return total + _PAIR * sum(min(rare[a], rare[b]) for a, b in close & near)

    columns = []
    for item in asked:
        terms, near = frozenset(item), frozenset(zip(item, item[1:]))
        scored = [(score(terms, near, passage), passage) for passage in passages]
        shown = max((s for s, p in scored if p[0] + len(p[2]) <= begin), default = 0.0)
        columns.append(
            sorted(
                (row for row in scored if row[1][0] >= begin and row[0] > shown),
                key = lambda row: (-row[0], row[1][0]),
            )[:16]
        )
    picked: dict[int, str] = {}
    for rank in range(16):
        for column in columns:
            if rank >= len(column) or column[rank][1][0] in picked:
                continue
            offset, lead, passage, *_ = column[rank][1]
            shown = f"{lead}\n{passage}" if lead else passage
            if len(shown) + 20 <= chars:
                chars -= len(shown) + 20
                picked[offset] = shown
    return sorted(picked.items())


def quoted(found: list[tuple[int, str]], place: str) -> str:
    return "\n".join(f"[{place} {at}] {passage}" for at, passage in found)
