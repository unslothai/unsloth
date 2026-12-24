# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""What the part of a tool result that did not fit says about the request, quoted with where it is."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable

from core.inference.turn_record import _HEADING, _MORE, _URL, _blocks, _headed, _words

MAX_CHARS = 2000
SHARE = 0.25
_MORE_CHARS, _NAME_CHARS = 400, 40
_LEAST_CHARS = 60
_SCAN_CHARS = 400_000
_REQUEST_CHARS = 8000
_MAX_ITEMS = 24
_ITEMS = re.compile(r"[,;\n،؛、，；。？！]|[.?!؟।](?=\s|$)|\b(?:and|or|then)\b", re.IGNORECASE)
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


def _best(text: str, begin: int, request: str) -> list[list[tuple]]:
    """For each thing ``request`` lists the passages of ``text`` not wholly before ``begin`` that say
    more about it than those that are, the best first."""
    request = _URL.sub(" ", request)[:_REQUEST_CHARS]
    asked = [_terms(part) for part in _ITEMS.split(request)][:_MAX_ITEMS]
    asked = [item for item in ([_terms(request)] if len(asked) < 2 else asked) if item]
    if not asked:
        return []
    words = frozenset(term for item in asked for term in item)
    pairs = {pair for item in asked for pair in zip(item, item[1:])}
    blocks = list(_blocks(text[: begin + _SCAN_CHARS]))
    leads = {lead for _, lead, _ in blocks}
    passages, seen = [], set()
    for offset, lead, passage in blocks:
        # A heading is quoted with what stands under it, not alone.
        if passage in seen or (offset >= begin and passage.strip() in leads):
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
            [
                passage[:3]
                for _, passage in sorted(
                    (
                        row
                        for row in scored
                        if row[1][0] + len(row[1][2]) > begin and row[0] > shown
                    ),
                    key = lambda row: (-row[0], row[1][0]),
                )[:16]
            ]
        )
    return columns


def _picked(text: str, columns: list[list[tuple]], chars: int) -> dict[int, tuple[str, str]]:
    picked: dict[int, tuple[str, str]] = {}
    for rank in range(16):
        for column in columns:
            if rank >= len(column) or column[rank][0] in picked:
                continue
            offset, lead, passage = column[rank]
            more = {**picked, offset: (lead, passage)}
            if sum(len(shown) + 20 for _, shown in _joined(text, more)) <= chars:
                picked = more
    return picked


def matches(text: str, begin: int, request: str, chars: int) -> list[tuple[int, str]]:
    """(character, passage) for what ``_best`` finds, in the order of ``text``, at most ``chars``
    long together."""
    if chars < _LEAST_CHARS:
        return []
    return _joined(text, _picked(text, _best(text, begin, request), chars))


def _joined(text: str, picked: dict[int, tuple[str, str]]) -> list[tuple[int, str]]:
    """Passages that follow each other in ``text`` as one quote, with their heading once.
    A quote is placed where what stands under its heading is, wherever the heading came from."""
    runs: list[list] = []
    for offset, (lead, passage) in sorted(picked.items()):
        start = text.index(passage, offset)
        own = passage.split("\n", 1)[0].strip() if _HEADING.match(passage) else ""
        if runs and runs[-1][0] == (lead or own) and not text[runs[-1][3] : start].strip():
            runs[-1][3] = start + len(passage)
        else:
            runs.append([lead or own, lead, start, start + len(passage)])
    quotes = []
    for _, lead, start, end in runs:
        quote = text[start:end]
        if lead:
            quotes.append((start, f"{lead}\n{quote}"))
        else:
            quotes.append((end - len(_headed(quote)[1]), quote))
    return quotes


def told(
    text: str,
    begin: int,
    request: str,
    chars: int,
    page_end: Callable[[int], int] | None = None,
) -> str:
    """The ``matches`` as the model reads them, and where to find the best ones that had no room: an
    item nothing is said about looks as if the page did not have it. ``page_end`` gives where the
    page shown beside so many characters ends; what it shows in full is not named."""
    if chars < _LEAST_CHARS:
        return ""
    columns = _best(text, begin, request)
    picked = _picked(text, columns, chars)
    lines = [f"[character {at}] {passage}" for at, passage in _joined(text, picked)]
    left = {
        column[0][0]: column[0][1:] for column in columns if column and column[0][0] not in picked
    }
    places = {at: f"{at} ({_label(*left[at])})" for at in sorted(left)}
    room = min(_MORE_CHARS, chars // 3) - len(_MORE)
    if len(", ".join(places.values())) > room:
        places = {at: str(at) for at in places}
        while places and len(", ".join(places.values())) > room:
            places.popitem()

    def written() -> str:
        return "\n".join([*lines, *([_MORE + ", ".join(places.values())] if places else [])])

    if places and page_end:
        end = page_end(len(written()))
        # Only ever shorter, so the page still shows what is left out here.
        places = {
            at: place
            for at, place in places.items()
            if text.index(left[at][1], at) + len(left[at][1]) > end
        }
    return written()


def _label(lead: str, passage: str) -> str:
    name = (lead or passage.lstrip().split("\n", 1)[0]).lstrip("# ").rstrip()
    return name if len(name) <= _NAME_CHARS else name[:_NAME_CHARS].rstrip() + "..."
