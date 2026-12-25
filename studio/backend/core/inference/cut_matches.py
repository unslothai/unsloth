# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""What the part of a tool result that did not fit says about the request, quoted with where it is."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Callable
from heapq import nsmallest
from itertools import zip_longest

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


def _best(text: str, begin: int, request: str) -> list[list[tuple[int, str, str]]]:
    """For each thing ``request`` lists the passages (offset, heading, text) not wholly before
    ``begin`` that say more about it than those that are, the best first."""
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
        own = _terms(passage)
        found = Counter(term for term in (*_terms(lead), *own) if term in words)
        close = pairs & set(zip(own, own[1:]))
        passages.append(((offset, lead, passage), len(own), found, close))
    held = Counter(term for _, _, found, _ in passages for term in found)
    count = len(passages)
    rare = {term: math.log(1 + (count - n + 0.5) / (n + 0.5)) for term, n in held.items()}
    usual = sum(length for _, length, _, _ in passages) / max(1, count) or 1

    columns = []
    for item in asked:
        terms, near = frozenset(item), frozenset(zip(item, item[1:]))
        shown, further = 0.0, []
        for place, length, found, close in passages:
            flat = _K1 * (1 - _B + _B * length / usual)
            score = sum(
                rare[t] * n * (_K1 + 1) / (n + flat) for t, n in found.items() if t in terms
            )
            score += _PAIR * sum(min(rare[a], rare[b]) for a, b in close & near)
            if place[0] + len(place[2]) > begin:
                further.append((-score, place))
            else:
                shown = max(shown, score)
        columns.append([place for score, place in nsmallest(16, further) if -score > shown])
    return columns


def _picked(text: str, columns: list[list[tuple]], chars: int) -> dict[int, tuple[str, str]]:
    picked: dict[int, tuple[str, str]] = {}
    for offset, *passage in (found for row in zip_longest(*columns) for found in row if found):
        more = {**picked, offset: passage}
        if offset not in picked and sum(len(q) + 20 for _, q in _joined(text, more)) <= chars:
            picked = more
    return picked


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
        quotes.append(
            (start, f"{lead}\n{quote}") if lead else (end - len(_headed(quote)[1]), quote)
        )
    return quotes


def told(
    text: str,
    begin: int,
    request: str,
    chars: int,
    page_end: Callable[[int], int] | None = None,
) -> str:
    """The best passages from ``begin`` on as the model reads them, and where to find those that had no
    room: an item nothing is said about looks as if the page did not have it. ``page_end`` gives where
    the page shown beside so many characters ends; what it shows in full is not named."""
    if chars < _LEAST_CHARS:
        return ""
    columns = _best(text, begin, request)
    picked = _picked(text, columns, chars)
    lines = [f"[character {at}] {passage}" for at, passage in _joined(text, picked)]
    left = {at: place for column in columns for at, *place in column[:1] if at not in picked}
    places = {at: f"{at} ({_label(*left[at])})" for at in sorted(left)}
    room = min(_MORE_CHARS, chars // 3) - len(_MORE)
    if len(", ".join(places.values())) > room:
        places = {at: str(at) for at in places}
        while places and len(", ".join(places.values())) > room:
            places.popitem()

    def written() -> str:
        return "\n".join([*lines, *([_MORE + ", ".join(places.values())] if places else [])])

    if places and page_end:
        # Only ever shorter, so the page still shows what is left out here.
        end = page_end(len(written()))
        hidden = [at for at in places if text.index(left[at][1], at) + len(left[at][1]) > end]
        places = {at: places[at] for at in hidden}
    return written()


def _label(lead: str, passage: str) -> str:
    name = (lead or passage.lstrip().split("\n", 1)[0]).lstrip("# ").rstrip()
    return name if len(name) <= _NAME_CHARS else name[:_NAME_CHARS].rstrip() + "..."
