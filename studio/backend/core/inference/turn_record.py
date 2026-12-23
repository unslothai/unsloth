# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""What a reset leaves of the dropped tool results. Rebuilt from the originals, never a summary of one."""

from __future__ import annotations

import json
import math
import os
import re
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from itertools import accumulate, groupby, zip_longest
from typing import NamedTuple, Optional

from core.inference import instruction_pin
from core.inference.checkpoint import _followup_index, _text_of
from core.inference.context_window import _reply_shows_execution, compact_completed_tool_arguments
from core.inference.instruction_pin import _FUNCTION_WORDS
from core.inference.message_content import is_injected
from core.inference.tool_loop_controller import is_tool_error

MAX_TOKENS = int(os.environ.get("UNSLOTH_TURN_RECORD_MAX_TOKENS", "8192"))
MAX_FRACTION = float(os.environ.get("UNSLOTH_TURN_RECORD_MAX_FRACTION", "0.125"))
_MIN_TOKENS = 48
_FREE_TOKENS = 1024
_CALLS_SHARE = 0.3
_NAMES_SHARE = 0.1
# Smaller list shares, tried when a needed quote would not fit.
_LIST_PARTS = (1, 0.5, 0.25)
_QUOTES_SHARE = 0.4
_RECENT_SHARE = float(os.environ.get("UNSLOTH_TURN_RECORD_RECENT_SHARE", "0.4"))
_RECENT_MIN_CHARS = 240
_OPENING_SHARE = 0.25
_OPENING_CHARS = 40
_UNIT_CHARS = 320
_SCAN_CHARS = 2_000_000
_CHARS_PER_TOKEN = 3.2
_SUBJECT_KEYS = ("url", "query", "command", "path", "file_path", "code")

_HEADER = (
    "[Compacted to save room: {} earlier tool result{} of this request {} removed and this "
    "list replaces {}.]"
)
_QUOTES = "Exact quotes from the removed results that match the request:"
_UNUSUAL = "Exact quotes that stand out, since most of the removed results read alike:"
_OVERVIEW = "Other exact passages from the removed results:"
_RECENT = "The newest removed results{cut}:"
_SEARCHABLE = "search_conversation finds the rest of the removed text."

_URL = re.compile(r"https?://\S+")
_CJK = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af"
# A number with a point in it is one word: "1.16" has nothing to do with a 1 in the request.
_TOKEN = re.compile(rf"[{_CJK}]+|\d+(?:[.,:]\d+)+|[^\W_]+(?:['’][^\W_]+)?")
_CJK_RUN = re.compile(rf"[{_CJK}]+")
_HEADING = re.compile(r"\s*#{1,6}\s")
_BLOCK = re.compile(r"(?:[^\n]*\S[^\n]*(?:\n|\Z))+")
_SENTENCE = re.compile(r".+?(?:[.!?。！？](?=\s|$)|$)", re.DOTALL)
_OWN = "You wrote:"
_SENTENCES = re.compile(r"[;\n；]|[.?!。？！](?=\s|$)")
_ITEMS = re.compile(r"[,、，]|\b(?:and|or|then)\b", re.IGNORECASE)
_LABELLED = re.compile(r"^([^:：=|\n]{1,60})[:：=|][ \t]*\S", re.MULTILINE)
_EXIT = re.compile(r"\AExit code (-?\d+):")
_CUT_NOTICE = re.compile(
    r"\n\n\.\.\. \((?:truncated to \d|tool result truncated to |\d+ chars total\. )"
)
_CUT_LINES = re.compile(r"showing lines 1-(\d+) of (\d+)")
_CUT_FILE = re.compile(r"[Ff]ull output saved to (\S+?\.txt)")
_CUT_NOTICE_CHARS = 2000
_DIGITS = re.compile(r"\d+")
_LETTER = re.compile(r"[^\W\d_]")
_ALIKE_RUN = 5
_RARE_ENOUGH = 0.25
# A word this many passages use, or this share of them, does not tell one passage from the others.
_COMMON = 3
_COMMON_SHARE = 0.25
# Passages stand out from at least this many results, which mostly have to read alike.
_ALIKE_RESULTS = 6
_ALIKE_MOST = 0.35
_STANDS_OUT = 0.4
# A page this short is read again as a whole, so the place of a quote in it says nothing.
_SHORT_PAGE_CHARS = 4000


class _Exchange(NamedTuple):
    call: dict
    name: str
    arguments: dict
    body: str
    note: str
    # The body without the notice of where it was cut.
    text: str
    # What that notice said.
    cut: str = ""
    # Of a page read: its address, and (start, end, characters of the page).
    url: str = ""
    page: tuple[int, float, Optional[int]] = (0, 0, None)


class _Unit(NamedTuple):
    source: int
    order: int
    where: Optional[int]
    text: str
    features: frozenset
    own: bool = False
    # 1 when no other passage is worded like this one; near 0 when many are.
    rare: float = 1.0


class _Recent(NamedTuple):
    source: int
    text: str
    cut: bool


class _Line(NamedTuple):
    text: str
    brief: str
    above: str = ""
    # The whole address of a page that was read to its end in one go.
    page: str = ""


def token_budget(prompt_target: int) -> int:
    return min(MAX_TOKENS, max(0, int(prompt_target * MAX_FRACTION)))


def recall_budget(prompt_target: int) -> int:
    """Room for passages recalled again at a later reset: the record's share, also with the record off."""
    return token_budget(prompt_target) or prompt_target // 8


def room_for(prompt_target: int, *, tokens: int, left: int, free: int) -> int:
    """Its share of ``left``, plus ``free`` room under the headroom line. The newest result can take
    all of ``left``; a short record then goes into what the prompt of ``tokens`` has beyond it, or
    nothing tells the model what it did before."""
    share = token_budget(prompt_target)
    room = max(min(share, left), free, min(share // 2, prompt_target - tokens))
    return min(room, max(share, min(MAX_TOKENS, _FREE_TOKENS)))


def _arguments(call: dict) -> dict:
    raw = (call.get("function") or {}).get("arguments")
    try:
        value = raw if isinstance(raw, dict) else json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _exchanges(turn: list[dict]) -> list[_Exchange]:
    """The turn's calls and results, oldest first; a rewritten copy replaces its original."""
    calls: dict[str, tuple[dict, str]] = {}
    found: dict[tuple[str, str], tuple[dict, str, str]] = {}
    for message in turn:
        if message.get("role") == "assistant":
            note = _text_of(message).strip()
            for call in message.get("tool_calls") or ():
                if isinstance(call, dict) and isinstance(call.get("id"), str):
                    calls[call["id"]] = (call, note)
                    note = ""
        elif message.get("role") == "tool" and message.get("tool_call_id") in calls:
            if is_injected(message):
                continue
            body, key = _text_of(message), _key(message)
            call, note, first = found.get(key, (*calls[key[0]], ""))
            found[key] = call, note, max(first, body, key = len)
    return [_exchange(*parts) for parts in found.values()]


def _exchange(call: dict, note: str, body: str) -> _Exchange:
    from core.inference.tools import _STALE_READ_ON_RE, _web_search_start

    name, arguments = str((call.get("function") or {}).get("name") or ""), _arguments(call)
    read = name == "web_search" and arguments.get("url")
    if not read or is_tool_error(body) or not _reply_shows_execution(body):
        return _Exchange(call, name, arguments, body, note, *_uncut(body))
    *_, notice = [None, *_STALE_READ_ON_RE.finditer(body)]
    end, total = (int(notice[2]), int(notice[1])) if notice else (math.inf, None)
    text = body[: notice.start()] if notice else body
    page = _web_search_start(arguments), end, total
    return _Exchange(call, name, arguments, body, note, text, url = str(read), page = page)


def _key(message: dict) -> tuple[str, str]:
    return message.get("tool_call_id"), _text_of(message)[:200]


def _uncut(body: str) -> tuple[str, str]:
    *_, notice = [None, *_CUT_NOTICE.finditer(body, max(0, len(body) - _CUT_NOTICE_CHARS))]
    if notice is None:
        return body, ""
    lines = _CUT_LINES.search(body, notice.start())
    said = f"lines 1-{lines[1]} of {lines[2]} were shown" if lines else "the first part was shown"
    return body[: notice.start()], said + _saved_in(body[notice.start() :])


def _saved_in(notice: str) -> str:
    file = _CUT_FILE.search(notice)
    return f", all of it is in {file[1]}" if file else ""


def _status(exchange: _Exchange) -> str:
    body, cut = exchange.text.strip(), exchange.cut
    if not _reply_shows_execution(body):
        return "did not run"
    if "no context room left" in body[:400].lower():
        return "its result did not fit" + _saved_in(body[:400])
    code = _EXIT.match(body)
    last = next((line.strip() for line in reversed(body.splitlines()) if line.strip()), "")
    if code or is_tool_error(body):
        state = f"failed, exit code {code[1]}" if code else "failed"
        return f"{state}: {last[:120]}" + (f" ({cut})" if cut else "")
    if cut:
        return f"finished, {cut}"
    if exchange.name in ("terminal", "python", "background_task"):
        return f"finished, last line: {last[:120]}" if last else "finished, no output"
    return f"finished, {len(body)} characters"


def _spans(reads: list[_Exchange]) -> list[list[float]]:
    merged: list[list[float]] = []
    for start, end, _ in sorted(read.page for read in reads):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return merged


def _span_text(spans: list[list[float]]) -> str:
    return ", ".join(f"{a}-{'end' if b == math.inf else b}" for a, b in spans)


def _call_line(exchange: _Exchange) -> _Line:
    subject = next(
        (str(exchange.arguments[k]) for k in _SUBJECT_KEYS if exchange.arguments.get(k)), ""
    )
    subject = " ".join(subject.split())
    status = _status(exchange)
    name, brief = (f"{exchange.name} {subject[:size]}".rstrip() for size in (120, 60))
    if not status.startswith("finished"):
        brief += ": " + re.split("[:,]", status)[0]
    above = "finished" if status.startswith("finished, last line: ") else status
    return _Line(f"{name}: {status}", brief, f"{name}: {above}")


def _page_line(url: str, reads: list[_Exchange], live: list[_Exchange]) -> _Line:
    gone, every = _span_text(_spans(reads)), _spans(reads + live)
    text = f"web_search {url}: already read characters {gone}"
    total = next((read.page[2] for read in reversed(reads + live) if read.page[2]), None)
    if total:
        text += f" of {total}"
    gaps = [[a[1], b[0]] for a, b in zip([[0, 0], *every], every) if a[1] < b[0]]
    if gaps:
        text += f"; not read: {_span_text(gaps)}"
    if live:
        text += "; the next read is below"
    elif every[-1][1] != math.inf:
        text += f'; to read on, use "start": {every[-1][1]}'
    whole = url if every == [[0, math.inf]] and not live else ""
    return _Line(text, f"web_search {url[:120]}: read {gone}", page = whole)


def _progress(dropped: list[_Exchange], live: list[_Exchange]) -> tuple[list[_Line], list[int]]:
    """A line for each dropped call, one for all reads of a page; and which line each call has."""
    groups: dict = {}
    for index, exchange in enumerate(dropped):
        groups.setdefault(exchange.url or index, []).append(exchange)
    lines = [
        _page_line(key, group, [read for read in live if read.url == key])
        if group[0].url
        else _call_line(group[0])
        for key, group in groups.items()
    ]
    at = {key: line for line, key in enumerate(groups)}
    return lines, [at[exchange.url or index] for index, exchange in enumerate(dropped)]


def _words(text: str) -> list[tuple[str, int, int]]:
    words = []
    for match in _TOKEN.finditer(text):
        word = match.group().casefold()
        if _CJK_RUN.fullmatch(word):
            pairs = [word[i : i + 2] for i in range(len(word) - 1)] or [word]
            words += [(pair, match.start(), match.start()) for pair in pairs]
            continue
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        words.append((word, match.start(), match.end()))
    return words


def _features(text: str, wanted: Optional[frozenset] = None) -> frozenset:
    """Content words, and neighbouring pairs of them: 'folk engineer' tells apart what 'folk' cannot."""
    found: set = set()
    previous = None
    for word, start, end in _words(text):
        if word in _FUNCTION_WORDS:
            previous = None
            continue
        found.add(word)
        if previous is not None and not text[previous[1] : start].strip(" \t-–\"'*_"):
            found.add((previous[0], word))
        previous = (word, end)
    return frozenset(found if wanted is None else found & wanted)


def _blocks(body: str):
    heading = ""
    for match in _BLOCK.finditer(body):
        block = match.group().rstrip("\n")
        lines = block.split("\n")
        if len(block) <= _UNIT_CHARS:
            own = _HEADING.match(lines[0])
            yield match.start(), "" if own else heading, block
            if own:
                heading = lines[0].strip()
            continue
        table = lines[0].lstrip().startswith("|")
        offset = match.start()
        for index, line in enumerate(lines):
            if _HEADING.match(line):
                heading = line.strip()
            elif line.strip():
                lead = lines[0].strip() if table and index else heading
                if len(line) <= _UNIT_CHARS:
                    yield offset, lead, line
                else:
                    for part in _SENTENCE.finditer(line):
                        if part.group().strip():
                            yield offset + part.start(), lead, part.group().strip()[:_UNIT_CHARS]
            offset += len(line) + 1


def _units(
    dropped: list[_Exchange],
    source_of: list[int],
    wanted: frozenset,
    visible: frozenset = frozenset(),
) -> list[_Unit]:
    """The passages of the dropped results. Lines in ``visible`` are in the prompt already."""
    rows: list[tuple[int, Optional[int], str, str]] = []
    scanned = 0
    for exchange, source in reversed(list(zip(dropped, source_of))):
        scanned += len(exchange.text)
        if scanned > _SCAN_CHARS:
            break
        start, end, _ = exchange.page
        long = start or end != math.inf or len(exchange.text) > _SHORT_PAGE_CHARS
        placed = exchange.url and long
        found = [
            (source, start + offset if placed else None, lead, text)
            for offset, lead, text in _blocks(exchange.text)
        ]
        if exchange.note:
            found += [(source, None, _OWN, text) for _, _, text in _blocks(exchange.note)]
        rows[:0] = found
    # A line most passages repeat says nothing about any one of them.
    repeated = Counter(line for *_, text in rows for line in set(text.split("\n")))
    units: list[_Unit] = []
    seen: set[str] = set()
    for source, where, lead, text in rows:
        kept = [
            line
            for line in text.split("\n")
            if (repeated[line] < 3 or len(line) < 24) and line.strip() not in visible
        ]
        if not any(line.strip() for line in kept):
            continue
        text = "\n".join([lead, *kept] if lead and lead not in kept else kept).strip()
        if text in seen:
            continue
        seen.add(text)
        # A number alone is in every log and says nothing about what it counts.
        features = _features(text, wanted) if _LETTER.search(text) else frozenset()
        units.append(_Unit(source, len(units), where, text, features, lead == _OWN))
    shapes = [_DIGITS.sub("0", unit.text) for unit in units]
    alike, most = Counter(shapes), math.log(1 + len(units))
    return [
        unit._replace(rare = math.log(1 + len(units) / alike[shape]) / most)
        for unit, shape in zip(units, shapes)
    ]


def _lines(texts) -> frozenset:
    return frozenset(
        line.strip() for text in texts for line in text.split("\n") if len(line.strip()) >= 12
    )


def _recent(
    dropped: list[_Exchange], source_of: list[int], chars: float, focus: frozenset, seen: frozenset
) -> list[_Recent]:
    """Newest dropped results as they were, since a run's next step needs the last few."""
    found: list[_Recent] = []
    for exchange, source in reversed(list(zip(dropped, source_of))):
        chars -= 24
        if chars < _RECENT_MIN_CHARS:
            break
        body = exchange.text.strip("\n")
        if not body.strip() or exchange.url or not _reply_shows_execution(body):
            continue
        own = _lines([body])
        if own and len(own & seen) > 0.6 * len(own):
            continue
        text = body if len(body) <= chars else _folded(body, focus)
        text = _window(text, int(chars), focus, last = _status(exchange).startswith("failed"))
        found.append(_Recent(source, text, text != body))
        seen = seen | own
        chars -= len(text)
    return found


def _folded(body: str, focus: frozenset) -> str:
    lines = body.split("\n")
    # A bare number of the request ("logs 0 to 19") is somewhere in every log.
    telling = frozenset(f for f in focus if type(f) is tuple or not f.isdecimal())
    matched = [_features(line, telling) for line in lines]
    counts = Counter(feature for features in matched for feature in features)
    out: list[str] = []
    for shape, group in groupby(range(len(lines)), key = lambda i: _DIGITS.sub("0", lines[i])):
        run = list(group)
        shown = {run[0], run[-1], *(i for i in run if any(counts[f] == 1 for f in matched[i]))}
        if len(run) < _ALIKE_RUN or not shape.strip():
            shown = set(run)
        for keep, part in groupby(run, key = shown.__contains__):
            part = [lines[i] for i in part]
            out += part if keep else [f"[{len(part)} similar lines]"]
    return "\n".join(out)


def _window(body: str, size: int, focus: frozenset, *, last: bool) -> str:
    if len(body) <= size:
        return body
    lines = body.splitlines(keepends = True)
    if max(map(len, lines)) > size:
        return body[-size:] if last else body[:size]
    matched = [_features(line, focus) for line in lines]
    counts = Counter(feature for features in matched for feature in features)
    offsets = [0, *accumulate(map(len, lines))]
    worth = [0, *accumulate(sum(1 / counts[f] for f in features) for features in matched)]
    ends = [bisect_right(offsets, offset + size) - 1 for offset in offsets]
    starts = range(ends.index(len(lines)) + 1)
    start = max(starts, key = lambda i: (round(worth[ends[i]] - worth[i], 9), i if last else -i))
    return body[offsets[start] : offsets[ends[start]]].rstrip("\n")


def _items(request: str) -> list[frozenset]:
    found = []
    for sentence in _SENTENCES.split(request):
        parts = [part for part in _ITEMS.split(sentence) if _features(part)]
        if len(parts) > 2:
            parts[:1] = _without_lead_in(parts[0], parts[1:])
        found += map(_features, parts)
    return list(dict.fromkeys(item for item in found if item))


def _without_lead_in(first: str, others: list[str]) -> list[str]:
    """The first of several things listed, apart from the words that lead in to the list: "tell me who
    won Best Song, Best Album, ..." asks for "Best Song"."""

    def _starts(text):
        return [start for word, start, _ in _words(text) if word not in _FUNCTION_WORDS]

    starts = _starts(first)
    size = sorted(len(_starts(other)) for other in others)[len(others) // 2]
    if not 0 < size < len(starts):
        return [first]
    return [first[starts[-size] :], first[: starts[-size]]]


def _telling(units: list[_Unit]) -> frozenset:
    counts = Counter(feature for unit in units for feature in unit.features)
    common = max(_COMMON, len(units) * _COMMON_SHARE)
    return frozenset(feature for feature, count in counts.items() if count <= common)


def _ranked(units: list[_Unit], items: list[frozenset]) -> tuple[list[_Unit], int]:
    """Most useful first, and how many things the request asks for. Each of those gets its best passage
    in turn, then its next best: "Best Latin Album" must not lose its place to "Southern Best Latin Album"."""
    wanted = frozenset().union(*items)
    counts = Counter(feature for unit in units for feature in unit.features)
    weight = {
        feature: math.log(1 + len(units) / counts[feature]) * (2 if type(feature) is tuple else 1)
        for feature in wanted
        if counts[feature]
    }
    covering = _covering(units, weight)
    if len(items) < 2:
        return covering, len(items)
    telling = _telling(units)
    columns = []
    for item in items:
        whole = sum(weight.get(feature, 0) for feature in item)
        scored = []
        for unit in units:
            value = sum(weight[feature] for feature in item & unit.features)
            if value and value >= whole * 0.5 and unit.rare >= _RARE_ENOUGH:
                extra = _extra_words(unit.text, item)
                scored.append((unit.own, -value, extra, unit.order, unit))
        best = [row[-1] for row in sorted(scored)[:8]]
        told = [weight[f] for unit in best[:1] for f in item & unit.features & telling]
        # "Open each page" matches every page: it must not take the room of a name that is on one.
        if told:
            shared = sum(weight[feature] for feature in item & best[0].features)
            columns.append((max(told) * shared / whole, best))
    columns = [best for _, best in sorted(columns, key = lambda column: -column[0])]
    turns = (unit for row in zip_longest(*columns) for unit in row if unit is not None)
    return list({id(unit): unit for unit in (*turns, *covering)}.values())[:64], len(columns)


def _extra_words(text: str, item: frozenset) -> int:
    best = max(text.split("\n"), key = lambda line: len(_features(line, item)))
    return sum(type(feature) is str for feature in _features(best) - item)


def _gives_value(unit: _Unit) -> bool:
    """Whether a line is "<asked>: value", which differs from page to page though its label does not."""
    return any(
        _features(line[1].lstrip("|"), unit.features)
        for line in _LABELLED.finditer(_URL.sub("", unit.text))
    )


def _standing_out(units: list[_Unit]) -> list[_Unit]:
    """The passages in words that few other results use, most unusual first, where the results mostly
    read alike: what a walk through many pages found, though the request did not name it."""
    results = len({unit.source for unit in units})
    if results < _ALIKE_RESULTS:
        return []
    words = [
        {
            word
            for word, *_ in _words(_URL.sub(" ", unit.text))
            if word not in _FUNCTION_WORDS and word.isalpha()
        }
        for unit in units
    ]
    pairs = {(word, unit.source) for unit, own in zip(units, words) for word in own}
    used_in = Counter(word for word, _ in pairs)
    unusual = {
        unit.order: sum(math.log(results / used_in[word]) for word in own)
        / (math.log(results) * len(own))
        for unit, own in zip(units, words)
        if own and not unit.own
    }
    if not unusual or sorted(unusual.values())[len(unusual) // 2] > _ALIKE_MOST:
        return []
    found = sorted((-value, order) for order, value in unusual.items() if value >= _STANDS_OUT)
    # One from each result first: all of a result of another kind, a search before a walk, stands out.
    nth: Counter = Counter()
    turns = []
    for place, (_, order) in enumerate(found):
        source = units[order].source
        turns.append((nth[source], place, units[order]))
        nth[source] += 1
    return [unit for *_, unit in sorted(turns)][:64]


def _covering(units: list[_Unit], weight: dict) -> list[_Unit]:
    """What earlier picks did not cover counts most, so each thing asked gets its own passage."""
    covered: set = set()
    by_source: set = set()
    left = [unit for unit in units if unit.features]
    ranked: list[_Unit] = []
    floor = 0.0

    def worth(unit: _Unit, feature) -> float:
        if feature not in covered:
            return weight[feature]
        return weight[feature] * (0.1 if (unit.source, feature) in by_source else 0.6)

    def gain(unit: _Unit) -> float:
        own = 0.5 if unit.own else 1.0
        return own * unit.rare * sum(worth(unit, feature) for feature in unit.features)

    while left and len(ranked) < 64:
        best = max(left, key = lambda unit: (gain(unit), -len(unit.text), -unit.order))
        value = gain(best)
        if not ranked:
            floor = value * 0.35
        if value < floor or value <= 0:
            break
        ranked.append(best)
        left.remove(best)
        covered.update(best.features)
        by_source.update((best.source, feature) for feature in best.features)
    return ranked


def _listed(lines: list[_Line], chars: float) -> dict[int, str]:
    """The newest calls in full, then older ones by name, as far as their shares of ``chars`` go."""
    listed: dict[int, str] = {}
    full, names = chars * _CALLS_SHARE, chars * _NAMES_SHARE
    for index in range(len(lines) - 1, -1, -1):
        cost = len(lines[index].page or lines[index].text) + 6
        if cost <= full:
            full -= cost
            listed[index] = lines[index].text
            continue
        names, full = names + full, 0
        names -= len(lines[index].brief) + 6
        if names < 0:
            break
        listed[index] = lines[index].brief
    return listed


def _label(unit: _Unit, lines: list[_Line], named: set[int]) -> str:
    line = lines[unit.source]
    name = "" if unit.source in named else f". {line.page or line.brief}"
    where = f", character {unit.where}" if unit.where is not None else ""
    return f"{unit.source + 1}{name}{where}"


def _fill(
    ranked: list[_Unit],
    chars: float,
    more: float,
    leads: int,
    lines: list[_Line],
    listed: dict[int, str],
) -> tuple[list[_Unit], float]:
    """Passages that fit ``chars``; the first ``leads`` and each result's first may use ``more``."""
    picked: list[_Unit] = []
    named, quoted, used = set(listed), set(), 0
    for index, unit in enumerate(ranked):
        cost = len(unit.text) + len(_label(unit, lines, named)) + 4
        new = index < leads or unit.source not in quoted
        if used + cost > (more if new else chars):
            continue
        used += cost
        named.add(unit.source)
        quoted.add(unit.source)
        picked.append(unit)
    return picked, used


def _call_lines(lines: list[_Line], listed: dict[int, str]) -> list[str]:
    """A line for each call; pages read to the end one after the other share theirs."""
    out: list[str] = []
    order = sorted(listed)
    key = lambda place: (order[place] - place, bool(lines[order[place]].page))
    for (_, pages), run in groupby(range(len(order)), key = key):
        calls = [order[place] for place in run]
        if pages and len(calls) > 1:
            urls = ", ".join(lines[index].page for index in calls)
            out.append(f"{calls[0] + 1}-{calls[-1] + 1}. web_search, all read to the end: {urls}")
        else:
            out += [f"{index + 1}. {listed[index]}" for index in calls]
    return out


def _overview(units: list[_Unit], picked: list[_Unit], chars: float) -> list[_Unit]:
    """For a request that names little of what it wants: how each result begins, then the passages
    with the words the rest returns to, each word once."""
    held = {id(unit) for unit in picked}
    left = [unit for unit in units if id(unit) not in held]
    words = [
        [w for w, *_ in _words(unit.text) if w not in _FUNCTION_WORDS and not w.isdecimal()]
        for unit in left
    ]
    said = Counter(word for found in words for word in found)
    spread = Counter(word for found in words for word in set(found))
    weight = {word: said[word] * math.log(len(left) / spread[word]) for word in said}
    chosen: list[_Unit] = []
    covered: set[str] = set()

    def take(index: int) -> bool:
        nonlocal chars
        cost = len(left[index].text) + 1
        if cost > chars:
            return False
        chars -= cost
        covered.update(words[index])
        chosen.append(left[index])
        return True

    def gain(index: int) -> float:
        fresh = sum(weight[word] for word in set(words[index]) - covered)
        return fresh / max(_OPENING_CHARS, len(left[index].text))

    sources = Counter(unit.source for unit in left)
    opening = dict.fromkeys(sources, chars * _OPENING_SHARE / max(1, len(sources)))
    later = []
    for index, unit in enumerate(left):
        opening[unit.source] -= len(unit.text) + 1
        if opening[unit.source] < 0 or not take(index):
            opening[unit.source] = 0
            later.append(index)
    heap = [(-gain(index), index) for index in later]
    heapify(heap)
    while heap and chars > _OPENING_CHARS:
        _, index = heappop(heap)
        now = gain(index)
        if heap and now < -heap[0][0]:
            heappush(heap, (-now, index))
        elif now <= 0:
            break
        else:
            take(index)
    return chosen


def _render(
    count: int,
    lines: list[_Line],
    listed: dict[int, str],
    units: Sequence[_Unit] = (),
    recent: Sequence[_Recent] = (),
    searchable: bool = False,
    unusual: Sequence[_Unit] = (),
    overview: Sequence[_Unit] = (),
) -> str:
    out = [_HEADER.format(count, *(("", "was", "it") if count == 1 else ("s", "were", "them")))]
    # The output of these is below, so their last line would only repeat it.
    listed = {**listed, **{part.source: lines[part.source].above for part in recent}}
    quoted = {unit.source for unit in (*units, *unusual)}
    hidden = set(range(len(lines))) - set(listed) - quoted
    if hidden:
        out.append(f"({len(hidden)} older calls are not listed.)")
    out += _call_lines(lines, listed)
    named = set(listed)
    for title, quotes in ((_QUOTES, units), (_UNUSUAL, unusual)):
        if quotes:
            out.append(title)
        for unit in sorted(quotes, key = lambda unit: unit.order):
            out.append(f"[{_label(unit, lines, named)}] {unit.text}")
            named.add(unit.source)
    if overview:
        out.append(_OVERVIEW)
        for source, part in groupby(
            sorted(overview, key = lambda unit: unit.order), key = lambda unit: unit.source
        ):
            text, heading = [], ""
            for unit in part:
                first, _, rest = unit.text.partition("\n")
                text.append(rest if rest and first == heading else unit.text)
                heading = first
            out.append(f"[{source + 1}] " + "\n".join(text))
    if recent:
        out.append(_RECENT.format(cut = ", cut where marked" if any(r.cut for r in recent) else ""))
        for part in reversed(recent):
            out.append(f"[{part.source + 1}{', cut' if part.cut else ''}]\n{part.text}")
    if searchable:
        out.append(_SEARCHABLE)
    return "\n".join(out)


class TurnRecord:
    def __init__(self, branch: Callable[[], list[dict]]):
        self._branch = branch
        self._made: dict[int, dict] = {}
        self._current: Optional[dict] = None

    def preview(self) -> "TurnRecord":
        """For pricing a reset that does not happen: knows the stand-ins, leaves this one alone."""
        copy = TurnRecord(self._branch)
        copy._made = dict(self._made)
        return copy

    def owns(self, message: dict) -> bool:
        return id(message) in self._made

    def originals(self, messages: list[dict]) -> list[dict]:
        return [message for message in messages if id(message) not in self._made]

    def shown_in(self, messages: list[dict]) -> bool:
        return any(message is self._current for message in messages)

    def open(self, messages: list[dict], source: Optional[list[dict]]) -> Optional["_Draft"]:
        branch = self._branch()
        question = _followup_index(branch, source)
        if MAX_FRACTION <= 0 or question is None:
            return None
        exchanges = _exchanges(self.originals(branch[question + 1 :]))
        items = _items(_URL.sub(" ", _request_text(source or branch, branch[question]))[:8000])
        return _Draft(self, messages, source, exchanges, items) if exchanges else None

    def _keep(self, pair: tuple) -> None:
        self._current = pair[1]
        self._made.update((id(message), message) for message in pair)


def _request_text(source: list[dict], question: dict) -> str:
    text = instruction_pin._text_of(question)
    if instruction_pin.is_thin_query(text):
        return instruction_pin.last_substantive_instruction(source) or text
    return text


@dataclass
class _Draft:
    record: TurnRecord
    messages: list[dict]
    source: Optional[list[dict]]
    exchanges: list[_Exchange]
    items: list[frozenset]
    most: Optional[int] = None

    def __post_init__(self):
        self.wanted = frozenset().union(*self.items)

    def _split(self, kept: list[dict]) -> tuple[list[_Exchange], list[_Exchange]]:
        shown = {_key(m) for m in self.record.originals(kept) if m.get("role") == "tool"}
        parts: tuple[list, list] = [], []
        for exchange in self.exchanges:
            parts[(exchange.call["id"], exchange.body[:200]) in shown].append(exchange)
        return parts

    def reserve(self, kept: list[dict], prompt_target: int) -> int:
        """Tokens to keep free: a large window gives up history only for what a record would hold."""
        if not self._split(kept)[0]:
            return 0
        share = token_budget(prompt_target)
        if share <= _FREE_TOKENS:
            return share
        if self.most is None:
            lines, source_of = _progress(self.exchanges, [])
            ranked, _ = _ranked(_units(self.exchanges, source_of, self.wanted), self.items)
            listed = _listed(lines, share * _CHARS_PER_TOKEN)
            text = _render(len(self.exchanges), lines, listed, ranked, searchable = True)
            self.most = _FREE_TOKENS // 4 + int(len(text) / _CHARS_PER_TOKEN)
        return min(share, self.most)

    def _position(self, kept: list[dict], projected: list[dict]) -> Optional[int]:
        """Just after the turn's last dropped message; recalled passages do not count, they came later."""
        question = _followup_index(self.messages, self.source)
        if question is None:
            return None
        alive = {id(message) for message in kept}
        order = {id(message): index for index, message in enumerate(self.messages)}
        gone = (m for m in self.messages if id(m) not in alive and not is_injected(m))
        last = max([question, *(order[id(m)] for m in gone)])
        return next(
            (i for i, message in enumerate(projected) if order.get(id(message), -1) > last), None
        )

    def attach(
        self,
        kept: list[dict],
        projected: list[dict],
        tokens: int,
        *,
        room: int,
        count_tokens: Callable[[list[dict]], int],
        searchable: bool,
    ) -> tuple[list[dict], int]:
        dropped, live = self._split(kept)
        at = self._position(kept, projected) if dropped else None
        if at is None or room < _MIN_TOKENS or projected[at].get("role") == "tool":
            return projected, tokens
        lines, source_of = _progress(dropped, live)
        visible = _lines([m.body for m in live] + [m.note for m in live])
        units = _units(dropped, source_of, self.wanted, visible)
        ranked, leads = _ranked(units, self.items)
        unusual = _standing_out(units)
        common: list[_Unit] = []
        if unusual:
            telling = _telling(units)
            common = [u for u in ranked if not u.features & telling and _gives_value(u)]
            ranked = [unit for unit in ranked if unit.features & telling]
        call, name, _, body, *_ = dropped[-1]
        reply = {"role": "tool", "tool_call_id": call["id"], **({"name": name} if name else {})}
        host = {"role": "assistant", "content": "", "tool_calls": [call]}
        host = compact_completed_tool_arguments([host, {**reply, "content": body}])[0][0]
        last = live[-1:]
        doing = " ".join(
            text for e in last for text in (e.note, *(str(v)[:2000] for v in e.arguments.values()))
        )
        focus = self.wanted | _features(doing[:8000])

        def compose(chars: float) -> str:
            for part in _LIST_PARTS:
                text, missing = compose_with(chars, _listed(lines, chars * part))
                if not missing:
                    break
            return text

        def compose_with(chars: float, listed: dict[int, str]) -> tuple[str, bool]:
            spare = chars - len(_render(len(dropped), lines, listed, searchable = searchable))
            spare -= len(_QUOTES) + 1
            share = spare * _QUOTES_SHARE
            most = spare * (1 - _RECENT_SHARE)
            picked, used = _fill(ranked, share, most, leads, lines, listed)
            shown = visible | _lines(unit.text for unit in picked)
            recent = _recent(dropped, source_of, spare - used - 40, focus, shown)
            if recent:
                most = spare - 40 - sum(len(part.text) + 24 for part in recent)
                held = _lines(part.text for part in recent)
                rest = [u for u in ranked if u in picked or not _lines([u.text]) <= held]
                again = _fill(rest, share, most, leads, lines, listed)[0]
                picked = max(picked, again, key = len)
            held = {id(unit) for unit in picked}
            rest = [unit for unit in unusual if id(unit) not in held]
            taken = sum(len(part.text) + 24 for part in recent)
            taken += sum(
                len(unit.text) + len(_label(unit, lines, set(listed))) + 4 for unit in picked
            )
            left = spare - taken - len(_UNUSUAL) - 1
            others, used = _fill(rest, left, left, 0, lines, listed)
            missing = len(others) < len(rest) or any(unit not in picked for unit in ranked[:leads])
            # Values under a label every page has, in room nothing else needs.
            held.update(id(unit) for unit in others)
            rest = [unit for unit in common if id(unit) not in held]
            picked = [*picked, *_fill(rest, left - used, left - used, 0, lines, listed)[0]]
            text = _render(len(dropped), lines, listed, picked, recent, searchable, others)
            left = chars - len(text) - len(_OVERVIEW) - 1
            if recent or unusual or left < _RECENT_MIN_CHARS:
                return text, missing
            overview = _overview(units, picked, left)
            shown_too = searchable, others, overview
            return _render(len(dropped), lines, listed, picked, recent, *shown_too), missing

        best = None
        grown = False
        chars = room * _CHARS_PER_TOKEN
        for _ in range(6):
            content = compose(chars)
            pair = (host, {**reply, "content": content})
            candidate = [*projected[:at], *pair, *projected[at:]]
            try:
                cost = count_tokens(candidate)
            except (RuntimeError, ValueError):
                break
            if 0 < cost <= tokens + room:
                if best is None or len(content) > len(best[1][1]["content"]):
                    best = candidate, pair, cost
                used = max(1, cost - tokens)
                if grown or len(content) < 0.8 * chars or used > 0.85 * room:
                    break
                grown = True
                chars *= 0.95 * room / used
                continue
            if best is not None or chars < _RECENT_MIN_CHARS:
                break
            chars = min(chars, len(content)) * min(0.9, 0.95 * room / max(1, cost - tokens))
        if best is None:
            return projected, tokens
        candidate, pair, cost = best
        self.record._keep(pair)
        return candidate, cost


__all__ = ["TurnRecord", "recall_budget", "room_for", "token_budget"]
