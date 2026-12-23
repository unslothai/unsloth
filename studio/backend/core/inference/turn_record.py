# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""What a checkpoint reset leaves of the tool results it drops from the turn in progress.

A long request resets many times and each reset drops the oldest results, so what they said and
which parts were read used to be gone. The last dropped call stays in place and its result becomes
a record: every dropped call with the ranges it read, then exact quotes that match the request.

Rebuilt from the original results at every reset, never from the last record: a summary of a
summary loses a little more each time.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from collections.abc import Callable, Sequence
from itertools import zip_longest
from typing import NamedTuple, Optional

from core.inference.context_window import _reply_shows_execution, compact_completed_tool_arguments

MAX_TOKENS = int(os.environ.get("UNSLOTH_TURN_RECORD_MAX_TOKENS", "8192"))
# Share of the prompt budget each reset keeps free for the record; 0 turns it off.
MAX_FRACTION = float(os.environ.get("UNSLOTH_TURN_RECORD_MAX_FRACTION", "0.125"))
_MIN_TOKENS = 48
# A small window may spend room the reset left free beyond its share, up to this many tokens.
_FREE_TOKENS = 1024
# Shares of the record for the newest calls with what came of them, and for older ones by name only.
_CALLS_SHARE = 0.3
_NAMES_SHARE = 0.1
# Those shares again, smaller, where the list would take the room of a quote the request needs.
_LIST_PARTS = (1, 0.5, 0.25)
# Shares of the text room: quotes that match the request, and the newest removed results.
_QUOTES_SHARE = 0.4
_RECENT_SHARE = float(os.environ.get("UNSLOTH_TURN_RECORD_RECENT_SHARE", "0.4"))
_RECENT_MIN_CHARS = 240
_UNIT_CHARS = 320
_SCAN_CHARS = 2_000_000
_CHARS_PER_TOKEN = 3.2
_SUBJECT_KEYS = ("url", "query", "command", "path", "file_path", "code")
_INJECTED = ("rag_auto_", "conv_recall_")

_HEADER = (
    "[Compacted to save room: {n} earlier tool result{s} of this request {were} removed and this "
    "list replaces {them}.]"
)
_QUOTES = "Exact quotes from the removed results that match the request:"
_UNUSUAL = "Exact quotes that stand out, since most of the removed results read alike:"
_RECENT = "The newest removed results{cut}:"
_SEARCHABLE = "search_conversation finds the rest of the removed text."

_URL = re.compile(r"https?://\S+")
_CJK = "\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af"
_TOKEN = re.compile(rf"[{_CJK}]+|[^\W_]+(?:['’][^\W_]+)?")
_CJK_RUN = re.compile(rf"[{_CJK}]+")
_BLOCK = re.compile(r"(?:[^\n]*\S[^\n]*(?:\n|\Z))+")
_SENTENCE = re.compile(r".+?(?:[.!?。！？](?=\s|$)|$)", re.DOTALL)
_OWN = "You wrote:"
# What separates the things one request asks for.
_SENTENCES = re.compile(r"[;\n；]|[.?!。？！](?=\s|$)")
_ITEMS = re.compile(r"[,、，]|\b(?:and|or|then)\b", re.IGNORECASE)
_EXIT = re.compile(r"\AExit code (-?\d+):")
# How Studio ends an output it cut; the model's window is what it says, not what the command wrote.
_CUT_NOTICE = re.compile(
    r"\n\n\.\.\. \((?:truncated to \d|tool result truncated to |\d+ chars total\. )"
)
_CUT_LINES = re.compile(r"showing lines 1-(\d+) of (\d+)")
_CUT_FILE = re.compile(r"[Ff]ull output saved to (\S+?\.txt)")
_CUT_NOTICE_CHARS = 2000
_DIGITS = re.compile(r"\d+")
# This many lines in a row that differ only in their numbers are folded in a result that must be cut.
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


class _Unit(NamedTuple):
    source: int
    order: int
    where: Optional[int]
    text: str
    features: frozenset
    own: bool = False
    # From 1 down to near 0 the more passages are worded like this one: a log line, a progress line.
    rare: float = 1.0


class _Recent(NamedTuple):
    source: int
    text: str
    cut: bool


def token_budget(prompt_target: int) -> int:
    return min(MAX_TOKENS, max(0, int(prompt_target * MAX_FRACTION)))


def room_for(prompt_target: int, *, left: int, free: int) -> int:
    """Tokens the record may take: its share of the ``left`` tokens the prompt can still grow by, and
    more only from the ``free`` ones under the headroom line."""
    share = token_budget(prompt_target)
    return min(max(min(share, left), free), max(share, min(MAX_TOKENS, _FREE_TOKENS)))


def _text_of(message: dict) -> str:
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            part["text"]
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    return ""


def _arguments(call: dict) -> dict:
    raw = (call.get("function") or {}).get("arguments")
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _exchanges(turn: list[dict]) -> list[_Exchange]:
    """The turn's own calls with their results, oldest first. A rewritten copy of a message (fed-back
    note, compacted arguments) replaces the one it was made from."""
    calls: dict[str, tuple[dict, str]] = {}
    found: list[_Exchange] = []
    at: dict[tuple[str, str], int] = {}
    for message in turn:
        if message.get("role") == "assistant":
            note = _text_of(message).strip()
            for call in message.get("tool_calls") or ():
                if isinstance(call, dict) and isinstance(call.get("id"), str):
                    calls[call["id"]] = (call, note)
                    note = ""
            continue
        call_id = message.get("tool_call_id")
        if message.get("role") != "tool" or not isinstance(call_id, str) or call_id not in calls:
            continue
        if call_id.startswith(_INJECTED):
            continue
        call, note = calls[call_id]
        body = _text_of(message)
        key = (call_id, body[:200])
        exchange = _Exchange(
            call, str((call.get("function") or {}).get("name") or ""), _arguments(call), body, note
        )
        if key in at:
            first = found[at[key]]
            found[at[key]] = first._replace(body = max(first.body, body, key = len))
        else:
            at[key] = len(found)
            found.append(exchange)
    return found


def _injected(message: dict) -> bool:
    ids = [message.get("tool_call_id"), *(c.get("id") for c in message.get("tool_calls") or ())]
    return any(isinstance(value, str) and value.startswith(_INJECTED) for value in ids)


def _shown(messages: list[dict]) -> set[tuple[str, str]]:
    return {
        (message["tool_call_id"], _text_of(message)[:200])
        for message in messages
        if message.get("role") == "tool" and isinstance(message.get("tool_call_id"), str)
    }


def _page_read(exchange: _Exchange) -> Optional[tuple[int, Optional[int], Optional[int], str]]:
    """(start, end, page length, text) of a page read; end and length are None once it hit the end."""
    from core.inference.tool_loop_controller import is_tool_error
    from core.inference.tools import _STALE_READ_ON_RE

    if exchange.name != "web_search" or not exchange.arguments.get("url"):
        return None
    if is_tool_error(exchange.body) or not _reply_shows_execution(exchange.body):
        return None
    try:
        start = max(0, int(exchange.arguments.get("start") or 0))
    except (TypeError, ValueError):
        start = 0
    notice = None
    for notice in _STALE_READ_ON_RE.finditer(exchange.body):
        pass
    if notice is None:
        return start, None, None, exchange.body
    return start, int(notice.group(2)), int(notice.group(1)), exchange.body[: notice.start()]


def _uncut(body: str) -> tuple[str, str]:
    """The output without the notice Studio ends a cut one with, and what that notice says."""
    notice = None
    for notice in _CUT_NOTICE.finditer(body, max(0, len(body) - _CUT_NOTICE_CHARS)):
        pass
    if notice is None:
        return body, ""
    tail = body[notice.start() :]
    lines, file = _CUT_LINES.search(tail), _CUT_FILE.search(tail)
    said = f"lines 1-{lines[1]} of {lines[2]} were shown" if lines else "the first part was shown"
    return body[: notice.start()], said + (f", all of it is in {file[1]}" if file else "")


def _status(exchange: _Exchange) -> str:
    from core.inference.tool_loop_controller import is_tool_error

    body = exchange.body.strip()
    if not _reply_shows_execution(body):
        return "did not run"
    if "no context room left" in body[:400].lower():
        file = _CUT_FILE.search(body[:400])
        return "its result did not fit" + (f", all of it is in {file[1]}" if file else "")
    body, cut = _uncut(body)
    code = _EXIT.match(body)
    last = next((line.strip() for line in reversed(body.splitlines()) if line.strip()), "")
    if code or is_tool_error(body):
        state = f"failed, exit code {code.group(1)}" if code else "failed"
        return f"{state}: {last[:120]}" + (f" ({cut})" if cut else "")
    if cut:
        return f"finished, {cut}"
    if exchange.name in ("terminal", "python", "background_task"):
        return f"finished, last line: {last[:120]}" if last else "finished, no output"
    return f"finished, {len(body)} characters"


def _spans(ranges: list[tuple[int, Optional[int]]]) -> list[list]:
    merged: list[list] = []
    for start, end in sorted(ranges, key = lambda r: (r[0], math.inf if r[1] is None else r[1])):
        if merged and (merged[-1][1] is None or start <= merged[-1][1]):
            if merged[-1][1] is not None and (end is None or end > merged[-1][1]):
                merged[-1][1] = end
        else:
            merged.append([start, end])
    return merged


def _span_text(spans: list[list]) -> str:
    return ", ".join(f"{a}-{'end' if b is None else b}" for a, b in spans)


class _Line(NamedTuple):
    """What the record says of a call: in full, by name only, or with its output quoted below."""

    text: str
    brief: str
    above: str = ""
    # The address of a page that was read to its end in one go.
    page: str = ""


def _progress(dropped: list[_Exchange], live: list[_Exchange]) -> tuple[list[_Line], list[int]]:
    """One line per page or call, and the line each dropped exchange belongs to."""
    lines: list[_Line] = []
    source_of: list[int] = []
    pages: dict[str, int] = {}
    reads: dict[str, list] = {}
    still: dict[str, list] = {}
    for exchange in live:
        read = _page_read(exchange)
        if read is not None:
            still.setdefault(str(exchange.arguments["url"]), []).append(read)
    for exchange in dropped:
        read = _page_read(exchange)
        if read is None:
            subject = next(
                (str(exchange.arguments[k]) for k in _SUBJECT_KEYS if exchange.arguments.get(k)), ""
            )
            subject = " ".join(subject.split())
            status = _status(exchange)
            source_of.append(len(lines))
            brief = f"{exchange.name} {subject[:60]}".rstrip()
            if not status.startswith("finished"):
                brief += ": " + re.split("[:,]", status)[0]
            name = f"{exchange.name} {subject[:120]}".rstrip()
            above = "finished" if status.startswith("finished, last line: ") else status
            lines.append(_Line(f"{name}: {status}", brief, f"{name}: {above}"))
            continue
        url = str(exchange.arguments["url"])
        if url not in pages:
            pages[url] = len(lines)
            lines.append(_Line("", ""))
        source_of.append(pages[url])
        reads.setdefault(url, []).append(read)
    for url, index in pages.items():
        gone = _spans([(r[0], r[1]) for r in reads[url]])
        every = _spans([(r[0], r[1]) for r in reads[url] + still.get(url, [])])
        total = next((r[2] for r in reversed(reads[url] + still.get(url, [])) if r[2]), None)
        text = f"web_search {url}: already read characters {_span_text(gone)}"
        if total:
            text += f" of {total}"
        gaps = [[a[1], b[0]] for a, b in zip(every, every[1:])]
        if every[0][0] > 0:
            gaps.insert(0, [0, every[0][0]])
        if gaps:
            text += f"; not read: {_span_text(gaps)}"
        if url in still:
            text += "; the next read is below"
        elif every[-1][1] is not None:
            text += f'; to read on, use "start": {every[-1][1]}'
        whole = url[:120] if every == [[0, None]] and url not in still else ""
        lines[index] = _Line(text, f"web_search {url[:120]}: read {_span_text(gone)}", page = whole)
    return lines, source_of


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
    from core.inference.instruction_pin import _FUNCTION_WORDS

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
    """(offset, heading, text) of each passage: a short paragraph whole, a long one line by line."""
    heading = ""
    for match in _BLOCK.finditer(body):
        block = match.group().rstrip("\n")
        lines = block.split("\n")
        if len(block) <= _UNIT_CHARS:
            own = lines[0].lstrip().startswith("#")
            yield match.start(), "" if own else heading, block
            if own:
                heading = lines[0].strip()
            continue
        table = lines[0].lstrip().startswith("|")
        offset = match.start()
        for index, line in enumerate(lines):
            if line.lstrip().startswith("#"):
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
        read = _page_read(exchange)
        body = read[3] if read else _uncut(exchange.body)[0]
        scanned += len(body)
        if scanned > _SCAN_CHARS:
            break
        placed = read and (read[0] or read[1] is not None or len(body) > _SHORT_PAGE_CHARS)
        found = [
            (source, read[0] + offset if placed else None, lead, text)
            for offset, lead, text in _blocks(body)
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
        if not text or text in seen:
            continue
        seen.add(text)
        units.append(_Unit(source, len(units), where, text, _features(text, wanted), lead == _OWN))
    alike = Counter(_DIGITS.sub("0", unit.text) for unit in units)
    most = math.log(1 + len(units))
    return [
        unit._replace(rare = math.log(1 + len(units) / alike[_DIGITS.sub("0", unit.text)]) / most)
        for unit in units
    ]


def _lines(texts) -> frozenset:
    """The lines of ``texts`` long enough to tell where they came from."""
    return frozenset(
        line.strip() for text in texts for line in text.split("\n") if len(line.strip()) >= 12
    )


def _recent(
    dropped: list[_Exchange], source_of: list[int], chars: float, focus: frozenset, seen: frozenset
) -> list[_Recent]:
    """The newest dropped results as they were, newest first, until ``chars`` are used. The next step
    of a run mostly needs what the last few showed. A result that is mostly ``seen`` is passed over."""
    found: list[_Recent] = []
    for exchange, source in reversed(list(zip(dropped, source_of))):
        chars -= 24
        if chars < _RECENT_MIN_CHARS:
            break
        body = _uncut(exchange.body)[0].strip("\n")
        # A page is quoted instead: what was read last is no more useful than the rest of it.
        if not body.strip() or _page_read(exchange) or not _reply_shows_execution(body):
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
    """``body`` with each long run of lines that differ only in their numbers cut to its ends and to
    the lines that alone say something about ``focus``."""
    lines = body.split("\n")
    # A bare number of the request ("logs 0 to 19") is somewhere in every log.
    telling = frozenset(f for f in focus if type(f) is tuple or not f.isdecimal())
    matched = [_features(line, telling) for line in lines]
    counts = Counter(feature for features in matched for feature in features)
    out: list[str] = []
    start = 0
    while start < len(lines):
        shape = _DIGITS.sub("0", lines[start])
        end = start + 1
        while end < len(lines) and _DIGITS.sub("0", lines[end]) == shape:
            end += 1
        run = lines[start:end]
        if len(run) < _ALIKE_RUN or not shape.strip():
            out += run
        else:
            skipped = 0
            for index in range(start, end):
                if index in (start, end - 1) or any(counts[f] == 1 for f in matched[index]):
                    out += [f"[{skipped} similar lines]"] if skipped else []
                    out.append(lines[index])
                    skipped = 0
                else:
                    skipped += 1
        start = end
    return "\n".join(out)


def _window(body: str, size: int, focus: frozenset, *, last: bool) -> str:
    """The run of whole lines, at most ``size`` characters, that says most about ``focus``."""
    if len(body) <= size:
        return body
    lines = body.splitlines(keepends = True)
    if max(map(len, lines)) > size:
        return body[-size:] if last else body[:size]
    offsets, values = [0], []
    counts: Counter = Counter()
    matched = [_features(line, focus) for line in lines]
    for features in matched:
        counts.update(features)
    for line, features in zip(lines, matched):
        offsets.append(offsets[-1] + len(line))
        values.append(sum(1 / counts[feature] for feature in features))
    best = (-1.0, 0, 0)
    end, total = 0, 0.0
    for start in range(len(lines)):
        while end < len(lines) and offsets[end + 1] - offsets[start] <= size:
            total += values[end]
            end += 1
        # The first of equal windows, or for a failed command the last.
        if total > best[0] + 1e-9 or (last and total >= best[0] - 1e-9):
            best = (total, start, end)
        if end == len(lines):
            break
        total -= values[start]
    _, start, end = best
    return body[offsets[start] : offsets[end]].rstrip("\n")


def _items(request: str) -> list[frozenset]:
    """The content words of each thing a request lists."""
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
    from core.inference.instruction_pin import _FUNCTION_WORDS

    def _starts(text):
        return [start for word, start, _ in _words(text) if word not in _FUNCTION_WORDS]

    starts = _starts(first)
    size = sorted(len(_starts(other)) for other in others)[len(others) // 2]
    if not 0 < size < len(starts):
        return [first]
    return [first[starts[-size] :], first[: starts[-size]]]


def _telling(units: list[_Unit]) -> frozenset:
    """The features that tell some of the passages from the rest."""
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
            shared = item & unit.features
            value = sum(weight[feature] for feature in shared)
            if value and value >= whole * 0.5 and unit.rare >= _RARE_ENOUGH:
                # Of two passages naming the item, the one that adds fewer words of its own.
                extra = _extra_words(unit.text, item)
                scored.append((unit.own, -value, extra, unit.order, unit))
        best = [row[4] for row in sorted(scored, key = lambda row: row[:4])[:8]]
        told = [weight[f] for unit in best[:1] for f in item & unit.features & telling]
        # "Open each page" matches every page: it must not take the room of a name that is on one.
        if told:
            shared = sum(weight[feature] for feature in item & best[0].features)
            columns.append((max(told) * shared / whole, best))
    columns = [best for _, best in sorted(columns, key = lambda column: -column[0])]
    turns = (unit for row in zip_longest(*columns) for unit in row if unit is not None)
    return list({id(unit): unit for unit in (*turns, *covering)}.values())[:64], len(columns)


def _extra_words(text: str, item: frozenset) -> int:
    """Content words around the item on the line that names most of it."""
    best = max(text.split("\n"), key = lambda line: len(_features(line, item)))
    return sum(type(feature) is str for feature in _features(best) - item)


def _standing_out(units: list[_Unit]) -> list[_Unit]:
    """The passages in words that few other results use, most unusual first, where the results mostly
    read alike: what a walk through many pages found, though the request did not name it."""
    from core.inference.instruction_pin import _FUNCTION_WORDS

    results = len({unit.source for unit in units})
    if results < _ALIKE_RESULTS:
        return []
    words = {
        id(unit): {
            word
            for word, *_ in _words(_URL.sub(" ", unit.text))
            if word not in _FUNCTION_WORDS and word.isalpha()
        }
        for unit in units
    }
    used_in: dict[str, set] = {}
    for unit in units:
        for word in words[id(unit)]:
            used_in.setdefault(word, set()).add(unit.source)
    unusual = {
        id(unit): sum(math.log(results / len(used_in[word])) for word in words[id(unit)])
        / (math.log(results) * len(words[id(unit)]))
        for unit in units
        if words[id(unit)] and not unit.own
    }
    if not unusual or sorted(unusual.values())[len(unusual) // 2] > _ALIKE_MOST:
        return []
    found = [unit for unit in units if unusual.get(id(unit), 0) >= _STANDS_OUT]
    found.sort(key = lambda unit: (-unusual[id(unit)], unit.order))
    # One from each result first: all of a result of another kind, a search before a walk, stands out.
    nth: Counter = Counter()
    turns = {}
    for unit in found:
        turns[id(unit)] = nth[unit.source]
        nth[unit.source] += 1
    return sorted(found, key = lambda unit: turns[id(unit)])[:64]


def _covering(units: list[_Unit], weight: dict) -> list[_Unit]:
    """Each pick counts mostly for what no earlier pick covered, so a question about several things
    gets several passages rather than several versions of the best match."""
    covered: set = set()
    by_source: set = set()
    left = [unit for unit in units if unit.features]
    ranked: list[_Unit] = []
    floor = 0.0

    def gain(unit: _Unit) -> float:
        # What a result says counts for more than what the model said about it.
        return (
            (0.5 if unit.own else 1.0)
            * unit.rare
            * sum(
                weight[feature]
                * (
                    1.0
                    if feature not in covered
                    else 0.6
                    if (unit.source, feature) not in by_source
                    else 0.1
                )
                for feature in unit.features
            )
        )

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
    """Which call a quote is from: its number, with its name when it is not listed or named yet."""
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
    """The best passages that fit in ``chars``, and what they cost. The best one for each thing asked
    (the first ``leads``) and the first from each result may take up to ``more``: another near miss
    from the same page is worth less than the room it takes from the next result."""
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
    """The listed calls. Pages read one after the other, each to its end, share a line."""
    out: list[str] = []
    pages: list[int] = []
    for index in [*sorted(listed), None]:
        joins = index is not None and lines[index].page and listed[index] != lines[index].above
        if pages and not (joins and index == pages[-1] + 1):
            if len(pages) > 1:
                urls = ", ".join(lines[page].page for page in pages)
                out.append(
                    f"{pages[0] + 1}-{pages[-1] + 1}. web_search, all read to the end: {urls}"
                )
            else:
                out.append(f"{pages[0] + 1}. {listed[pages[0]]}")
            pages = []
        if joins:
            pages.append(index)
        elif index is not None:
            out.append(f"{index + 1}. {listed[index]}")
    return out


def _render(
    count: int,
    lines: list[_Line],
    listed: dict[int, str],
    units: Sequence[_Unit] = (),
    recent: Sequence[_Recent] = (),
    searchable: bool = False,
    unusual: Sequence[_Unit] = (),
) -> str:
    many = count != 1
    out = [
        _HEADER.format(
            n = count,
            s = "s" if many else "",
            were = "were" if many else "was",
            them = "them" if many else "it",
        )
    ]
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
    if recent:
        out.append(_RECENT.format(cut = ", cut where marked" if any(r.cut for r in recent) else ""))
        for part in reversed(recent):
            out.append(f"[{part.source + 1}{', cut' if part.cut else ''}]\n{part.text}")
    if searchable:
        out.append(_SEARCHABLE)
    return "\n".join(out)


class TurnRecord:
    """The record of one request. ``branch`` returns the request's whole branch, originals only."""

    def __init__(self, branch: Callable[[], list[dict]]):
        self._branch = branch
        self._made: dict[int, dict] = {}
        self._current: tuple = ()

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
        """Whether the newest record is in ``messages``."""
        return bool(self._current) and any(message is self._current[1] for message in messages)

    def open(self, messages: list[dict], source: Optional[list[dict]]) -> Optional["_Draft"]:
        from core.inference.checkpoint import _followup_index

        if MAX_FRACTION <= 0:
            return None
        branch = self._branch()
        question = _followup_index(branch, source)
        if question is None:
            return None
        exchanges = _exchanges(self.originals(branch[question + 1 :]))
        if not exchanges:
            return None
        request = _request_text(source or branch, branch[question])
        return _Draft(self, messages, source, exchanges, request)

    def _keep(self, pair: tuple) -> None:
        self._current = pair
        self._made.update((id(message), message) for message in pair)


def _request_text(source: list[dict], question: dict) -> str:
    from core.inference import instruction_pin

    text = instruction_pin._text_of(question)
    if instruction_pin.is_thin_query(text):
        return instruction_pin.last_substantive_instruction(source) or text
    return text


class _Draft:
    def __init__(
        self,
        record: TurnRecord,
        messages: list[dict],
        source: Optional[list[dict]],
        exchanges: list[_Exchange],
        request: str,
    ):
        self._record = record
        self._messages = messages
        self._source = source
        self._exchanges = exchanges
        self._items = _items(_URL.sub(" ", request)[:8000])
        self._wanted = frozenset().union(*self._items)
        self._most: Optional[int] = None

    def _split(self, kept: list[dict]) -> tuple[list[_Exchange], list[_Exchange]]:
        shown = _shown(self._record.originals(kept))
        dropped, live = [], []
        for exchange in self._exchanges:
            (live if (exchange.call["id"], exchange.body[:200]) in shown else dropped).append(
                exchange
            )
        return dropped, live

    def reserve(self, kept: list[dict], prompt_target: int) -> int:
        """Tokens to keep free: a large window gives up history only for what a record would hold."""
        if not self._split(kept)[0]:
            return 0
        share = token_budget(prompt_target)
        if share <= _FREE_TOKENS:
            return share
        if self._most is None:
            lines, source_of = _progress(self._exchanges, [])
            ranked, _ = _ranked(_units(self._exchanges, source_of, self._wanted), self._items)
            listed = _listed(lines, share * _CHARS_PER_TOKEN)
            text = _render(len(self._exchanges), lines, listed, ranked, searchable = True)
            self._most = _FREE_TOKENS // 4 + int(len(text) / _CHARS_PER_TOKEN)
        return min(share, self._most)

    def _position(self, kept: list[dict], projected: list[dict]) -> Optional[int]:
        """Right after the last of the turn's own messages dropped, where the stand-in's call was.
        Recalled passages do not count: they were added after results that are still shown."""
        from core.inference.checkpoint import _followup_index

        question = _followup_index(self._messages, self._source)
        if question is None:
            return None
        alive = {id(message) for message in kept}
        order = {id(message): index for index, message in enumerate(self._messages)}
        gone = (m for m in self._messages if id(m) not in alive and not _injected(m))
        last = max([question, *(order[id(m)] for m in gone)])
        return next(
            (i for i, message in enumerate(projected) if order.get(id(message), -1) > last), None
        )

    def _host(self, dropped: list[_Exchange]) -> dict:
        call = dropped[-1].call
        host = {"role": "assistant", "content": "", "tool_calls": [call]}
        reply = {"role": "tool", "tool_call_id": call["id"], "content": dropped[-1].body}
        return dict(compact_completed_tool_arguments([host, reply])[0][0])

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
        units = _units(dropped, source_of, self._wanted, visible)
        ranked, leads = _ranked(units, self._items)
        unusual = _standing_out(units)
        if unusual:
            telling = _telling(units)
            ranked = [unit for unit in ranked if unit.features & telling]
        host = self._host(dropped)
        name = dropped[-1].name
        doing = " ".join(
            [live[-1].note, *(str(value)[:2000] for value in live[-1].arguments.values())]
            if live
            else []
        )
        focus = self._wanted | _features(doing[:8000])

        def compose(chars: float) -> str:
            for part in _LIST_PARTS:
                text, missing = compose_with(chars, _listed(lines, chars * part))
                if not missing:
                    break
            return text

        def compose_with(chars: float, listed: dict[int, str]) -> tuple[str, bool]:
            spare = chars - len(_render(len(dropped), lines, listed, searchable = searchable))
            spare -= len(_QUOTES) + 1
            # Quotes take their share first; what they leave unused goes to the newest results.
            share = spare * _QUOTES_SHARE
            most = spare * (1 - _RECENT_SHARE)
            picked, used = _fill(ranked, share, most, leads, lines, listed)
            shown = visible | _lines(unit.text for unit in picked)
            recent = _recent(dropped, source_of, spare - used - 40, focus, shown)
            if recent:
                # What those leave goes back to quotes they do not hold already.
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
            others = _fill(rest, left, left, 0, lines, listed)[0]
            missing = len(others) < len(rest) or any(unit not in picked for unit in ranked[:leads])
            text = _render(len(dropped), lines, listed, picked, recent, searchable, others)
            return text, missing

        best = None
        grown = False
        chars = room * _CHARS_PER_TOKEN
        for _ in range(6):
            content = compose(chars)
            reply = {"role": "tool", "tool_call_id": host["tool_calls"][0]["id"]}
            pair = (host, {**reply, **({"name": name} if name else {}), "content": content})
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
                # These tokens are longer than guessed, so more fits.
                grown = True
                chars *= 0.95 * room / used
                continue
            if best is not None or chars < _RECENT_MIN_CHARS:
                break
            # What this one measured, not a guess, says how much shorter the next must be.
            chars = min(chars, len(content)) * min(0.9, 0.95 * room / max(1, cost - tokens))
        if best is None:
            return projected, tokens
        candidate, pair, cost = best
        self._record._keep(pair)
        return candidate, cost


def stand_in_ids(record: Optional[TurnRecord], messages: list[dict]) -> set[int]:
    return {id(m) for m in messages if record.owns(m)} if record is not None else set()


__all__ = ["TurnRecord", "room_for", "stand_in_ids", "token_budget"]
