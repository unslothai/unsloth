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
_MIN_CALLS = 10
_CALLS_SHARE = 0.4
# Share of the text room for the newest removed results; quotes that match the request get the rest.
_RECENT_SHARE = float(os.environ.get("UNSLOTH_TURN_RECORD_RECENT_SHARE", "0.6"))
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
_ITEMS = re.compile(r"[,;\n、，；]|[.?!。？！](?=\s|$)|\b(?:and|or|then)\b", re.IGNORECASE)
_EXIT = re.compile(r"\AExit code (-?\d+):")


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


class _Recent(NamedTuple):
    source: int
    where: Optional[int]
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


def _status(exchange: _Exchange) -> str:
    from core.inference.tool_loop_controller import is_tool_error

    body = exchange.body.strip()
    if not _reply_shows_execution(body):
        return "did not run"
    if "no context room left" in body[:400].lower():
        return "its result did not fit"
    code = _EXIT.match(body)
    last = next((line.strip() for line in reversed(body.splitlines()) if line.strip()), "")
    if code or is_tool_error(body):
        state = f"failed, exit code {code.group(1)}" if code else "failed"
        return f"{state}: {last[:120]}"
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


def _progress(dropped: list[_Exchange], live: list[_Exchange]) -> tuple[list[str], list[int]]:
    """One line per page or call, and the line each dropped exchange belongs to."""
    lines: list[str] = []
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
            subject = " ".join(subject.split())[:120]
            source_of.append(len(lines))
            lines.append(f"{exchange.name} {subject}".rstrip() + f": {_status(exchange)}")
            continue
        url = str(exchange.arguments["url"])
        if url not in pages:
            pages[url] = len(lines)
            lines.append("")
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
        lines[index] = text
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
        body = read[3] if read else exchange.body
        scanned += len(body)
        if scanned > _SCAN_CHARS:
            break
        found = [
            (source, read[0] + offset if read else None, lead, text)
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
    return units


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
        read = _page_read(exchange)
        body = (read[3] if read else exchange.body).strip("\n")
        if not body.strip() or not _reply_shows_execution(exchange.body):
            continue
        own = _lines([body])
        if own and len(own & seen) > 0.6 * len(own):
            continue
        start, text = _window(body, int(chars), focus, last = _status(exchange).startswith("failed"))
        found.append(
            _Recent(source, read[0] + start if read else None, text, len(text) < len(body))
        )
        seen = seen | own
        chars -= len(text)
    return found


def _window(body: str, size: int, focus: frozenset, *, last: bool) -> tuple[int, str]:
    """The run of whole lines, at most ``size`` characters, that says most about ``focus``."""
    if len(body) <= size:
        return 0, body
    lines = body.splitlines(keepends = True)
    if max(map(len, lines)) > size:
        return (len(body) - size, body[-size:]) if last else (0, body[:size])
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
    return offsets[start], body[offsets[start] : offsets[end]].rstrip("\n")


def _items(request: str) -> list[frozenset]:
    """The content words of each thing a request lists."""
    found = [_features(part) for part in _ITEMS.split(request)]
    return list(dict.fromkeys(item for item in found if item))


def _ranked(units: list[_Unit], items: list[frozenset]) -> list[_Unit]:
    """Most useful first. A request that lists things gets the best passage for each in turn, then
    the next best for each: "Best Latin Album" must not lose its place to "Southern Best Latin Album"."""
    wanted = frozenset().union(*items)
    counts = Counter(feature for unit in units for feature in unit.features)
    weight = {
        feature: math.log(1 + len(units) / counts[feature]) * (2 if type(feature) is tuple else 1)
        for feature in wanted
        if counts[feature]
    }
    covering = _covering(units, weight)
    if len(items) < 2:
        return covering
    columns = []
    for item in items:
        whole = sum(weight.get(feature, 0) for feature in item)
        scored = []
        for unit in units:
            shared = item & unit.features
            value = sum(weight[feature] for feature in shared)
            if value and value >= whole * 0.5:
                # Of two passages naming the item, the one that adds fewer words of its own.
                extra = _extra_words(unit.text, item)
                scored.append((unit.own, -value, extra, unit.order, unit))
        columns.append([row[4] for row in sorted(scored, key = lambda row: row[:4])[:8]])
    turns = (unit for row in zip_longest(*columns) for unit in row if unit is not None)
    return list({id(unit): unit for unit in (*turns, *covering)}.values())[:64]


def _extra_words(text: str, item: frozenset) -> int:
    """Content words around the item on the line that names most of it."""
    best = max(text.split("\n"), key = lambda line: len(_features(line, item)))
    return sum(type(feature) is str for feature in _features(best) - item)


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
        return (0.5 if unit.own else 1.0) * sum(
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


def _listed(lines: list[str], room: float) -> int:
    """How many of the newest calls to list in ``room`` tokens; every one a quote cites is listed too."""
    left = room * _CHARS_PER_TOKEN * _CALLS_SHARE
    listed = 0
    for line in reversed(lines):
        left -= len(line) + 5
        if left < 0 and listed >= _MIN_CALLS:
            break
        listed += 1
    return listed


def _render(
    count: int,
    lines: list[str],
    units: list[_Unit],
    searchable: bool,
    listed: int,
    recent: Sequence[_Recent] = (),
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
    first = max(0, len(lines) - listed)
    cited = {unit.source for unit in (*units, *recent)}
    hidden = [index for index in range(first) if index not in cited]
    if hidden:
        out.append(f"({len(hidden)} older calls are not listed.)")
    hidden_set = set(hidden)
    out += [f"{index + 1}. {line}" for index, line in enumerate(lines) if index not in hidden_set]
    if units:
        out.append(_QUOTES)
        for unit in sorted(units, key = lambda unit: unit.order):
            where = f", character {unit.where}" if unit.where is not None else ""
            out.append(f"[{unit.source + 1}{where}] {unit.text}")
    if recent:
        out.append(_RECENT.format(cut = ", cut where marked" if any(r.cut for r in recent) else ""))
        for part in reversed(recent):
            where = f", character {part.where}" if part.where is not None else ""
            cut = ", cut" if part.cut else ""
            out.append(f"[{part.source + 1}{where}{cut}]\n{part.text}")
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
            ranked = _ranked(_units(self._exchanges, source_of, self._wanted), self._items)
            text = _render(len(self._exchanges), lines, ranked, True, _listed(lines, share))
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
        listed = _listed(lines, room)
        visible = _lines([m.body for m in live] + [m.note for m in live])
        ranked = _ranked(_units(dropped, source_of, self._wanted, visible), self._items)
        host = self._host(dropped)
        name = dropped[-1].name
        doing = " ".join(
            [live[-1].note, *(str(value)[:2000] for value in live[-1].arguments.values())]
            if live
            else []
        )
        focus = self._wanted | _features(doing[:8000])

        def trial(picked: list[_Unit], recent: list[_Recent]) -> tuple[list[dict], tuple]:
            pair = (
                host,
                {
                    "role": "tool",
                    "tool_call_id": host["tool_calls"][0]["id"],
                    **({"name": name} if name else {}),
                    "content": _render(len(dropped), lines, picked, searchable, listed, recent),
                },
            )
            return [*projected[:at], *pair, *projected[at:]], pair

        spare = room * _CHARS_PER_TOKEN - len(_render(len(dropped), lines, [], searchable, listed))
        best = None
        for _ in range(5):
            # Quotes take their share first; what they leave unused goes to the newest results.
            picked, left = [], spare * (1 - _RECENT_SHARE)
            for unit in ranked:
                left -= len(unit.text) + 24
                if left < 0:
                    break
                picked.append(unit)
            used = sum(len(unit.text) + 24 for unit in picked)
            shown = visible | _lines(unit.text for unit in picked)
            recent = _recent(dropped, source_of, spare - used - 40, focus, shown)
            candidate, pair = trial(picked, recent)
            try:
                cost = count_tokens(candidate)
            except (RuntimeError, ValueError):
                break
            if 0 < cost <= tokens + room:
                best = candidate, pair, cost
                break
            if not picked and not recent:
                break
            spare = spare * min(0.9, room / max(1, cost - tokens)) - 40
        if best is None:
            return projected, tokens
        candidate, pair, cost = best
        self._record._keep(pair)
        return candidate, cost


def stand_in_ids(record: Optional[TurnRecord], messages: list[dict]) -> set[int]:
    return {id(m) for m in messages if record.owns(m)} if record is not None else set()


__all__ = ["TurnRecord", "room_for", "stand_in_ids", "token_budget"]
