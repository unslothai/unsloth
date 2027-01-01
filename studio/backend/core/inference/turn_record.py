# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""What a reset leaves of the dropped tool results, rebuilt from the originals, never a summary."""

from __future__ import annotations

import json
import math
import os
import re
import threading
from bisect import bisect_right
from collections import Counter, OrderedDict, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache, partial
from heapq import heapify, heappop, heappush, heapreplace
from itertools import accumulate, chain, groupby, islice, takewhile, zip_longest
from typing import NamedTuple, Optional

from core.inference import instruction_pin, task_list
from core.inference._html_to_md import METADATA_RECORD
from core.inference.checkpoint import _followup_index, _text_of
from core.inference.context_window import (
    _ARG_COMPACTION_TOTAL_FLOOR_CHARS,
    _FILE_WRITING_TOOLS,
    AskedAgain,
    SentAgain,
    WithoutThought,
    _counted_overflow,
    _reply_floor,
    _reply_shows_execution,
    compact_completed_tool_arguments,
    compact_refused_tool_arguments,
    estimate_message_tokens,
    is_loop_notice,
    prompt_budget,
    prompt_ceiling,
    source_of,
)
from core.inference.cut_thought import notes_alone
from core.inference.instruction_pin import _FUNCTION_WORDS, LATIN, UNSPACED
from core.inference.message_content import is_injected
from core.inference.tool_loop_controller import is_tool_error, own_output

MAX_TOKENS = int(os.environ.get("UNSLOTH_TURN_RECORD_MAX_TOKENS", "8192"))
MAX_FRACTION = float(os.environ.get("UNSLOTH_TURN_RECORD_MAX_FRACTION", "0.125"))
_MIN_TOKENS = 48
_FREE_TOKENS = 1024
_CALLS_SHARE = 0.3
_NAMES_SHARE = 0.1
# Smaller list shares, tried when a needed quote would not fit.
_LIST_PARTS = (1, 0.5, 0.25)
_QUOTES_SHARE = 0.4
_CHANGES_SHARE = 0.15
_CHANGE_NOTE_CHARS = 160
_RUN_TOKENS = 8 * 1024
_RECENT_SHARE = float(os.environ.get("UNSLOTH_TURN_RECORD_RECENT_SHARE", "0.4"))
_RECENT_MIN_CHARS = 240
_OPENING_SHARE = 0.25
_OPENING_CHARS = 40
_UNIT_CHARS = 320
_SCAN_CHARS = 2_000_000
# Passages a request remembers: with less room than _SCAN_CHARS of short ones, none is found again.
_PASSAGES = 131072
_LEAD_CHARS = 4000
_CHARS_PER_TOKEN = 3.2
_BRIEF_LINE_CHARS = 40
_SHELLS = ("terminal", "python", "background_task")
_SUBJECT_KEYS = ("url", "query", "command", "path", "file_path", "code")

_HEADER = (
    "[Compacted to save room: {} earlier tool result{} of this request {} removed and this "
    "list replaces {}.]"
)
_REMOVED = "[Removed to save room] "
_CUT = "[Cut to save room] "
_QUOTES = "Exact quotes from the removed results that match the request:"
_UNUSUAL = "Exact quotes that stand out, since most of the removed results read alike:"
_OVERVIEW = "Other exact passages from the removed results:"
_OWN_QUOTES = "Exact quotes from it that match the request:"
_OWN_UNUSUAL = "Exact quotes from it that stand out:"
_OWN_OVERVIEW = "Other exact passages from it:"
_OWN_REST = "The part of it that is kept:"
_CHANGED = "Every file that this request changed{until}:"
_RECENT = "The newest removed results{cut}:"
_SEARCHABLE = "search_conversation finds the rest of the removed text."

_URL = re.compile(r"https?://\S+")
# 1.16 is one word; so is a Latin-letter name, even inside unspaced text.
_NAME = rf"[{LATIN}][{LATIN}\d]*(?:['’][{LATIN}\d]+)?"
_TOKEN = re.compile(
    rf"{_NAME}|[{UNSPACED}]+|\d+(?:[.,:]\d+)+|\d+{_NAME}"
    rf"|[^\W_{LATIN}{UNSPACED}]+(?:['’][^\W_]+)?"
)
_UNSPACED_RUN = re.compile(rf"[{UNSPACED}]+")
_WORD_CHAR = rf"[^\W{UNSPACED}]"
_HEADING = re.compile(r"\s*#{1,6}\s")
# From a line's start only: a long run of spaces would take quadratic time.
_BLOCK = re.compile(r"^(?:[^\n]*\S[^\n]*(?:\n|\Z))+", re.MULTILINE)
_SENTENCE = re.compile(r".+?(?:[.!?؟।](?=\s|$)|[。！？]|$)", re.DOTALL)
_OWN = "You wrote:"
_SENTENCES = re.compile(r"[;\n؛；。？！]|[.?!؟।](?=\s|$)")
_ITEMS = re.compile(r"[,،、，]|\b(?:and|or|then)\b", re.IGNORECASE)
_LABELLED = re.compile(
    r"^[ \t]*\|?([^:：=|\n]{1,60})[:：=|][ \t]*\S|^([^#\d\n][^\d\n]{0,80})\d", re.MULTILINE
)
_SHORT_NUMBER = re.compile(r"\d{1,2}")
_EXIT = re.compile(r"\AExit code (-?\d+):")
_CUT_NOTICE = re.compile(
    r"\n\n\.\.\. \((?:truncated to \d|tool result truncated to |\d+ chars total\. )"
)
_CUT_LINES = re.compile(r"showing lines 1-(\d+) of (\d+)")
_CUT_FILE = re.compile(r"(?:[Ff]ull output|\) is) saved to (\S+?\.txt)")
_CUT_NOTICE_CHARS = 2000
_HIT = re.compile(r"^Title: [^\n]*\nURL: \S", re.MULTILINE)
_IMAGE = re.compile(r"^(?:[^\n]+:\n)?- \[\[img:[^\n]+", re.MULTILINE)
# Lines of a quote that would read as lines of the list around it.
_LIST_LIKE = re.compile(
    r"\n(?=\d+(?:-\d+)?\. |Quote(?: at character \d+)?: |\[(?:\d|Compacted )|\(\d+ older "
    r"|Exact quotes |Other exact passages |The newest removed )"
)
_DIGITS = re.compile(r"\d+")
_FURTHER = re.compile(r"^\[character (\d{1,12})\] ", re.MULTILINE)
_MORE = 'Also on the page, not shown here. Read each with its "start": '
_LETTER = re.compile(r"[^\W\d_]")
_ALIKE_RUN = 5
_FOLDED, _FOLDED_LINES = 256, 8192
_RARE_ENOUGH = 0.25
# A word in this many passages, or this share of them, does not tell them apart.
_COMMON = 3
_TITLE_PASSAGES = 8
_COMMON_SHARE = 0.25
# Passages stand out from at least this many results that mostly read alike.
_ALIKE_RESULTS = 6
_ALIKE_MOST = 0.35
_STANDS_OUT = 0.4
# A short page is read again whole, so the place of a quote says nothing.
_SHORT_PAGE_CHARS = 4000


class _Exchange(NamedTuple):
    call: dict
    name: str
    arguments: dict
    body: str
    note: str
    # The body without the notice of where it was cut.
    text: str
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
    # All that the call printed, not only all that the model saw.
    whole: bool = False


class _Parts(NamedTuple):
    quotes: Sequence[_Unit] = ()
    recent: Sequence[_Recent] = ()
    overview: Sequence[_Unit] = ()
    unusual: Sequence[_Unit] = ()


class _Line(NamedTuple):
    name: str
    state: str
    brief: str
    # One line of what the call printed, and what a short mention of the call adds of it.
    printed: str = ""
    said: str = ""
    # page: address of a page read to its end at once; shared: its form on a line with the previous page.
    page: str = ""
    shared: str = ""

    @property
    def above(self) -> str:
        return f"{self.name}: {self.state}"

    @property
    def text(self) -> str:
        return self.above + self.printed

    @property
    def short(self) -> str:
        return self.brief + self.said

    @property
    def cost(self) -> int:
        return len(self.shared or self.page or self.text) + 6

    @property
    def short_cost(self) -> int:
        return len(self.shared or max(self.short, self.page, key = len)) + 6


class _Fitted(NamedTuple):
    made: list[dict]
    prompt: list[dict]
    cost: int
    # Whether it names every removed call, and how many quotes it has and lacks.
    every: bool
    quotes: int
    missing: bool


def token_budget(prompt_target: int) -> int:
    return min(MAX_TOKENS, max(0, int(prompt_target * MAX_FRACTION)))


def recall_budget(prompt_target: int) -> int:
    """Room for passages recalled later: the record's share, also with the record off."""
    return token_budget(prompt_target) or prompt_target // 8


def room_for(prompt_target: int, *, tokens: int, left: int, free: int) -> int:
    """The newest result can take all of ``left``, so a short record may use the prompt's unused room."""
    share = token_budget(prompt_target)
    room = max(min(share, left), free, min(share, prompt_target - tokens))
    return min(room, max(share, min(MAX_TOKENS, _FREE_TOKENS)))


def room_for_every_call(prompt_target: int, tokens: int) -> int:
    return min(2 * token_budget(prompt_target), _FREE_TOKENS, prompt_target - tokens)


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
    said = ""
    for message in turn:
        if message.get("role") == "assistant":
            note = _text_of(message).strip()
            if not message.get("tool_calls"):
                # The notes of a cut thought, when the model goes on from them to a call.
                said = notes_alone(note)
            elif said:
                note, said = f"{said}\n\n{note}".strip(), ""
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
        text, cut = _uncut(body)
        if name == "web_search" and not read:
            text = _hits(text)
        return _Exchange(call, name, arguments, body, note, text, cut)
    *_, notice = [None, *_STALE_READ_ON_RE.finditer(body)]
    end, total = (int(notice[2]), int(notice[1])) if notice else (math.inf, None)
    text = body[: notice.start()] if notice else body
    page = _web_search_start(arguments), end, total
    return _Exchange(call, name, arguments, body, note, text, url = str(read), page = page)


def _hits(text: str) -> str:
    """What a search found, without what Studio says around it: how to open a page or a file."""
    found = []
    for part in text.split("\n\n---\n\n"):
        hit = _HIT.search(part)
        found.append(part[hit.start() :] if hit else "\n\n".join(_IMAGE.findall(part)))
    kept = "\n\n---\n\n".join(filter(None, found))
    return kept or ("" if text.startswith("No results found") else text)


def _key(message: dict) -> tuple[str, str]:
    return message.get("tool_call_id"), _text_of(message)[:200]


def _headed(quote: str) -> tuple[str, str]:
    """The heading or table header a quote opens with, and what stands under it."""
    lead, _, under = quote.partition("\n")
    if under.strip() and (_HEADING.match(lead) or lead.lstrip().startswith("|")):
        return lead, under
    return "", quote


def _further(body: str) -> list[tuple[int, str, str]]:
    from core.inference.tools import _PAGE_READ_ON_RE

    notice = _PAGE_READ_ON_RE.search(body)
    quotes = (notice.group("matches") or "").partition("\n" + _MORE)[0] if notice else ""
    parts = _FURTHER.split(quotes)[1:]
    found = []
    for at, text in zip(parts[::2], parts[1::2]):
        lead, under = _headed(text.strip())
        found += [(int(at) + offset, lead, passage) for offset, _, passage in _blocks(under)]
    return found


def _uncut(body: str) -> tuple[str, str]:
    *_, notice = [None, *_CUT_NOTICE.finditer(body, max(0, len(body) - _CUT_NOTICE_CHARS))]
    if notice is None:
        return body, ""
    lines = _CUT_LINES.search(body, notice.start())
    said = f"lines 1-{lines[1]} of {lines[2]} were shown" if lines else "the first part was shown"
    return body[: notice.start()], said + _saved_in(body[notice.start() :])


def _saved_in(notice: str, what: str = "all of it") -> str:
    file = _CUT_FILE.search(notice)
    return f", {what} is in {file[1]}" if file else ""


def _status(exchange: _Exchange) -> str:
    body, cut = exchange.text.strip(), exchange.cut
    if exchange.name == "web_search" and not body:
        return "found nothing"
    if not _reply_shows_execution(body):
        return "did not run" + _saved_in(body[:400], "its text so far")
    if "no context room left" in body[:400].lower():
        return "its result did not fit" + _saved_in(body[:400])
    code = _EXIT.match(body)
    lines = own_output(body).splitlines()
    last = next((line.strip() for line in reversed(lines) if line.strip()), "")
    if code or is_tool_error(body):
        state = f"failed, exit code {code[1]}" if code else "failed"
        # A command that failed without a word leaves only its exit code.
        said = f": {last[:120]}" if last and last != (code and code[0]) else ""
        return state + said + (f" ({cut})" if cut else "")
    if cut:
        return f"finished, {cut}"
    if exchange.name in _SHELLS:
        return "finished" if last else "finished, no output"
    return f"finished, {len(body)} characters"


def _shape(line: str) -> list[str]:
    return _DIGITS.sub("0", line).split()


def _same_kind(ours: list[str], theirs: list[str]) -> bool:
    """Whether two lines differ only in numbers or read like two rows of a table."""
    if ours == theirs or len(ours) != len(theirs):
        return ours == theirs
    pairs = list(zip(ours, theirs))
    return (
        any(a == b and _LETTER.search(a) for a, b in pairs)
        and all(bool(_LETTER.search(a)) == bool(_LETTER.search(b)) for a, b in pairs)
        and any("0" in a for a in ours)
    )


def _printed(text: str, cut: bool) -> tuple[str, str]:
    """The last line of the output, or the first if the end was cut off or is one of many alike."""
    lines = [line.strip() for line in own_output(text).splitlines() if line.strip()]
    if not lines:
        return "", ""
    # A line can be a whole result: read each once, if enough could be alike.
    shape = lru_cache(None)(_shape)
    like_last = (line for line in reversed(lines) if _same_kind(shape(line), shape(lines[-1])))
    alike = (
        len(lines) >= _ALIKE_RUN
        and len([*islice(like_last, _ALIKE_RUN)]) == _ALIKE_RUN
        and not any(_same_kind(shape(line), shape(lines[0])) for line in lines[1:])
    )
    return ("first line: ", lines[0]) if cut or alike else ("last line: ", lines[-1])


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


def _call_line(exchange: _Exchange, printed: Callable = _printed) -> _Line:
    subject = next(
        (str(exchange.arguments[k]) for k in _SUBJECT_KEYS if exchange.arguments.get(k)), ""
    )
    subject = " ".join(subject.split())
    status = _status(exchange)
    which, line = "", ""
    if exchange.name in _SHELLS and status.startswith("finished"):
        which, line = printed(exchange.text, bool(exchange.cut))
    name, brief = (f"{exchange.name} {subject[:size]}".rstrip() for size in (120, 60))
    if not status.startswith("finished"):
        brief += ": " + re.split("[:,]", status)[0]
    if not line:
        return _Line(name, status, brief)
    return _Line(name, status, brief, f", {which}{line[:120]}", f": {line[:_BRIEF_LINE_CHARS]}")


def _page_line(url: str, reads: list[_Exchange], live: list[_Exchange]) -> _Line:
    gone, every = _span_text(_spans(reads)), _spans(reads + live)
    text = f"already read characters {gone}"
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
    return _Line(f"web_search {url}", text, f"web_search {url[:120]}: read {gone}", page = whole)


def _progress(
    dropped: list[_Exchange],
    live: list[_Exchange],
    printed: Callable = _printed,
) -> tuple[list[_Line], list[int]]:
    """A line per dropped call, one for all reads of a page, and the index of each call's line."""
    groups: dict = {}
    for index, exchange in enumerate(dropped):
        key = exchange.url or index
        groups[key] = [*groups.pop(key, ()), exchange]
    lines = [
        _page_line(key, group, [read for read in live if read.url == key])
        if group[0].url
        else _call_line(group[0], printed)
        for key, group in groups.items()
    ]
    for index, (before, line) in enumerate(zip(lines, lines[1:]), 1):
        folder, _, name = line.page.rpartition("/")
        if name and "://" in folder and before.page.rpartition("/")[0] == folder:
            lines[index] = line._replace(shared = f"…/{name}")
    at = {key: line for line, key in enumerate(groups)}
    return lines, [at[exchange.url or index] for index, exchange in enumerate(dropped)]


def _words(text: str) -> list[tuple[str, int, int]]:
    words = []
    for match in _TOKEN.finditer(text):
        word = match.group().casefold()
        if not word.isascii() and _UNSPACED_RUN.fullmatch(word):
            pairs = [word[i : i + 2] for i in range(len(word) - 1)] or [word]
            words += [(pair, match.start(), match.start()) for pair in pairs]
            continue
        if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        words.append((word, match.start(), match.end()))
    return words


def _features(text: str, wanted: Optional[frozenset] = None) -> frozenset:
    """Content words, and neighbouring pairs of them as tuples."""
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
                if len(line) <= _UNIT_CHARS or METADATA_RECORD.match(line):
                    yield offset, lead, line
                else:
                    for part in _SENTENCE.finditer(line):
                        if part.group().strip():
                            yield offset + part.start(), lead, part.group().strip()[:_UNIT_CHARS]
            offset += len(line) + 1


def _numberless(text: str) -> str:
    return _DIGITS.sub("0", text)


def _read(text: str, body: str, start: int, note: str) -> tuple[list, list, bool, list]:
    """Of one result: its passages, the model's own, whether all differ, and each passage's lines."""
    read = [(start + offset, lead, passage) for offset, lead, passage in _blocks(text)]
    if body:
        read += _further(body)
    own = [passage for _, _, passage in _blocks(note)] if note else []
    lines = [line for *_, passage in read for line in set(passage.split("\n"))]
    lines += [line for passage in own for line in set(passage.split("\n"))]
    return read, own, len(set(read)) == len(read), lines


def _plain(
    lead: str,
    text: str,
    wanted: frozenset,
    same: Callable = lambda found, _order: found,
) -> tuple[str, frozenset, str]:
    """Of a passage that is kept whole: how it is quoted, its features and its shape."""
    kept = text.split("\n")
    leads = 0 < len(lead) <= _LEAD_CHARS and lead not in kept
    said = f"{lead}\n{text}".strip() if leads else text.strip()
    found = _features(said, wanted) if _LETTER.search(said) else frozenset()
    return said, same(found, tuple(found)), _numberless(said)


def _name(heading: str) -> str:
    return heading.strip().lstrip("#").strip()


def _rows(
    dropped: list[_Exchange], source_of: list[int], once: Mapping[Callable, Callable]
) -> tuple[list[tuple], Counter]:
    """All passages as (result, place, heading, text), and in how many of them each line is."""
    read_of = once.get(_read, _read)
    rows: list[tuple[int, Optional[int], str, str]] = []
    # What a call returned again is still one passage.
    told: dict = {}
    said_lines: list[str] = []
    scanned = 0
    for exchange, source in reversed(list(zip(dropped, source_of))):
        scanned += len(exchange.text)
        if scanned > _SCAN_CHARS:
            break
        start, end, _ = exchange.page
        long = start or end != math.inf or len(exchange.text) > _SHORT_PAGE_CHARS
        placed = exchange.url and long
        call = exchange.url or (exchange.name, str(exchange.arguments))
        body = exchange.body if exchange.url else ""
        read, own, differ, lines = read_of(exchange.text, body, start, exchange.note)
        if call in told or not differ:
            known = set(chain.from_iterable(told.get(call, ())))
            read = [row for row in dict.fromkeys(read) if row not in known]
            texts = chain((text for *_, text in read), own)
            lines = [line for text in texts for line in set(text.split("\n"))]
        told.setdefault(call, []).append(read)
        said_lines += lines
        found = [(source, where if placed else None, lead, text) for where, lead, text in read]
        rows[:0] = [*found, *((source, None, _OWN, text) for text in own)]
    return rows, Counter(said_lines)


def _units(
    dropped: list[_Exchange],
    source_of: list[int],
    wanted: frozenset,
    visible: Mapping[str, int] = {},
    once: Mapping[Callable, Callable] = {},
    read: Optional[tuple] = None,
) -> list[_Unit]:
    """``visible``: lines in the prompt already, with how often each occurs."""
    works = (_features, _plain, _numberless, _gives_value)
    features, plain, shape, gives_value = (once.get(work, work) for work in works)
    rows, repeated = read or _rows(dropped, source_of, once)
    often = {line for line, count in repeated.items() if count > 2 and len(line) >= 24}
    shown = {line for line in repeated if line.strip() in visible} if visible else often

    # The title of a page stands above all its passages.
    leads = {lead: _name(lead) for lead in {lead for _, _, lead, _ in rows} if _HEADING.match(lead)}
    under = Counter((source, leads[lead]) for source, _, lead, _ in rows if lead in leads)
    passages = Counter(source for source, *_ in rows)
    titles = {
        source: name
        for (source, name), count in under.items()
        if name and count > max(_TITLE_PASSAGES, passages[source] / 2)
    }
    # Where only a few passages say it themselves, those are about it.
    echoes = Counter(
        source for source, *_, text in rows if source in titles and titles[source] in text
    )

    def few_say(line: str) -> bool:
        """Two pages can give the same value; what more of them say is no value."""
        said = repeated[line] + visible.get(line.strip(), 0)
        return said < _COMMON and gives_value(line, wanted)

    units: list[tuple] = []
    shapes: list[str] = []
    seen: set = set()
    for source, where, lead, text in rows:
        own = lead == _OWN
        kept = text.split("\n")
        said, found, shaped = plain(lead, text, wanted)
        whole = often.isdisjoint(kept) and shown.isdisjoint(kept)
        titled = lead and titles.get(source) == _name(lead)
        if whole and not titled:
            if (said, source) in seen or said in seen and (own or not any(map(few_say, kept))):
                continue
            seen.update((said, (said, source)))
            units.append((source, len(units), where, said, found, own))
            shapes.append(shaped)
            continue
        if not whole:
            kept = [
                line
                for line in kept
                if line not in often and (line not in shown or not own and few_say(line))
            ]
            if not any(line.strip() for line in kept):
                continue
        leads = 0 < len(lead) <= _LEAD_CHARS and lead not in kept
        said = "\n".join(kept)
        text = f"{lead}\n{said}".strip() if leads else said.strip()
        if (text, source) in seen or text in seen and (own or not any(map(few_say, kept))):
            continue
        seen.update((text, (text, source)))
        # A number alone does not say what it counts.
        if not titled:
            said = text
        elif echoes[source] > passages[source] / 2:
            title = re.escape(titles[source])
            said = re.sub(rf"(?<!{_WORD_CHAR}){title}(?!{_WORD_CHAR})", " ", said)
        found = features(said, wanted) if _LETTER.search(text) else frozenset()
        units.append((source, len(units), where, text, found, own))
        shapes.append(shape(text))
    most = math.log(1 + len(units))
    rare = {
        shape: math.log(1 + len(units) / count) / most for shape, count in Counter(shapes).items()
    }
    return [_Unit(*unit, rare[shape]) for unit, shape in zip(units, shapes)]


def _lines(texts) -> frozenset:
    return frozenset(
        line.strip() for text in texts for line in text.split("\n") if len(line.strip()) >= 12
    )


def _recent(
    dropped: list[_Exchange],
    source_of: list[int],
    chars: float,
    focus: frozenset,
    seen: frozenset,
    once: Mapping[Callable, Callable] = {},
) -> list[_Recent]:
    """Newest dropped results as they were, since a run's next step needs the last few."""
    folded, window, lines = (once.get(work, work) for work in (_folded, _window, _lines))
    found: list[_Recent] = []
    for exchange, source in reversed(list(zip(dropped, source_of))):
        chars -= 24
        if chars < _RECENT_MIN_CHARS:
            break
        body = exchange.text.strip("\n")
        if not body.strip() or exchange.url or not _reply_shows_execution(body):
            continue
        own = lines((body,))
        if own and len(own & seen) > 0.6 * len(own):
            continue
        text = body if len(body) <= chars else folded(body, focus)
        failed = _status(exchange).startswith("failed")
        text = window(text, int(chars), focus, last = failed)
        found.append(_Recent(source, text, text != body, text == body and not exchange.cut))
        seen = seen | own
        chars -= len(text)
    return found


def _folded(
    body: str,
    focus: frozenset,
    features_of: Callable = _features,
) -> str:
    lines = body.split("\n")
    # A bare number of the request ("logs 0 to 19") is somewhere in every log.
    telling = frozenset(f for f in focus if type(f) is tuple or not f.isdecimal())
    matched = [features_of(line) & telling for line in lines]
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


def _window(
    body: str,
    size: int,
    focus: frozenset,
    *,
    last: bool,
    features_of: Callable = _features,
) -> str:
    if len(body) <= size:
        return body
    lines = body.splitlines(keepends = True)
    if max(map(len, lines)) > size:
        return body[-size:] if last else body[:size]
    matched = [features_of(line) & focus for line in lines]
    counts = Counter(chain.from_iterable(matched))
    offsets = [0, *accumulate(map(len, lines))]
    worth = [0, *accumulate(sum(1 / counts[f] for f in found) for found in matched)]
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
        for part in map(_features, parts):
            # "Read these 6 files" and "part-6.txt" do not ask for each line with a 6.
            words = {f for f in part if type(f) is tuple or not _SHORT_NUMBER.fullmatch(f)}
            found.append(frozenset(words) or part)
    return list(dict.fromkeys(item for item in found if item))


def _without_lead_in(first: str, others: list[str]) -> list[str]:
    """ "tell me who won Best Song, Best Album, ..." asks for "Best Song"."""

    def _starts(text):
        return [start for word, start, _ in _words(text) if word not in _FUNCTION_WORDS]

    starts = _starts(first)
    size = sorted(len(_starts(other)) for other in others)[len(others) // 2]
    if not 0 < size < len(starts):
        return [first]
    return [first[starts[-size] :], first[: starts[-size]]]


def _telling(units: list[_Unit]) -> frozenset:
    """Words of the request that few passages have: of all, of the results and of the model's own."""
    telling = {feature for unit in units for feature in unit.features}
    own = [unit for unit in units if unit.own]
    for some in (units, [unit for unit in units if not unit.own], own):
        counts = Counter(feature for unit in some for feature in unit.features)
        common = max(_COMMON, len(some) * _COMMON_SHARE)
        telling -= {feature for feature, count in counts.items() if count > common}
    return frozenset(telling)


def _extra_words(
    text: str,
    item: frozenset,
    features_of: Callable = _features,
) -> int:
    best = max(map(features_of, text.split("\n")), key = lambda found: len(found & item))
    return sum(type(feature) is str for feature in best - item)


def _ranked(
    units: list[_Unit],
    items: list[frozenset],
    extra_words: Callable = _extra_words,
) -> tuple[list[_Unit], int]:
    """Most useful first, and the number of things asked; each of those gets its best passage in turn."""
    wanted = frozenset().union(*items)
    asked = [unit for unit in units if unit.features]
    counts = Counter(feature for unit in asked for feature in unit.features)
    weight = {
        feature: math.log(1 + len(units) / counts[feature]) * (2 if type(feature) is tuple else 1)
        for feature in wanted
        if counts[feature]
    }
    covering = _covering(asked, weight)
    if len(items) < 2:
        return covering, len(items)
    telling = _telling(units)
    having = defaultdict(list)
    for unit in asked:
        if unit.rare >= _RARE_ENOUGH:
            for feature in unit.features:
                having[feature].append(unit)
    columns = []
    for item in items:
        whole = sum(weight.get(feature, 0) for feature in item)
        scored = []
        for unit in {u.order: u for feature in item for u in having.get(feature, ())}.values():
            value = sum(weight[feature] for feature in item & unit.features)
            if value and value >= whole * 0.5:
                extra = extra_words(unit.text, item)
                scored.append((unit.own, -value, extra, unit.order, unit))
        best = [row[-1] for row in sorted(scored)[:8]]
        told = [weight[f] for unit in best[:1] for f in item & unit.features & telling]
        # "Open each page" matches every page: a name that is on one goes first.
        if told:
            shared = sum(weight[feature] for feature in item & best[0].features)
            columns.append((max(told) * shared / whole, best))
    columns = [best for _, best in sorted(columns, key = lambda column: -column[0])]
    turns = (unit for row in zip_longest(*columns) for unit in row if unit is not None)
    return list({id(unit): unit for unit in (*turns, *covering)}.values())[:64], len(columns)


def _gives_value(text: str, asked: frozenset) -> bool:
    """A line "<asked>: value" or "<asked> 12" differs from page to page though its label does not."""
    return any(
        _features(line[1] or line[2], asked) for line in _LABELLED.finditer(_URL.sub("", text))
    )


def _plain_words(text: str, same: Callable = lambda word, _: word) -> tuple[str, ...]:
    words = {word for word, *_ in _words(_URL.sub(" ", text))}
    found = [word for word in words - _FUNCTION_WORDS if word.isalpha()]
    return tuple(map(same, found, found))


def _standing_out(units: list[_Unit], plain_words: Callable = _plain_words) -> list[_Unit]:
    """What a walk through pages that read alike found, though the request did not name it."""
    results = len({unit.source for unit in units})
    if results < _ALIKE_RESULTS:
        return []
    words = [plain_words(unit.text) for unit in units]
    used: dict[int, set] = defaultdict(set)
    for unit, own in zip(units, words):
        used[unit.source].update(own)
    rare = {
        word: math.log(results / count)
        for word, count in Counter(chain.from_iterable(used.values())).items()
    }
    unusual = {
        unit.order: sum([rare[word] for word in own]) / (math.log(results) * len(own))
        for unit, own in zip(units, words)
        if own and not unit.own
    }
    if not unusual or sorted(unusual.values())[len(unusual) // 2] > _ALIKE_MOST:
        return []
    found = sorted((-value, order) for order, value in unusual.items() if value >= _STANDS_OUT)
    # One from each result first, last what stands out as a whole.
    passages = Counter(units[order].source for order in unusual)
    standing = Counter(units[order].source for _, order in found)
    nth: Counter = Counter()
    turns = []
    for place, (_, order) in enumerate(found):
        source = units[order].source
        whole = 2 * standing[source] > max(4, passages[source])
        turns.append((whole, nth[source], place, units[order]))
        nth[source] += 1
    return [unit for *_, unit in sorted(turns)][:64]


def _covering(units: list[_Unit], weight: dict) -> list[_Unit]:
    """What earlier picks did not cover counts most: each thing asked gets its own passage."""
    covered: set = set()
    by_source: set = set()
    ranked: list[_Unit] = []
    floor = 0.0

    def priced(unit: _Unit) -> float:
        """Below zero, so that a heap has the best first."""
        source = unit.source
        worth = [
            weight[feature]
            if feature not in covered
            else weight[feature] * (0.1 if (source, feature) in by_source else 0.6)
            for feature in unit.features
        ]
        return -((0.5 if unit.own else 1.0) * unit.rare * sum(worth))

    left = [(priced(unit), len(unit.text), unit.order, unit) for unit in units if unit.features]
    heapify(left)
    while left and len(ranked) < 64:
        # A pick only lowers the others' worth: the first is best once its own still holds.
        now, *place = left[0]
        price = priced(place[-1])
        if price != now:
            heapreplace(left, (price, *place))
            continue
        value, best = -price, place[-1]
        if not ranked:
            floor = value * 0.35
        if value < floor or value <= 0:
            break
        ranked.append(best)
        heappop(left)
        covered.update(best.features)
        by_source.update((best.source, feature) for feature in best.features)
    return ranked


def _listed(
    lines: list[_Line],
    full: float,
    names: float,
    listed: Mapping[int, str] = {},
) -> dict[int, str]:
    """The newest calls not in ``listed`` as whole lines within ``full``, then older ones by name."""
    listed = dict(listed)
    for index in range(min(listed, default = len(lines)) - 1, -1, -1):
        line = lines[index]
        if line.cost <= full:
            full -= line.cost
            listed[index] = line.text
            continue
        names, full = names + full - line.short_cost, 0
        if names < 0:
            break
        listed[index] = line.short
    return listed


def _said_again(text: str, above: str) -> str:
    """A quote without its first line, where the list already shows that line."""
    first, _, rest = text.partition("\n")
    return rest if rest.strip() and above.endswith(f": {first.strip()}") else text


def _set_apart(quote: str) -> str:
    return _LIST_LIKE.sub("\n  ", quote)


def _label(unit: _Unit, lines: list[_Line], named: set[int]) -> str:
    line, name = lines[unit.source], ""
    if unit.source not in named:
        folder = line.page.rpartition("/")[0]
        near = line.shared and any(lines[i].page.rpartition("/")[0] == folder for i in named)
        name = f". {line.shared if near else line.page or line.brief}"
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
        text = _said_again(unit.text, listed.get(unit.source, ""))
        cost = len(text) + len(_label(unit, lines, named)) + 4
        new = index < leads or unit.source not in quoted
        if used + cost > (more if new else chars):
            continue
        used += cost
        named.add(unit.source)
        quoted.add(unit.source)
        picked.append(unit)
    return picked, used


def _call_lines(
    lines: list[_Line], listed: dict[int, str], quotes: dict[int, list[str]]
) -> list[str]:
    """Moves quotes under the lines of their calls; calls that share a line leave theirs in ``quotes``."""
    out: list[str] = []
    order = sorted(listed)
    key = lambda place: (order[place] - place, bool(lines[order[place]].page))
    for (_, pages), run in groupby(range(len(order)), key = key):
        calls = [order[place] for place in run]
        if pages and len(calls) > 1:
            urls = ", ".join(
                [lines[calls[0]].page, *(lines[i].shared or lines[i].page for i in calls[1:])]
            )
            out.append(f"{calls[0] + 1}-{calls[-1] + 1}. web_search, all read to the end: {urls}")
        else:
            for index in calls:
                out.append(f"{index + 1}. {listed[index]}")
                out += quotes.pop(index, ())
    return out


def _content_words(text: str) -> list[str]:
    return [w for w, *_ in _words(text) if w not in _FUNCTION_WORDS and not w.isdecimal()]


def _overview(
    units: list[_Unit],
    picked: list[_Unit],
    chars: float,
    content_words: Callable = _content_words,
) -> list[_Unit]:
    """For a vague request: how results begin, then passages with recurring words."""
    held = {id(unit) for unit in picked}
    left = [unit for unit in units if id(unit) not in held]
    words = [content_words(unit.text) for unit in left]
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


def _render(count: int, lines: list[_Line], listed: dict[int, str], parts: _Parts) -> str:
    units, recent, overview, unusual = parts
    out = [_HEADER.format(count, *(("", "was", "it") if count == 1 else ("s", "were", "them")))]
    # The output of these is below: their last line would repeat it.
    listed = {**listed, **{part.source: lines[part.source].above for part in recent}}
    quoted = {unit.source for unit in (*units, *unusual)}
    hidden = set(range(len(lines))) - set(listed) - quoted
    if hidden:
        out.append(f"({len(hidden)} older calls are not listed.)")
    # A model that has to match "[7]" to line 7 can miss the answer.
    below: dict[int, list[str]] = {}
    for unit in sorted((*units, *unusual), key = lambda unit: unit.order):
        if unit.source in listed:
            where = f" at character {unit.where}" if unit.where is not None else ""
            text = _said_again(unit.text, listed[unit.source])
            below.setdefault(unit.source, []).append(f"Quote{where}: {_set_apart(text)}")
    placed = set(below)
    out += _call_lines(lines, listed, below)
    placed -= set(below)
    if placed:
        out[0] = out[0].removesuffix("]") + " Quotes are exact.]"
    units, unusual = (
        [unit for unit in some if unit.source not in placed] for some in (units, unusual)
    )
    named = set(listed)
    for title, quotes in ((_QUOTES, units), (_UNUSUAL, unusual)):
        if quotes:
            out.append(title)
        for unit in sorted(quotes, key = lambda unit: unit.order):
            text = _said_again(unit.text, listed.get(unit.source, ""))
            out.append(f"[{_label(unit, lines, named)}] {_set_apart(text)}")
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
            out.append(f"[{source + 1}] " + _set_apart("\n".join(text)))
    if recent:
        out.append(_RECENT.format(cut = ", cut where marked" if any(r.cut for r in recent) else ""))
        for part in reversed(recent):
            out.append(f"[{part.source + 1}{', cut' if part.cut else ''}]\n{part.text}")
    return "\n".join(out)


def _own_result(line: _Line, parts: _Parts) -> str:
    units, recent, overview, unusual = parts
    if recent and recent[0].whole and not any(unit.own for unit in units):
        return recent[0].text
    out = [_CUT + line.state if recent else _REMOVED + line.state + line.printed]
    quotes = (_OWN_QUOTES, units), (_OWN_UNUSUAL, unusual), (_OWN_OVERVIEW, overview)
    for title, parts in quotes:
        if parts:
            out.append(title)
        heading = "" if recent else line.printed.partition(" line: ")[2]
        for unit in sorted(parts, key = lambda unit: unit.order):
            first, _, rest = unit.text.partition("\n")
            quoted = title == _OWN_QUOTES and unit.where is not None
            at = f"[character {unit.where}] " if quoted else ""
            out.append(at + (rest if rest and first == heading else unit.text))
            heading = first
    if recent:
        out += [_OWN_REST] * (len(out) > 1) + [recent[0].text]
    return "\n".join(out)


def _standins(exchange: _Exchange) -> tuple[dict, dict]:
    call, name = exchange.call, exchange.name
    reply = {"role": "tool", "tool_call_id": call["id"], **({"name": name} if name else {})}
    host = {"role": "assistant", "content": "", "tool_calls": [call]}
    # A message of its own, not a copy of one of the turn's.
    pair = [host, {**reply, "content": exchange.body}]
    if _reply_shows_execution(exchange.body):
        host = compact_completed_tool_arguments(pair)[0][0]
    elif len(call["function"]["arguments"]) >= _ARG_COMPACTION_TOTAL_FLOOR_CHARS:
        # The turn may hold a declined call whole; without room the loop shows this.
        host = compact_refused_tool_arguments(pair, call["id"])[0]
    return dict(host), reply


def _open_plan(dropped: list[_Exchange], live: list[_Exchange], chars: float) -> list[dict]:
    """The newest task list, when its call went and steps are open: its result does not name them."""
    plans = [
        exchange
        for exchange in (*dropped, *live)
        if exchange.name == task_list.TOOL_NAME and not is_tool_error(exchange.body)
    ]
    if not plans or plans[-1] is dropped[-1] or any(plans[-1] is exchange for exchange in live):
        return []
    plan, steps = plans[-1], plans[-1].arguments.get("todos")
    is_open = isinstance(steps, list) and any(
        isinstance(step, dict) and step.get("status") != "completed" for step in steps
    )
    if not is_open or len(json.dumps(steps)) > chars:
        return []
    host, reply = _standins(plan)
    return [host, {**reply, "content": plan.body}]


def _size(texts: list[str]) -> int:
    return sum(map(len, texts))


class _Notes:
    """The newest call stands alone, or a small model takes the list for its output."""

    def __init__(
        self,
        dropped: list[_Exchange],
        live: list[_Exchange],
        searchable: bool,
        printed: Callable = _printed,
        finished: bool = False,
    ):
        self.lines, self.source_of = _progress(dropped, live, printed)
        self.searchable = searchable
        self.last = len(self.lines) - 1
        newest = dict(zip(self.source_of, dropped))
        self.pairs = [_standins(newest[source]) for source in range(self.last + 1)[-2:]]
        self.older = sum(source < self.last for source in self.source_of)
        self.edits = [e for e in (*dropped, *live) if e.name in _FILE_WRITING_TOOLS]
        self.until = "" if finished else " until this list was made"
        self.changed: list[str] = []

    def name_changes(self, chars: float) -> None:
        """No search finds them all; those that newer calls changed are named too, or the list reads as complete without them."""
        said: dict[str, list[str]] = {}
        for exchange in self.edits:
            path = str(exchange.arguments.get("path") or "")
            if path and _status(exchange).startswith("finished"):
                notes = said.setdefault(path, [])
                notes.append(" ".join(exchange.note.split())[:_CHANGE_NOTE_CHARS])
        files = {path: [*dict.fromkeys(filter(None, notes))] for path, notes in said.items()}
        for most in (3, 1, 0):
            lines = [
                f"{path}: {' '.join(notes[-most:])}" if most and notes else path
                for path, notes in files.items()
            ]
            if _size(lines) + 3 * len(lines) <= chars:
                break
        kept = len(lines)
        while kept and _size(lines[-kept:]) + 3 * kept > chars:
            kept -= 1
        if gone := len(lines) - kept:
            lines = [f"({gone} more, changed before these)", *lines[gone:]]
        self.changed = lines

    def listed(self, chars: float) -> dict[int, str]:
        return _listed(self.lines[: self.last], chars * _CALLS_SHARE, chars * _NAMES_SHARE)

    def texts(
        self,
        listed: dict[int, str],
        parts: _Parts = _Parts(),
    ) -> list[str]:
        older = _Parts(*([part for part in some if part.source < self.last] for some in parts))
        own = _Parts(*([part for part in some if part.source == self.last] for some in parts))
        text = _own_result(self.lines[self.last], own)
        if self.searchable and not (own.recent and own.recent[0].whole):
            text += "\n" + _SEARCHABLE
        if not self.older:
            return [text]
        above = _render(self.older, self.lines[: self.last], listed, older)
        if self.changed:
            head, *rest = above.split("\n")
            above = "\n".join(
                [
                    head,
                    _CHANGED.format(until = self.until),
                    *(f"- {line}" for line in self.changed),
                    *rest,
                ]
            )
        return [above, text]

    def messages(self, texts: list[str]) -> list[dict]:
        return [
            message
            for (host, reply), text in zip(self.pairs, texts)
            for message in (host, {**reply, "content": text})
        ]


def _named(call: dict) -> tuple:
    function = call.get("function") or {}
    arguments = function.get("arguments")
    try:
        arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
    except ValueError:
        pass
    return function.get("name"), arguments


def rows_after_cut(rows: list[dict], cut: Optional[dict]) -> Optional[list[dict]]:
    """``rows`` after the call ``cut`` and its results; None when that call is not clear."""
    if cut is None:
        return rows or None
    found = [
        (at, call)
        for at, row in enumerate(rows)
        for call in row.get("tool_calls") or ()
        if isinstance(call, dict) and call.get("id") == cut["id"]
    ]
    if len(found) > 1:
        # Some models start again at call_0 in every reply.
        found = [(at, call) for at, call in found if _named(call) == _named(cut)]
    if len(found) != 1:
        return None
    at = found[0][0] + 1
    while at < len(rows) and rows[at].get("role") == "tool":
        at += 1
    return rows[at:] or None


def _said(messages: list[dict], calls: bool) -> list[tuple]:
    rows = (
        (
            m.get("role"),
            _text_of(m).strip(),
            [_named(c) for c in m.get("tool_calls") or () if calls],
        )
        for m in messages
        if calls or m.get("role") != "tool"
    )
    return [row for row in rows if row[1] or row[2]]


def _printed_by(call: dict, rows: list[dict]) -> Optional[str]:
    """How the newest result of ``call`` in ``rows`` begins."""
    own = (source_of(m) for m in reversed(rows) if m.get("tool_call_id") == call.get("id"))
    return next((_text_of(m)[:200] for m in own), None)


def _document_results(messages) -> tuple[int, ...]:
    return tuple(
        hash(_text_of(message))
        for message in messages
        if message.get("role") == "tool" and message.get("name") == "search_knowledge_base"
    )


class _Sent(NamedTuple):
    """How a run's prompt began after its newest cut; ``cut`` is the last call that went, if any."""

    cut: Optional[dict]
    printed: Optional[str]
    said: list[tuple]
    documents: tuple[int, ...]
    before: list[dict]
    request: dict
    between: list[dict]
    # What the reset saved with its boundary, for a later message sent otherwise.
    boundary: dict
    # The chat is longer than this many tokens.
    over: int
    settings: Optional[str]
    settled: int = 0
    bare: bool = False


# By account and chat; in memory, as the server's prompt cache dies with the process.
_SENT: "OrderedDict[tuple, _Sent]" = OrderedDict()
_SENT_CHATS = 32
_SENT_LOCK = threading.Lock()


class TurnRecord:
    def __init__(
        self,
        branch: Callable[[], list[dict]],
        chat: Optional[tuple] = None,
        extends: Callable[..., bool] = lambda _thought, _then, _past = False: True,
        settings: Optional[str] = None,
    ):
        """``extends``: whether the next prompt starts with a run that had thoughts or not and was sent with these settings."""
        self._branch = branch
        self._chat = chat
        self._extends = extends
        # A tool offered once per run leaves these while it runs.
        self.sent_as = settings
        self._left: Optional[_Sent] = None
        # Only its opening identifies an unsaved chat, so its calls must match too.
        self._unsaved = chat is not None and chat[1] == ""
        self._sent: Optional[_Sent] = None
        self._request: Optional[dict] = None
        self.boundary: dict = {}
        self.over = 0
        # The first message after a run that lost calls, and whether it goes on from the run.
        self.first_after = self.looks_back = False
        self.look_up_room = 0
        self._made: dict[int, dict] = {}
        self._current: Optional[dict] = None
        self.finished: Optional[dict] = None
        self._since: list[str] = []
        self.kept_run = False
        self.outgrown = False
        # Each compaction reads all removed results again; what they say stays.
        self.once = {
            work: lru_cache(maxsize = _PASSAGES)(work)
            for work in (
                _printed,
                _read,
                _features,
                _numberless,
                _content_words,
                _gives_value,
            )
        }
        # Asked again for another last call or item: the words of a line stay.
        line = lru_cache(maxsize = _FOLDED_LINES)(_features)
        for work, size in ((_folded, _FOLDED), (_window, _FOLDED), (_extra_words, _PASSAGES)):
            self.once[work] = lru_cache(maxsize = size)(partial(work, features_of = line))
        self.once[_lines] = lru_cache(maxsize = _FOLDED)(_lines)
        # Many passages have the same few words of the request, or none: one set for all.
        # Not across orders: below Python 3.12 the order of a float sum can change a rank.
        same = lru_cache(maxsize = _FOLDED_LINES)(lambda found, _order: found)
        self.once[_plain] = lru_cache(maxsize = _PASSAGES)(partial(_plain, same = same))
        # Not sys.intern: Python 3.12.0 to 3.12.4 never frees those.
        words = partial(_plain_words, same = {}.setdefault)
        self.once[_plain_words] = lru_cache(maxsize = _PASSAGES)(words)
        self.judged: dict = {}

    def preview(self) -> "TurnRecord":
        """Prices a reset that does not happen: knows the stand-ins, leaves this one alone."""
        copy = TurnRecord(self._branch)
        copy._made, copy.once, copy.judged = dict(self._made), self.once, self.judged
        return copy

    def owns(self, message: dict) -> bool:
        return id(message) in self._made

    def remember(
        self,
        messages: list[dict],
        kept: list[dict],
        sent: list[dict],
        source: Optional[list[dict]],
        boundary: Optional[dict] = None,
        over: int = 0,
    ) -> None:
        """Notes a cut of ``messages`` down to ``kept`` that was made while a turn ran."""
        self._sent = None
        asked, start = _followup_index(messages, source), _followup_index(sent, source)
        alive = {id(message) for message in kept}
        cut, place, left = None, 0, set()
        turn = messages[len(messages) if asked is None else asked + 1 :]
        for at, message in enumerate(turn):
            if message.get("tool_calls") and id(message) in alive:
                left.add(id(message))
            elif message.get("tool_calls"):
                cut, place, left = source_of(message)["tool_calls"][-1], at + 1, set()
        end = next((i for i, message in enumerate(sent) if id(message) in left), len(sent))
        if source and (start or end > 1) and (cut.get("id") if cut else left):
            self._request = sent[start]
            results = list(takewhile(lambda m: m.get("role") == "tool", turn[place:]))
            self._sent = _Sent(
                cut,
                _printed_by(cut, results) if cut else None,
                _said(source, self._unsaved),
                _document_results(chain(source, turn[:place], results)),
                sent[:start],
                sent[start],
                sent[start + 1 : end],
                boundary or {},
                over,
                self.sent_as,
            )
        self._store()

    def _store(self) -> None:
        if self._chat is None:
            return
        with _SENT_LOCK:
            _SENT.pop(self._chat, None)
            if self._sent:
                _SENT[self._chat] = self._sent
            while len(_SENT) > _SENT_CHATS:
                _SENT.popitem(last = False)

    def sending(
        self,
        prompt: list[dict],
        request: Optional[dict] = None,
    ) -> tuple[Optional[dict], list[dict]]:
        """The last call the cut took, and what the running turn is sent with after it."""
        if self._sent is None:
            self.leave_run()
            at = next((i for i, m in enumerate(prompt) if source_of(m) is request), len(prompt))
            return None, prompt[at + 1 :]
        if self._request is not None and not any(m is self._request for m in prompt):
            # An inline look-up puts what it found into a copy of the request.
            at = _followup_index(prompt, [request]) if request else None
            self._request = self._request if at is None else prompt[at]
        front = {id(m) for m in (self._request, *self._sent.between)}
        place = max((i for i, message in enumerate(prompt) if id(message) in front), default = None)
        if place is None:
            return None, []
        asked = next((i for i, m in enumerate(prompt[: place + 1]) if m is self._request), None)
        if asked is not None:
            # Look-ups of earlier turns can leave between the cut and this.
            self._sent = self._sent._replace(
                before = prompt[:asked],
                request = prompt[asked],
                between = prompt[asked + 1 : place + 1],
                settings = self.sent_as,
            )
            self._store()
        if not self._stays(prompt[place + 1 :], self.sent_as, self._sent):
            return None, []
        if self._sent.settled:
            at = next((i for i, m in enumerate(prompt) if source_of(m) is request), len(prompt))
            return None, prompt[at + 1 :]
        return self._sent.cut, prompt[place + 1 :]

    def leave_run(self) -> None:
        """This message did not go on from the run, so no later one returns to its prompt."""
        if self._left is not None:
            self._drop(self._left)

    def _drop(self, sent: _Sent) -> None:
        with _SENT_LOCK:
            if _SENT.get(self._chat) is sent:
                del _SENT[self._chat]

    def _stays(self, run: list[dict], then: Optional[str], sent: _Sent) -> bool:
        """A template that drops earlier thoughts would have the server read the whole run again."""
        if sent.settled:
            return self._extends(not sent.bare, then, True)
        return self._extends(any(message.get("reasoning_content") for message in run), then)

    def _run(self, messages: list[dict]) -> Optional[tuple[_Sent, int, list[dict]]]:
        """How the finished run was sent, where its request stands and what is left; None if not cached."""
        with _SENT_LOCK:
            sent = _SENT.get(self._chat)
        if sent is None:
            return None
        said: list[tuple] = []
        for asked, message in enumerate(messages):
            said += _said([message], self._unsaved)
            if message.get("role") == "user" and said == sent.said:
                break
            if len(said) > len(sent.said):
                return None
        else:
            return None
        if asked + 1 == len(messages):
            # Made again: the calls of the new run can have the same ids.
            self._drop(sent)
            return None
        rows = messages[asked + 1 :]
        run = rows_after_cut(rows, sent.cut)
        if run and sent.documents != _document_results(islice(messages, len(messages) - len(run))):
            return None
        if run and self._unsaved and sent.cut:
            gone = rows[: len(rows) - len(run)]
            call = next(c for m in reversed(gone) for c in reversed(m.get("tool_calls") or ()))
            if (_named(call), _printed_by(call, gone)) != (_named(sent.cut), sent.printed):
                return None
        if run and not self._stays(run, sent.settings, sent):
            self._left = sent
            return None
        return (sent, asked, run) if run else None

    def request_of_run(self, messages: list[dict]) -> Optional[int]:
        found = self._run(messages)
        return found and found[1]

    def goes_on(self, messages: list[dict]) -> Optional[list[dict]]:
        """The prompt a finished run was sent with, and what was said since."""
        found = self._run(messages)
        if found is None:
            return None
        sent, asked, run = found
        self.boundary, self.over = sent.boundary, sent.over
        self.first_after = bool(sent.cut) and sum(m.get("role") == "user" for m in run) == 1
        before, between = (
            [SentAgain(message) for message in part] for part in (sent.before, sent.between)
        )
        self._made.update((id(message), message) for message in (*before, *between))
        request = messages[asked]
        if _text_of(request) != _text_of(sent.request):
            request = AskedAgain(request, content = sent.request.get("content"))
        if sent.bare:
            run[: sent.settled] = [
                WithoutThought(m) if m.get("reasoning_content") else m for m in run[: sent.settled]
            ]
        return [*before, request, *between, *run]

    def originals(self, messages: list[dict]) -> list[dict]:
        return [message for message in messages if id(message) not in self._made]

    def shown_in(self, messages: list[dict]) -> bool:
        return any(message is self._current for message in messages)

    def open(self, messages: list[dict], source: Optional[list[dict]]) -> Optional["_Draft"]:
        branch = self._branch()
        if self.finished:
            branch = branch or messages
        question = _followup_index(branch, source)
        if MAX_FRACTION <= 0 or question is None:
            return None
        turn = branch[question + 1 :]
        if self.finished:
            turn = list(takewhile(lambda m: source_of(m) is not self.finished, turn))
        exchanges = _exchanges(self.originals(turn))
        asked = request_text(source or branch, branch[question])
        if self.finished:
            asked = "\n".join([*self._since, asked])
        items = _items(_URL.sub(" ", asked)[:8000])
        return _Draft(self, messages, source, exchanges, items) if exchanges else None

    def cut_finished_run(
        self,
        messages: list[dict],
        source: Optional[list[dict]],
        prompt_target: int,
        count_tokens: Callable[[list[dict]], int],
        fit: Callable,
        over: bool = True,
    ) -> Optional[tuple[list[dict], Optional[dict]]]:
        """Cuts the last long run as a compaction inside it would have, but leaves less of it: the server reads that again."""
        source = source or messages
        asked = _followup_index(messages, source)
        if self._chat is None or not asked or self.finished:
            return None
        end = asked
        for at in range(asked - 1, -1, -1):
            if messages[at].get("role") != "user" or is_loop_notice(messages[at]):
                continue
            last = next(
                (i for i in range(end - 1, at, -1) if messages[i].get("role") == "tool"), at
            )
            if sum(map(estimate_message_tokens, messages[at + 1 : last + 1])) >= prompt_target / 4:
                break
            end = at
        else:
            return None
        request = next((i for i, m in enumerate(source) if m is source_of(messages[at])), None)
        if request is None:
            return None
        if not over and count_tokens(list(messages)) <= prompt_target:
            return messages, None
        after = messages[last + 1 :]
        system = takewhile(lambda m: m.get("role") in ("system", "developer"), messages)
        answer = next((text for m in messages[last + 1 : end] if (text := _text_of(m)).strip()), "")
        self._since = [_text_of(messages[asked])[:2000], answer[-2000:]]
        self.finished = source_of(messages[end])
        try:
            made = fit(
                messages[: last + 1],
                source[: request + 1],
                lambda rows: count_tokens([*rows, *after]),
                count_tokens([*system, messages[at], *after]) + _RUN_TOKENS,
            )
        finally:
            self.finished = None
        fitted, truncation = made or (messages, None)
        run = {id(m) for m in messages[at + 1 : last + 1] if m.get("role") == "tool"}
        kept = sum(id(m) in run for m in fitted) > 1 and truncation and truncation["fits"]
        sent, self._sent = self._sent, None
        rows = rows_after_cut(source[request + 1 :], sent.cut) if kept and sent else None
        whole = next((i for i, m in enumerate(rows or ()) if m is source_of(messages[asked])), None)
        if whole is None:
            # Without a record of it, each later message would be cut and read anew.
            if sent:
                self._store()
            return None
        bare = any(isinstance(m, WithoutThought) for m in messages[at + 1 : asked])
        self._sent = sent._replace(settled = whole, bare = bare)
        self._store()
        self.kept_run = True
        return [*fitted, *after], truncation

    def _keep(self, made: list[dict]) -> None:
        self._current = made[-1]
        self._made.update((id(message), message) for message in made)


def request_text(messages: list[dict], question: Optional[dict] = None) -> str:
    """What ``question`` asks, or for one like "continue" the last message before it that asks anything."""
    users = [message for message in messages if message.get("role") == "user"]
    question = question or (users[-1] if users else {})
    text = instruction_pin._text_of(question)
    if not instruction_pin.is_thin_query(text):
        return text
    earlier = (instruction_pin._text_of(message) for message in reversed(users[:-1]))
    return next((said for said in earlier if not instruction_pin.is_thin_query(said)), text)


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

    def _judged(self, dropped: list[_Exchange], source_of: list[int], visible: Mapping) -> tuple:
        """A compaction is priced before it is made: what both judge alike is judged once."""
        kept = self.record.judged
        read = tuple((e.name, str(e.arguments), e.body, e.note) for e in dropped)
        key = read, tuple(source_of), tuple(self.items)
        held = kept.get(key)
        if not held:
            # Only the last one stays, and it goes first: with long logs it is tens of MB.
            kept.clear()
            rows, repeated = _rows(dropped, source_of, self.record.once)
            edged = {line.strip() for line in repeated if line != line.strip()}
            held = kept[key] = (rows, repeated), edged, {}
        told, edged, judged = held
        # Of what the prompt shows, only lines that these results hold matter.
        shown = {n: count for n, count in visible.items() if n in told[1] or n in edged}
        seen = frozenset(shown.items())
        found = judged.get(seen)
        if not found:
            judged.clear()
            found = judged[seen] = self._judge(dropped, source_of, shown, told)
        return found

    def _judge(
        self, dropped: list[_Exchange], source_of: list[int], visible: Mapping, told: tuple
    ) -> tuple[list[_Unit], list[_Unit], int, list[_Unit], list[_Unit]]:
        """All passages, the best and how many lead, what stands out, and values that many results have."""
        once = self.record.once
        units = _units(dropped, source_of, self.wanted, visible, once, told)
        ranked, leads = _ranked(units, self.items, once[_extra_words])
        unusual = _standing_out(units, once[_plain_words])
        common: list[_Unit] = []
        if unusual:
            telling = _telling(units)
            said = Counter(unit.text for unit in units)
            asked = (unit for unit in units if unit.features)
            common = [
                unit
                for unit in sorted(asked, key = lambda unit: (unit.own, unit.order))
                if not unit.features & telling
                and said[unit.text] < _COMMON
                and once[_gives_value](unit.text, unit.features)
            ]
            ranked = [unit for unit in ranked if unit.features & telling]
        return units, ranked, leads, unusual, common

    def reserve(self, kept: list[dict], prompt_target: int) -> int:
        """Tokens to keep free: a large window gives up history only for a record's content."""
        if not self._split(kept)[0]:
            return 0
        share = token_budget(prompt_target)
        if share <= _FREE_TOKENS:
            return share
        if self.most is None:
            once = self.record.once
            notes = _Notes(self.exchanges, [], True, once[_printed])
            units = _units(self.exchanges, notes.source_of, self.wanted, {}, once)
            ranked, _ = _ranked(units, self.items, once[_extra_words])
            chars = _size(notes.texts(notes.listed(share * _CHARS_PER_TOKEN), _Parts(ranked)))
            self.most = _FREE_TOKENS // 4 + int(chars / _CHARS_PER_TOKEN)
        return min(share, self.most)

    def _position(self, kept: list[dict], projected: list[dict]) -> Optional[int]:
        """Just after the turn's last dropped message; recalled passages came later and do not count."""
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
        most: int = 0,
        count_tokens: Callable[[list[dict]], int],
        searchable: bool,
    ) -> tuple[list[dict], int]:
        """``room`` tokens for the record, up to ``most`` where it takes that to name every call."""
        dropped, live = self._split(kept)
        at = self._position(kept, projected) if dropped else None
        if at is None or room < _MIN_TOKENS or projected[at].get("role") == "tool":
            return projected, tokens
        once = self.record.once
        plan = _open_plan(dropped, live, room * _CHARS_PER_TOKEN / 4)
        notes = _Notes(dropped, live, searchable, once[_printed], bool(self.record.finished))
        lines, source_of = notes.lines, notes.source_of
        visible = Counter(line for m in live for line in _lines([m.body, m.note]))
        # The model's kept messages are in the prompt too; its notes are counted above.
        visible |= Counter(_lines(_text_of(m) for m in kept if m.get("role") == "assistant"))
        units, ranked, leads, unusual, common = self._judged(dropped, source_of, visible)
        last = live[-1:]
        doing = " ".join(
            text for e in last for text in (e.note, *(str(v)[:2000] for v in e.arguments.values()))
        )
        focus = self.wanted | _features(doing[:8000])

        def compose(chars: float, brief: bool) -> tuple[list[str], bool, int, bool]:
            notes.name_changes(chars * _CHANGES_SHARE)
            for part in _LIST_PARTS:
                told = compose_with(chars, chars * part, brief)
                if brief or not told[-1]:
                    break
            return told

        def compose_with(
            chars: float, calls: float, brief: bool
        ) -> tuple[list[str], bool, int, bool]:
            older = lines[: notes.last]
            listed = notes.listed(calls)
            if brief:
                listed = {index: line.short for index, line in enumerate(older)}
            spare = chars - _size(notes.texts(listed)) - len(_QUOTES) - 1
            named = {**listed, notes.last: lines[notes.last].printed}
            share = spare * _QUOTES_SHARE
            most = spare * (1 - _RECENT_SHARE)
            picked, used = _fill(ranked, share, most, leads, lines, named)
            shown = _lines(unit.text for unit in picked).union(visible)
            # A brief one names every call and quotes; it holds no other text.
            text = 0 if brief else spare - used - 40
            recent = _recent(dropped, source_of, text, focus, shown, once)
            most = spare - sum(len(part.text) + 24 for part in recent) - (40 if recent else 0)
            held = _lines(part.text for part in recent)
            rest = [u for u in ranked if u in picked or not _lines([u.text]) <= held]
            again = _fill(rest, share, most, leads, lines, named)[0]
            picked = max(picked, again, key = len)
            taken = sum(len(part.text) + 24 for part in recent)
            taken += sum(
                len(unit.text) + len(_label(unit, lines, set(named))) + 4 for unit in picked
            )
            left = spare - taken - len(_UNUSUAL) - 1
            # Asked values that every result has: first if half the room holds all, else last.
            values = [unit for unit in common if not unit.own]
            asked, used = _fill(values, left / 2, left / 2, 0, lines, named)
            if len(asked) < len(values):
                asked, used = [], 0
            held = {id(unit) for unit in (*picked, *asked)}
            rest = [unit for unit in unusual if id(unit) not in held]
            others, more = _fill(rest, left - used, left - used, 0, lines, named)
            missing = len(others) < len(rest) or any(unit not in picked for unit in ranked[:leads])
            held.update(id(unit) for unit in others)
            rest = [unit for unit in common if id(unit) not in held]
            rest = _fill(rest, left - used - more, left - used - more, 0, lines, named)[0]
            picked = [*picked, *asked, *rest]
            parts = _Parts(picked, recent, unusual = others)
            left = chars - _size(notes.texts(listed, parts)) - len(_OVERVIEW) - 1
            if not brief and not recent and not unusual and left >= _RECENT_MIN_CHARS:
                parts = parts._replace(
                    overview = _overview(units, picked, left, once[_content_words])
                )
            # Not while a quote has no room: names can take more tokens than guessed.
            if not missing:
                left = chars - _size(notes.texts(listed, parts))
                listed = _listed(older, 0, left, listed)
            every = len(listed) == len(older)
            return notes.texts(listed, parts), every, len(picked) + len(others), missing

        def fit(room: int, brief: bool = False) -> Optional[_Fitted]:
            chars = room * _CHARS_PER_TOKEN
            best, longest = None, 0
            for _ in range(6):
                texts, *has = compose(chars, brief)
                made = [*plan, *notes.messages(texts)]
                if self.record.finished:
                    made = list(map(SentAgain, made))
                candidate = [*projected[:at], *made, *projected[at:]]
                try:
                    cost = count_tokens(candidate)
                except (RuntimeError, ValueError):
                    break
                size, used = _size(texts), max(1, cost - tokens)
                if 0 < cost <= tokens + room:
                    grown = best is not None
                    if size > longest:
                        best, longest = _Fitted(made, candidate, cost, *has), size
                    if grown or brief or size < 0.8 * chars or used > 0.85 * room:
                        break
                    chars *= 0.95 * room / used
                    continue
                if best is not None or chars < _RECENT_MIN_CHARS:
                    break
                chars = min(chars, size) * min(0.9, 0.95 * room / used)
            return best

        best = fit(room)
        if most > room and not (best and best.every and not best.missing):
            # What the calls returned counts before their names.
            wider = [fit(most)] if best is None or best.missing else []
            named = fit(most, brief = True)
            options = [best, *wider, named if named and named.every else None]
            worth = lambda option: (option.quotes, option.every, -option.cost)
            best = max(filter(None, options), key = worth, default = None)
        if best is None:
            return projected, tokens
        self.record._keep(best.made)
        return best.prompt, best.cost


def fit_as_sent(
    messages: list[dict],
    turn_record: TurnRecord,
    *,
    context_length: int,
    max_tokens: Optional[int],
    count_tokens: Callable[[list[dict]], int],
    checkpoint: bool,
    estimate_message: Callable[[dict], int] = estimate_message_tokens,
    reserve_tokens: int = 0,
    attachment_window: Optional[tuple[int, Optional[int]]] = None,
    **_other_fits,
) -> Optional[tuple[list[dict], dict]]:
    """A message after a run that was compacted while it worked: its prompt goes on while it fits."""
    turn_record.look_up_room, turn_record.outgrown = 0, False
    if any(map(turn_record.owns, messages)):
        return None  # A later step of the same message.
    prompt = turn_record.goes_on(messages)
    target = prompt_budget(context_length, max_tokens)
    if prompt is None:
        return None
    # Built anew, all of it is read again: it stays while the reply can lend it the room.
    most = prompt_ceiling(context_length, max_tokens, attachment_window)
    # Its first message may ask for lost calls and needs room to look them up.
    looks_back = turn_record.first_after
    if (after := count_tokens(prompt)) > most - (reserve_tokens if looks_back else 0):
        turn_record.outgrown = True
        return None
    before = max(target + 1, sum(map(estimate_message, messages)))
    if turn_record.over < target:
        before = count_tokens(list(messages))
        if before <= target:
            return None
    turn_record.looks_back = looks_back
    turn_record.look_up_room = reserve_tokens if looks_back else 0
    alive = {id(source_of(message)) for message in prompt}
    dropped = sum(
        id(source_of(m)) not in alive and m.get("role") not in ("system", "developer")
        for m in messages
    )
    return prompt, {
        "dropped_messages": dropped,
        "prompt_tokens_before": before,
        "prompt_tokens_after": after,
        "context_length": context_length,
        "fits": True,
        **turn_record.boundary,
        **({"checkpoint": True, "checkpoint_started": False} if checkpoint else {}),
    }


def fit_without_reset(
    messages: list[dict],
    turn_record: TurnRecord,
    *,
    context_length: int,
    max_tokens: Optional[int],
    count_tokens: Callable[[list[dict]], int],
    estimate_message: Callable[[dict], int],
    source: Optional[list[dict]] = None,
    protected_message_ids: Optional[set[int]] = None,
    sticky_dropped: Optional[int] = None,
    headroom_ratio: Optional[float] = None,
    searchable: bool = False,
    force: bool = False,
    most_kept: Optional[int] = None,
    on_evict: Optional[Callable[[], None]] = None,
    **_other_fits,
) -> Optional[tuple[list[dict], Optional[dict]]]:
    """Fits a chat that cannot reset; None without results or when it cannot fit."""
    from core.inference import context_window

    prompt_target = context_window.prompt_budget(context_length, max_tokens)
    draft = turn_record.open(messages, source)

    def cut_finished_run(over: bool = True):
        return turn_record.cut_finished_run(
            messages,
            source,
            prompt_target,
            count_tokens,
            lambda run, asked, count, most: fit_without_reset(
                run,
                turn_record,
                context_length = context_length,
                max_tokens = max_tokens,
                count_tokens = count,
                estimate_message = estimate_message,
                source = asked,
                protected_message_ids = protected_message_ids,
                headroom_ratio = headroom_ratio,
                searchable = searchable,
                on_evict = on_evict,
                most_kept = most,
            ),
            over,
        )

    if draft is None:
        return cut_finished_run(over = False)
    base = turn_record.originals(messages)
    # Proves a history too long from its newest part, without rendering it all.
    proof = context_window._counted_overflow(
        base, prompt_target, count_tokens, estimate_message, protected_message_ids
    )
    if proof is None:
        before, least_dropped = count_tokens(list(messages)), 1
        if before <= prompt_target and not force:
            return messages, None
    else:
        window, least_dropped, window_tokens = proof
        total = sum(map(estimate_message, messages))
        before = max(
            prompt_target + 1,
            context_window._calibrated_total(total, window, window_tokens, estimate_message),
        )
    if not force and (finished := cut_finished_run()):
        return finished
    ratio = context_window.clamp_compaction_headroom_ratio(headroom_ratio)
    if ratio is None:
        ratio = context_window._COMPACTION_HEADROOM_RATIO
    hold_target = min(prompt_target - int(prompt_target * ratio), most_kept or prompt_target)

    def cut(least: int) -> tuple[list[dict], int, bool]:
        kept, _ = context_window.truncate_oldest_messages(
            base,
            1.0,
            protected_message_ids = protected_message_ids,
            min_dropped = least,
            estimate_message = estimate_message,
        )
        tokens = count_tokens(kept)
        return kept, tokens, tokens <= hold_target - draft.reserve(kept, prompt_target)

    low, high = max(least_dropped, sticky_dropped or 0), len(base)
    kept, tokens, roomy = cut(high)
    while roomy and low < high:
        middle = (low + high) // 2
        trial = cut(middle)
        if trial[2]:
            kept, tokens, high = trial[0], trial[1], middle
        else:
            low = middle + 1
    if len(kept) == len(messages):
        return None
    if tokens > prompt_target:
        # As at a reset, the older ones go only if the reply gains much room.
        room = context_length - before
        if before - tokens < room // 4 or tokens + _reply_floor(context_length) > context_length:
            return None
    if on_evict is not None:
        on_evict()
    projected, tokens = draft.attach(
        kept,
        list(kept),
        tokens,
        room = room_for(
            prompt_target,
            tokens = tokens,
            left = prompt_target - prompt_target // 16 - tokens
            if tokens <= prompt_target
            else min(context_length - tokens, before - tokens) // 4,
            free = hold_target - tokens,
        ),
        most = room_for_every_call(prompt_target, tokens),
        count_tokens = count_tokens,
        searchable = searchable,
    )
    turn_record.remember(messages, kept, projected, source, over = 0 if force else prompt_target)
    return projected, {
        "dropped_messages": len(messages) - len(kept),
        "prompt_tokens_before": before,
        "prompt_tokens_after": tokens,
        "context_length": context_length,
        "fits": True,
    }


__all__ = [
    "TurnRecord",
    "rows_after_cut",
    "fit_as_sent",
    "fit_without_reset",
    "recall_budget",
    "request_text",
    "room_for",
    "token_budget",
]
