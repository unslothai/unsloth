# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import csv
import os
import re
from bisect import bisect_right
from collections import Counter
from functools import cached_property, lru_cache
from itertools import accumulate, zip_longest
from statistics import median
from typing import NamedTuple

from . import store

_DELIMITERS = {".csv": ",;\t|", ".tsv": "\t", ".psv": "|"}
_NUMBER = re.compile(r"[-+(]?\s*(?:[$€£¥]\s*)?\d[\d.,\s]*(?:[eE][-+]?\d+\s*)?[%$€£¥]?\)?")
_NUMBER_CELL = re.compile(r"(?:^|[,;\t|])[^\w,;\t|]{0,20}\d")
_LEADING_DIGIT = re.compile(r"\W*\d")
_UNIT = re.compile(r"(?<=\d)\s?[^\W\d_]{1,4}[²³.]?$")
_DATE = re.compile(r"\d{1,4}[-/]\d{1,2}[-/]\d{1,4}\b|\d{1,2}:\d\d\b")
_CODE = re.compile(r"[\d()+/:.\s-]*\d")
_YEAR = re.compile(r"(?:19|20)\d\d")
_MISSING = frozenset(
    "n/a na nan none null unknown tbd - -- – — ? #n/a #null! #num! #name? #ref! #div/0! #value!".split()
)
_HEADING_LINES = 40
_MAX_HEADING_CHARS = 800
_MAX_NAMED_CHARS = 3000


def _cells(line: str, delimiter: str | None) -> list[str]:
    if delimiter:
        try:
            return [cell.strip() for cell in next(csv.reader([line], delimiter = delimiter), [])]
        except csv.Error:
            return []
    # Passages are stripped, so a row whose first cell is empty starts at the separator.
    return [cell.strip() for cell in (f" {line}" if line.startswith("| ") else line).split(" | ")]


def _is_count(cell: str) -> bool:
    return bool(_NUMBER.fullmatch(cell))


def _is_date(cell: str) -> bool:
    """A date, a time, or digits written like a phone number."""
    return bool(_DATE.match(cell) or _CODE.fullmatch(cell)) and not _is_count(cell)


def _kind(cell: str) -> str:
    if not _LEADING_DIGIT.match(cell):
        return ""
    if _is_count(_UNIT.sub("", cell.strip("<>~≈≤≥*† "))):
        return "number"
    return "date" if _is_date(cell) else ""


def _is_amount(cell: str) -> bool:
    return _kind(cell) == "number" and not _YEAR.fullmatch(cell)


def _amount_in_row(delimiter: str | None) -> str:
    """Finds a cell that `_is_amount`, such as $12.00, "1,234" or 5 kg, without splitting the row.

    Misses rare spellings, never the other way round.
    """

    def amount(digits: str, end: str) -> str:
        return (
            rf"(?!(?:19|20)\d\d{end})[-+]?[$€£¥]?\d{digits}*"
            rf"(?: ?[%$€£¥]|(?<=\d) ?[^\W\d_]{{1,4}})?{end}"
        )

    if not delimiter:
        return rf"(?:\| )?(?:[^|\n]* \| )*?{amount('[0-9.,]', r'(?: [|] |$)')}"
    mark = re.escape(delimiter)
    plain = amount("[0-9.]" if delimiter == "," else "[0-9.,]", rf" ?(?:{mark}|$)")
    quoted = amount("[0-9.,]", rf'"(?:{mark}|$)')
    return rf'(?:(?:"[^"\n]*"|[^"{mark}\n]*){mark})*?(?: ?{plain}|"{quoted})'


class _Row(NamedTuple):
    cells: list[str]
    kinds: list[str]


# Consecutive rows of words are compared with the same rows below them.
@lru_cache(maxsize = 16)
def _parsed(line: str, delimiter: str | None) -> _Row:
    cells = _cells(line, delimiter)
    return _Row(cells, list(map(_kind, cells)))


class _Table(NamedTuple):
    start: int
    body: int
    heading: str
    names: list[str]
    width: int
    kinds: list[str]


def _may_continue(rows: list[list[str]], i: int, width: int) -> bool:
    """A line break in a cell leaves two short lines."""
    cells = len(rows[i])
    while i and len(rows[i - 1]) < 2:
        i -= 1
    if not i or cells >= width or any(map(_is_amount, rows[i - 1])):
        return False
    return cells + len(rows[i - 1]) - 1 <= width


def _heading(
    lines: list[str], delimiter: str | None, above: list[list[str]]
) -> tuple[int, list[str], int, list[str]] | None:
    rows = [_cells(line, delimiter) for line in lines]
    filled = [[i for i, cell in enumerate(row) if cell] for row in rows]
    wide = median([columns[-1] for columns in filled if len(columns) > 1] or [0])
    end = next(
        (n for n, cols in enumerate(filled, 1) if len(cols) > 1 and cols[-1] * 2 > wide), None
    )
    if end is None or any(_is_amount(cell) or cell.lower() in _MISSING for cell in rows[end - 1]):
        return None
    names, first = rows[end - 1], end - 1
    if any(_is_date(c) and _is_date(v) for row in rows[end:] for c, v in zip(names, row)):
        return None
    for row in rows[end:]:
        if any(map(_is_amount, row)) or not any(
            cell and _is_amount(value)
            for later in rows[end + 1 :]
            for cell, value in zip(row, later)
        ):
            break
        # A second heading line leaves the first column to the line above; a row of the table fills it.
        if (names[0] and row[0]) or any(cell.lower() in _MISSING for cell in row):
            break
        merged, group, fills = [], "", False
        for name, cell in zip_longest(names, row, fillvalue = ""):
            fills = fills or bool(group and cell and not name)
            group = name or group
            merged.append(f"{group} {cell}".strip() if cell else name)
        if not fills:
            break
        names, end = merged, end + 1
    width = int(median([len(row) for row in rows[end:] if len(row) > 1] or [len(names)]))
    worded = not any(_is_amount(cell) for row in rows[end:] for cell in row)
    # A text file that is all words may be a list without a heading.
    if delimiter and worded:
        return None
    if not delimiter:
        halves = [len(row) for row in rows[max(0, first - 2) : first]]
        # Two equal halves of a heading are both too short to be found: a row of words was.
        if _may_continue([*above, *rows], len(above) + first, width) or (
            worded and len(halves) == 2 and halves[0] == halves[1] and sum(halves) - 1 == width
        ):
            return None
    columns = [
        [cell for cell in column if cell] for column in zip_longest(*rows[end:], fillvalue = "")
    ]
    # Years above a column of years are values too: the list has no heading.
    if any(
        _YEAR.fullmatch(name)
        and sum(bool(_YEAR.fullmatch(cell)) for cell in cells) * 2 > len(cells)
        for name, cells in zip(names, columns)
    ):
        return None
    kinds = []
    for cells in columns:
        kind, count = Counter(map(_kind, cells)).most_common(1)[0] if cells else ("", 0)
        kinds.append(kind if count * 2 > len(cells) else "")
    return end, names, width, kinds


def _shares_name(row: list[str], names: list[str]) -> bool:
    return any(
        cell and cell == name and not _YEAR.fullmatch(cell) for cell, name in zip(row, names)
    )


def _names_over_numbers(row: _Row, below: _Row) -> list[str]:
    # A date over a date, or a year over a year, is a row; over a number it can be a column name.
    named = [
        cell
        for cell, kind, value, value_kind in zip(*row, *below)
        if cell
        and value_kind
        and not (kind == value_kind == "date" or (_is_date(cell) and _is_date(value)))
        and (kind != "number" or (_YEAR.fullmatch(cell) and not _YEAR.fullmatch(value)))
    ]
    if not named:
        return []
    lowered = {cell.lower() for cell in named}
    if len(lowered) < len(named) or lowered & _MISSING:
        return []
    years = [int(cell) for cell in named if _YEAR.fullmatch(cell)]
    if len(years) < 2 or any(abs(a - b) != 1 for a, b in zip(years, years[1:])):
        return [cell for cell in named if not _YEAR.fullmatch(cell)]
    return named


def _delimiter(lines: list[str], marks: str) -> str | None:
    # The first line with a mark decides: rows can hold more decimal commas than semicolons.
    first = next((i for i, line in enumerate(lines) if set(line) & set(marks)), None)
    if first is None:
        return None
    held = [mark for mark in marks if mark in lines[first]]
    if len(held) > 1:
        sample = [line for line in lines[first : first + _HEADING_LINES] if line]
        widths = {mark: [len(_cells(line, mark)) for line in sample] for mark in held}
        held = [
            mark
            for mark, (width, *rest) in widths.items()
            if width > 1 and rest.count(width) * 2 >= len(rest)
        ]
    # "Power, kW;Weight, kg" over "132,0;2910,0" splits evenly at both marks.
    return held[0] if len(held) == 1 else None


class _Sheet:
    def __init__(self, text: str, marks: str | None):
        self.tables: list[_Table] = []
        self.lines = text.split("\n")
        self.starts = [0, *accumulate(len(line) + 1 for line in self.lines)]
        self.delimiter = None
        if marks:
            self.delimiter = _delimiter(self.lines, marks)
            if not self.delimiter:
                return
        self.broken = self._broken_lines()
        if not self._add_table(0):
            # Its rows still keep near matches in other sheets from being written out.
            self.tables.append(_Table(0, 0, "", [], 0, []))
            return
        names, mark = self.tables[0].names, re.escape(self.delimiter or "|")
        end = rf" ?(?:{mark}|$)"
        cell = rf"(?! ?(?!(?:19|20)\d\d{end})\d[\d.]*{end})[^{mark}\n]*"
        worded = re.compile(
            rf"^(?={cell}(?:{mark}{cell})*$)(?!{_amount_in_row(self.delimiter)})", re.MULTILINE
        )
        for match in worded.finditer(text, self.tables[0].body):
            i = bisect_right(self.starts, match.start()) - 1
            if match.start() < self.tables[-1].body:
                continue
            if i in self.broken:
                row = _Row(self.broken[i], list(map(_kind, self.broken[i])))
            else:
                row = _parsed(self.lines[i], self.delimiter)
            if sum(map(bool, row.cells)) < 2 or (
                "number" in row.kinds and any(map(_is_amount, row.cells))
            ):
                continue
            shared = _shares_name(row.cells, names)
            if shared and self._add_table(i):
                names = self.tables[-1].names
            elif shared or (self.tables[-1].names and self._ends_table(i, row)):
                self.tables.append(_Table(self.starts[i], self.starts[i + 1], "", [], 0, []))

    def _ends_table(self, i: int, row: _Row) -> bool:
        # The rows below can be broken up by a line break in a cell, or miss their numbers.
        k = bisect_right(self._with_numbers, i)
        if k == len(self._with_numbers):
            return False
        below = (_parsed(self.lines[j], self.delimiter) for j in self._with_numbers[k : k + 3])
        found = (_names_over_numbers(row, other) for other in below)
        named = next(filter(None, found), [])
        if len(named) != 1:
            return bool(named)
        # One word over a number can be a remark such as "closed", which other rows have too.
        name = named[0]
        known = any(name in table.names for table in self.tables)
        return known or self._held_by[row.cells.index(name), name] < 2

    @cached_property
    def _with_numbers(self) -> list[int]:
        return [
            i
            for i, line in enumerate(self.lines)
            if i not in self.broken and _NUMBER_CELL.search(line)
        ]

    @cached_property
    def _held_by(self) -> Counter:
        rows = (_cells(line, self.delimiter) for line in set(self.lines))
        return Counter(cell for row in rows for cell in enumerate(row))

    def _broken_lines(self) -> dict[int, list[str]]:
        broken: dict[int, list[str]] = {}
        if self.delimiter and any('"' in line for line in self.lines):
            reader, end = csv.reader(self.lines, delimiter = self.delimiter), 0
            try:
                for row in reader:
                    if reader.line_num > end + 1:
                        broken.update(dict.fromkeys(range(end, reader.line_num), []))
                        broken[end] = [cell.strip() for cell in row]
                    end = reader.line_num
            except csv.Error:
                # A quote that is never closed takes in more than a field may hold.
                broken.update(dict.fromkeys(range(end, len(self.lines)), []))
        return broken

    def _row(self, i: int) -> list[str] | None:
        return None if i in self.broken else _cells(self.lines[i], self.delimiter)

    def _add_table(self, first: int) -> bool:
        lines = self.lines[first : first + _HEADING_LINES]
        above = [self._row(i) or [] for i in range(max(0, first - 3), first)]
        found = _heading(lines, self.delimiter, above)
        if found and first + found[0] - 1 in self.broken:
            return False
        if found:
            end, names, width, kinds = found
            heading = "\n".join(lines[:end]).strip("\n")
            body = self.starts[first + end]
            self.tables.append(_Table(body - len(heading) - 1, body, heading, names, width, kinds))
        return bool(found)

    def table_at(self, offset: int) -> _Table:
        return self.tables[max(0, bisect_right(self.tables, (offset + 1,)) - 1)]

    def cells_at(self, offset: int, line: str) -> list[str]:
        i = bisect_right(self.starts, offset) - 1
        whole = self.starts[i] == offset and line.strip() == self.lines[i].strip()
        if not whole or i in self.broken:
            return []
        table, cells = self.table_at(offset), _cells(line, self.delimiter)
        if self.delimiter:
            return cells if len(cells) == len(table.names) else []
        most = max(table.width, len(table.names))
        above = len(self._row(i - 1)) if self.starts[i] > table.body else most
        # A cell's line break leaves two short lines; a lone line above can also end the previous row's last cell.
        if above == 1 and len(cells) == most and not any(table.kinds[most - 1 : most]):
            above = most
        part = above < table.width and above + len(cells) - 1 <= most
        return [] if part or len(cells) > most else cells


def _sheet(conn, page: tuple, filename: str, last: int) -> _Sheet | None:
    marks = _DELIMITERS.get(os.path.splitext(filename.lower())[1])
    chunks = (
        "SELECT text, page_char_start FROM chunks WHERE document_id=? AND source_page_index IS ? "
        "AND chunk_index<=? ORDER BY chunk_index"
    )
    if not marks:
        opening = conn.execute(f"{chunks} LIMIT 1", (*page, last)).fetchone()
        if not opening or not opening["text"].startswith("Sheet: "):
            return None
    parts, length = [], 0
    # One passage more shows whether the last row found goes on.
    for text, start in conn.execute(chunks, (*page, last + 1)):
        if start is None:
            return None
        parts += "\n" * (start - length), text[max(0, length - start) :]
        length = max(length, start + len(text))
    sheet = _Sheet("".join(parts), marks)
    return sheet if sheet.tables else None


def _words(text: str) -> set[str]:
    return {term for token in store._TOKEN.findall(text.lower()) for term in store._terms(token)}


def _rows_meant(lines: dict[tuple, str], query: str) -> list[tuple]:
    asked = _words(query) - store._ARCHIVE_STOPWORDS
    matches = {key: frozenset(asked & _words(line)) for key, line in lines.items()}
    held_by = Counter(word for words in matches.values() for word in words)
    scores = {key: sum(1 / held_by[word] for word in words) for key, words in matches.items()}
    enough = max(scores.values(), default = 0) / 4
    kinds = set(matches.values())
    # Asked about Blue Garage, a model also given the names of Red Garage's values reads those.
    partly = {words for words in kinds if any(words < other for other in kinds)}
    meant = [key for key, words in matches.items() if words not in partly and scores[key] > enough]
    return sorted(meant, key = scores.__getitem__, reverse = True)


def with_column_names(conn, rows: dict, query: str) -> dict:
    last: dict[tuple, int] = {}
    for row in rows.values():
        page = (row["document_id"], row["source_page_index"])
        last[page] = max(last.get(page, 0), row["chunk_index"])
    sheets, passages, table_lines = {}, {}, {}
    for chunk_id, row in rows.items():
        page = (row["document_id"], row["source_page_index"])
        if page not in sheets:
            sheets[page] = _sheet(conn, page, row["filename"] or "", last[page])
        if sheet := sheets[page]:
            lines, offset = row["text"].split("\n"), row["page_char_start"]
            passages[chunk_id] = sheet, lines
            for i, line in enumerate(lines):
                if offset >= sheet.table_at(offset).body:
                    table_lines[chunk_id, i, offset] = line
                offset += len(line) + 1

    room = _MAX_NAMED_CHARS
    for key in _rows_meant(table_lines, query):
        chunk_id, i, offset = key
        sheet, lines = passages[chunk_id]
        table, cells = sheet.table_at(offset), sheet.cells_at(offset, lines[i])
        cut = not i and len(cells) < table.width
        if cut or len(table.names) < 3 or sum(map(bool, cells)) < 3:
            continue
        named = list(zip_longest(table.names, cells, fillvalue = ""))
        # Under a cover line or a merged heading some columns of numbers have no name.
        if any(_kind(cell) and not name for name, cell in named[1:]):
            continue
        # A word below numbers belongs to another table, or a mark inside a cell moved it there.
        if any(
            cell and kind and cell.lower() not in _MISSING and _kind(cell) != kind
            for (_, cell), kind in zip(named, table.kinds)
        ):
            continue
        line = "; ".join(f"{name}: {cell}" if name else cell for name, cell in named if cell)
        if len(line) <= room:
            lines[i] = line
            room -= len(line)

    out = dict(rows)
    for chunk_id, (sheet, lines) in passages.items():
        start = rows[chunk_id]["page_char_start"]
        table = sheet.table_at(start)
        if table.heading and table.start < start:
            lines = [table.heading[:_MAX_HEADING_CHARS], "...", *lines]
        out[chunk_id] = {**dict(rows[chunk_id]), "text": "\n".join(lines)}
    return out
