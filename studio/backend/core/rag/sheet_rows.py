# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Gives sheet rows found by search their column names; only the passage a table starts in has them."""

from __future__ import annotations

import csv
import os
import re
from bisect import bisect_right
from collections import Counter
from itertools import accumulate, pairwise, zip_longest
from statistics import median
from typing import NamedTuple

from . import store

_DELIMITERS = {".csv": ",;\t|", ".tsv": "\t", ".psv": "|"}
_NUMBER = re.compile(r"[-+(]?\s*[$€£¥]?\s*\d[\d.,\s]*[%$€£¥]?\)?")
_YEAR = re.compile(r"(?:19|20)\d\d")
_MISSING = frozenset(
    ("n/a", "na", "nan", "none", "null", "unknown", "tbd", "-", "--", "–", "—", "?")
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
    return [cell.strip() for cell in re.sub(r"^\| ", " | ", line).split(" | ")]


def _is_number(cell: str) -> bool:
    return bool(_NUMBER.fullmatch(cell)) and not _YEAR.fullmatch(cell)


class _Table(NamedTuple):
    start: int
    body: int
    heading: str
    names: list[str]
    width: int


def _heading(lines: list[str], delimiter: str | None) -> tuple[int, list[str], int] | None:
    rows = [_cells(line, delimiter) for line in lines]
    filled = [[i for i, cell in enumerate(row) if cell] for row in rows]
    # Titles and "Date | 2026" lines above a table are narrower than the table.
    wide = median([columns[-1] for columns in filled if len(columns) > 1] or [0])
    end = next(
        (n for n, cols in enumerate(filled, 1) if len(cols) > 1 and cols[-1] * 2 > wide), None
    )
    if end is None or any(map(_is_number, rows[end - 1])):
        return None
    names = rows[end - 1]
    for row in rows[end:]:
        # Another heading line fills columns to the right of a name and has numbers only below it.
        if any(map(_is_number, row)) or not any(
            cell and _is_number(value)
            for later in rows[end + 1 :]
            for cell, value in zip(row, later)
        ):
            break
        merged, group, fills = [], "", False
        for name, cell in zip_longest(names, row, fillvalue = ""):
            fills = fills or bool(group and cell and not name)
            group = name or group
            merged.append(f"{group} {cell}".strip() if cell else name)
        if not fills:
            break
        names, end = merged, end + 1
    return end, names, int(median([len(row) for row in rows[end:]] or [len(names)]))


def _shares_name(row: list[str], names: list[str]) -> bool:
    return any(cell and cell == name for cell, name in zip(row, names))


def _names_numbers(row: list[str], below: list[str], titled: bool) -> bool:
    named = [cell.lower() for cell, value in zip(row, below) if cell and _is_number(value)]
    years = [int(cell) for cell in named if _YEAR.fullmatch(cell)]
    if len(years) < 2 or any(abs(a - b) != 1 for a, b in pairwise(years)):
        # A count such as 2039 looks like a year; only years in a row are names.
        named = [cell for cell in named if not _YEAR.fullmatch(cell)]
    # One is enough under a title; elsewhere it can be a remark in a row of the same table.
    return (
        len(named) >= (1 if titled else 2)
        and len(set(named)) == len(named)
        and not any(cell in _MISSING or cell.startswith("#") for cell in named)
    )


class _Sheet:
    """A sheet's text up to the last passage found, as only that tells rows and tables apart."""

    def __init__(self, text: str, marks: str | None):
        self.tables: list[_Table] = []
        self.lines = text.split("\n")
        self.starts = [0, *accumulate(len(line) + 1 for line in self.lines)]
        # The first line with a mark decides: rows can hold more decimal commas than semicolons.
        marked = next((line for line in self.lines if set(line) & set(marks or "")), "")
        self.delimiter = marks and max(marks, key = marked.count)
        if not self._add_table(0):
            return
        self.broken = self._broken_lines()
        names, mark = self.tables[0].names, re.escape(self.delimiter or "|")
        # Splitting every row of a large sheet takes seconds, so lines with a plain number are skipped.
        end = rf" ?(?:{mark}|$)"
        cell = rf"(?! ?(?!(?:19|20)\d\d{end})\d[\d.]*+{end})[^{mark}\n]*+"
        worded = re.compile(rf"^{cell}(?:{mark}{cell})*+$", re.MULTILINE)
        for match in worded.finditer(text, self.tables[0].body):
            i = bisect_right(self.starts, match.start()) - 1
            row, above = self._row(i) or [], self._row(i - 1)
            if (
                match.start() < self.tables[-1].body
                or sum(map(bool, row)) < 2
                or any(map(_is_number, row))
            ):
                continue
            # Only a name it shares proves a heading; after other likely ones the names are unknown.
            if _shares_name(row, names) and self._add_table(i):
                names = self.tables[-1].names
            elif i + 1 < len(self.lines) and _names_numbers(
                row, self._row(i + 1) or [], above is not None and sum(map(bool, above)) < 2
            ):
                self.tables.append(_Table(self.starts[i], self.starts[i + 1], "", [], 0))

    def _broken_lines(self) -> set[int]:
        """The lines of CSV rows that take several, none of which is a row."""
        broken: set[int] = set()
        if self.delimiter and any('"' in line for line in self.lines):
            reader, end = csv.reader(self.lines, delimiter = self.delimiter), 0
            try:
                for _ in reader:
                    if reader.line_num > end + 1:
                        broken.update(range(end, reader.line_num))
                    end = reader.line_num
            except csv.Error:
                # A quote that is never closed takes in more than a field may hold.
                broken.update(range(end, len(self.lines)))
        return broken

    def _row(self, i: int) -> list[str] | None:
        return None if i in self.broken else _cells(self.lines[i], self.delimiter)

    def _add_table(self, first: int) -> bool:
        lines = self.lines[first : first + _HEADING_LINES]
        found = _heading(lines, self.delimiter)
        if found:
            end, names, width = found
            heading = "\n".join(lines[:end]).strip("\n")
            body = self.starts[first + end]
            self.tables.append(_Table(body - len(heading) - 1, body, heading, names, width))
        return bool(found)

    def table_at(self, offset: int) -> _Table:
        return self.tables[max(0, bisect_right(self.tables, offset, key = lambda t: t.start) - 1)]

    def cells_at(self, offset: int, line: str) -> list[str]:
        """The cells of a whole row; none for a part of one."""
        i = bisect_right(self.starts, offset) - 1
        if self.starts[i] != offset or i in self.broken:
            return []
        table, cells = self.table_at(offset), _cells(line, self.delimiter)
        if self.delimiter:
            return cells if len(cells) == len(table.names) else []
        # A line break in a cell leaves two short lines that make up one row.
        joined = len(cells)
        while joined < table.width and self.starts[i] > table.body:
            i -= 1
            joined += len(self._row(i)) - 1
            if joined == table.width:
                return []
        return cells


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
    for text, start in conn.execute(chunks, (*page, last)):
        if start is None:
            return None
        parts += "\n" * (start - length), text[max(0, length - start) :]
        length = max(length, start + len(text))
    sheet = _Sheet("".join(parts), marks)
    return sheet if sheet.tables else None


def _words(text: str) -> set[str]:
    return {term for token in store._TOKEN.findall(text.lower()) for term in store._terms(token)}


def _rows_meant(lines: dict[tuple, str], query: str) -> list[tuple]:
    asked = _words(query)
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
        # A row longer than a passage can be cut at a space.
        cut = not i and len(cells) < table.width
        if room <= 0 or cut or len(table.names) < 3 or sum(map(bool, cells)) < 3:
            continue
        named = zip_longest(table.names, cells, fillvalue = "")
        lines[i] = "; ".join(f"{name}: {cell}" if name else cell for name, cell in named if cell)
        room -= len(lines[i])

    out = dict(rows)
    for chunk_id, (sheet, lines) in passages.items():
        start = rows[chunk_id]["page_char_start"]
        table = sheet.table_at(start)
        if table.heading and table.start < start:
            lines = [table.heading[:_MAX_HEADING_CHARS], "...", *lines]
        out[chunk_id] = {**dict(rows[chunk_id]), "text": "\n".join(lines)}
    return out
