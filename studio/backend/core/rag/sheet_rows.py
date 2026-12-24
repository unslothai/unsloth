# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Gives sheet rows found by search their column names; only a sheet's first passage holds them."""

from __future__ import annotations

import csv
import os
import re
from collections import Counter
from itertools import zip_longest
from statistics import median

from . import store

_DELIMITERS = {".csv": ",;\t|", ".tsv": "\t", ".psv": "|"}
_NUMBER = re.compile(r"[-+(]?\s*[$€£¥]?\s*\d[\d.,\s]*[%$€£¥]?\)?")
_YEAR = re.compile(r"(?:19|20)\d\d")
_MAX_HEADING_CHARS = 800
_MAX_NAMED_CHARS = 3000


def _cells(line: str, delimiter: str | None) -> list[str]:
    if delimiter:
        return [cell.strip() for cell in next(csv.reader([line], delimiter = delimiter), [])]
    # Passages are stripped, so a row whose first cell is empty starts at the separator.
    return [cell.strip() for cell in re.sub(r"^\| ", " | ", line).split(" | ")]


def _is_number(cell: str) -> bool:
    return bool(_NUMBER.fullmatch(cell)) and not _YEAR.fullmatch(cell)


def _heading(filename: str, opening: str) -> tuple[list[str], list[str], str | None] | None:
    lines = opening.split("\n")
    marks = _DELIMITERS.get(os.path.splitext(filename.lower())[1])
    if not marks and not lines[0].startswith("Sheet: "):
        return None
    # The first line with a mark decides: rows can hold more decimal commas than semicolons.
    marked = next((line for line in lines if set(line) & set(marks or "")), "")
    delimiter = marks and max(marks, key = marked.count)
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
    return lines[:end], names, delimiter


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
    openings, passages = {}, {}
    for chunk_id, row in rows.items():
        page = (row["document_id"], row["source_page_index"])
        if page not in openings:
            first = conn.execute(
                "SELECT id, text FROM chunks WHERE document_id=? AND source_page_index IS ? "
                "ORDER BY chunk_index LIMIT 1",
                page,
            ).fetchone()
            heading = first and _heading(row["filename"] or "", first["text"])
            openings[page] = heading and (first["id"], *heading)
        if openings[page]:
            passages[chunk_id] = (*openings[page], row["text"].split("\n"))

    room = _MAX_NAMED_CHARS
    table_lines = {
        (chunk_id, i): line
        for chunk_id, (first_id, heading, *_, lines) in passages.items()
        for i, line in enumerate(lines)
        if chunk_id != first_id or i >= len(heading)
    }
    for chunk_id, i in _rows_meant(table_lines, query):
        _, _, names, delimiter, lines = passages[chunk_id]
        cells = _cells(lines[i], delimiter)
        # A row cut in two starts a passage with its second half, which has too few cells.
        cut = len(cells) != len(names) if delimiter else not i and len(cells) < len(names)
        if room <= 0 or cut or len(names) < 3 or sum(map(bool, cells)) < 3:
            continue
        named = zip_longest(names, cells, fillvalue = "")
        lines[i] = "; ".join(f"{name}: {cell}" if name else cell for name, cell in named if cell)
        room -= len(lines[i])

    out = dict(rows)
    for chunk_id, (first_id, heading, *_, lines) in passages.items():
        if chunk_id != first_id:
            lines = ["\n".join(heading)[:_MAX_HEADING_CHARS], "...", *lines]
        out[chunk_id] = {**dict(rows[chunk_id]), "text": "\n".join(lines)}
    return out
