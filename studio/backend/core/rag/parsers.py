# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Document parsing to list[Page]; PDFs keep per-page page_number, txt/md/docx/html give one page;
deps are lazy so importing never fails on a missing one."""

from __future__ import annotations

import calendar
import codecs
import contextlib
import functools
import io
import itertools
import logging
import math
import os
import posixpath
import re
import secrets
import struct
import sys
import threading
import traceback
import unicodedata
import zipfile
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from html.parser import HTMLParser

from . import config, pdf_worker

logger = logging.getLogger(__name__)

# PyMuPDF shares one MuPDF context between threads, so two calls at once can crash the process.
MUPDF_LOCK = threading.RLock()


def mupdf_serialized(fn):
    @functools.wraps(fn)
    def locked(*args, **kwargs):
        with MUPDF_LOCK:
            return fn(*args, **kwargs)

    return locked


def open_document(path: str):
    """Clear a failed open's frames: PyMuPDF 1.28 holds the file while the error lives; Windows blocks replacing it."""
    import pymupdf
    try:
        return pymupdf.open(path)
    except Exception as exc:
        for error in (exc, exc.__cause__):
            if error is not None:
                traceback.clear_frames(error.__traceback__)
        raise


def mupdf_isolated(failed = None, seconds: float | None = None):
    def isolate(fn):
        serialized = mupdf_serialized(fn)

        @functools.wraps(fn)
        def isolated(*args, **kwargs):
            if pdf_worker.here():
                return serialized(*args, **kwargs)
            try:
                return pdf_worker.call(isolated, args, kwargs, seconds)
            except pdf_worker.PdfStopped as exc:
                if failed is None:
                    raise
                logger.warning("%s: %s", fn.__name__, exc)
                return failed(*args)

        return isolated

    return isolate


def _without_stopped_pages(read, failed):
    skip: frozenset[int] = frozenset()
    while True:
        try:
            return read(skip)
        except pdf_worker.PdfStopped as exc:
            logger.warning("left out: %s", exc)
            if exc.page is None or exc.page in skip or len(skip) == 3:
                return failed
            skip |= {exc.page}


@dataclass(frozen = True)
class Page:
    """A unit of extracted text. ``page_number`` is 1-based (None if N/A)."""

    text: str
    page_number: int | None = None
    char_count: int = 0
    needs_ocr: bool = False


@dataclass(frozen = True)
class ParsedImage:
    image_bytes: bytes
    page_number: int | None
    xref: int
    full_page: bool = False
    tile_index: int | None = None
    tile_count: int = 0


def _page(text: str, page_number: int | None) -> Page:
    return Page(text = text, page_number = page_number, char_count = len(text))


_HTML_SKIP_TAGS = frozenset(("script", "style", "template"))
_HTML_BLOCK_TAGS = frozenset(
    "address article aside blockquote br caption center dd details dialog dir div dl dt"
    " fieldset figcaption figure footer form h1 h2 h3 h4 h5 h6 header hgroup hr legend li"
    " listing main menu nav ol optgroup option p plaintext pre search section summary table"
    " td text textarea th title tr ul xmp".split()
)
_HTML_PRE_TAGS = frozenset(("listing", "plaintext", "pre", "textarea", "xmp"))
_HTML_BOX_TAGS = frozenset(("button", "img", "select"))
# Firefox displays month and week as text, like unknown types.
_HTML_OTHER_INPUT_TYPES = frozenset(
    "button color file hidden image password range reset submit".split()
)
_HTML_DATE = r"([0-9]{4,})-(0[1-9]|1[0-2])-([0-9]{2})"
_HTML_TIME = r"(?:[01][0-9]|2[0-3]):[0-5][0-9](?::[0-5][0-9](?:\.[0-9]{1,3})?)?"
_HTML_INPUT_FORMS = {
    "number": re.compile(r"-?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"),
    "date": re.compile(_HTML_DATE),
    "time": re.compile(_HTML_TIME),
    "datetime-local": re.compile(f"{_HTML_DATE}[T ]{_HTML_TIME}"),
}
_HTML_ROW_GROUPS = frozenset(("thead", "tbody", "tfoot"))
_HTML_RAW_TEXT = frozenset("iframe noembed noframes plaintext textarea title xmp".split())
_HTML_LIST_TAGS = frozenset(("dir", "menu", "ol", "ul"))
_HTML_LIST_FORMATS = {
    "1": "decimal",
    "a": "lowerAlpha",
    "A": "upperAlpha",
    "i": "lowerRoman",
    "I": "upperRoman",
}
_HTML_TABLE_DEPTH = 32
_HTML_VOID_TAGS = frozenset(
    "area base br col embed hr img input link meta param source track wbr".split()
)
# Includes SVG/MathML integration points, whose HTML children keep their own scope.
_HTML_P_SCOPE = frozenset(
    "annotation-xml applet button caption desc foreignobject html marquee mi mn mo ms mtext"
    " object select table td template th title".split()
)
_HTML_TABLE_SCOPE = frozenset(("table", "template"))
_HTML_CELL_CLOSERS = frozenset(("td", "th", "tr")) | _HTML_ROW_GROUPS
# optional end tags: open element -> (start tags that end it, ancestors that stop the search)
_HTML_IMPLIED_END = {
    "p": (
        frozenset(
            "address article aside blockquote center dd details dialog dir div dl dt fieldset"
            " figcaption figure footer form h1 h2 h3 h4 h5 h6 header hgroup hr li listing main"
            " menu nav ol p pre search section summary table ul".split()
        ),
        _HTML_P_SCOPE,
    ),
    "li": (frozenset(("li",)), _HTML_LIST_TAGS | _HTML_P_SCOPE),
    "dt": (frozenset(("dt", "dd")), frozenset(("dl",)) | _HTML_P_SCOPE),
    "dd": (frozenset(("dt", "dd")), frozenset(("dl",)) | _HTML_P_SCOPE),
    "tr": (frozenset(("tr",)) | _HTML_ROW_GROUPS, _HTML_TABLE_SCOPE),
    "td": (_HTML_CELL_CLOSERS, _HTML_TABLE_SCOPE),
    "th": (_HTML_CELL_CLOSERS, _HTML_TABLE_SCOPE),
    "thead": (_HTML_ROW_GROUPS, _HTML_TABLE_SCOPE),
    "tbody": (_HTML_ROW_GROUPS, _HTML_TABLE_SCOPE),
    "tfoot": (_HTML_ROW_GROUPS, _HTML_TABLE_SCOPE),
    "caption": (
        frozenset(("caption", "col", "colgroup", "td", "th", "tr")) | _HTML_ROW_GROUPS,
        _HTML_TABLE_SCOPE,
    ),
    "option": (
        frozenset(("option", "optgroup", "hr")),
        frozenset(("select", "datalist", "template")),
    ),
}
_HTML_IMPLIED_BY = {
    tag: tuple(
        (name, scope) for name, (closers, scope) in _HTML_IMPLIED_END.items() if tag in closers
    )
    for tag in frozenset().union(*(closers for closers, _ in _HTML_IMPLIED_END.values()))
}
# other optional-end elements have no tracked end, so a hidden one would swallow the rest
_HTML_HIDDEN_IGNORED = frozenset("body colgroup head html optgroup rb rp rt rtc".split())
_HTML_PAGE_MARKER_TAGS = frozenset(("a", "div", "p", "span"))
_HTML_PAGE_LABEL_TAGS = frozenset(
    "a abbr b bdi bdo cite code del dfn em font i img ins kbd mark q s samp small span"
    " strong sub sup time u var wbr".split()
)
_HTML_PAGE_BREAK = {"epub:type": "pagebreak", "role": "doc-pagebreak"}
_HTML_PAGE_NUMBER = re.compile(r"(?:page\s+)?\d+", re.IGNORECASE)
# Not <canvas>: its fallback content shows when scripting is off.
_HTML_UNRENDERED = frozenset(("audio", "video"))
# MathML <semantics> draws its first child; later annotations are alternate encodings.
_MATH_ANNOTATIONS = frozenset(("annotation", "annotation-xml"))
# inside these, a MathML or SVG parent's children parse as HTML again
_MATH_HTML_POINTS = frozenset("foreignobject mi mn mo ms mtext".split())
_MATH_HTML_ENCODINGS = frozenset(("text/html", "application/xhtml+xml"))


class _HtmlPre(str):
    pass


class _HtmlTable:
    def __init__(
        self,
        sink: list,
        nested: bool = False,
    ) -> None:
        self.sink = sink
        self.nested = nested
        self.row: list[list | None] | None = None
        self.spans: list[int] = []


def _html_input_visible(kind: str, value: str) -> bool:
    pattern = _HTML_INPUT_FORMS.get(kind)
    if pattern is None:
        return kind not in _HTML_OTHER_INPUT_TYPES
    match = pattern.fullmatch(value)
    if not match:
        return False
    if kind == "number":
        return math.isfinite(float(value))
    if kind == "time":
        return True
    year, month, day = match.groups()
    # Leap years repeat every 400 years; don't parse an unbounded integer.
    last_day = calendar.monthrange(int(year[-4:]), int(month))[1]
    return bool(year.strip("0")) and 1 <= int(day) <= last_day


def _html_int(value) -> int | None:
    match = re.match(r"\s*([+-]?\d{1,18})(?!\d)", value or "")
    return int(match.group(1)) if match else None


def _html_span(attrs, name: str, limit: int) -> int:
    try:
        value = int(dict(attrs).get(name) or 1)
    except ValueError:
        return 1
    # rowspan="0" runs to the end of its row group
    return limit if value == 0 and name == "rowspan" else min(max(value, 1), limit)


def _html_hidden(tag: str, attrs) -> bool:
    # until-found stays searchable, so it is not hidden; CSS is not evaluated.
    for name, value in attrs:
        if name == "hidden":
            return (
                (value or "").lower() != "until-found"
                and tag not in _HTML_HIDDEN_IGNORED
                and "tabpanel" not in (dict(attrs).get("role") or "").lower().split()
            )
    return False


class _Stripper(HTMLParser):
    def __init__(self, span_budget: int = 0) -> None:
        super().__init__()
        self._skip = 0
        self._hidden_at: int | None = None
        self._open_tags: list[str] = []
        self._tag_positions: dict[str, list[int]] = {}
        # stack index of each open MathML <semantics> -> whether its first child has started
        self._semantics_started: dict[int, bool] = {}
        self._html_annotation_positions: list[int] = []
        self._pre = 0
        self._templates: list[bool] = []
        self._line: list[str] = []
        self._page_marker: tuple[int, list[str], int] | None = None
        self.out: list[str] = []
        self._tables: list[_HtmlTable] = []
        self._span_budget = span_budget
        self._deep = 0
        self._lists: list[tuple[str, dict | None, list]] = []
        self._open_lists: dict[str, int] = {}
        self.labels: list[str] = []
        self.nonce = secrets.token_hex(4)
        self._label: str | None = None
        self._sups: list[list] = []
        self._anchor: tuple[int, list[str], int] | None = None

    def _in_table(self) -> bool:
        return bool(self._tables) and not self._skip and not self._deep

    def _end_cell(self) -> None:
        if self.out is not self._tables[-1].sink:
            self._emit_label()
        self._flush()
        self.out = self._tables[-1].sink

    def _end_row(self) -> None:
        self._end_cell()
        table = self._tables[-1]
        row, table.row = table.row, None
        if row is None:
            return
        missing = max(len(table.spans) - len(row), 0)
        for col in range(len(row), len(table.spans)):
            table.spans[col] = max(table.spans[col] - 1, 0)
        self._span_budget -= missing
        if self._span_budget < 0:
            table.spans.clear()
        else:
            row.extend([None] * missing)
        while table.spans and not table.spans[-1]:
            table.spans.pop()
        if len(row) == 1:
            table.sink.extend(line for line in row[0] or () if line is not None)
            return
        cells: list[str] = []
        below: list[str] = []
        for cell in row:
            lines = cell or []
            parent: list[str] = []
            in_nested = False
            for line in lines:
                if line is None:
                    in_nested = not in_nested
                elif in_nested:
                    below.append(line)
                else:
                    parent.append(line)
            parts: list[str] = []
            previous_pre = False
            for line in parent:
                is_pre = isinstance(line, _HtmlPre)
                if parts:
                    parts.append("\n" if previous_pre or is_pre else " ")
                parts.append(str(line) if is_pre else " ".join(line.split()))
                previous_pre = is_pre
            cells.append("".join(parts))
        if any(cells):
            table.sink.append(" | ".join(cells))
        table.sink.extend(below)

    def _start_cell(self, attrs) -> None:
        self._end_cell()
        table = self._tables[-1]
        if table.row is None:
            table.row = []
        row, spans = table.row, table.spans
        start = len(row)
        while len(row) < len(spans) and spans[len(row)]:
            spans[len(row)] -= 1
            row.append(None)
        self._flush()
        cell: list[str] = []
        rowspan = _html_span(attrs, "rowspan", 65534)
        colspan = _html_span(attrs, "colspan", 1000)
        # Each spanned slot adds an empty field; stop when fields outnumber input characters.
        self._span_budget -= len(row) - start + colspan - 1
        if self._span_budget < 0:
            rowspan = colspan = 1
            spans[:] = [0] * len(spans)
        for i in range(colspan):
            if len(row) < len(spans):
                spans[len(row)] = rowspan - 1
            else:
                spans.append(rowspan - 1)
            row.append(None if i else cell)
        self.out = cell

    def _end_list(self) -> str:
        tag, attrs, items = self._lists.pop()
        self._open_lists[tag] -= 1
        if attrs is not None:
            backwards = "reversed" in attrs
            number = _html_int(attrs.get("start"))
            if number is None:
                number = len(items) if backwards else 1
            kind = _HTML_LIST_FORMATS.get(attrs.get("type") or "")
            for index, value, item_kind in items:
                number = number if value is None else value
                item_format = _HTML_LIST_FORMATS.get(item_kind or "", kind)
                self.labels[index] = _list_number(number, item_format) + "."
                number += -1 if backwards else 1
        return tag

    def _emit_label(self) -> None:
        if self._label:
            self._flush()
            self._line.append(self._label)
            self._label = None
            self._flush()

    def _flush(self) -> None:
        text = "".join(self._line)
        self._line = []
        # whitespace inside <pre>/<textarea> is content; elsewhere it is layout
        text = text.strip("\n") if self._pre else " ".join(text.split())
        if text.strip():
            self.out.append(_HtmlPre(text) if self._pre else text)

    def _mathml_start(self) -> int | None:
        math = self._tag_positions.get("math")
        if not math:
            return None
        boundary = max(
            (
                positions[-1]
                for point in _MATH_HTML_POINTS
                if (positions := self._tag_positions.get(point))
            ),
            default = -1,
        )
        if self._html_annotation_positions:
            boundary = max(boundary, self._html_annotation_positions[-1])
        return math[bisect_right(math, boundary)] if math[-1] > boundary else None

    def _track_mathml(self, tag: str, attrs, index: int) -> None:
        if tag == "semantics" and self._mathml_start() is not None:
            self._semantics_started[index] = False
        elif (
            tag == "annotation-xml"
            and (dict(attrs).get("encoding") or "").lower() in _MATH_HTML_ENCODINGS
            and self._mathml_start() is not None
        ):
            self._html_annotation_positions.append(index)

    def _pop_tags(self, index: int) -> None:
        while len(self._open_tags) > index:
            tag = self._open_tags.pop()
            self._tag_positions[tag].pop()
            if self._semantics_started and tag == "semantics":
                self._semantics_started.pop(len(self._open_tags), None)
        while self._html_annotation_positions and self._html_annotation_positions[-1] >= index:
            self._html_annotation_positions.pop()
        if self._page_marker is not None and self._page_marker[0] >= index:
            self._page_marker = None
        if self._hidden_at is not None and self._hidden_at >= index:
            self._hidden_at = None

    def _close_implied(self, tag: str, preserve_boundary: bool) -> None:
        implied = _HTML_IMPLIED_BY.get(tag)
        if not implied:
            return
        index = len(self._open_tags)
        for name, barriers in implied:
            positions = self._tag_positions.get(name)
            if positions and positions[-1] < index:
                barrier = max(
                    (self._tag_positions[b][-1] for b in barriers if self._tag_positions.get(b)),
                    default = -1,
                )
                if positions[-1] > barrier:
                    index = positions[-1]
        if index == len(self._open_tags):
            return
        if preserve_boundary and (self._hidden_at is None or index < self._hidden_at):
            self.handle_endtag(self._open_tags[index], explicit = False)
        else:
            self._pop_tags(index)

    def handle_starttag(self, tag, attrs):
        if self._tag_positions.get("math") and not self._skip:
            from ..inference._html_to_md import _FOREIGN_HTML_BREAKOUT_START_TAGS
            if (
                tag in _FOREIGN_HTML_BREAKOUT_START_TAGS
                or (tag == "font" and any(n in ("color", "face", "size") for n, _ in attrs))
            ) and not any(self._tag_positions.get(raw) for raw in _HTML_RAW_TEXT):
                start = self._mathml_start()
                if start is not None:
                    # leaving foreign content closes all MathML up to the HTML integration point
                    self._pop_tags(start)
        in_ruby = tag in ("rb", "rp", "rt", "rtc") and bool(self._tag_positions.get("ruby"))
        if in_ruby:
            closes = ("rb", "rp", "rt", "rtc") if tag in ("rb", "rtc") else ("rb", "rp", "rt")
            while self._open_tags[-1] in closes:
                self._pop_tags(len(self._open_tags) - 1)
        alternate = False
        if self._semantics_started:
            parent = len(self._open_tags) - 1
            if parent in self._semantics_started:
                alternate = tag in _MATH_ANNOTATIONS and self._semantics_started[parent]
                self._semantics_started[parent] = True
        # Markup inside raw text is literal, even where older HTMLParsers parse it.
        hidden = (
            _html_hidden(tag, attrs)
            or (in_ruby and tag != "rb")
            or tag in _HTML_UNRENDERED
            or alternate
        ) and not any(self._tag_positions.get(raw) for raw in _HTML_RAW_TEXT)
        self._close_implied(tag, self._hidden_at is not None or hidden)
        if tag not in _HTML_VOID_TAGS:
            index = len(self._open_tags)
            self._tag_positions.setdefault(tag, []).append(index)
            self._open_tags.append(tag)
            if tag in _MATH_ANNOTATIONS or tag == "semantics":
                self._track_mathml(tag, attrs, index)
            if hidden and self._hidden_at is None:
                self._hidden_at = index
        if self._page_marker is not None:
            # a browser ends an open <a> at the next <a>, even a hidden one
            nested_link = tag == "a" and len(self._tag_positions["a"]) > 1
            if tag not in _HTML_PAGE_LABEL_TAGS or nested_link:
                self._page_marker = None
        if self._hidden_at is not None or hidden:
            if tag in _HTML_RAW_TEXT:
                # older HTMLParser versions parse these as markup, so hidden tags inside could end the scope
                self.set_cdata_mode(tag)
            return
        if tag == "template":
            # declarative shadow roots render; other templates are inert
            inert = (dict(attrs).get("shadowrootmode") or "").lower() not in ("open", "closed")
            self._templates.append(inert)
            self._skip += inert
        elif tag in _HTML_SKIP_TAGS:
            self._skip += 1
        elif tag in ("td", "th") and self._in_table():
            self._start_cell(attrs)
        elif tag == "tr" and self._in_table():
            self._end_row()
            self._flush()
            self._tables[-1].row = []
        elif tag in _HTML_ROW_GROUPS and self._in_table():
            self._end_row()
            self._tables[-1].spans = []
        elif tag in _HTML_BLOCK_TAGS and not self._skip:
            self._flush()
            # Nested tables copy lines into parents, so too-deep ones read as plain blocks.
            if tag == "table" and (self._deep or len(self._tables) >= _HTML_TABLE_DEPTH):
                self._deep += 1
            elif tag == "table":
                nested = bool(self._tables and self.out is not self._tables[-1].sink)
                if nested:
                    self.out.append(None)
                self._tables.append(_HtmlTable(self.out, nested))
            if tag in _HTML_PRE_TAGS:
                self._pre += 1
            if tag in _HTML_LIST_TAGS or tag == "li":
                self._emit_label()
            if tag in _HTML_LIST_TAGS:
                self._lists.append((tag, dict(attrs) if tag == "ol" else None, []))
                self._open_lists[tag] = self._open_lists.get(tag, 0) + 1
            elif tag == "li" and self._lists and self._lists[-1][1] is not None:
                attrs = dict(attrs)
                item = (len(self.labels), _html_int(attrs.get("value")), attrs.get("type"))
                self._lists[-1][2].append(item)
                self._label = f"\ue000{self.nonce}.{len(self.labels)}\ue001 "
                self.labels.append("")
        elif tag == "input" and not self._skip:
            # HTML keeps the first occurrence of a duplicate attribute.
            input_attrs = dict(reversed(attrs))
            input_type = (input_attrs.get("type") or "text").lower()
            if input_type in ("checkbox", "radio"):
                self.handle_data(" ☒ " if "checked" in input_attrs else " ☐ ")
            elif (value := input_attrs.get("value")) and _html_input_visible(input_type, value):
                value = value.replace("\r", "").replace("\n", "")
                self.handle_data(f" {value} ")
            elif not self._pre:
                self._line.append(" ")
        elif tag in _HTML_BOX_TAGS and not self._skip and not self._pre:
            self._line.append(" ")
        elif tag == "tspan" and not self._skip and any(k in ("x", "y") for k, _ in attrs):
            # Absolute x/y starts a separate SVG text label or line.
            self._flush()
        elif tag == "sup" and not self._skip:
            from ..inference._html_to_md import _MAX_SUP_DEPTH, _note_reference

            while self._sups and self._sups[-1][0] >= index:
                self._sups.pop()
            # A footnote link around or inside the sup makes it a reference.
            anchor = self._anchor
            linked = (
                anchor is not None
                and anchor[0] in self._tag_positions.get("a", ())
                and anchor[1] is self._line
                and anchor[2] == len(self._line)
            )
            if len(self._sups) < _MAX_SUP_DEPTH and not linked and not _note_reference(dict(attrs)):
                self._sups.append([index, self._line, len(self._line), False])
        elif tag == "a" and not self._skip:
            self._anchor = (index, self._line, len(self._line))
            for sup in self._sups:
                sup[3] = True
        if self._page_marker is None and tag in _HTML_PAGE_MARKER_TAGS and attrs and not self._skip:
            for name, value in attrs:
                if value and name in _HTML_PAGE_BREAK and _HTML_PAGE_BREAK[name] in value.split():
                    if not (
                        self._tag_positions.get("plaintext")
                        or any(self._tag_positions.get(raw) for raw in _HTML_RAW_TEXT)
                    ):
                        self._page_marker = (index, self._line, len(self._line))
                    break

    def handle_startendtag(self, tag, attrs):
        self.handle_starttag(tag, attrs)
        if tag in _HTML_RAW_TEXT:
            self.clear_cdata_mode()
        # no synthesized </br> or </input> end for a hidden void element
        if tag not in _HTML_VOID_TAGS or not _html_hidden(tag, attrs):
            self.handle_endtag(tag)

    def handle_endtag(
        self,
        tag,
        *,
        explicit = True,
    ):
        positions = self._tag_positions.get(tag)
        if positions:
            index = positions[-1]
            muted = self._hidden_at is not None and index >= self._hidden_at
            if explicit and (marker := self._page_marker) is not None and marker[0] == index:
                self._drop_page_number(marker[1], marker[2])
            self._pop_tags(index)
            if muted:
                return
            if tag == "sup":
                self._end_sup(index)
        elif self._hidden_at is not None:
            return
        if tag == "template":
            if self._templates and self._templates.pop() and self._skip:
                self._skip -= 1
        elif tag in _HTML_SKIP_TAGS:
            if self._skip:
                self._skip -= 1
        elif tag in ("td", "th") and self._in_table():
            self._end_cell()
        elif tag in _HTML_ROW_GROUPS and self._in_table():
            self._end_row()
            self._tables[-1].spans = []
        elif tag in ("tr", "table") and self._in_table():
            self._end_row()
            if tag == "table":
                table = self._tables.pop()
                if table.nested:
                    self.out.append(None)
            self._flush()
        elif tag in _HTML_BLOCK_TAGS and not self._skip:
            self._flush()
            if tag == "table" and self._deep:
                self._deep -= 1
            if tag in _HTML_PRE_TAGS and self._pre:
                self._pre -= 1
            if self._open_lists.get(tag):
                self._emit_label()
                while self._end_list() != tag:
                    pass
        elif tag in _HTML_BOX_TAGS and not self._skip and not self._pre:
            self._line.append(" ")

    def _end_sup(self, index: int) -> None:
        from ..inference._html_to_md import _raise_superscript
        while self._sups and self._sups[-1][0] > index:
            self._sups.pop()
        if self._sups and self._sups[-1][0] == index:
            _, line, start, linked = self._sups.pop()
            if line is self._line and not linked:
                _raise_superscript(line, start)

    def _drop_page_number(self, line: list[str], start: int) -> None:
        if line is not self._line:
            return
        text = "".join(line[start:])
        if _HTML_PAGE_NUMBER.fullmatch(text.strip()):
            # Whitespace in the marker may be the only separator between words.
            line[start:] = [text[: len(text) - len(text.lstrip())] + text[len(text.rstrip()) :]]

    def handle_data(self, data):
        if not self._skip and self._hidden_at is None:
            if self._label and data.strip():
                self._line.append(self._label)
                self._label = None
                if self._page_marker is not None and self._page_marker[1] is self._line:
                    self._page_marker = (self._page_marker[0], self._line, len(self._line))
            self._line.append(data)

    def close(self):
        super().close()
        while self._tables:
            self._end_row()
            table = self._tables.pop()
            if table.nested:
                self.out.append(None)
        self._emit_label()
        self._flush()
        while self._lists:
            self._end_list()


def _html(raw: str) -> list[Page]:
    from ..inference._html_to_md import _place_streamed_parts

    raw = _place_streamed_parts(raw)
    parser = _Stripper(len(raw))
    parser.feed(raw)
    parser.close()
    label = re.compile(f"\ue000{parser.nonce}\\.(\\d+)\ue001")
    text = label.sub(lambda match: parser.labels[int(match.group(1))], "\n".join(parser.out))
    return [_page(text, 1)]


# pymupdf4llm can corrupt RTL/Indic glyphs; thresholds from unslothai/unsloth#5351.
_SHAPED_PRESENTATION_FORMS = re.compile("[\ufb1d-\ufdff\ufe70-\ufefc]")
_PDF_FALLBACK_MIN_BAD_GLYPHS = 5
_PDF_FALLBACK_BAD_GLYPH_RATIO = 0.0005
_PDF_INCOMPLETE_RATIO = 0.75
_PDF_INCOMPLETE_MIN_LETTERS = 200


def _markdown_corrupted(text: str) -> bool:
    """The floor and ratio keep one legitimate shaped glyph from forcing the fallback."""
    if not text:
        return False
    threshold = max(_PDF_FALLBACK_MIN_BAD_GLYPHS, _PDF_FALLBACK_BAD_GLYPH_RATIO * len(text))
    shaped = len(_SHAPED_PRESENTATION_FORMS.findall(text))
    return shaped > threshold or text.count("\ufffd") > threshold


def _markdown_incomplete(markdown: str, plain: str) -> bool:
    """Catches heavy-RTL pages pymupdf4llm silently drops without shaped glyphs."""
    plain_letters = sum(1 for c in plain if c.isalnum())
    if plain_letters < _PDF_INCOMPLETE_MIN_LETTERS:
        return False
    markdown_letters = sum(1 for c in markdown if c.isalnum())
    return markdown_letters < _PDF_INCOMPLETE_RATIO * plain_letters


# A logo stays far below this pixel count, a 300 dpi scan far above.
_SCAN_IMAGE_MIN_PIXELS = 1_000_000


def _image_covers_a_corner(doc, number: int) -> bool:
    """pymupdf4llm's render of a scan-sized image in a sampled corner holds the GIL."""
    try:
        import pymupdf

        page = doc[number]
        r = page.rect
        # 1pt slack: the render clip rounds outward to whole pixels.
        corners = [
            pymupdf.Rect(x - 1, y - 1, x + 11, y + 11)
            for x in (r.x0, r.x1 - 10)
            for y in (r.y0, r.y1 - 10)
        ]
        # Image boxes are unrotated; the probe clips page.rect, which is rotated.
        boxes = [
            pymupdf.Rect(info["bbox"]) * page.rotation_matrix
            for info in page.get_image_info()
            if info["width"] * info["height"] >= _SCAN_IMAGE_MIN_PIXELS
        ]
    except Exception:
        return False
    return any(box.intersects(corner) for box in boxes for corner in corners)


# PyMuPDF releases _no_lined_table_possible was checked against for lines_strict.
_TABLE_GUARD_PYMUPDF = ("1.27.2.3", "1.28.2")
_TABLE_SNAP = 3  # pymupdf.table.DEFAULT_SNAP_TOLERANCE
_TABLE_GUARD_MAX_RECTS = 1000


def _table_guard_enabled(pymupdf4llm) -> bool:
    try:
        import inspect

        import pymupdf

        to_markdown = pymupdf4llm.to_markdown
        params = inspect.signature(to_markdown).parameters
        return (
            to_markdown.__module__ == "pymupdf4llm.helpers.pymupdf_rag"
            and params["table_strategy"].default == "lines_strict"
            and "hdr_info" in params
            and pymupdf.__version__ in _TABLE_GUARD_PYMUPDF
            and getattr(pymupdf, "_get_layout", None) is None
        )
    except Exception:
        return False


def _reads_pages_apart() -> bool:
    """Only checked releases: a page's Markdown needs the file's font sizes, but no other page's."""
    try:
        import pymupdf4llm
        return pymupdf4llm.VERSION == _DRAWINGS_PYMUPDF4LLM and _table_guard_enabled(pymupdf4llm)
    except Exception:
        return False


def _graphics_bboxes(rects: list) -> list:
    """make_edges' clean_graphics clusters (before its has-text check), copied verbatim."""
    import pymupdf

    snap_x = snap_y = _TABLE_SNAP

    def are_neighbors(r1, r2):
        if (
            r2.x0 - snap_x <= r1.x0 <= r2.x1 + snap_x or r2.x0 - snap_x <= r1.x1 <= r2.x1 + snap_x
        ) and (
            r2.y0 - snap_y <= r1.y0 <= r2.y1 + snap_y or r2.y0 - snap_y <= r1.y1 <= r2.y1 + snap_y
        ):
            return True
        if (
            r1.x0 - snap_x <= r2.x0 <= r1.x1 + snap_x or r1.x0 - snap_x <= r2.x1 <= r1.x1 + snap_x
        ) and (
            r1.y0 - snap_y <= r2.y0 <= r1.y1 + snap_y or r1.y0 - snap_y <= r2.y1 <= r1.y1 + snap_y
        ):
            return True
        return False

    prects = sorted(set(pymupdf.Rect(r) for r in rects), key = lambda r: (r.y1, r.x0))
    boxes = []
    while prects:
        prect0 = prects[0]
        repeat = True
        while repeat:
            repeat = False
            for i in range(len(prects) - 1, 0, -1):
                if are_neighbors(prect0, prects[i]):
                    prect0 |= prects[i].tl
                    prect0 |= prects[i].br
                    del prects[i]
                    repeat = True
        boxes.append(prect0)
        del prects[0]
    return boxes


def _drawn_edges(item) -> list[tuple]:
    if item[0] == "l":
        return [item[1:3]]
    if item[0] == "re":
        x0, y0, x1, y1 = item[1]
        ul, ur, ll, lr = (x0, y0), (x1, y0), (x0, y1), (x1, y1)
    elif item[0] == "qu":
        ul, ur, ll, lr = item[1]
    else:
        return []
    return [(ul, ll), (ll, lr), (lr, ur), (ur, ul)]


def _no_lined_table_possible(page) -> bool:
    """Must stay an upper bound: lines_strict needs 3+ vertical and 3+ horizontal edges for a 2x2 table."""
    if page.rotation != 0:
        return False
    v = h = 0

    def line(a, b):
        nonlocal v, h
        if abs(b[1] - a[1]) >= 1:
            v += 1
        if abs(b[0] - a[0]) >= 1:
            h += 1

    rects = []
    for path in page.get_cdrawings():
        x0, y0, x1, y1 = path["rect"]
        if path["type"] == "f" and x1 - x0 > _TABLE_SNAP and y1 - y0 > _TABLE_SNAP:
            continue
        rects.append(path["rect"])
        items = path["items"]
        for item in items:
            for a, b in _drawn_edges(item):
                line(a, b)
        if path.get("closePath", True) and items and items[0][0] == "l" and items[-1][0] == "l":
            line(items[-1][2], items[0][1])
        if v >= 3 and h >= 3:
            return False
    if len(rects) > _TABLE_GUARD_MAX_RECTS:
        return False
    for box in _graphics_bboxes(rects):
        if box.y1 - box.y0 >= 1:
            v += 2
        if box.x1 - box.x0 >= 1:
            h += 2
    return v < 3 or h < 3


def _skips_table_search(doc, number: int) -> bool:
    try:
        return _no_lined_table_possible(doc[number])
    except Exception:  # noqa: BLE001 - an unreadable page keeps the full table search
        return False


def _pdf_markdown_skipping_tables(pymupdf4llm, doc, indices, calls, kwargs) -> list | None:
    # Bake as to_markdown would, so the guard sees the same page.
    if doc.is_form_pdf or (doc.is_pdf and doc.has_annots()):
        doc.bake()
    by_page = {}
    for group, detect in calls:
        if not group:
            continue
        headers = pymupdf4llm.IdentifyHeaders(doc)
        skip = {i for i in group if _skips_table_search(doc, i)}
        for part_pages, extra in (
            ([i for i in group if i not in skip], {}),
            ([i for i in group if i in skip], {"table_strategy": None}),
        ):
            if not part_pages:
                continue
            part = pymupdf4llm.to_markdown(
                doc,
                pages = part_pages,
                hdr_info = headers,
                detect_bg_color = detect,
                **extra,
                **kwargs,
            )
            if not isinstance(part, list) or len(part) != len(part_pages):
                return None
            by_page.update(zip(part_pages, part))
    return [by_page[i] for i in indices]


# The pymupdf4llm release _text_on_drawings_kept was checked against.
_DRAWINGS_PYMUPDF4LLM = "0.3.4"


# pymupdf4llm takes close shapes, like highlights, for a picture and drops their text.
@contextlib.contextmanager
def _text_on_drawings_kept():
    try:
        from pymupdf4llm import VERSION
        from pymupdf4llm.helpers import pymupdf_rag
    except Exception:
        VERSION = None
    if VERSION != _DRAWINGS_PYMUPDF4LLM:
        yield
        return
    is_significant = pymupdf_rag.is_significant
    pymupdf_rag.is_significant = lambda box, paths: False
    try:
        yield
    finally:
        pymupdf_rag.is_significant = is_significant


# Table finding takes seconds per 10,000 drawings; pages over this are read without tables.
_MAX_PAGE_DRAWINGS = 100_000


def _too_many_drawings(doc, number: int) -> bool:
    try:
        drawings = sum("path" in entry[0] for entry in doc[number].get_bboxlog())
    except Exception:  # noqa: BLE001 - an unreadable page is reported by its reader
        return False
    if drawings > _MAX_PAGE_DRAWINGS:
        logger.warning("Page %d has %d drawings: read without tables", number + 1, drawings)
    return drawings > _MAX_PAGE_DRAWINGS


@_text_on_drawings_kept()
def _pdf_markdown(
    doc,
    pages: range | None = None,
    plain: frozenset[int] = frozenset(),
) -> list[str] | None:
    """None when unavailable or misaligned; the caller then uses plain PyMuPDF text."""
    try:
        import pymupdf4llm
    except Exception:
        return None
    try:
        kwargs = {"page_chunks": True, "show_progress": False, "ignore_images": True}
        wanted = list(range(doc.page_count) if pages is None else pages)
        indices = [i for i in wanted if i + 1 not in plain and not _too_many_drawings(doc, i)]
        if len(indices) < len(wanted):
            pages = indices
        if not indices:
            return [""] * len(wanted)
        scans = {i for i in indices if _image_covers_a_corner(doc, i)}
        if _table_guard_enabled(pymupdf4llm):
            calls = [(indices, True)]
            if scans:
                calls = [
                    ([i for i in indices if i not in scans], True),
                    ([i for i in indices if i in scans], False),
                ]
            chunks = _pdf_markdown_skipping_tables(pymupdf4llm, doc, indices, calls, kwargs)
            if chunks is None:
                return None
        elif not scans:
            if pages is not None:
                kwargs["pages"] = indices
            chunks = pymupdf4llm.to_markdown(doc, **kwargs)
        else:
            # Each call builds headers from the whole baked document, so heading levels agree.
            by_page = {}
            for group, detect in (
                ([i for i in indices if i not in scans], True),
                ([i for i in indices if i in scans], False),
            ):
                if not group:
                    continue
                part = pymupdf4llm.to_markdown(doc, pages = group, detect_bg_color = detect, **kwargs)
                if not isinstance(part, list) or len(part) != len(group):
                    return None
                by_page.update(zip(group, part))
            chunks = [by_page[i] for i in indices]
    except Exception:  # noqa: BLE001 - never let Markdown extraction break ingestion
        logger.warning("pymupdf4llm extraction failed; using plain text", exc_info = True)
        return None
    if not isinstance(chunks, list) or len(chunks) != len(indices):
        return None
    texts = {i: str(c.get("text") or "") for i, c in zip(indices, chunks)}
    return [texts.get(i, "") for i in wanted]


def _pdf_form_field_lines(page) -> list[str]:
    import pymupdf

    try:
        widgets = list(page.widgets())
    except Exception as exc:  # noqa: BLE001 - a malformed field must not fail the whole PDF
        logger.warning("skipping form fields on PDF page %d: %s", page.number + 1, exc)
        return []
    tooltip_owners: dict[str, set[str]] = {}
    for widget in widgets:
        tooltip = " ".join((widget.field_label or "").split())
        tooltip_owners.setdefault(tooltip, set()).add(widget.field_name)
    fields = {}
    for widget in widgets:
        shown = dict(c for c in widget.choice_values or [] if isinstance(c, (list, tuple)))
        value = widget.field_value
        value = ", ".join(
            shown.get(part, part)
            for part in (value if isinstance(value, list) else [value])
            if isinstance(part, str)
        )
        radio = widget.field_type == pymupdf.PDF_WIDGET_TYPE_RADIOBUTTON
        # Kids of one field share /V; the widget's own /AS says which is ticked.
        unchecked = (radio or widget.field_type == pymupdf.PDF_WIDGET_TYPE_CHECKBOX) and (
            value == "Off" or page.parent.xref_get_key(widget.xref, "AS") == ("name", "/Off")
        )
        password = (
            widget.field_type == pymupdf.PDF_WIDGET_TYPE_TEXT
            and widget.field_flags & pymupdf.PDF_TX_FIELD_IS_PASSWORD
        )
        _, flags = page.parent.xref_get_key(widget.xref, "F")
        hidden = widget.field_display in (1, 3) or (
            flags.isdigit() and int(flags) & pymupdf.PDF_ANNOT_IS_INVISIBLE
        )
        if not widget.field_name or not value.strip() or unchecked or password or hidden:
            continue
        # A radio widget's /TU tooltip names one option, not the group's value.
        tooltip = "" if radio else " ".join((widget.field_label or "").split())
        label = tooltip or widget.field_name
        if tooltip and len(tooltip_owners[tooltip]) > 1:
            label = f"{tooltip} ({widget.field_name})"
        fields[widget.field_name] = f"{label}: {value}"
    return list(fields.values())


# Chrome draws a right-to-left line from left to right. MuPDF then puts the letters of each word in reading
# order but not the words (reverse_bidi_line in its stext-device.c; pymupdf/PyMuPDF#5296, no flag for it).
_RTL_WORD = re.compile(
    "[\u0590-\u08ff\ufb1d-\ufdff\ufe70-\ufefc\U00010800-\U00010fff\U0001e800-\U0001efff]+"
)
_BRACKETS = str.maketrans("()[]{}<>«»‹›", ")(][}{><»«›‹")
# These patterns run on a line whose right-to-left letters are all written as alef.
_ALEF = "\u05d0"
_LTR_LETTER = rf"[^\W\d_{_ALEF}]"
# After Arabic letters a sign or a dash is not part of a number (UAX #9, rules W2 and W4).
_HEBREW_NUMBER = r"[-+\u2212±#$€£₪]?\d+(?:[-+\u2212±.,:/°′\u00a0\u066b\u066c]\d+)*[%٪‰°′″]*"
_ARABIC_NUMBER = r"\d+(?:[.,:/\u00a0\u066b\u066c]\d+)*"
_PHRASE_CHAR = rf"(?:(?!\s[,;\u060c]\S)[^{_ALEF}])"
_IN_PHRASE = f"{_PHRASE_CHAR}*"
# Bounded, or a long row of dots is read again from each of them.
_LETTER_AHEAD = rf"(?={_PHRASE_CHAR}{{0,200}}?{_LTR_LETTER})"
_HEBREW_PIECES, _ARABIC_PIECES = (
    re.compile(
        rf"{_LETTER_AHEAD}(?:{number}|{_LTR_LETTER})"
        rf"(?:{_IN_PHRASE}(?:{number}|{_LTR_LETTER}))?|{number}|.",
        re.DOTALL,
    )
    for number in (_HEBREW_NUMBER, _ARABIC_NUMBER)
)
_CLOSING = re.compile(r"[^\w\s()\[\]{}]*[)\]}]")
_RTL_WORDS = re.compile(rf"{_ALEF}(?:(?:(?![,;]\s|{_LTR_LETTER}).)*{_ALEF})?", re.DOTALL)


@dataclass(slots = True)
class _Glyph:
    text: str
    left: float
    right: float
    size: float
    added: bool = False  # a space MuPDF put into a gap

    @property
    def thin(self) -> bool:
        return self.right - self.left < 0.01 * self.size

    @property
    def middle(self) -> float:
        return (self.left + self.right) / 2

    @property
    def bidi(self) -> str:
        if "\ufc5e" <= self.text[0] <= "\ufc63" or "\ufe70" <= self.text[0] <= "\ufe7f":
            return "NSM"  # vowel marks with a code of their own, listed as letters
        return unicodedata.bidirectional(self.text[0])

    @property
    def rtl(self) -> bool:
        return self.bidi in ("R", "AL")


def _stands_after(left: _Glyph, right: _Glyph) -> bool:
    return right.left > left.right - 0.1 * right.size


def _rtl_glyphs(line: dict) -> list[_Glyph]:
    dx, dy = line["dir"]
    chars = []
    for span in line["spans"]:
        for char in span["chars"]:
            x0, y0, x1, y1 = char["bbox"]
            left, right = sorted((x0 * dx + y0 * dy, x1 * dx + y1 * dy))
            added = bool(char.get("synthetic"))
            chars.append(_Glyph(char["c"], left, right, span["size"] or 1, added))

    def at_edge(char: _Glyph, after: _Glyph) -> bool:
        return abs(char.left - after.right) < 0.02 * char.size

    # Chrome's /ActualText swaps the names of a vowel mark's glyph and its letter's glyph.
    named = any(char.bidi == "NSM" and not char.thin for char in chars)
    # The other characters of a ligature (lam-alef) have no width and stand at its right edge; MuPDF
    # turned them around as well. Nastaliq fonts have letters without a width, which stand anywhere.
    ligatures = named or all(
        at_edge(char, after)
        for char, after in zip(chars, chars[1:])
        if char.rtl and char.thin and after.bidi != "NSM"
    )

    glyphs: list[_Glyph] = []
    strays: list[tuple[_Glyph, int]] = []

    def attach(rest: list[_Glyph]) -> None:
        for char in rest:
            mark = char.bidi == "NSM"
            if glyphs and glyphs[-1].rtl and (mark or at_edge(char, glyphs[-1])):
                glyphs[-1].text += char.text
            elif mark:
                strays.append((char, len(glyphs)))
            else:
                glyphs.append(char)

    thin: list[_Glyph] = []
    index = 0
    while index < len(chars):
        char = chars[index]
        index += 1
        mark = char.bidi == "NSM"
        if char.thin and (mark or char.rtl):
            thin.append(char)
            continue
        start = len(thin)
        if mark or (char.rtl and ligatures):
            while start and at_edge(thin[start - 1], char):
                start -= 1
        if mark:
            near = [c for c in thin[-1:] + chars[index : index + 1] if c.rtl and c.thin]
            letter = min(near, key = lambda c: abs(c.left - char.middle), default = None)
            if letter and thin and letter is thin[-1]:
                thin.pop()
                start = min(start, len(thin))
            elif letter:
                index += 1
            char.text = (letter.text if letter else "") + char.text
        else:
            while not named and start < len(thin) and thin[start].bidi == "NSM":
                start += 1
        attach(thin[:start])
        char.text += "".join(c.text for c in reversed(thin[start:]))
        thin = []
        glyphs.append(char)
    attach(thin)
    for mark, place in strays:
        word = list(itertools.takewhile(lambda g: g.rtl, glyphs[place:]))
        if word:
            nearest = min(word, key = lambda g: abs(g.middle - mark.left))
            nearest.text += mark.text
    for number in re.finditer(_ARABIC_NUMBER, "".join(g.text[0] for g in glyphs)):
        if glyphs[number.start()].left > glyphs[number.end() - 1].left:
            glyphs[slice(*number.span())] = glyphs[slice(*number.span())][::-1]
    words: list[_Glyph] = []
    for glyph in glyphs:
        last = words[-1] if words else None
        if (
            last
            and last.rtl
            and glyph.rtl
            and not _stands_after(last, glyph)
            and last.left - glyph.right < 0.15 * glyph.size
        ):
            last.text += glyph.text
            last.left, last.right = min(last.left, glyph.left), max(last.right, glyph.right)
        else:
            words.append(glyph)
    return words


def _split_at_gaps(glyphs: list[_Glyph]) -> list[list[_Glyph]]:
    runs: list[list[_Glyph]] = []
    last = None
    for glyph in sorted((g for g in glyphs if not g.added), key = lambda g: g.left + g.right):
        gap = 0
        if last and not last.text.isspace() and not glyph.text.isspace():
            gap = (glyph.left - last.right) / glyph.size
        if not last or gap > 0.8:
            runs.append([])
        elif gap > 0.15:
            runs[-1].append(_Glyph(" ", last.right, glyph.left, glyph.size, True))
        runs[-1].append(glyph)
        last = glyph
    order = {id(g): n for n, g in enumerate(glyphs)}
    return sorted(runs, key = lambda run: min(order.get(id(g), len(order)) for g in run))


def _drawn_from_left(glyphs: list[_Glyph]) -> bool:
    last = None
    for glyph in glyphs:
        if glyph.rtl:
            if last and _stands_after(last, glyph):
                return True
            last = glyph
        elif glyph.text[0].isalpha():
            last = None
    return False


def _read_run(run: list[_Glyph], rtl_line: bool, mirror: bool) -> str:
    line = "".join(_ALEF if g.rtl else g.text[0] for g in run)
    pattern = _ARABIC_PIECES if any(g.bidi == "AL" for g in run) else _HEBREW_PIECES
    spans = [(0, len(run))] if rtl_line else [m.span() for m in _RTL_WORDS.finditer(line)]
    text = []
    done = 0
    for start, end in spans:
        text += [g.text for g in run[done:start]]
        pieces = []
        while start < end:
            stop = pattern.match(line, start, end).end()
            # A bracket opened in a left-to-right phrase is closed in it (UAX #9, rule N0).
            unclosed = sum((c in "([{") - (c in ")]}") for c in line[start:stop])
            while stop - start > 1 and unclosed > 0 and (close := _CLOSING.match(line, stop, end)):
                stop = close.end()
                unclosed -= 1
            piece = "".join(g.text for g in run[start:stop])
            pieces.append(piece.translate(_BRACKETS) if mirror and len(piece) == 1 else piece)
            start = stop
        text += reversed(pieces)
        done = end
    return "".join(text + [g.text for g in run[done:]])


def _rtl_reading_order(page, text: str) -> str:
    import pymupdf

    if not _RTL_WORD.search(text):
        return text
    rows = text.split("\n")
    blocks = page.get_text("rawdict", flags = pymupdf.TEXTFLAGS_TEXT)["blocks"]
    lines = [line for block in blocks for line in block.get("lines", [])]
    if len(rows) != len(lines) + 1:
        return text
    edges = []
    split = {}
    drawn = False
    for number, line in enumerate(lines):
        dx, dy = line["dir"]
        if _RTL_WORD.search(rows[number]) and max(abs(dx), abs(dy)) > 0.99:
            glyphs = _rtl_glyphs(line)
            rows[number] = "".join(g.text for g in glyphs)
            split[number] = _split_at_gaps(glyphs)
            drawn = drawn or _drawn_from_left(glyphs)
            edges += [(run[0].left, run[-1].right) for run in split[number]]
        else:
            x0, y0, x1, y1 = line["bbox"]
            edges.append(sorted((x0 * dx + y0 * dy, x1 * dx + y1 * dy)))
    if not drawn:
        return "\n".join(rows)

    def more_rtl(chars: str) -> bool:
        rtl = sum(unicodedata.bidirectional(c) in ("R", "AL") for c in chars)
        return 2 * rtl > sum(c.isalpha() for c in chars)

    rtl_page = more_rtl(text)
    lefts, rights = map(sorted, zip(*edges))

    def aligned(sides: list[float], side: float) -> int:
        return bisect_left(sides, side + 1) - bisect_right(sides, side - 1)

    def is_rtl_line(run: list[_Glyph]) -> bool:
        mostly_rtl = more_rtl("".join(g.text for g in run))
        if mostly_rtl and rtl_page:
            return True
        left, right = run[0].left, run[-1].right
        lean = aligned(rights, right) - aligned(lefts, left)
        if lean:
            return lean > 0
        return (rtl_page or mostly_rtl) and left - lefts[0] > rights[-1] - right

    split = {number: [(run, is_rtl_line(run)) for run in runs] for number, runs in split.items()}

    def read(mirror: bool) -> dict[int, str]:
        return {
            number: "\n".join(_read_run(run, rtl_line, mirror) for run, rtl_line in runs)
            for number, runs in split.items()
        }

    read_rows = read(mirror = False)
    brackets = "\n".join(read_rows.values())
    away, facing = r"[)\]}][^()\[\]{}]*[(\[{]", r"[(\[{][^()\[\]{}]*[)\]}]"
    if len(re.findall(away, brackets)) > len(re.findall(facing, brackets)):
        read_rows = read(mirror = True)
    return "\n".join(read_rows.get(number, row) for number, row in enumerate(rows))


# The pymupdf4llm release _lines_beside_tables_kept was checked against.
_TABLE_LINES_PYMUPDF4LLM = "0.3.4"


def _covered(box, areas) -> bool:
    x0, y0, x1, y1 = box
    for area, share in areas:
        width, height = min(x1, area[2]) - max(x0, area[0]), min(y1, area[3]) - max(y0, area[1])
        if width > 0 and height > 0 and width * height > (x1 - x0) * (y1 - y0) * share:
            return True
    return False


def _spans_outside_cells(textpage, tables, boxes) -> dict[tuple[int, int], list[dict]]:
    import pymupdf

    # A cell prints characters it half covers; an external header prints all it touches.
    cells = [(cell, 0.5) for t in tables for cell in t.cells]
    cells += [(cell, 0) for t in tables if t.header.external for cell in t.header.cells if cell]
    boxes = [(box, 0.5) for box in boxes]
    outside = {}
    for block_no, block in enumerate(textpage.extractRAWDICT()["blocks"]):
        for line_no, line in enumerate(block.get("lines", ())):
            near = [cell for cell in cells if _covered(line["bbox"], [(cell[0], 0)])]
            if not near:
                continue
            words, in_cells = [], False
            for span in line["spans"]:
                chars, text, held = span.pop("chars"), "", False
                for char in chars:
                    # Later letters of a ligature have no width and go with its first.
                    if char["bbox"][0] < char["bbox"][2]:
                        held = _covered(char["bbox"], near)
                    in_cells |= held and not char["c"].isspace()
                    text += " " if held else char["c"]
                for match in re.finditer(r"\S+", text):
                    rects = [pymupdf.Rect(char["bbox"]) for char in chars[slice(*match.span())]]
                    words.append(
                        (span, match.group(), functools.reduce(pymupdf.Rect.__or__, rects))
                    )
            if in_cells:
                # Words left between two cells are scraps; keep only what lies past the table.
                words = [word for word in words if not _covered(word[2], boxes)]
            spans = []
            for span, text, box in words:
                if spans and spans[-1]["origin"] == span["origin"]:
                    spans[-1]["text"] += f" {text}"
                    spans[-1]["bbox"] |= box
                else:
                    spans.append({**span, "text": text, "bbox": box})
            outside[block_no, line_no] = spans
    return outside


_MONEY = "[$\u00a2-\u00a5\u058f\u060b\u09f2\u09f3\u0e3f\u17db\u20a0-\u20c0\ufdfc\uff04\uffe0\uffe1\uffe5\uffe6]"
_CURRENCY = rf"(?:{_MONEY}|EUR|USD|GBP|CHF|SEK|NOK|DKK|PLN|R\$|kr\.?|Fr\.?|zł)"
_AMOUNT = re.compile(
    rf"\(?[-+\u2212]?\s*(?:{_CURRENCY}\s*)?[-+\u2212]?[0-9]{{1,3}}(?:[ ,.\u00a0]?[0-9]{{3}})*"
    rf"(?:[.,](?:[0-9]{{1,2}}|[-\u2013]{{1,2}}))?(?:\s*{_CURRENCY})?\)?[-*+]?"
)
_PRICE_RANGE = re.compile(
    rf"({_MONEY})\s*[0-9]+(?:[.,][0-9]{{1,2}})?\s*[-–—]\s*\1\s*[0-9]+(?:[.,][0-9]{{1,2}})?"
)
_ITEM_HEADER = re.compile(r"item(?:\s*(?:#|no\.?|id|code))?|sku|id|code", re.IGNORECASE)
_GROUPED = re.compile(r"(?<=[0-9])[ ,.\u00a0](?=[0-9]{3}(?![0-9]))")
_NOT_GIVEN = re.compile(r"n/?a", re.IGNORECASE)
_DASHES = "-\u2010\u2011\u2012\u2013\u2014\u2015"
_RTL_TEXT = re.compile(r"[\u0590-\u08ff\ufb1d-\ufdfb\ufe70-\ufefc]")


def _number(text: str) -> float:
    text = _GROUPED.sub("", text)
    try:
        return float(
            re.sub("[^0-9.-]", "", re.sub("[\u2212\u2013]", "-", text.replace(",", ".", 1)))
        )
    except ValueError:
        return float("nan")


@dataclass(eq = False)
class _PdfLine:
    key: tuple[int, int]
    text: str
    left: float
    right: float
    y: float
    em: float
    spans: list[dict]
    area: int
    kind: str = ""


def _extent(lines: list[_PdfLine]) -> tuple[float, float]:
    return min(l.left for l in lines), max(l.right for l in lines)


def _meets(line: _PdfLine, extent: tuple[float, float]) -> bool:
    return line.left < extent[1] and line.right > extent[0]


def _flat_rules(page) -> list[list[float]]:
    rules = []
    for path in page.get_cdrawings():
        for item in path["items"]:
            edges = _drawn_edges(item)
            heights = [y for edge in edges for _, y in edge]
            if len(edges) == 4 and path["type"] == "f" and max(heights) - min(heights) > 3:
                continue
            rules += [
                [(ay + by) / 2, min(ax, bx), max(ax, bx)]
                for (ax, ay), (bx, by) in edges
                if abs(by - ay) <= 3 and ax != bx
            ]
    joined = []
    for at, left, right in sorted(rules):
        if joined and joined[-1][0] == at and left <= joined[-1][2] + 3:
            joined[-1][2] = max(joined[-1][2], right)
        else:
            joined.append([at, left, right])
    return joined


def _amounts_beside_names(
    blocks: list[dict],
    area_of,
    flat = (),
) -> dict[tuple[int, int], list[_PdfLine]]:
    """Amounts drawn as a list beside names, keyed by the name's line; rules mirror amountsBesideNames in pdf-text.ts."""
    lines, runs = [], [[]]
    for block_no, block in enumerate(blocks):
        for line_no, line in enumerate(block.get("lines", ())):
            spans = [span for span in line["spans"] if span["text"].strip()]
            area = area_of((block_no, line_no), spans[-1]["bbox"]) if spans else None
            if area is None:
                continue
            text = "".join(span["text"] for span in line["spans"]).strip()
            if _RTL_TEXT.search(text):
                return {}
            l = _PdfLine(
                (block_no, line_no),
                text,
                spans[0]["bbox"][0],
                max(span["bbox"][2] for span in spans),
                spans[0]["origin"][1],
                spans[0]["size"],
                spans,
                area,
            )
            lines.append(l)
            if line["dir"][0] > 0.999:
                if _AMOUNT.fullmatch(text) or _PRICE_RANGE.fullmatch(text):
                    l.kind = "amount"
                elif sum(map(str.isalpha, text)) > 1 and not _NOT_GIVEN.fullmatch(text):
                    l.kind = "name"
            above = runs[-1][-1] if runs[-1] else None
            if l.kind != "amount" or not (
                above
                and l.y > above.y
                and min(
                    abs(l.left - above.left),
                    abs(l.right - above.right),
                    abs(l.left - above.left + l.right - above.right) / 2,
                )
                < l.em * 0.3
            ):
                runs.append([])
            if l.kind == "amount":
                runs[-1].append(l)
    lists = [run for run in runs if len(run) > 2]
    if not lists:
        return {}

    by_height = sorted(lines, key = lambda l: l.y)
    heights = [l.y for l in by_height]

    def row_of(l, reach):
        start = bisect_right(heights, l.y - l.em * reach)
        stop = bisect_right(heights, l.y + l.em * reach)
        return [] if stop - start > 200 else sorted(by_height[start:stop], key = lambda l: l.left)

    def is_before(a, b):
        return a.right <= b.left + b.em * 0.3

    def names_before(l, row):
        names = [other for other in row if other.kind == "name" and is_before(other, l)]
        if not names:
            return []
        column = max(names, key = lambda name: name.right)
        return sorted(
            (name for name in names if name.right > column.left), key = lambda name: abs(name.y - l.y)
        )

    def is_apart(l, name, row):
        across = [rule for rule in flat if rule[1] <= l.left and rule[2] >= l.right]
        over = next((rule for rule in reversed(across) if rule[0] < l.y), None)
        under = next((rule for rule in across if rule[0] >= l.y), None)
        return all(
            rule
            and (rule[1] > name.left or rule[2] < name.right)
            and any(o is not l and o.left >= rule[1] and o.right <= rule[2] for o in row)
            for rule in (over, under)
        )

    def place(l):
        row = row_of(l, 0.4)
        name = next(iter(names_before(l, row)), None)
        if name and any(
            other.y != name.y
            and other.kind == "name"
            and other.left < name.right
            and other.right > name.left
            and abs(other.y - l.y) - abs(name.y - l.y) < l.em * 0.3
            for other in row_of(l, 0.8)
        ):
            name = None
        if name and is_apart(l, name, row):
            name = None
        last_price = next((i for i in reversed(range(len(row))) if row[i].kind == "amount"), 0)
        return (
            name,
            next((other for other in row if other is not l and is_before(l, other)), None),
            row[last_price : last_price + 2],
        )

    places = {l: place(l) for l in lines if l.kind == "amount"}
    first = sum(
        (not name and next_ is not None and next_.kind == "name") - (name is not None and not next_)
        for name, next_, _ in places.values()
    )

    def is_list_of_names(amounts):
        names = [places[l][0] for l in amounts]
        if not all(names):
            return False
        top = amounts[0]
        if all(l.text.isdigit() for l in amounts) and any(
            h.y < top.y and _meets(h, (top.left, top.right)) and _ITEM_HEADER.fullmatch(h.text)
            for h in row_of(top, 2.5)
        ):
            return False
        rise = [(l.y - name.y) / l.em for l, name in zip(amounts, names)]
        is_even = max(rise) - min(rise) < 0.4 and all(
            abs(b - a) < 0.2 for a, b in zip(rise, rise[1:])
        )
        if not is_even and any(abs(r) > 0.3 for r in rise):
            return False
        if not re.search(_MONEY, amounts[0].text):
            value = [_number(l.text) for l in amounts]
            step = value[1] - value[0]
            if step and all(abs(b - a - step) < 1e-6 for a, b in zip(value, value[1:])):
                return False
            if len({l.text for l in amounts}) == len(amounts) and all(
                re.fullmatch("0*10*", re.sub("[^0-9]", "", l.text)) for l in amounts
            ):
                return False
        leads = ends_in_name = prose = 0
        for l, name in zip(amounts, names):
            _, next_, last = places[l]
            if [other.kind for other in last] == ["amount", "name"]:
                before, end = last
                ends_in_name += first >= 0 or end.left - before.right < before.left - name.right
            if re.fullmatch("[0-9]+", l.text) and next_ and next_.kind == "name":
                leads += next_.left - l.right < l.em * 4
            prose += next(filter(str.isalnum, name.text)).islower()
        return (
            leads * 2 < len(amounts)
            and ends_in_name * 2 < len(amounts)
            and prose * 3 < len(amounts)
        )

    kept = {id(amounts): amounts for amounts in lists if is_list_of_names(amounts)}
    listed = {l for amounts in kept.values() for l in amounts}
    lists_of = {}
    for amounts in kept.values():
        for l in amounts:
            lists_of.setdefault(places[l][0], []).append(amounts)
    unsure = [
        name
        for l in (lines if kept else ())
        if l.kind != "name"
        and l not in listed
        and (_NOT_GIVEN.fullmatch(l.text) or any(c.isnumeric() or c in _DASHES for c in l.text))
        for name in names_before(l, row_of(l, 0.8))
        if abs(name.y - l.y) < name.em * 0.8
    ]
    for amounts in kept.values():
        x = _extent(amounts)
        row = _extent([*amounts, *(places[l][0] for l in amounts)])
        steps = sorted(below.y - l.y for l, below in zip(amounts, amounts[1:]))
        reach = steps[len(steps) // 2] * 1.9
        top, bottom, em = amounts[0].y - reach, amounts[-1].y + reach, amounts[0].em
        near = by_height[bisect_right(heights, top - em) : bisect_right(heights, bottom + em)]
        near = [l for l in near if l in places and places[l][0]]
        priced = {places[l][0] for l in near if _meets(l, x)}
        alone = [
            places[l][0]
            for l in near
            if top < l.y < bottom and places[l][0] not in priced and _meets(places[l][0], row)
        ]
        if alone:
            unsure += [*alone, *(places[l][0] for l in amounts)]
    last_of = {}
    for l in sorted(listed, key = lambda l: l.left):
        name = places[l][0]
        if name in last_of and l.area < last_of[name].area:
            unsure.append(name)
        last_of[name] = l
    while unsure:
        for amounts in lists_of.get(unsure.pop(), ()):
            if kept.pop(id(amounts), None):
                unsure += [places[l][0] for l in amounts]
    moved = {}
    for amounts in kept.values():
        for l in amounts:
            moved.setdefault(places[l][0], []).append(l)
    return {name.key: sorted(amounts, key = lambda l: l.left) for name, amounts in moved.items()}


# MuPDF 1.28 breaks a line at superscripts and formula parts; column_boxes() repeats its pieces.
class _WholeLines:
    def __init__(self, textpage):
        self._textpage = textpage

    def extractDICT(self):
        page = self._textpage.extractDICT()
        blocks = []
        for block in page["blocks"]:
            if blocks and _continues_line(blocks[-1], block):
                (a, b, c, d), (e, f, g, h) = blocks[-1]["bbox"], block["bbox"]
                blocks[-1]["bbox"] = (min(a, e), min(b, f), max(c, g), max(d, h))
                blocks[-1]["lines"].extend(block["lines"])
            else:
                blocks.append(block)
        page["blocks"] = blocks
        return page


def _continues_line(block: dict, following: dict) -> bool:
    if not block.get("lines") or not following.get("lines"):
        return False
    last, first = block["lines"][-1], following["lines"][0]
    if any(abs(1 - line["dir"][0]) > 1e-3 for line in (last, first)):
        return False
    (left, top, right, bottom), (x0, y0, _x1, y1) = last["bbox"], first["bbox"]
    height = min(bottom - top, y1 - y0)
    return min(bottom, y1) - max(top, y0) > height / 2 and left < x0 <= right + height


# pymupdf4llm drops every line touching a table, though the table prints only its cells.
@contextlib.contextmanager
def _lines_beside_tables_kept():
    try:
        import pymupdf
        from pymupdf4llm import VERSION
        from pymupdf4llm.helpers import pymupdf_rag
    except Exception:
        VERSION = None
    if VERSION != _TABLE_LINES_PYMUPDF4LLM:
        yield
        return
    parameters, get_raw_lines = pymupdf_rag.Parameters, pymupdf_rag.get_raw_lines
    column_boxes, outside_bbox, page = pymupdf_rag.column_boxes, pymupdf_rag.outside_bbox, None

    class PageParameters(parameters):
        def __init__(self):
            nonlocal page
            page = self
            self.outside_cells, self.printed, self.amounts = None, set(), None
            self.text_boxes = None

    def recorded_boxes(
        *args,
        textpage = None,
        **kwargs,
    ):
        if textpage is not None and pymupdf.mupdf_version_tuple >= (1, 28):
            textpage = _WholeLines(textpage)
        page.text_boxes = column_boxes(*args, textpage = textpage, **kwargs)
        return page.text_boxes

    def area_of(key, box):
        if key in page.outside_cells:
            return None
        areas = [box] if page.text_boxes is None else page.text_boxes
        return next((n for n, area in enumerate(areas) if _covered(box, [(area, 0.8)])), None)

    def lines_beside_tables(textpage, *, clip, **kwargs):
        if page.outside_cells is None:
            page.outside_cells = (
                _spans_outside_cells(textpage, page.tabs, page.tab_rects0) if page.tabs else {}
            )
        blocks = textpage.extractDICT()["blocks"]
        if page.amounts is None:
            page.amounts = _amounts_beside_names(blocks, area_of)
            if page.amounts and (flat := _flat_rules(page.page)):
                page.amounts = _amounts_beside_names(blocks, area_of, flat)
        for (block, line), spans in page.outside_cells.items():
            blocks[block]["lines"][line]["spans"] = [dict(span) for span in spans]
        for (block, line), amounts in page.amounts.items():
            spans = [s for s in blocks[block]["lines"][line]["spans"] if s["text"].strip()]
            left, top, right, bottom = spans[-1]["bbox"]
            for n, amount in enumerate(amounts):
                blocks[amount.key[0]]["lines"][amount.key[1]]["spans"] = []
                x = (left + right) / 2 + n * 0.01
                moved = [{**span, "bbox": (x, top, x + 0.01, bottom)} for span in amount.spans]
                moved[0]["text"] = f" {moved[0]['text']}"
                spans += moved
            blocks[block]["lines"][line]["spans"] = spans
        blocks = [b for b in blocks if b["type"] == 0 and not pymupdf_rag.bbox_is_empty(b["bbox"])]
        lines = get_raw_lines(blocks = blocks, clip = clip, **kwargs)
        if not page.tabs:
            return lines
        for line in lines:
            rect = line[0]
            for table in page.tab_rects0:
                if outside_bbox(rect, table):
                    continue
                if rect.y0 + rect.y1 <= 2 * table.y0:
                    rect = rect & (rect.x0, rect.y0, rect.x1, table.y0)
                else:
                    rect = rect + (0, table.y1 - rect.y0, 0, max(0, table.y1 + 1 - rect.y1))
            if rect is line[0] or not all(
                outside_bbox(rect, box) for box in (*page.tab_rects0, *page.img_rects)
            ):
                continue
            # Text areas overlap around a table, so two of them can hold the same line.
            keys = [(s["block"], s["line"], s["bbox"].x0) for s in line[1]]
            spans = [s for s, key in zip(line[1], keys) if key not in page.printed]
            if any(char.isalnum() for span in spans for char in span["text"]):
                line[:] = rect, spans
                page.printed.update(keys)
        return lines

    pymupdf_rag.Parameters, pymupdf_rag.get_raw_lines = PageParameters, lines_beside_tables
    pymupdf_rag.column_boxes = recorded_boxes
    try:
        yield
    finally:
        pymupdf_rag.Parameters, pymupdf_rag.get_raw_lines = parameters, get_raw_lines
        pymupdf_rag.column_boxes = column_boxes


def _pdf(
    source: str | bytes,
    want_images: bool,
    max_pages: int | None = None,
    first_page: int = 0,
) -> tuple[list[Page], list[ParsedImage], int]:
    plain: frozenset[int] = frozenset()
    while True:
        try:
            return _read_pdf_together(source, want_images, max_pages, first_page, plain)
        except pdf_worker.PdfStopped as exc:
            if plain is None or exc.page in plain:
                raise
            logger.warning("read again as plain text: %s", exc)
            plain = None if exc.page is None or len(plain) == 3 else plain | {exc.page}


# With fewer pages for each, starting another reader costs more than it saves.
_PAGES_PER_READER = 10
# A file this small has no text worth a second reader.
_ONE_READER_BYTES = 50_000


def _read_pdf_together(
    source: str | bytes,
    want_images: bool,
    max_pages: int | None,
    first_page: int,
    plain: frozenset[int] | None,
) -> tuple[list[Page], list[ParsedImage], int]:
    """_read_pdf(), with a long file's pages shared between the readers to spare."""
    whole = (source, want_images, max_pages, first_page, plain)
    short = 2 * _PAGES_PER_READER - 1
    try:
        size = len(source) if isinstance(source, bytes) else os.path.getsize(source)
    except OSError:
        size = 0
    if (
        plain is None
        or size < _ONE_READER_BYTES
        or (max_pages is not None and max_pages <= short)
        or not config.PDF_MARKDOWN
        or not pdf_worker.spare_readers()
    ):
        return _read_pdf(*whole)
    with pdf_worker.place_for_file():
        total = _read_pdf(*whole, longest = short)
        if not isinstance(total, int):
            return total
        pages = len(range(total)[first_page:][:max_pages])
        with pdf_worker.spare_places(pages // _PAGES_PER_READER - 1) as spare:
            # Every reader takes pages from the whole file: pages with slow tables often follow each other.
            parts = spare and pdf_worker.call_together(
                _read_pdf_part, [(*whole, (number, 1 + spare)) for number in range(1 + spare)]
            )
        if not parts:
            return _read_pdf(*whole)
    return (
        sorted((page for part in parts for page in part[0]), key = lambda page: page.page_number),
        sorted((image for part in parts for image in part[1]), key = lambda image: image.page_number),
        total,
    )


def _read_pdf_part(source, want_images, max_pages, first_page, plain, part):
    return _read_pdf(source, want_images, max_pages, first_page, plain, part = part)


@mupdf_isolated()
@_lines_beside_tables_kept()
def _read_pdf(
    source: str | bytes,
    want_images: bool,
    max_pages: int | None,
    first_page: int,
    plain: frozenset[int] | None,
    *,
    longest: int | None = None,
    part: tuple[int, int] | None = None,
) -> tuple[list[Page], list[ParsedImage], int] | int:
    """Only the page count when more than ``longest`` pages are to be read and can be read in parts.

    ``part`` (0, 3) is every third of these pages; it raises without Markdown: other parts have theirs."""
    import pymupdf

    pages: list[Page] = []
    images: list[ParsedImage] = []
    doc = (
        pymupdf.open(stream = source, filetype = "pdf")
        if isinstance(source, bytes)
        else open_document(source)
    )
    try:
        if doc.needs_pass:
            raise ValueError("encrypted PDF requires a password")
        total_pages = doc.page_count
        page_numbers = range(total_pages)[first_page:][:max_pages]
        if longest is not None and len(page_numbers) > longest and _reads_pages_apart():
            return total_pages
        if part:
            page_numbers = page_numbers[part[0] :: part[1]]
        # Read before pymupdf4llm, which bakes the widgets into page content.
        form_fields = (
            {n: _pdf_form_field_lines(doc[n]) for n in page_numbers} if doc.is_form_pdf else {}
        )
        if not config.PDF_MARKDOWN or plain is None:
            md = None
        elif plain:
            md = _pdf_markdown(doc, page_numbers, plain)
        elif max_pages is None and not first_page and not part:
            md = _pdf_markdown(doc)
        else:
            md = _pdf_markdown(doc, page_numbers)
        if part and md is None:
            raise ValueError("no Markdown for these pages")
        for i, page_number in enumerate(page_numbers):
            page = doc[page_number]
            drawn = plain = page.get_text("text") or ""
            try:
                plain = _rtl_reading_order(page, drawn)
            except Exception:  # noqa: BLE001 - never let word order break ingestion
                logger.warning("right-to-left text of a PDF page keeps its order", exc_info = True)
            candidate = md[i] if md else ""
            # pymupdf4llm sorts a line's spans from left to right, whatever order they are read in.
            if (
                candidate
                and plain == drawn
                and _RTL_WORD.findall(candidate) == _RTL_WORD.findall(plain)
                and not _markdown_corrupted(candidate)
                and not _markdown_incomplete(candidate, plain)
            ):
                text = candidate
            else:
                text = plain
            # Scan detection uses the PDF: Markdown placeholders appear even without a text layer.
            images_on_page = page.get_image_info()
            needs_ocr = bool(images_on_page) and not plain.strip()
            for info in images_on_page:
                image_rect = pymupdf.Rect(info["bbox"]) & page.rect
                if image_rect.get_area() < page.rect.get_area() * 0.5:
                    continue
                # A selectable header/footer does not make the scanned body readable.
                body = pymupdf.Rect(
                    image_rect.x0,
                    image_rect.y0 + image_rect.height * 0.1,
                    image_rect.x1,
                    image_rect.y1 - image_rect.height * 0.1,
                )
                if len(page.get_text("text", clip = body).strip()) < config.OCR_MIN_CHARS:
                    needs_ocr = True
                    break
            if needs_ocr:
                text = plain
            text = "\n".join(filter(None, [text, *form_fields.get(page_number, [])]))
            pages.append(Page(text, page_number + 1, len(text), needs_ocr = needs_ocr))
            if want_images:
                for img in page.get_images(full = True):
                    xref = img[0]
                    try:
                        extracted = doc.extract_image(xref)
                    except Exception as exc:  # noqa: BLE001
                        logger.debug("skipping image xref %s: %s", xref, exc)
                        continue
                    image_bytes = extracted.get("image")
                    if image_bytes:
                        images.append(
                            ParsedImage(
                                image_bytes = image_bytes,
                                page_number = page_number + 1,
                                xref = xref,
                            )
                        )
    finally:
        doc.close()
    return pages, images, total_pages


def parse_pdf_bytes(
    data: bytes,
    *,
    max_pages: int | None = None,
    first_page: int = 0,
) -> tuple[list[Page], int]:
    pages, _images, total_pages = _pdf(
        data, want_images = False, max_pages = max_pages, first_page = first_page
    )
    return pages, total_pages


@mupdf_isolated()
def mupdf_document_text(path: str) -> str:
    with open_document(path) as doc:
        # A tall page keeps paragraphs from splitting at page breaks.
        doc.layout(width = 1000, height = 100000, fontsize = 11)
        paragraphs = [
            " ".join(block[4].split())
            for page in doc
            for block in page.get_text("blocks")
            if block[6] == 0
        ]
    return "\n\n".join(p for p in paragraphs if p)


def _merge_rects(boxes: list) -> list:
    import pymupdf

    rects = [pymupdf.Rect(b) for b in boxes]
    rects = [r for r in rects if r.width > 5 and r.height > 5]
    merged: list = []
    for box in sorted(rects, key = lambda r: -r.get_area()):
        placed = False
        for m in merged:
            if m.intersects(box):
                m |= box
                placed = True
                break
        if not placed:
            merged.append(+box)
    return merged


def _figure_boxes(
    page,
    *,
    min_area_frac: float = 0.04,
    min_side: float = 40.0,
) -> list:
    boxes: list = []
    try:
        boxes.extend(info["bbox"] for info in page.get_image_info())
    except Exception:
        pass
    try:
        boxes.extend(page.cluster_drawings())
    except Exception:
        pass
    if not boxes:
        return []
    page_area = page.rect.width * page.rect.height
    keep: list = []
    for box in _merge_rects(boxes):
        if (
            box.get_area() >= min_area_frac * page_area
            and box.width >= min_side
            and box.height >= min_side
        ):
            keep.append(box)
    return keep


def pages_with_figures(
    path: str,
    *,
    max_pages: int = 4,
    min_area_frac: float = 0.04,
    min_side: float = 40.0,
    exclude_pages: set[int] | None = None,
) -> list[int]:
    """Returns 1-based pages; exclude_pages are those already OCR'd whole."""
    exclude = exclude_pages or set()
    return _without_stopped_pages(
        lambda skip: _find_figure_pages(path, max_pages, min_area_frac, min_side, exclude | skip),
        [],
    )


@mupdf_isolated()
def _find_figure_pages(
    path: str, max_pages: int, min_area_frac: float, min_side: float, exclude: set[int]
) -> list[int]:
    try:
        import pymupdf
    except Exception:
        return []
    try:
        doc = pymupdf.open(path)
    except Exception:
        return []
    pages: list[int] = []
    try:
        for i, page in enumerate(doc):
            if (i + 1) in exclude:
                continue
            # A map or a plan is one figure.
            if _too_many_drawings(doc, i) or _figure_boxes(
                page, min_area_frac = min_area_frac, min_side = min_side
            ):
                pages.append(i + 1)
                if len(pages) >= max_pages:
                    break
        return pages
    finally:
        doc.close()


def fitting_dpi(rect, dpi: int) -> int:
    pixels = rect.width * rect.height * (dpi / 72) ** 2
    if pixels <= config.IMAGE_MAX_PIXELS:
        return dpi
    return max(1, int(dpi * (config.IMAGE_MAX_PIXELS / pixels) ** 0.5))


def render_pdf_figure_tiles(
    path: str,
    page_numbers,
    *,
    dpi: int = 200,
    rows: int = 2,
    cols: int = 2,
    overlap: float = 0.12,
    fullpage: bool = True,
    max_tiles: int = 24,
) -> list[ParsedImage]:
    wanted = [int(n) for n in page_numbers]
    if not wanted:
        return []
    return _without_stopped_pages(
        lambda skip: _render_figure_tiles(
            path,
            [n for n in wanted if n not in skip],
            dpi,
            rows,
            cols,
            overlap,
            fullpage,
            max_tiles,
        ),
        [],
    )


@mupdf_isolated()
def _render_figure_tiles(
    path: str,
    wanted: list[int],
    dpi: int,
    rows: int,
    cols: int,
    overlap: float,
    fullpage: bool,
    max_tiles: int,
) -> list[ParsedImage]:
    rows, cols = max(1, int(rows)), max(1, int(cols))
    try:
        import pymupdf
    except Exception:
        return []
    try:
        doc = pymupdf.open(path)
    except Exception:
        return []
    out: list[ParsedImage] = []
    try:
        for num in wanted:
            if num < 1 or num > doc.page_count:
                continue
            page = doc[num - 1]
            rect = page.rect
            clips: list = [rect] if fullpage else []
            cw, ch = rect.width / cols, rect.height / rows
            ox, oy = cw * overlap, ch * overlap
            for r in range(rows):
                for c in range(cols):
                    clips.append(
                        pymupdf.Rect(
                            rect.x0 + c * cw - ox,
                            rect.y0 + r * ch - oy,
                            rect.x0 + (c + 1) * cw + ox,
                            rect.y0 + (r + 1) * ch + oy,
                        )
                        & rect
                    )
            for index, clip in enumerate(clips):
                try:
                    pix = page.get_pixmap(dpi = fitting_dpi(clip, dpi), clip = clip)
                    is_full_page = fullpage and index == 0
                    out.append(
                        ParsedImage(
                            image_bytes = pix.tobytes("png"),
                            page_number = num,
                            xref = 0,
                            full_page = is_full_page,
                            tile_index = None if is_full_page else index - int(fullpage),
                            tile_count = rows * cols,
                        )
                    )
                except Exception:
                    continue
                if len(out) >= max_tiles:
                    return out
        return out
    finally:
        doc.close()


_RENDER_BATCH = 20


def render_pdf_pages(
    path: str,
    page_numbers,
    *,
    dpi: int = 150,
) -> dict[int, bytes]:
    wanted = sorted({int(n) for n in page_numbers})
    out: dict[int, bytes] = {}
    # Batched: a long scan's pictures together would reach the reader's memory limit.
    for start in range(0, len(wanted), _RENDER_BATCH):
        part = set(wanted[start : start + _RENDER_BATCH])
        out |= _without_stopped_pages(lambda skip: _render_pages(path, part - skip, dpi), {})
    return out


@mupdf_isolated()
def _render_pages(path: str, wanted: set[int], dpi: int) -> dict[int, bytes]:
    try:
        import pymupdf
    except Exception:
        return {}
    try:
        doc = pymupdf.open(path)
    except Exception:
        return {}
    out: dict[int, bytes] = {}
    try:
        for num in sorted(n for n in wanted if 1 <= n <= doc.page_count):
            try:
                page = doc[num - 1]
                pix = page.get_pixmap(dpi = fitting_dpi(page.rect, dpi))
                out[num] = pix.tobytes("png")
            except Exception:
                continue
        return out
    finally:
        doc.close()


_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
_W14 = "{http://schemas.microsoft.com/office/word/2010/wordml}"
_MC = "{http://schemas.openxmlformats.org/markup-compatibility/2006}"
_M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
_DOCX_MATH = frozenset((_M + "oMathPara", _M + "oMath"))
# Runs not shown as body text; text boxes are read as blocks of their own.
_DOCX_BOX = _W + "txbxContent"
_DOCX_SKIP_RUNS_UNDER = frozenset(
    (_W + "del", _W + "moveFrom", _W + "rt", _W + "txbxContent", _MC + "Fallback")
)
_DOCX_SKIP_RUNS_OR_MATH = _DOCX_SKIP_RUNS_UNDER | _DOCX_MATH
_DOCX_MATH_ROWS = {
    "oMathPara": ("oMath", "\n"),
    "eqArr": ("e", "\n"),
    "m": ("mr", " \\\\ "),
    "mr": ("e", " & "),
}
# Symbol-font characters from 0x20, as mammoth maps them.
_DOCX_SYMBOL_FONTS = {
    "symbol": (
        " !∀#∃%&∍()*+,−./0123456789:;<=>?"
        "≅ΑΒΧΔΕΦΓΗΙϑΚΛΜΝΟΠΘΡΣΤΥςΩΞΨΖ[∴]⊥_"
        "‾αβχδεφγηιϕκλμνοπθρστυϖωξψζ{|}~\0"
        "\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0\0"
        "€ϒ′≤⁄∞ƒ♣♦♥♠↔←↑→↓°±″≥×∝∂•÷≠≡≈…⏐⎯↵"
        "ℵℑℜ℘⊗⊕∅∩∪⊃⊇⊄⊂⊆∈∉∠∇®©™∏√⋅¬∧∨⇔⇐⇑⇒⇓"
        "◊〈®©™∑⎛⎜⎝⎡⎢⎣⎧⎨⎩⎪\0〉∫⌠⎮⌡⎞⎟⎠⎤⎥⎦⎫⎬⎭"
    ),
    "wingdings": (
        " 🖉✂✁👓🕭🕮🕯🕿✆🖂🖃📪📫📬📭🗀🗁🗎🗏🗐🗄⌛🖮🖰🖲🖳🖴🖫🖬✇✍"
        "🖎✌🖏👍👎☜☞☝☟🖐☺😐☹💣🕱🏳🏱✈☼🌢❄🕆✞🕈✠✡☪☯🕉☸♈♉"
        "♊♋♌♍♎♏♐♑♒♓🙰🙵⚫🔾◼🞏🞐❑❒🞟⧫◆❖⬩⌧⮹⌘🏵🏶🙶🙷▯"
        "🄋➀➁➂➃➄➅➆➇➈➉🄌➊➋➌➍➎➏➐➑➒➓🙢🙠🙡🙣🙞🙜🙝🙟∙•"
        "⬝⭘🞆🞈🞊🞋🔿▪🞎🟁🟅★🟋🟏🟓🟑⯐⌖⯎⯏⯑✪✰🕐🕑🕒🕓🕔🕕🕖🕗🕘"
        "🕙🕚🕛⮰⮱⮲⮳⮴⮵⮶⮷🙪🙫🙕🙔🙗🙖🙐🙑🙒🙓⌫⌦⮘⮚⮙⮛⮈⮊⮉⮋🡨"
        "🡪🡩🡫🡬🡭🡯🡮🡸🡺🡹🡻🡼🡽🡿🡾⇦⇨⇧⇩⬄⇳⬁⬀⬃⬂🢬🢭🗶✓🗷🗹"
    ),
    "wingdings 2": (
        " 🖊🖋🖌🖍✄✀🕾🕽🗅🗆🗇🗈🗉🗊🗋🗌🗍📋🗑🗔🖵🖶🖷🖸🖭🖯🖱🖒🖓🖘🖙"
        "🖚🖛👈👉🖜🖝🖞🖟🖠🖡👆👇🖢🖣🖑🗴🗸🗵☑⮽☒⮾⮿🛇⦸🙱🙴🙲🙳‽🙹🙺"
        "🙻🙦🙤🙥🙧🙚🙘🙙🙛⓪①②③④⑤⑥⑦⑧⑨⑩⓿❶❷❸❹❺❻❼❽❾❿\0"
        "☉🌕☽☾⸿✝🕇🕜🕝🕞🕟🕠🕡🕢🕣🕤🕥🕦🕧🙨🙩⋅🞄⦁●○🞅🞇🞉⊙⦿🞌"
        "🞍◾■□🞑🞒🞓🞔▣🞕🞖🞗🞘⬩⬥◇🞚◈🞛🞜🞝🞞⬪⬧◊🞠◖◗⯊⯋⯀⯁"
        "⬟⯂⬣⬢⯃⯄🞡🞢🞣🞤🞥🞦🞧🞨🞩🞪🞫🞬🞭🞮🞯🞰🞱🞲🞳🞴🞵🞶🞷🞸🞹🞺"
        "🞻🞼🞽🞾🞿🟀🟂🟄🟆🟉🟊✶🟌🟎🟐🟒✹🟃🟇✯🟍🟔⯌⯍※⁂"
    ),
    "wingdings 3": (
        " ⭠⭢⭡⭣⭦⭧⭩⭨⭰⭲⭱⭳⭶⭸⭻⭽⭤⭥⭪⭬⭫⭭⭍⮠⮡⮢⮣⮤⮥⮦⮧"
        "⮐⮑⮒⮓⮀⮃⭾⭿⮄⮆⮅⮇⮏⮍⮎⮌⭮⭯⎋⌤⌃⌥␣⍽⇪⮸🢠🢡🢢🢣🢤🢥"
        "🢦🢧🢨🢩🢪🢫🡐🡒🡑🡓🡔🡕🡗🡖🡘🡙▲▼△▽◀▶◁▷◣◢◤◥🞀🞂🞁\0"
        "🞃⯅⯆⯇⯈⮜⮞⮝⮟🠐🠒🠑🠓🠔🠖🠕🠗🠘🠚🠙🠛🠜🠞🠝🠟🠀🠂🠁🠃🠄🠆🠅"
        "🠇🠈🠊🠉🠋🠠🠢🠤🠦🠨🠪🠬🢜🢝🢞🢟🠮🠰🠲🠴🠶🠸🠺🠹🠻🢘🢚🢙🢛🠼🠾🠽"
        "🠿🡀🡂🡁🡃🡄🡆🡅🡇⮨⮩⮪⮫⮬⮭⮮⮯🡠🡢🡡🡣🡤🡥🡧🡦🡰🡲🡱🡳🡴🡵🡷"
        "🡶🢀🢂🢁🢃🢄🢅🢇🢆🢐🢒🢑🢓🢔🢖🢕🢗"
    ),
    "webdings": (
        " 🕷🕸🕲🕶🏆🎖🖇🗨🗩🗰🗱🌶🎗🙾🙼🗕🗖🗗⏴⏵⏶⏷⏪⏩⏮⏭⏸⏹⏺🗚🗳"
        "🛠🏗🏘🏙🏚🏜🏭🏛🏠🏖🏝🛣🔍🏔👁👂🏞🏕🛤🏟🛳🕬🕫🕨🔈🎔🎕🗬🙽🗭🗪🗫"
        "⮔✔🚲⬜🛡📦🛱⬛🚑🛈🛩🛰🟈🕴⬤🛥🚔🗘🗙❓🛲🚇🚍⛳⦸⊖🚭🗮⏐🗯🗲\0"
        "🚹🚺🛉🛊🚼👽🏋⛷🏂🏌🏊🏄🏍🏎🚘🗠🛢💰🏷💳👪🗡🗢🗣✯🖄🖅🖃🖆🖹🖺🖻"
        "🕵🕰🖽🖾📋🗒🗓🕮📚🗞🗟🗃🗂🖼🎭🎜🎘🎙🎧💿🎞📷🎟🎬📽📹📾📻🎚🎛📺💻"
        "🖥🖦🖧🕹🎮🕻🕼📟🖁🖀🖨🖩🖿🖪🗜🔒🔓🗝📥📤🕳🌣🌤🌥🌦☁🌨🌧🌩🌪🌬🌫"
        "🌜🌡🛋🛏🍽🍸🛎🛍Ⓟ♿🛆🖈🎓🗤🗥🗦🗧🛪🐿🐦🐟🐕🐈🙬🙮🙭🙯🗺🌍🌏🌎🕊"
    ),
}


def _docx_on(flag, ns = _W) -> bool:
    return flag is not None and flag.get(ns + "val", "true") not in ("0", "false", "off")


def _docx_placeholder(element) -> bool:
    # An unfilled content control holds Word's prompt ("Click or tap here to enter text."), not a value.
    if element.tag != _W + "sdt":
        return False
    return _docx_on(element.find(_W + "sdtPr/" + _W + "showingPlcHdr"))


def _docx_inside(element, stop, tags) -> bool:
    node = element.getparent()
    while node is not stop:
        if node.tag in tags or _docx_placeholder(node):
            return True
        node = node.getparent()
    return False


def _docx_outside(element, wanted, tags):
    """Does not enter tags: else paragraphs around text boxes each reread every box inside."""
    stack = [iter(element)]
    while stack:
        node = next(stack[-1], None)
        if node is None:
            stack.pop()
            continue
        if node.tag in wanted:
            yield node
        if node.tag not in tags and not _docx_placeholder(node):
            stack.append(iter(node))


def _docx_keep_written_prompts(body) -> None:
    for props in list(body.iter(_W + "sdtPr")):
        flag = props.find(_W + "showingPlcHdr")
        part = props.find(f"{_W}placeholder/{_W}docPart")
        # Word's own prompts all come from building blocks with this name.
        stock = part is not None and part.get(_W + "val", "").startswith("DefaultPlaceholder")
        if flag is not None and not stock:
            props.remove(flag)


def _docx_write_checkboxes(body) -> None:
    from docx.oxml import OxmlElement
    for box in list(body.iter(_W14 + "checkbox")):
        props = box.getparent()
        run = next(props.getparent().iterfind(f"{_W}sdtContent//{_W}r"), None)
        if run is None:
            continue
        shown = _docx_run_text(run).strip()
        # The control names its two glyphs; "X" can be one. Other letters are a label.
        glyphs = {(state.get(_W14 + "val") or "").upper() for state in box}
        own = len(shown) == 1 and f"{ord(shown):04X}" in glyphs
        if not own and any(map(str.isalnum, shown)):
            continue
        for child in [child for child in run if child.tag != _W + "rPr"]:
            run.remove(child)
        text = OxmlElement("w:t")
        text.text = "☒" if _docx_on(box.find(_W14 + "checked"), _W14) else "☐"
        run.append(text)
        prompt = props.find(_W + "showingPlcHdr")
        if prompt is not None:
            props.remove(prompt)


def _docx_write_style_strikes(document) -> None:
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    from docx.oxml import OxmlElement

    styles = _docx_related(document, RT.STYLES)
    if styles is None:
        return
    by_id = {style.get(_W + "styleId"): style for style in styles.iterchildren(_W + "style")}

    def strikes(
        style_id,
        name,
        depth = 0,
    ) -> bool | None:
        style = by_id.get(style_id)
        if style is None or depth > 20:
            return None
        flag = style.find(f"{_W}rPr/{_W}{name}")
        if flag is not None:
            return _docx_on(flag)
        base = style.find(_W + "basedOn")
        return None if base is None else strikes(base.get(_W + "val"), name, depth + 1)

    for name in ("strike", "dstrike"):
        set_by = {style_id: strikes(style_id, name) for style_id in by_id}
        for run in list(document.element.body.iter(_W + "r")) if any(set_by.values()) else ():
            if run.find(f"{_W}rPr/{_W}{name}") is not None:
                continue
            p = next(run.iterancestors(_W + "p"), None)
            used = (
                run.find(f"{_W}rPr/{_W}rStyle"),
                None if p is None else p.find(f"{_W}pPr/{_W}pStyle"),
            )
            values = [set_by.get(style.get(_W + "val")) for style in used if style is not None]
            values = [value for value in values if value is not None]
            # Word shows text plain when both its styles cross it out, but not for a double line.
            if sum(values if name == "strike" else values[:1]) == 1:
                run.get_or_add_rPr().append(OxmlElement(f"w:{name}"))


def _docx_join_deleted_marks(body) -> None:
    run_on: dict = {}
    for p in list(body.iter(_W + "p")):
        content = run_on.pop(p, [])
        props = p.find(_W + "pPr")
        if props is not None and props.find(f"{_W}rPr/{_W}del") is not None:
            blocks = p.itersiblings(_W + "p", _W + "tbl", _W + "sdt", _W + "customXml")
            following = next(blocks, None)
            if following is not None and following.tag == _W + "p":
                # The same list all along: a long chain moves each run once.
                content.extend(child for child in p if child is not props)
                run_on[following] = content
                p.getparent().remove(p)
                continue
        if content:
            at = 0 if props is None else p.index(props) + 1
            p[at:at] = content


def _docx_unwrap_table_controls(body) -> None:
    # python-docx skips w:tr / w:tc wrapped in content controls.
    for wrapper in list(body.iter(_W + "sdt", _W + "customXml")):
        parent = wrapper.getparent()
        if parent is None or parent.tag not in (_W + "tbl", _W + "tr"):
            continue
        content = wrapper.find(_W + "sdtContent") if wrapper.tag == _W + "sdt" else wrapper
        keep = (_W + "tr", _W + "tc", _W + "sdt", _W + "customXml")
        placeholder = _docx_placeholder(wrapper)
        for child in [c for c in (content if content is not None else ()) if c.tag in keep]:
            if placeholder:  # Keep the cells so columns line up.
                for tc in child.iter(_W + "tc"):
                    for el in [e for e in tc if e.tag != _W + "tcPr"]:
                        tc.remove(el)
            wrapper.addprevious(child)  # by position, a long table would take quadratic time
        parent.remove(wrapper)


def _docx_blocks(element, parent):
    from docx.table import Table
    from docx.text.paragraph import Paragraph
    for child in element:
        if child.tag == _W + "p":
            yield Paragraph(child, parent)
            if next(child.iter(_DOCX_BOX), None) is not None:
                # Nested boxes are read with their outer box; fallback copies repeat the real one.
                for box in _docx_outside(child, (_DOCX_BOX,), _DOCX_SKIP_RUNS_UNDER):
                    yield from _docx_blocks(box, parent)
        elif child.tag == _W + "tbl":
            yield Table(child, parent)
        elif child.tag in (_W + "sdt", _W + "customXml") and not _docx_placeholder(child):
            content = child.find(_W + "sdtContent")
            yield from _docx_blocks(child if content is None else content, parent)


def _docx_math_text(element) -> str:
    # Mirrored by docxMathText in the frontend's office-math.ts; slides pass ElementTree nodes.
    tag = element.tag
    if tag in _DOCX_SKIP_RUNS_UNDER or _docx_placeholder(element):
        return ""
    if tag == _W + "r":
        return _docx_run_text(element)
    if tag == _W + "sym":
        return _docx_symbol(element)
    if tag == _M + "t":
        return element.text or ""
    name = tag[len(_M) :] if tag.startswith(_M) else ""

    def arg(key):
        child = element.find(_M + key)
        if child is None or prop(f"{key}Hide", "off") not in ("0", "false", "off"):
            return ""
        return _docx_math_text(child)

    def prop(key, default):
        node = element.find(f"{_M}{name}Pr/{_M}{key}")
        return default if node is None else node.get(_M + "val", "")

    def scripts(sub, sup):
        return (f"_{{{sub}}}" if sub else "") + (f"^{{{sup}}}" if sup else "")

    if name == "f":
        if prop("type", "bar") == "noBar":
            return f"{{{arg('num')} \\atop {arg('den')}}}"
        return f"\\frac{{{arg('num')}}}{{{arg('den')}}}"
    if name == "phant" and prop("show", "on") in ("0", "false", "off"):
        return ""
    if name in ("sSub", "sSup", "sSubSup"):
        return arg("e") + scripts(arg("sub"), arg("sup"))
    if name == "sPre":
        return "{}" + scripts(arg("sub"), arg("sup")) + arg("e")
    if name == "limLow":
        return arg("e") + scripts(arg("lim"), "")
    if name == "limUpp":
        return arg("e") + scripts("", arg("lim"))
    if name == "nary":
        return prop("chr", "\u222b") + scripts(arg("sub"), arg("sup")) + arg("e")
    if name == "rad":
        deg = arg("deg")
        return f"\\sqrt[{deg}]{{{arg('e')}}}" if deg else f"\\sqrt{{{arg('e')}}}"
    if name == "acc":
        return arg("e") + prop("chr", "\u0302")
    if name in ("bar", "groupChr"):
        side = "over" if prop("pos", "bot") == "top" else "under"
        if name == "bar":
            return f"\\{side}line{{{arg('e')}}}"
        mark = prop("chr", "\u23df")
        if mark in ("\u23de", "\u23df"):
            return f"\\{side}brace{{{arg('e')}}}"
        return f"\\{side}set{{{mark}}}{{{arg('e')}}}"
    if name == "func":
        return f"{arg('fName')} {arg('e')}"
    if name == "d":
        return (
            prop("begChr", "(")
            + prop("sepChr", "|").join(_docx_math_text(e) for e in element.findall(_M + "e"))
            + prop("endChr", ")")
        )
    if name in _DOCX_MATH_ROWS:
        child, sep = _DOCX_MATH_ROWS[name]
        return sep.join(_docx_math_text(c) for c in element.findall(_M + child))
    return "".join(_docx_math_text(child) for child in element.findall("*"))


def _docx_checkbox(field) -> str:
    box = field.find(f"{_W}ffData/{_W}checkBox")
    if box is None:
        return ""
    flag = box.find(_W + "checked")
    if flag is None:
        flag = box.find(_W + "default")
    return "☒" if _docx_on(flag) else "☐"


def _docx_symbol(sym) -> str:
    try:
        code = int(sym.get(_W + "char") or "", 16)
    except ValueError:
        return ""
    table = _DOCX_SYMBOL_FONTS.get((sym.get(_W + "font") or "").lower())
    if table is not None and code >> 8 in (0, 0xF0):
        index = (code & 0xFF) - 0x20
        code = ord(table[index]) if 0 <= index < len(table) else 0
    return chr(code) if 0 <= code <= 0x10FFFF and chr(code).isprintable() else ""


_docx_xpath = threading.local()


def _docx_run_text(run) -> str:
    # Per thread: run.xpath() recompiles per call; lxml locks a shared evaluator.
    parts = getattr(_docx_xpath, "run_parts", None)
    if parts is None:
        from lxml import etree
        parts = _docx_xpath.run_parts = etree.XPath(
            "w:br | w:cr | w:noBreakHyphen | w:ptab | w:t | w:tab | w:fldChar | w:sym | w:rPr/w:vanish"
            # An emoji: Word keeps its text only in the copy for older versions.
            " | mc:AlternateContent/mc:Fallback/w:t",
            namespaces = {"w": _W[1:-1], "mc": _MC[1:-1]},
        )
    text = []
    for part in parts(run):
        if part.tag == _W + "vanish":
            if part.get(_W + "val", "true") in ("1", "true", "on"):
                return ""
        elif part.tag == _W + "fldChar":
            text.append(_docx_checkbox(part))
        elif part.tag == _W + "sym":
            text.append(_docx_symbol(part))
        elif part.tag == _W + "br":
            # str() drops page and column breaks, joining the words around them.
            text.append("\n")
        else:
            text.append(str(part))
    return "".join(text)


_DOCX_LEADING_SPACE = re.compile(r"\s")


def _docx_superscripts(p) -> list:
    find = getattr(_docx_xpath, "superscripts", None)
    if find is None:
        from lxml import etree
        find = _docx_xpath.superscripts = etree.XPath(
            ".//w:r[w:rPr/w:vertAlign/@w:val = 'superscript']"
            "[not(w:footnoteReference | w:endnoteReference)]",
            namespaces = {"w": _W[1:-1]},
        )
    return find(p)


def _docx_paragraph_text(paragraph) -> str:
    """Paragraph.text skips runs in w:ins, w:sdt, w:fldSimple, w:smartTag, and equations."""
    p = paragraph._p
    wanted = (_W + "r", *_DOCX_MATH)
    if next(p.iter(_DOCX_BOX), None) is None:
        nodes = (
            node for node in p.iter(*wanted) if not _docx_inside(node, p, _DOCX_SKIP_RUNS_OR_MATH)
        )
    else:
        nodes = _docx_outside(p, wanted, _DOCX_SKIP_RUNS_OR_MATH)
    superscripts = _docx_superscripts(p)
    # Word splits a crossed-out phrase into runs even for a change of font.
    struck = {
        flag.getparent().getparent()
        for flag in p.iter(_W + "strike", _W + "dstrike")
        if flag.getparent().tag == _W + "rPr" and _docx_on(flag)
    }
    if not superscripts and not struck:
        return "".join(
            _docx_math_text(node) if node.tag in _DOCX_MATH else _docx_run_text(node)
            for node in nodes
        )
    from ..inference._html_to_md import _raise_superscript

    superscripts = set(superscripts)
    parts: list[str] = []
    raised = None
    changes: list[int] = []
    striking = False

    def raise_from(start: int) -> None:
        # A group opening with Word whitespace (content, not layout) is no exponent.
        if not _DOCX_LEADING_SPACE.match("".join(parts[start:])):
            _raise_superscript(parts, start)

    for node in nodes:
        text = _docx_math_text(node) if node.tag in _DOCX_MATH else _docx_run_text(node)
        if not text:
            continue
        superscript = node in superscripts
        strike = node in struck
        if raised is not None and (not superscript or strike != striking):
            raise_from(raised)
            raised = None
        if strike != striking:
            changes.append(len(parts))
            striking = strike
        if raised is None and superscript:
            raised = len(parts)
        parts.append(text)
    if raised is not None:
        raise_from(raised)
    # Add marks last so exponent detection can still see the unmarked base.
    if not changes:
        return "".join(parts)
    output = []
    start = 0
    for i, end in enumerate([*changes, len(parts)]):
        span = "".join(parts[start:end])
        if i % 2:
            span = "\n".join(_docx_strike_line(line) for line in span.split("\n"))
        output.append(span)
        start = end
    return "".join(output)


def _docx_strike_line(line: str) -> str:
    words = line.strip()
    if not words:
        return line
    return line.replace(words, f"~~{words}~~", 1)


def _docx_int(value) -> int:
    try:
        return max(-(10**18), min(int(value or 0), 10**18))
    except ValueError:
        return 0


def _docx_related(document, reltype):
    from docx.oxml import parse_xml

    part = next(
        (
            r.target_part
            for r in document.part.rels.values()
            if r.reltype == reltype and not r.is_external
        ),
        None,
    )
    if part is None:
        return None
    return part.element if hasattr(part, "element") else parse_xml(part.blob)


def _docx_number_lists(document) -> None:
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    from docx.oxml import OxmlElement

    def val(node, name):
        child = None if node is None else node.find(_W + name)
        return None if child is None else child.get(_W + "val") or None

    def first_by_level(nodes):
        by_level = {}
        for node in nodes:
            by_level.setdefault(node.get(_W + "ilvl"), node)
        return by_level

    numbering = _docx_related(document, RT.NUMBERING)
    if numbering is None:
        return
    styles = _docx_related(document, RT.STYLES)
    style_by_id = {
        style.get(_W + "styleId"): style
        for style in (() if styles is None else styles.iterchildren(_W + "style"))
    }
    default_style = next(
        (
            style_id
            for style_id, style in style_by_id.items()
            if style.get(_W + "type") == "paragraph"
            and style.get(_W + "default") in ("1", "true", "on")
        ),
        None,
    )
    abstracts = {a.get(_W + "abstractNumId"): a for a in numbering.iterchildren(_W + "abstractNum")}
    nums = {n.get(_W + "numId"): n for n in numbering.iterchildren(_W + "num")}

    style_nums = {}

    # numId and ilvl inherit through basedOn independently.
    def style_num(
        style_id,
        name,
        depth = 0,
    ):
        if depth == 0 and (style_id, name) in style_nums:
            return style_nums[style_id, name]
        style = style_by_id.get(style_id)
        if style is None or depth > 20:
            value = None
        else:
            value = val(style.find(f"{_W}pPr/{_W}numPr"), name)
            if value is None:
                value = style_num(val(style, "basedOn"), name, depth + 1)
        if depth == 0:
            style_nums[style_id, name] = value
        return value

    def linked(abstract_id, depth = 0):
        num_id = style_num(val(abstracts.get(abstract_id), "numStyleLink"), "numId")
        target = val(nums.get(num_id), "abstractNumId")
        if target in (None, abstract_id) or depth > 5:
            return abstract_id
        return linked(target, depth + 1)

    instances = {}

    def instance(num_id):
        if num_id in instances:
            return instances[num_id]
        num = nums.get(num_id)
        abstract_id = linked(val(num, "abstractNumId"))
        abstract = abstracts.get(abstract_id)
        instances[num_id] = None
        if num is None or abstract is None:
            return None
        overrides = first_by_level(num.iterchildren(_W + "lvlOverride"))
        defined = first_by_level(abstract.iterchildren(_W + "lvl"))
        levels = []
        for index in range(9):
            override = overrides.get(str(index))
            lvl = None if override is None else override.find(_W + "lvl")
            lvl = defined.get(str(index)) if lvl is None else lvl
            legal = lvl is not None and any(
                node.get(_W + "val", "true") not in ("0", "false", "off")
                for node in lvl.iterchildren(_W + "isLgl")
            )
            start = _docx_int(val(override, "startOverride") or val(lvl, "start"))
            fmt, restart, text = (val(lvl, key) for key in ("numFmt", "lvlRestart", "lvlText"))
            levels.append((lvl, start, fmt, restart, legal, text or ""))
        restarts = [
            int(at)
            for at, node in overrides.items()
            if at in tuple("012345678") and node.find(_W + "startOverride") is not None
        ]
        by_style = {}
        for index, (lvl, *_) in enumerate(levels):
            by_style.setdefault(val(lvl, "pStyle"), index)
        instances[num_id] = (abstract_id, levels, restarts, by_style)
        return instances[num_id]

    w15 = "{http://schemas.microsoft.com/office/word/2012/wordml}"
    restart_after_break = {
        linked(abstract_id)
        for abstract_id, abstract in abstracts.items()
        if abstract.get(w15 + "restartNumberingAfterBreak") in ("1", "true", "on")
    }
    counters: dict[str, list] = {}
    started: set[str] = set()
    restartable: set[str] = set()

    def label(p_pr):
        mark = None if p_pr is None else p_pr.find(_W + "rPr")
        if mark is not None and (
            mark.find(_W + "del") is not None or mark.find(_W + "moveFrom") is not None
        ):
            return None
        direct = None if p_pr is None else p_pr.find(_W + "numPr")
        style = style_id = val(p_pr, "pStyle") or default_style
        num_id = val(direct, "numId") or style_num(style, "numId")
        found = None if num_id is None else instance(num_id)
        if found is None:
            return None
        abstract_id, levels, restarts, by_style = found
        # A heading style's numPr often names only the list, not the level.
        linked_level = None
        for _ in range(21):
            if style is None or linked_level is not None:
                break
            linked_level = by_style.get(style)
            style = val(style_by_id.get(style), "basedOn")
        ilvl = val(direct, "ilvl") or style_num(style_id, "ilvl") or linked_level
        ilvl = min(8, max(0, _docx_int(ilvl)))
        lvl, _, fmt, _, legal, text = levels[ilvl]
        if lvl is None:
            return None
        # Word shares counters across one abstract's instances; a startOverride restarts once.
        counts = counters.setdefault(abstract_id, [None] * 9)
        if abstract_id in restart_after_break:
            restartable.add(abstract_id)
        if num_id not in started:
            started.add(num_id)
            for at in restarts:
                counts[at:] = [None] * (9 - at)
        for i in range(ilvl):
            if counts[i] is None:
                counts[i] = levels[i][1]
        counts[ilvl] = levels[ilvl][1] if counts[ilvl] is None else counts[ilvl] + 1
        for i in range(ilvl + 1, 9):
            restart = levels[i][3]
            if restart is None or ilvl < _docx_int(restart):
                counts[i] = None
        if fmt == "bullet" or len(text) > 256:
            return None
        value = ""
        for index, piece in enumerate(re.split("%([1-9])", text)):
            if index % 2 == 0:
                value += piece
            else:
                _, start, piece_fmt, *_ = levels[int(piece) - 1]
                if legal and piece_fmt != "none" and not (piece_fmt or "").startswith("decimal"):
                    piece_fmt = "decimal"
                count = counts[int(piece) - 1]
                value += _list_number(start if count is None else count, piece_fmt)
            if len(value) > 256:
                return None
        return value if value.strip() else None

    body = document.element.body
    hidden = _DOCX_SKIP_RUNS_UNDER - {_W + "txbxContent"}
    labels = []
    budget = 1 << 20
    for p in body.iter(_W + "p"):
        if _docx_inside(p, body, hidden):
            # Word still counts a numbered paragraph that only holds placeholder text.
            if not any(node.tag in hidden for node in p.iterancestors()):
                label(p.find(_W + "pPr"))
            continue
        p_pr = p.find(_W + "pPr")
        value = label(p_pr)
        if value is not None:
            labels.append((p, p_pr, value))
            budget -= len(value)
            if budget < 0:
                return
        if p_pr is not None and restartable and p_pr.find(_W + "sectPr") is not None:
            for abstract_id in restartable:
                counters.pop(abstract_id, None)
            restartable.clear()
    for p, p_pr, value in labels:
        text = OxmlElement("w:t")
        text.text = f"{value} "
        run = OxmlElement("w:r")
        run.append(text)
        if p_pr is None:
            p.insert(0, run)
        else:
            p_pr.addnext(run)


# Word allows 63 columns; a declared span past this is never real layout, only a memory bomb.
_DOCX_GRID_MAX = 1000
_DOCX_GRID_TAGS = (_W + "gridSpan", _W + "gridBefore", _W + "gridAfter")


def _docx_row_grid_elements(tr):
    """Skips rows of nested tables."""
    for child in tr:
        if child.tag == _W + "trPr":
            yield from (el for el in child if el.tag in _DOCX_GRID_TAGS)
        elif child.tag == _W + "tc":
            for tc_pr in child:
                if tc_pr.tag == _W + "tcPr":
                    yield from (el for el in tc_pr if el.tag in _DOCX_GRID_TAGS)


def _docx_clamp_grid(tbl) -> None:
    """A few bytes of XML must not become a giant row; python-docx will not stop it."""
    for tr in tbl.tr_lst:
        budget = _DOCX_GRID_MAX
        for el in _docx_row_grid_elements(tr):
            floor = 1 if el.tag == _W + "gridSpan" else 0
            clamped = max(floor, min(_docx_int(el.get(_W + "val")), budget))
            el.set(_W + "val", str(clamped))
            budget = max(0, budget - clamped)


def _docx_vertical_merge(tc) -> str | None:
    node = tc.find(f"{_W}tcPr/{_W}vMerge")
    value = None if node is None else node.get(_W + "val", "continue")
    return value if value in ("restart", "continue") else None


def _docx_table_rows(table, budget) -> list[str]:
    """The locator splits anchors on pipes."""
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    _docx_clamp_grid(table._tbl)
    rows: list[str] = []
    merged_above: set[tuple[int, int]] = set()
    for row in table.rows:
        cells: list[str] = [""] * getattr(row, "grid_cols_before", 0)
        trailing: list[str] = []
        merged: set[tuple[int, int]] = set()
        # Not row.cells: it raises if a vertically merged cell has none lined up above.
        for tc in row._tr.tc_lst:
            # Text before a nested table is the aligned field; the rest flattens below.
            field: list[str] = []
            after_table = False
            columns = (len(cells), tc.grid_span)
            merge = _docx_vertical_merge(tc)
            if merge:
                merged.add(columns)
            # Word shows only a merge's top cell; text in cells below is hidden.
            hidden = merge == "continue" and columns in merged_above
            for item in () if hidden else _docx_blocks(tc, table):
                if isinstance(item, Table):
                    after_table = True
                    trailing.extend(_docx_table_rows(item, budget))
                elif isinstance(item, Paragraph):
                    text = " ".join(_docx_paragraph_text(item).split())
                    if text:
                        (trailing if after_table else field).append(text)
            cells.extend([" ".join(field), *[""] * (tc.grid_span - 1)])
        merged_above = merged
        cells.extend([""] * getattr(row, "grid_cols_after", 0))
        budget.widen(len(cells))
        if any(c.strip() for c in cells):
            rows.append(" | ".join(cells))
        rows.extend(trailing)
    return rows


def _docx_flat_text(element, document, budget) -> str:
    from docx.table import Table

    texts: list[str] = []
    for block in _docx_blocks(element, document):
        if isinstance(block, Table):
            texts.extend(_docx_table_rows(block, budget))
        else:
            texts.append(" ".join(_docx_paragraph_text(block).split()))
    return " ".join(t for t in texts if t)


_WORD_EXTS = frozenset((".docx", ".docm", ".dotx", ".dotm"))
_WORD_MAIN_TYPES = (
    "application/vnd.ms-word.document.macroEnabled.main+xml",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.template.main+xml",
    "application/vnd.ms-word.template.macroEnabledTemplate.main+xml",
)
_WORD_LINKS = ("styles", "numbering", "footnotes", "endnotes")
# Of the root element: a document's text may quote the namespace.
_STRICT_WORD_ROOT = re.compile(rb"[^<]*(?:<[?!][^>]*>\s*)*<[^>]*http://purl\.oclc\.org/ooxml/")
_STRICT_WORD_NS = re.compile(
    rb"""(=\s*["'])http://purl\.oclc\.org/ooxml/(wordprocessingml|officeDocument)/(main|math|relationships)\b"""
)


def _readable_word_copy(path: str, comments: bool = False) -> io.BytesIO:
    """python-docx unpacks every part and refuses ISO Strict or broken links."""
    from xml.sax.saxutils import quoteattr

    from docx.opc.oxml import parse_xml, serialize_part_xml

    from .office_formats import _Archive

    office = "http://schemas.openxmlformats.org/officeDocument/2006/relationships/"
    copy = io.BytesIO()
    part = ""
    followed = []
    with _Archive(path) as source, zipfile.ZipFile(copy, "w") as target:
        types = parse_xml(source.markup("[Content_Types].xml"))
        for kinds in (("officeDocument",), (*_WORD_LINKS, "comments") if comments else _WORD_LINKS):
            links = {}
            for link_id, kind, name in source.relationships(part):
                kind = kind.rpartition("/")[2]
                if kind in kinds and source.has(name):
                    links.setdefault(kind, (link_id, name))
            folder, _, base = part.rpartition("/")
            target.writestr(
                f"{folder}/_rels/{base}.rels".lstrip("/"),
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                + "".join(
                    f"<Relationship Id={quoteattr(link_id)} Type={quoteattr(office + kind)} Target={quoteattr('/' + name)}/>"
                    for kind, (link_id, name) in links.items()
                )
                + "</Relationships>",
            )
            for name in dict.fromkeys(name for _, name in links.values()):
                data = source.markup(name)
                if _STRICT_WORD_ROOT.match(data):
                    data = _STRICT_WORD_NS.sub(
                        rb"\1http://schemas.openxmlformats.org/\2/2006/\3", data
                    )
                target.writestr(name, data)
                followed.append(name)
                part = name
            if not links:
                break
        for extension in {posixpath.splitext(name)[1][1:] for name in followed} - {""}:
            default = types.makeelement(
                types.tag.replace("}Types", "}Default"),
                {"Extension": extension, "ContentType": "application/xml"},
            )
            types.insert(0, default)  # first, so the file's own default wins
        target.writestr("[Content_Types].xml", serialize_part_xml(types))
    copy.seek(0)
    return copy


def _open_word(path: str, comments: bool = False):
    # docx.Document() rejects the macro and template main parts.
    import docx  # noqa: F401  (registers the part types)
    from docx.opc.constants import CONTENT_TYPE as CT
    from docx.opc.part import PartFactory
    from docx.package import Package
    from docx.parts.document import DocumentPart

    for content_type in _WORD_MAIN_TYPES:
        PartFactory.part_type_for.setdefault(content_type, DocumentPart)
    part = Package.open(_readable_word_copy(path, comments)).main_document_part
    if part.content_type not in (CT.WML_DOCUMENT_MAIN, *_WORD_MAIN_TYPES):
        raise ValueError(
            f"file '{os.path.basename(path)}' is not a Word file, content type is '{part.content_type}'"
        )
    return part.document


def _docx(path: str, written_prompts: bool = False) -> list[Page]:
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    from .office_formats import _Budget

    document = _open_word(path)
    budget = _Budget()
    lines: list[str] = []
    if written_prompts:
        _docx_keep_written_prompts(document.element.body)
    _docx_write_checkboxes(document.element.body)
    _docx_unwrap_table_controls(document.element.body)
    _docx_write_style_strikes(document)
    _docx_join_deleted_marks(document.element.body)
    try:
        _docx_number_lists(document)
    except Exception as exc:
        logger.warning("Could not number lists in %s: %s", os.path.basename(path), exc)
    label_notes = _docx_mark_notes(document, budget)
    for block in _docx_blocks(document.element.body, document):
        if isinstance(block, Paragraph):
            text = _docx_paragraph_text(block)
            if text.strip():
                lines.append(text)
        elif isinstance(block, Table):
            lines.extend(_docx_table_rows(block, budget))
    return [_page(label_notes("\n".join(lines)), None)]


_MAX_COMMENTED_CHARS = 200


def word_comments(path: str) -> list[Page]:
    from docx.opc.constants import RELATIONSHIP_TYPE as RT

    from .office_formats import _Budget

    try:
        document = _open_word(path, comments = True)
        comments = _docx_related(document, RT.COMMENTS)
    except Exception as exc:
        logger.warning("Could not read the comments in %s: %s", os.path.basename(path), exc)
        return []
    if comments is None:
        return []
    budget = _Budget()
    body = document.element.body
    _docx_keep_written_prompts(body)
    hidden = _DOCX_SKIP_RUNS_UNDER - {_W + "txbxContent"}
    start, end = _W + "commentRangeStart", _W + "commentRangeEnd"
    quotes: dict[str, str] = {}
    active: set[str] = set()
    for node in body.iter(start, end, _W + "p", _W + "r", _M + "t"):
        if node.tag == start:
            active.add(node.get(_W + "id"))
        elif node.tag == end:
            active.discard(node.get(_W + "id"))
        elif active and not _docx_inside(node, body, hidden):
            text = " " if node.tag == _W + "p" else _docx_math_text(node)
            for comment_id in tuple(active) if text else ():
                quotes[comment_id] = quotes.get(comment_id, "") + text
                if len(quotes[comment_id]) > _MAX_COMMENTED_CHARS:
                    active.discard(comment_id)
    lines = []
    for comment in comments.iterchildren(_W + "comment"):
        text = _docx_flat_text(comment, document, budget)
        if not text:
            continue
        author = (comment.get(_W + "author") or "").strip()
        quote = " ".join(quotes.get(comment.get(_W + "id"), "").split())
        if len(quote) > _MAX_COMMENTED_CHARS:
            quote = f"{quote[:_MAX_COMMENTED_CHARS]}…"
        by = f" by {author}" if author else ""
        on = f' on "{quote}"' if quote else ""
        lines.append(f"[Comment{by}{on}: {text}]")
    return [_page("\n".join(["Comments", *lines]), None)] if lines else []


def _roman(n: int) -> str:
    out = ""
    for value, digits in zip(
        (1000, 900, 500, 400, 100, 90, 50, 40, 10, 9, 5, 4, 1),
        ("m", "cm", "d", "cd", "c", "xc", "l", "xl", "x", "ix", "v", "iv", "i"),
    ):
        count, n = divmod(n, value)
        out += digits * count
    return out


def _list_number(n: int, fmt: str | None) -> str:
    fmt = fmt or ""
    if fmt == "none":
        return ""
    if fmt == "ordinal" and n >= 1:
        suffix = "th" if 11 <= n % 100 <= 13 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
        return f"{n}{suffix}"
    lower = fmt.startswith("lower")
    limit = 3999 if fmt.endswith("Roman") else 26 * 256 if fmt.endswith("Letter") else n
    if not (lower or fmt.startswith("upper")) or not 1 <= n <= limit:
        return f"0{n}" if fmt == "decimalZero" and 0 <= n < 10 else str(n)
    if fmt.endswith("Roman"):
        text = _roman(n)
    elif fmt.endswith("Alpha"):
        # CSS lower-alpha is bijective (z, aa, ab); Word's lowerLetter repeats (z, aa, bb).
        text = ""
        while n > 0:
            n, rest = divmod(n - 1, 26)
            text = chr(97 + rest) + text
    else:
        text = chr(97 + (n - 1) % 26) * ((n + 25) // 26)
    return text if lower else text.upper()


def _docx_mark_notes(document, budget):
    from docx.opc.constants import RELATIONSHIP_TYPE as RT
    from docx.oxml import OxmlElement

    kinds = []
    for kind, reltype, label in (
        ("footnote", RT.FOOTNOTES, str),
        ("endnote", RT.ENDNOTES, _roman),
    ):
        notes = _docx_related(document, reltype)
        if notes is None:
            continue
        bodies: dict[str, str] = {}
        for note in notes.iterchildren(_W + kind):
            if note.get(_W + "type", "normal") != "normal":
                continue
            bodies[note.get(_W + "id")] = _docx_flat_text(note, document, budget)
        if bodies:
            kinds.append((kind, label, bodies))
    if not kinds:
        return lambda text: text

    refs: list[tuple[int, str]] = []
    # Nonce: document text shaped like a sentinel stays as written.
    nonce = secrets.token_hex(4)
    sentinel = re.compile(f"\ue000{nonce}\\.(\\d+)\ue001")
    referenced: list[set[str]] = [set() for _ in kinds]
    for k, (kind, _, bodies) in enumerate(kinds):
        for ref in document.element.body.iter(_W + kind + "Reference"):
            note_id = ref.get(_W + "id")
            if note_id in bodies:
                referenced[k].add(note_id)
                marker = OxmlElement("w:t")
                marker.text = f"\ue000{nonce}.{len(refs)}\ue001"
                refs.append((k, note_id))
                ref.addnext(marker)

    def label_notes(text: str) -> str:
        numbers: list[dict[str, int]] = [{} for _ in kinds]

        def label(match) -> str:
            index = int(match.group(1))
            if index >= len(refs):
                return match.group(0)
            k, note_id = refs[index]
            number = numbers[k].setdefault(note_id, len(numbers[k]) + 1)
            return f"[{kinds[k][1](number)}]"

        text = sentinel.sub(label, text)
        lines = [text] if text else []
        for k, (kind, label_of, bodies) in enumerate(kinds):
            # Unreferenced notes stay; ones referenced only from deleted or moved text go.
            for note_id in bodies:
                if note_id not in referenced[k]:
                    numbers[k].setdefault(note_id, len(numbers[k]) + 1)
            notes = [
                f"[{label_of(number)}] {bodies[note_id]}"
                for note_id, number in sorted(numbers[k].items(), key = lambda item: item[1])
                if bodies[note_id]
            ]
            if notes:
                lines += [kind.capitalize() + "s", *notes]
        return "\n".join(lines)

    return label_notes


_HIGH_BYTES = bytes(range(0x80, 0x100))
_ASCII_BYTES = bytes(range(0x80))
_ASCII_LETTERS = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
_HIGH_RUN = re.compile(rb"[\x80-\xff]+")
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0e-\x1f\x7f-\x9f]")


def _declared_charset(data: bytes) -> str | None:
    # Lazy import: tools is heavy.
    from ..inference.tools import _META_CHARSET_SCAN_BYTES, _sniff_meta_charset
    return _sniff_meta_charset(data[:_META_CHARSET_SCAN_BYTES], "text/html")


def _alphabets(*languages: str) -> tuple[frozenset[str], ...]:
    return tuple(frozenset(letters + letters.upper()) for letters in languages)


# Accented letters per Latin-script Windows code page; non-Latin ones are told apart by bytes.
_LATIN_ALPHABETS = {
    "cp1252": _alphabets(
        "äöüßé",  # German
        "àâæçéèêëîïôœùûüÿ",  # French
        "áéíñóúü",  # Spanish
        "áâãàçéêíóôõú",  # Portuguese
        "àèéìíîòóùú",  # Italian
        "àçéèíïóòúü",  # Catalan
        "áäèéêëíîïóôöúûü",  # Dutch, Afrikaans
        "æøåéèêóòô",  # Danish, Norwegian
        "åäöéü",  # Swedish
        "äöåšž",  # Finnish
        "áðéíóúýþæö",  # Icelandic
        "áðíóúýæø",  # Faroese
    ),
    "cp1250": _alphabets(
        "ąćęłńóśźż",  # Polish
        "áčďéěíňóřšťúůýž",  # Czech
        "áäčďéíĺľňóôŕšťúýž",  # Slovak
        "áéíóöőúüű",  # Hungarian
        "čćđšž",  # Croatian, Bosnian, Serbian, Slovenian
        "ăâîşţ",  # Romanian
        "çë",  # Albanian
    ),
    "cp1254": _alphabets("çğıİöşüâîû"),  # Turkish
    "cp1257": _alphabets(
        "ąčęėįšųūž",  # Lithuanian
        "āčēģīķļņšūž",  # Latvian
        "õäöüšž",  # Estonian
    ),
}
# Ordinal, micro and florin signs pass str.isalpha() but are no language's letters.
_SIGNS_LIKE_LETTERS = frozenset("ªºµƒ")


@functools.lru_cache(maxsize = None)
def _ansi_code_page() -> str:
    """Notepad's "ANSI" code page on this machine when it is a Latin one, else cp1252."""
    if sys.platform != "win32":
        return "cp1252"
    try:
        import ctypes
        name = codecs.lookup(f"cp{ctypes.windll.kernel32.GetACP()}").name
    except Exception:  # noqa: BLE001 - keep the cp1252 default
        return "cp1252"
    return name if name in _LATIN_ALPHABETS else "cp1252"


def _latin_letter(byte: int, code_page: str) -> str | None:
    ch = bytes((byte,)).decode(code_page, "replace")
    return ch if ch.isalpha() and ch not in _SIGNS_LIKE_LETTERS else None


@functools.lru_cache(maxsize = None)
def _signs_in_words(code_page: str) -> tuple[frozenset[int], re.Pattern[bytes]] | None:
    """Bytes that are this code page's letters but cp1252 signs, between letters ("zosta³o", not "x³y")."""
    signs = bytes(
        b
        for b in range(0x80, 0x100)
        if _latin_letter(b, code_page)
        and not _latin_letter(b, "cp1252")
        # "NºCliente" and "1ªFila" put cp1252's ordinals beside letters too.
        and bytes((b,)).decode("cp1252", "replace") not in _SIGNS_LIKE_LETTERS
    )
    if not signs:
        return None
    byte = b"[" + b"".join(re.escape(bytes((b,))) for b in signs) + b"]"
    # Byte first so the scan skips ahead to candidates instead of trying lookbehinds everywhere.
    return frozenset(signs), re.compile(
        byte + rb"(?:(?<=[A-Za-z]{2}.)(?=[A-Za-z])|(?<=[A-Za-z].)(?=[A-Za-z]{2}))", re.DOTALL
    )


_MATH_FUNCTIONS = frozenset(
    b"sin cos tan cot sec csc sinh cosh tanh coth arcsin arccos arctan log ln lg exp".split()
)
_WORD_END = re.compile(rb"[A-Za-z]+\Z")


def _after_math_function(data: bytes, pos: int) -> bool:
    window = data[max(0, pos - 7) : pos]
    word = _WORD_END.search(window)
    return word is not None and len(word[0]) < 7 and word[0].lower() in _MATH_FUNCTIONS


def _spells_one_language(high: set[int], code_page: str) -> bool:
    # No editor saves a byte its code page leaves undefined (cp1257 has no 0x9C, cp1252's "œ").
    try:
        bytes(high).decode(code_page)
    except UnicodeDecodeError:
        return False
    letters = {ch for byte in high if (ch := _latin_letter(byte, code_page))}
    return any(letters <= alphabet for alphabet in _LATIN_ALPHABETS[code_page])


def _in_machine_code_page(data: bytes, code_page: str) -> bool:
    high = set(data.translate(None, _ASCII_BYTES))
    try:
        bytes(high).decode(code_page)
    except UnicodeDecodeError:
        return False
    # cp1252 putting signs inside words ("zosta³o") settles it, even beside a quoted "Müller".
    signs = _signs_in_words(code_page)
    if signs is not None and not high.isdisjoint(signs[0]):
        found = (m for m in signs[1].finditer(data) if not _after_math_function(data, m.start()))
        if next(found, None) and next(found, None):
            return True
    return _spells_one_language(high, code_page) and not _spells_one_language(high, "cp1252")


def _decode_text(data: bytes, *, html: bool = False) -> str:
    # Check UTF-32 before its overlapping UTF-16 prefix.
    for bom, codec in (
        (codecs.BOM_UTF32_LE, "utf-32"),
        (codecs.BOM_UTF32_BE, "utf-32"),
        (codecs.BOM_UTF16_LE, "utf-16"),
        (codecs.BOM_UTF16_BE, "utf-16"),
        (codecs.BOM_UTF8, "utf-8-sig"),
    ):
        if data.startswith(bom):
            return data.decode(codec, errors = "replace")
    # No BOM: NULs dominating one side of the byte pairs mean ASCII-heavy UTF-16.
    if len(data) >= 8:
        pairs = even_nulls = odd_nulls = 0
        for i in range(0, min(len(data), 1024) - 1, 2):
            if data[i : i + 2] == b"\0\0":
                break
            pairs += 1
            if data[i] == 0:
                even_nulls += 1
            elif data[i + 1] == 0:
                odd_nulls += 1
        codec = None
        if even_nulls >= 4 and odd_nulls * 10 <= even_nulls and 2 * even_nulls > pairs:
            codec = "utf-16-be"
        elif odd_nulls >= 4 and even_nulls * 10 <= odd_nulls and 2 * odd_nulls > pairs:
            codec = "utf-16-le"
        if codec is not None:
            decoded = data.decode(codec, errors = "replace")
            # Real text has no C0/C1 controls; NUL-shaped binaries fall through to the binary guard.
            if _CONTROL_CHARS.search(decoded) is None:
                return decoded
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        pass
    else:
        # ISO-2022-JP is 7-bit, so it always passes as UTF-8; its escapes give it away.
        if html and "\x1b$" in text and _declared_charset(data) == "iso2022_jp":
            return data.decode("iso2022_jp", errors = "replace")
        return text
    declared = _declared_charset(data) if html else None
    # WHATWG reads UTF-16 labels as UTF-8, which these bytes already failed.
    if declared and declared != "utf-8":
        return data.decode(declared, errors = "replace")
    text = data.decode("utf-8", errors = "replace")
    # Ties stay UTF-8 (truncated file); cp1252 can form a stray valid sequence ("à\xa0»").
    non_ascii = len(text) - len(text.encode("ascii", "ignore"))
    if non_ascii >= 2 * text.count("\ufffd"):
        return text
    high = len(data) - len(data.translate(None, _HIGH_BYTES))
    letters = len(data) - len(data.translate(None, _ASCII_LETTERS))
    # A Latin-alphabet text never has half as many accented letters as plain ones.
    if high >= 8 and 2 * high > letters:
        from charset_normalizer import from_bytes

        legacy = [
            "cp1252",
            "gb18030",
            "cp950",
            "cp932",
            "cp949",
            "cp1251",
            "cp1253",
            "cp1255",
            "cp1256",
        ]
        results = from_bytes(data, cp_isolation = legacy)
        match = results.best()
        if match is not None:
            guess = str(match)
            # Ties are ambiguous; unpaired CJK bytes mean katakana.
            tied = any(
                other is not match
                and (other.chaos, other.coherence) == (match.chaos, match.coherence)
                for other in results
            )
            if match.encoding == "cp1252":
                plausible = True
            elif match.encoding in ("cp1251", "cp1253", "cp1255", "cp1256"):
                in_words = sum(len(run) for run in _HIGH_RUN.findall(data) if len(run) >= 3)
                plausible = match.coherence > 0 and 2 * in_words > high
            else:
                plausible = len(guess) < len(data)
            if not tied and plausible:
                return guess
    # A Polish, Czech, Turkish or Baltic Windows saves "ANSI" text in its own Latin code page.
    code_page = _ansi_code_page()
    if code_page != "cp1252" and _in_machine_code_page(data, code_page):
        return data.decode(code_page, errors = "replace")
    return data.decode("cp1252", errors = "replace")


def parse(path: str, *, want_images: bool = False):
    """Returns list[Page], or (list[Page], list[ParsedImage]) with want_images; only PDFs yield images."""
    ext = os.path.splitext(path)[1].lower()

    if ext == ".pdf":
        pages, images, _total = _pdf(path, want_images)
        return (pages, images) if want_images else pages

    if ext in _WORD_EXTS:
        pages = _docx(path)
        return (pages, []) if want_images else pages

    if ext in config.DOCUMENT_UPLOAD_EXTS:
        pages = _office_document(path, ext)
        return (pages, []) if want_images else pages

    # .dot/.pot are Graphviz and gettext text too; only an OLE compound file is a Word/PowerPoint template.
    if ext in _OFFICE_TEMPLATE_EXTS and _is_compound_file(path):
        pages = _office_document(path, _OFFICE_TEMPLATE_EXTS[ext])
        return (pages, []) if want_images else pages

    if ext in (".html", ".htm", ".txt", ".md", ".markdown") or ext in config.SOURCE_TEXT_EXTS:
        is_html = ext in (".html", ".htm")
        with open(path, "rb") as f:
            raw = _decode_text(f.read(), html = is_html)
        # NUL never appears in source text.
        if ext in config.SOURCE_TEXT_EXTS and "\x00" in raw:
            raise ValueError(f"unsupported binary content in text file: {os.path.basename(path)}")
        # Universal newlines, as text-mode open() gave: the chunker splits on "\n\n".
        raw = raw.replace("\r\n", "\n").replace("\r", "\n")
        pages = _html(raw) if is_html else [_page(raw, None)]
        return (pages, []) if want_images else pages

    raise ValueError(f"unsupported file type: {ext}")


def parse_for_chat(path: str) -> list[Page]:
    """parse(), plus a Word file's comments and author-written prompts, which only chat should see."""
    if os.path.splitext(path)[1].lower() not in _WORD_EXTS:
        return parse(path)
    return _docx(path, written_prompts = True) + word_comments(path)


_OFFICE_TEMPLATE_EXTS = {".dot": ".doc", ".pot": ".ppt"}
_OLE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"


def _is_compound_file(path: str) -> bool:
    with open(path, "rb") as f:
        return f.read(len(_OLE_MAGIC)) == _OLE_MAGIC


def _html_bytes_text(raw: bytes) -> str:
    return "\n\n".join(page.text for page in _html(_decode_text(raw, html = True)))


def _xhtml(path: str) -> list[tuple[str, int | None]]:
    with open(path, "rb") as f:
        return [(_html_bytes_text(f.read()), None)]


def _office_document(path: str, ext: str) -> list[Page]:
    from . import office_formats as office

    readers = {
        ".doc": office.doc,
        **dict.fromkeys((".xls", ".xlt"), office.xls),
        **dict.fromkeys((".ppt", ".pps"), office.ppt),
        ".rtf": office.rtf,
        ".epub": lambda p: office.epub(p, _html_bytes_text),
        ".msg": lambda p: office.msg(p, _html_bytes_text),
        **dict.fromkeys((".xlsx", ".xlsm", ".xltx", ".xltm"), office.xlsx),
        **dict.fromkeys((".pptx", ".pptm", ".potx", ".potm", ".ppsx", ".ppsm"), office.pptx),
        **dict.fromkeys((".odt", ".ods", ".odp", ".ott", ".ots", ".otp"), office.opendocument),
        # .mht/.mhtml are MIME with an HTML body.
        **dict.fromkeys((".eml", ".mht", ".mhtml"), lambda p: office.eml(p, _html_bytes_text)),
        **dict.fromkeys((".xhtml", ".xht"), _xhtml),
    }
    try:
        sections = readers[ext](path)
    except (KeyError, IndexError, struct.error, UnicodeError, EOFError) as exc:
        raise ValueError(f"could not read {os.path.basename(path)}: file is damaged") from exc
    return [_page(text, number) for text, number in sections if text.strip()]


def parse_text(text: str) -> list[Page]:
    return [_page(text, None)]
