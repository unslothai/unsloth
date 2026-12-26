# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Chat export to PDF with PyMuPDF. Run as `python -m core.chat_pdf` (JSON {title, html} on stdin, PDF on stdout):
PyMuPDF is not thread safe, so the server renders each export in a child process, never a thread."""

from __future__ import annotations

import base64
import html
import io
import itertools
import json
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

TOO_LONG_EXIT_CODE = 3
MAX_EXPORT_PAGES = 5000
_SIDE_MARGIN_PT = 60
_VERTICAL_MARGIN_PT = 58

# MuPDF's HTML engine takes a CSS subset; unknown families fall back to its bundled Noto/Droid fonts.
_PDF_CSS = """
@font-face { font-family: Hellix; src: url(Hellix-Regular.ttf); }
@font-face { font-family: Hellix; src: url(Hellix-SemiBold.ttf); font-weight: bold; }
@font-face { font-family: FiraCode; src: url(FiraCode-Regular.ttf); }
body { margin: 0; font-family: sans-serif; font-size: 10.5pt; line-height: 1.48; color: #28292c; overflow-wrap: break-word; }
h1, h2, h3, h4, .masthead { font-family: Hellix, sans-serif; }
h1 { font-size: 24pt; line-height: 1.16; margin: 15pt 0 19pt 0; color: #18191b; }
.masthead { width: 100%; border-collapse: collapse; }
.masthead td { border: 0; border-bottom: 1pt solid #d4d5d6; padding: 0 0 12pt 0; vertical-align: middle; }
.brand { width: 50%; height: 23pt; }
.masthead .masthead-model { padding: 4.5pt 0 7.5pt 0; font-size: 9pt; text-align: right; color: #595c60; }
.conversation-title { font-size: 16pt; margin: 20pt 0 12pt 0; }
.message { margin: 0 0 13pt 0; }
.message.assistant { margin-bottom: 21pt; }
.model { font-size: 9pt; color: #595c60; margin: 0 0 14pt 0; }
.role { page-break-after: avoid; font-size: 10pt; font-weight: bold; margin: 0; color: #424549; }
.message.user .content, .message.system .content { white-space: pre-wrap; padding-left: 0.5pt; }
.content { margin-top: 4pt; }
.assistant .role { color: #212327; }
.role .quant { font-weight: normal; color: #595c60; }
.content h1 { font-size: 18pt; margin: 14pt 0 8pt 0; }
.content h2 { font-size: 15pt; margin: 13pt 0 7pt 0; }
.content h3, .content h4 { font-size: 12pt; margin: 12pt 0 6pt 0; }
p { margin: 0 0 8pt 0; }
pre { margin: 13pt 0; padding: 0 12pt; font-family: FiraCode, monospace; font-size: 9pt; line-height: 1.6; white-space: pre-wrap; }
code { font-family: FiraCode, monospace; font-size: 9pt; padding: 0 2pt; }
pre code { padding: 0; }
strong { font-weight: bold; }
ul, ol { margin: 8pt 0 10pt 0; padding-left: 20pt; }
ul[dir=rtl], ol[dir=rtl] { padding: 0 20pt 0 0; }
li { margin: 0 0 5pt 0; }
blockquote { margin: 10pt 0; padding: 0 0 0 12pt; border-left: 2pt solid #93969a; color: #595c60; }
blockquote[dir=rtl] { padding: 0 12pt 0 0; border-left: 0; border-right: 2pt solid #93969a; }
table { width: 100%; border-collapse: collapse; margin-bottom: 10pt; }
th, td { overflow-wrap: normal; border: 0.6pt solid #dbdcde; padding: 5pt 7pt; }
th { font-weight: bold; }
details { display: block; color: #595c60; margin: 0 0 6pt 0; }
summary { display: block; font-style: italic; }
a { color: #212327; }
.formula { font-family: FiraCode, monospace; font-size: 9pt; white-space: pre-wrap; }
.formula-display { display: block; }
hr { border: 0; border-top: 0.7pt solid #dbdcde; margin: 14pt 0; }
"""

_WEBP_IMAGE_SRC = re.compile(r'<img src="data:image/webp;base64,([a-z0-9+/=\s]+)"', re.IGNORECASE)


def _webp_is_lossy(webp: bytes) -> bool:
    position = 12
    while position + 8 <= len(webp):
        fourcc = webp[position : position + 4]
        if fourcc in (b"VP8 ", b"VP8L"):
            return fourcc == b"VP8 "
        size = int.from_bytes(webp[position + 4 : position + 8], "little")
        position += 8 + size + (size & 1)
    return False


def _webp_to_supported(match: re.Match[str]) -> str:
    """MuPDF's Story does not draw WebP; opaque lossy ones become JPEG, since PNG bloats photos."""
    from PIL import Image

    try:
        webp = base64.b64decode(match[1])
        with Image.open(io.BytesIO(webp), formats = ("WEBP",)) as image:
            converted = io.BytesIO()
            if image.mode == "RGB" and _webp_is_lossy(webp):
                kind = "jpeg"
                image.save(converted, "JPEG", quality = 95, icc_profile = image.info.get("icc_profile"))
            else:
                kind = "png"
                image.save(converted, "PNG")
    except (EOFError, OSError, ValueError, Image.DecompressionBombError):
        return match[0]
    encoded = base64.b64encode(converted.getvalue()).decode("ascii")
    return f'<img src="data:image/{kind};base64,{encoded}"'


def _without_code_ligatures(font: bytes) -> bytes:
    """MuPDF cannot map ligature-only glyphs back to their original text."""
    from fontTools.ttLib import TTFont
    with TTFont(io.BytesIO(font), recalcTimestamp = False) as face:
        if "GSUB" not in face:
            return font
        # Fira Code draws operators with contextual alternates. Keep composition,
        # localized forms and script shaping in the original feature list.
        for record in face["GSUB"].table.FeatureList.FeatureRecord:
            if record.FeatureTag in {"calt", "liga", "dlig"}:
                record.Feature.LookupListIndex = []
        output = io.BytesIO()
        face.save(output)
        return output.getvalue()


# Formulas and typed messages keep their newlines.
_KEPT_LINES = re.compile(
    r'(<span class="formula[^>]*>|<div class="content" dir="auto">(?:<p><img[^>]*></p>)*)([^<]*)'
)
_CHECKBOX = re.compile(r"<input\b[^>]*>")
_LINE_TAGS = {"p", "h1", "h2", "h3", "h4", "h5", "h6"}
_INLINE_TAGS = {"a", "code", "del", "em", "img", "span", "strong"}
_BLOCK_TAGS = _LINE_TAGS | {"blockquote", "details", "div", "hr", "ol", "pre", "table", "ul"}


def _number_list(body, ordered) -> None:
    """Story counts every <ol> from 1 and cuts off numbers wider than the list's padding."""
    # Not get_attribute_value: it never returns when another attribute comes first.
    start = ordered.get_attributes().get("start", "1")
    first = int(start) if start.isdecimal() else 1
    items = _items(ordered)
    last = first + len(items) - 1
    rtl = _is_rtl(ordered)
    if last > 99:
        side = "right" if rtl else "left"
        ordered.set_attribute("style", f"padding-{side}: {_number_width(last):.3f}em")
    if first != 1 or rtl:
        for number, item in enumerate(items, start = first):
            _hang_marker(body, item, f"{number}. ", 0 if rtl else _number_width(number))


def _items(listing) -> list:
    items = []
    node = listing.first_child
    while node is not None:
        if node.tagname == "li":
            items.append(node)
        node = node.next
    return items


def _inherited_direction(node) -> str | None:
    node = node.parent
    while node is not None and "dir" not in node.get_attributes():
        node = node.parent
    return _direction(node) if node is not None else None


def _is_rtl(node) -> bool:
    return node.get_attributes().get("dir") == "rtl"


def _direction(node) -> str | None:
    direction = node.get_attributes().get("dir")
    if direction != "auto":
        return direction
    return "rtl" if _first_strong(node) in ("R", "AL") else "ltr"


# set_attribute alone leaves the old value in place, where get_attributes still finds it.
def _set_direction(node, side: str) -> None:
    node.remove_attribute("dir")
    node.set_attribute("dir", side)


def _has_rtl(text: str) -> bool:
    return any(unicodedata.bidirectional(char) in ("R", "AL", "AN") for char in text)


def _first_strong(node) -> str | None:
    if node.is_text:
        kinds = map(unicodedata.bidirectional, node.text)
        return next((kind for kind in kinds if kind in ("L", "R", "AL")), None)
    child = node.first_child
    while child is not None:
        if child.is_text or "dir" not in child.get_attributes():
            if found := _first_strong(child):
                return found
        child = child.next
    return None


_MARK = {"ltr": "\u200e", "rtl": "\u200f", "arabic": "\u061c", "quote": "\u202b\u202c"}
_LETTER = {"L": "ltr", "R": "rtl", "AL": "arabic"}
_EMBED = {"ltr": "\u202a", "rtl": "\u202b"}


@dataclass
class _Run:
    # Text of one side, a bracket, or an isolate with its own runs; no side while it is neutral.
    side: str | None = None
    char: str = ""
    offset: int = 0
    direction: str = ""
    letter: str = ""
    written: bool = False
    after_mark: bool = False
    sign: tuple[list[_Run], int] | None = None
    runs: list[_Run] = field(default_factory = list)


def _resolve(scope) -> None:
    runs = scope.runs
    sides = [run.side for run in runs]

    def before(n):
        return next(filter(None, reversed(sides[:n])), scope.direction)

    openers, pairs = [], []
    for n, run in enumerate(runs):
        if run.char in ("(", "[", "{"):
            openers.append(n)
        elif run.char:
            match = next(
                (m for m in reversed(openers) if runs[m].char + run.char in ("()", "[]", "{}")),
                None,
            )
            if match is not None:
                pairs.append((match, n))
                del openers[openers.index(match) :]
    for start, end in sorted(pairs):
        if inside := set(filter(None, sides[start + 1 : end])):
            sides[start] = sides[end] = (
                scope.direction if scope.direction in inside else before(start)
            )
    for n, run in enumerate(runs):
        if run.char:
            run.side = sides[n]
        elif run.direction:
            after = next(filter(None, sides[n + 1 :]), scope.direction)
            run.side = after if before(n) == after else scope.direction


# Story's bidi algorithm predates U+2066-2069 and bracket pairs (UAX #9, X5a and N0). So isolates become
# embeddings between marks of the side a neutral in their place takes, and brackets get marks of their pair's side.
def _isolate(body, block, side: str) -> None:
    if own := _direction(block):
        side = own
        _set_direction(block, side)
    scopes, texts, ends = [], [], []

    def enter(direction):
        scope = _Run(direction = direction, letter = direction)
        if scopes:
            scopes[-1].runs.append(scope)
            scopes[-1].sign = None
        scopes.append(scope)

    def leave():
        scope = scopes.pop()
        _resolve(scope)
        if scopes:
            scopes[-1].after_mark = True
        return scope

    # Embeddings end with their line; text on the next one opens them again.
    def end_line():
        directions = [leave().direction for _ in scopes[:]]
        for direction in reversed(directions):
            enter(direction)

    def read(node):
        opened = [scope for scope in scopes[1:] if not scope.written] if node.text.strip() else []
        for scope in opened:
            scope.written = True
        scope, marked = scopes[-1], []
        for offset, char in enumerate(node.text):
            if char == "\n" and block.tagname == "pre":
                end_line()
                scope = scopes[-1]
            kind = unicodedata.bidirectional(char)
            sign = scope.sign
            scope.sign = (sign or (marked, offset)) if kind == "ET" else None
            if char in "()[]{}":
                marked.append(_Run(char = char, offset = offset))
                scope.runs.append(marked[-1])
                scope.after_mark = True
                continue
            if char == '"':
                # Story reads a quote as an embedding by the first letter in it, unless one starts right there.
                marked.append(_Run(side = "quote", offset = offset + 1))
            if kind in _LETTER:
                scope.letter = _LETTER[kind]
                scope.after_mark = False
            elif kind not in ("EN", "AN"):
                continue
            elif kind == "EN" and scope.after_mark:
                # A number goes with the last letter, not with the marks of a bracket or an isolate.
                # A sign joins its number, even from another node, except after an Arabic letter.
                place, start = sign if sign and scope.letter != "arabic" else (marked, offset)
                place.append(_Run(side = scope.letter, offset = start))
                scope.after_mark = False
            side = "ltr" if kind != "AN" and scope.letter == "ltr" else "rtl"
            if not scope.runs or scope.runs[-1].side != side:
                scope.runs.append(_Run(side = side))
        texts.append((node, opened, marked))

    def walk(node):
        child = node.first_child
        while child is not None:
            following = child.next
            if child.is_text:
                read(child)
            elif child.tagname in _INLINE_TAGS:
                classes = child.get_attributes().get("class", "")
                is_line = "formula-display" in classes
                if is_line:
                    end_line()
                is_ltr = (child.tagname == "code" and block.tagname != "pre") or classes.startswith(
                    "formula"
                )
                if direction := "ltr" if is_ltr else _direction(child):
                    enter(direction)
                walk(child)
                if direction:
                    child.remove_attribute("dir")
                    ends.append((child, leave()))
                if is_line:
                    end_line()
            else:
                end_line()
                if child.tagname == "pre":
                    child.set_attribute("dir", "ltr")
                if child.tagname != "br":
                    _isolate(body, child, side)
            child = following

    enter(side)
    walk(block)
    leave()
    if side == "ltr" and not any(_has_rtl(node.text) for node, *_ in texts):
        return
    for node, opened, marked in texts:
        text = node.text
        for run in reversed(marked):
            if run.side:
                mark, start = _MARK[run.side], run.offset
                bracket = f"{run.char}{mark}" if run.char else ""
                text = f"{text[:start]}{mark}{bracket}{text[start + len(run.char):]}"
        text = "".join(_MARK[scope.side] + _EMBED[scope.direction] for scope in opened) + text
        if text != node.text:
            node.insert_before(body.create_text_node(text))
            node.remove()
    for node, scope in ends:
        if scope.written:
            node.append_child(body.create_text_node("\u202c" + _MARK[scope.side]))


# As in the HTML export: the paragraph stands on its list's side, its text keeps its own direction.
def _align_with_list(body, node) -> None:
    side, direction = _inherited_direction(node), _direction(node)
    if direction in (None, side) or side is None:
        return
    text = body.create_element("span")
    text.set_attribute("dir", direction)
    while (child := node.first_child) is not None:
        child.remove()
        text.append_child(child)
    node.append_child(text)
    _set_direction(node, side)


def _number_width(number: int) -> float:
    # In Story's sans a digit is 0.556em wide, the dot and the space 0.278em each.
    return 0.556 * (len(str(number)) + 1)


def _hang_marker(body, item, text: str, width: float) -> None:
    item.set_attribute("style", "list-style-type: none")
    marker = body.create_text_node(text)
    style = f"text-indent: -{width:.3f}em"
    node = item.first_child
    while node is not None and node.is_text and not node.text.strip():
        node = node.next
    if node is not None and node.tagname in _LINE_TAGS and node.first_child is not None:
        node.set_attribute("style", style)
        node.first_child.insert_before(marker)
        return
    line = body.create_element("div")
    line.set_attribute("style", style)
    line.append_child(marker)
    if node is None:
        item.append_child(line)
    else:
        node.insert_before(line)
    while node is not None and node.tagname not in _BLOCK_TAGS:
        following = node.next
        node.remove()
        line.append_child(node)
        node = following


# Story drops the rest of a page that starts with bare text after a block.
def _box_loose_text(body, parent) -> None:
    after_block, box = False, None
    node = parent.first_child
    while node is not None:
        following = node.next
        if node.tagname in _BLOCK_TAGS:
            after_block, box = True, None
        elif box is not None or (after_block and not (node.is_text and not node.text.strip())):
            if box is None:
                box = body.create_element("div")
                node.insert_before(box)
            node.remove()
            box.append_child(node)
        node = following


class ChatPdfTooLong(Exception):
    pass


def render_chat_pdf(
    title: str,
    body_html: str,
    model: str | None = None,
) -> bytes:
    """The archive contains only bundled fonts; no filesystem directory is exposed."""
    import pymupdf

    body_html = _CHECKBOX.sub(lambda box: "\u2611" if " checked" in box[0] else "\u2610", body_html)
    # At a page end Story starts over after a table with a margin, and runs past an empty list item.
    body_html = body_html.replace("<table>", "<div><table>").replace("</table>", "</table></div>")
    body_html = body_html.replace("<li></li>", "<li>&#160;</li>")
    if 'dir="' in body_html:
        body_html = _KEPT_LINES.sub(lambda kept: kept[1] + kept[2].replace("\n", "<br>"), body_html)
    heading = html.escape(" ".join(title.split()) or "Conversation")
    model_label = f"Model: {html.escape(model)}" if model else ""
    body_html = _WEBP_IMAGE_SRC.sub(_webp_to_supported, body_html)
    document = (
        '<table class="masthead"><tr><td class="brand">&#160;</td>'
        f'<td class="masthead-model">{model_label}</td></tr></table>'
        f"<h1>{heading}</h1>{body_html}"
    )
    archive = pymupdf.Archive()
    font_dir = Path(__file__).resolve().parents[1] / "assets/pdf"
    for name in ("Hellix-Regular.ttf", "Hellix-SemiBold.ttf", "FiraCode-Regular.ttf"):
        archive.add((_without_code_ligatures(font_dir.joinpath(name).read_bytes()), name))
    story = pymupdf.Story(html = document, user_css = _PDF_CSS, archive = archive)
    # Backgrounds are painted beneath the text after layout: Story has no inline backgrounds and repeats
    # block ones (pre, th) on every later page. set_attribute, not set_id: set_id scans the document per call.
    fills = {}

    def each(name):
        node = story.body.find(name, None, None)
        while node is not None:
            yield node
            node = node.find_next(name, None, None)

    for name in ("div", "li", "blockquote", "details"):
        for parent in list(each(name)):
            _box_loose_text(story.body, parent)
    if 'dir="' in body_html:
        # A list or quote without letters has no side of its own.
        for name in ("ul", "ol", "blockquote"):
            for node in list(each(name)):
                if "dir" not in node.get_attributes() and (side := _inherited_direction(node)):
                    node.set_attribute("dir", side)
        for name in _LINE_TAGS:
            for node in list(each(name)):
                if node.parent.tagname == "li":
                    _align_with_list(story.body, node)
    for ordered in list(each("ol")):
        _number_list(story.body, ordered)
    # Story draws bullets on the left whatever the direction.
    for listing in list(each("ul")):
        if _is_rtl(listing):
            for item in _items(listing):
                _hang_marker(story.body, item, "\u2022 ", 0)
    story.body.find("h1", None, None).set_attribute("dir", "auto")
    if 'dir="' in body_html:
        _isolate(story.body, story.body, "ltr")
    elif _has_rtl(title):
        _isolate(story.body, story.body.find("h1", None, None), "ltr")

    def tag(node, fill):
        identifier = f"pdf-fill-{len(fills)}"
        node.set_attribute("id", identifier)
        fills[identifier] = fill

    for number, pre in enumerate(each("pre")):
        pre.set_attribute("id", f"pdf-block-{number}")
    for node in each("th"):
        tag(node, "th")
    for node in each("td"):
        node.set_attribute("id", "pdf-cell")
    # A code element reports one box per line, so a block's extent on each page needs no per-span ids.
    for node in each("code"):
        block = node.parent
        while block is not None and block.tagname != "pre":
            block = block.parent
        tag(node, block.get_attribute_value("id") if block is not None else "inline")
    block_boxes = {}
    boxes = []

    def record_fill(position):
        kind = fills.get(position.id)
        if kind is None:
            return
        x0, y0, x1, y1 = position.rect
        if kind == "th":
            x0, y0, x1, y1 = x0 - 7, y0 - 5, x1 + 7, y1 + 5
        elif y1 <= y0 or (kind == "inline" and x1 <= x0):
            return
        rect = (
            x0 * scale + where.x0,
            y0 * scale + where.y0,
            x1 * scale + where.x0,
            y1 * scale + where.y0,
        )
        if kind in ("th", "inline"):
            boxes.append((pages, kind, rect))
        elif (old := block_boxes.get((pages, kind))) is None:
            block_boxes[pages, kind] = rect
        else:
            block_boxes[pages, kind] = (
                min(old[0], rect[0]),
                min(old[1], rect[1]),
                max(old[2], rect[2]),
                max(old[3], rect[3]),
            )

    buffer = io.BytesIO()
    writer = pymupdf.DocumentWriter(buffer)
    mediabox = pymupdf.paper_rect("letter")
    where = mediabox + (
        _SIDE_MARGIN_PT,
        _VERTICAL_MARGIN_PT,
        -_SIDE_MARGIN_PT,
        -_VERTICAL_MARGIN_PT,
    )
    # Story lays the rest out below the page when a line ends exactly with it.
    width, height = where.width, where.height - 0.005
    pages = 0
    links = []

    def add_link(position):
        if position.open_close & 1 and (position.href or "").startswith(
            ("http:", "https:", "mailto:")
        ):
            rect = pymupdf.Rect(position.rect) * matrix
            last = links[-1] if links else None
            # One box per word: merge only touching boxes, so text between two anchors stays unlinked.
            if (
                last
                and last[:2] == (pages, position.href)
                and last[2].y0 == rect.y0
                and abs(last[2].x1 - rect.x0) < 0.01
            ):
                last[2].include_rect(rect)
            else:
                links.append((pages, position.href, rect))

    def record_position(position):
        record_fill(position)
        add_link(position)

    more = 1
    while more:
        if pages >= MAX_EXPORT_PAGES:
            writer.close()
            raise ChatPdfTooLong(f"export exceeds {MAX_EXPORT_PAGES} pages")
        device = writer.begin_page(mediabox)
        scale = 1.0
        more, filled = story.place(pymupdf.Rect(0, 0, width, height))
        # MuPDF never shrinks a table below its natural width or splits a row: re-place this page shrunk to fit it,
        # so no column and no end of a row is cut off.
        for _ in range(40):
            positions = []
            story.element_positions(lambda position: positions.append(position))
            if filled[2] > width / scale * 1.001:
                scale = width / filled[2]
            elif any(position.rect[3] > height / scale for position in positions):
                scale *= 0.95
            else:
                break
            more, filled = story.place(pymupdf.Rect(0, 0, width / scale, height / scale))
        matrix = pymupdf.Matrix(scale, 0, 0, scale, where.x0, where.y0)
        if pages == 0:
            first_page_scale = scale
        for position in positions:
            record_position(position)
        story.draw(device, matrix)
        writer.end_page()
        pages += 1
    writer.close()

    pdf = pymupdf.open("pdf", buffer.getvalue())
    try:
        shapes = {}

        def shape_on(number):
            if number not in shapes:
                shapes[number] = pdf[number].new_shape()
            return shapes[number]

        def corner(rect, points):
            return min(0.5, points / max(min(rect.width, rect.height), 1))

        for (number, _), coordinates in block_boxes.items():
            rect = pymupdf.Rect(where.x0, coordinates[1] - 6, where.x1, coordinates[3] + 6) & where
            shape = shape_on(number)
            shape.draw_rect(rect, radius = corner(rect, 5))
            shape.finish(color = (0.85, 0.86, 0.87), fill = (0.973, 0.974, 0.978), width = 0.6)
        for number, kind, coordinates in dict.fromkeys(boxes):
            shape = shape_on(number)
            if kind == "th":
                shape.draw_rect(pymupdf.Rect(coordinates))
                shape.finish(color = None, fill = (0.957, 0.957, 0.957))
            else:
                rect = (pymupdf.Rect(coordinates) + (-2, -1, 2, 1)) & where
                shape.draw_rect(rect, radius = corner(rect, 2))
                shape.finish(color = None, fill = (0.93, 0.934, 0.94))
        for shape in shapes.values():
            shape.commit(overlay = False)
        wordmark = pymupdf.Rect(
            where.x0, where.y0, where.x0 + 74 * first_page_scale, where.y0 + 23 * first_page_scale
        )
        pdf[0].insert_image(wordmark, filename = str(font_dir / "wordmark.png"))
        if len(pdf) > 1:
            for number, page in enumerate(pdf, start = 1):
                page.insert_textbox(
                    pymupdf.Rect(where.x0, mediabox.y1 - 40, where.x1, mediabox.y1 - 22),
                    f"{number} / {len(pdf)}",
                    align = pymupdf.TEXT_ALIGN_RIGHT,
                    fontname = "helv",
                    fontsize = 8,
                    color = (0.38, 0.39, 0.4),
                )
        pdf.set_metadata({"title": " ".join(title.split()), "creator": "Unsloth"})
        for number, group in itertools.groupby(links, key = lambda link: link[0]):
            page = pdf[number]
            for _, uri, rect in group:
                page.insert_link({"kind": pymupdf.LINK_URI, "from": rect, "uri": uri})
        # The CJK fallback font alone is ~2 MB; keep only the glyphs used.
        pdf.subset_fonts()
        return pdf.tobytes(garbage = 3, deflate = True)
    finally:
        pdf.close()


def main() -> int:
    request = json.loads(sys.stdin.buffer.read().decode("utf-8"))
    try:
        pdf = render_chat_pdf(
            str(request.get("title") or ""), str(request["html"]), request.get("model")
        )
    except ChatPdfTooLong as error:
        print(error, file = sys.stderr)
        return TOO_LONG_EXIT_CODE
    sys.stdout.buffer.write(pdf)
    sys.stdout.buffer.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
