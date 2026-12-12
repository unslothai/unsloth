# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Model Markdown to Telegram Bot API HTML, split into messages Telegram accepts.

Telegram's HTML mode knows only a few tags, needs every other `<`, `>` and `&` escaped, rejects
unbalanced tags, and caps a message at 4096 UTF-16 code units (captions at 1024). Every chunk this
module returns is valid on its own: splitting closes the open tags at the cut and reopens them in
the next chunk. Anything that does not parse cleanly as Markdown stays as escaped literal text.
"""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Optional

MESSAGE_LIMIT = 4096
CAPTION_LIMIT = 1024
_MIN_LIMIT = 16

_HR = "──────────"
_MAX_URL = 2048
_MAX_EMPHASIS_LINE = 10000
# Placeholders carry already rendered inline pieces (code spans, links, escapes) through emphasis.
_PH_OPEN, _PH_CLOSE = "", ""
_PH = re.compile("(\\d+)")

_THINK_PAIR = re.compile(r"<think>.*?</think>", re.S | re.I)
_THINK_CLOSE = re.compile(r"</think>", re.I)
_THINK_OPEN = re.compile(r"<think>", re.I)
_CONTROL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")

_FENCE_OPEN = re.compile(
    r"^(?P<indent>[ \t]*)(?P<fence>`{3,}|~{3,})[ \t]*(?P<info>[^`\n]*?)[ \t]*$"
)
_LANG = re.compile(r"^[A-Za-z0-9_+#.-]{1,32}$")
_HR_LINE = re.compile(r"^ {0,3}([-*_])[ \t]*(?:\1[ \t]*){2,}$")
_HEADING = re.compile(r"^ {0,3}(#{1,6})(?:[ \t]+(.*?))?(?:[ \t]+#+)?[ \t]*$")
_BULLET = re.compile(r"^([ \t]*)[-*+][ \t]+(.*)$")
_NUMBERED = re.compile(r"^([ \t]*)(\d{1,9}[.)])[ \t]+(.*)$")
_TASK = re.compile(r"^\[([ xX])\][ \t]+")
_QUOTE = re.compile(r"^ {0,3}>")
_QUOTE_MARKS = re.compile(r"^ {0,3}(?:>[ \t]?)+")
_TABLE_SEP_CELL = re.compile(r"^\s*:?-{1,}:?\s*$")
_CELL_SPLIT = re.compile(r"(?<!\\)\|")

_INLINE_TOKEN = re.compile(
    r"(?<!`)(?P<ticks>`+)(?!`)(?P<body>.+?)(?<!`)(?P=ticks)(?!`)|\\(?P<esc>[!-/:-@\[-`{-~])"
)
_LINK = re.compile(
    r"(?P<img>!?)\[(?P<text>[^\[\]\n]*)\]\(\s*"
    r"(?P<url><[^<>\n]*>|[^\s()<>]*(?:\([^\s()<>]*\)[^\s()<>]*)*)"
    r"(?:\s+(?:\"[^\"\n]*\"|'[^'\n]*'))?\s*\)"
    r"|<(?P<auto>(?:https?|mailto|tg):[^\s<>]+)>"
)
_SAFE_SCHEME = re.compile(r"^(?:https?://|tg://|mailto:)", re.I)

_EMPHASIS = (
    ("bi", re.compile(r"\*\*\*(?=[^\s*])(.{1,2000}?)(?<=[^\s*])\*\*\*")),
    ("b", re.compile(r"\*\*(?=\S)(.{1,2000}?)(?<=\S)\*\*")),
    ("b", re.compile(r"(?<!\w)__(?=\S)(.{1,2000}?)(?<=\S)__(?!\w)")),
    ("s", re.compile(r"~~(?=\S)(.{1,2000}?)(?<=\S)~~")),
    ("i", re.compile(r"(?<![\w*])\*(?=[^\s*])(.{1,2000}?)(?<=[^\s*])\*(?![\w*])")),
    ("i", re.compile(r"(?<!\w)_(?=[^\s_])(.{1,2000}?)(?<=[^\s_])_(?!\w)")),
)
# `__init__` and friends are Python names, not bold.
_DUNDER_BODY = re.compile(r"^[a-z0-9_]+$")

_TOKEN = re.compile(r"<[^<>]*>|&(?:#\d+|#x[0-9a-fA-F]+|[a-zA-Z]+);|[\s\S]")
_TAG_NAME = re.compile(r"^</?([a-zA-Z-]+)")


def _u16(text: str) -> int:
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


def utf16_len(text: str) -> int:
    """Length as Telegram counts it: UTF-16 code units."""
    return _u16(text)


def strip_think(text: str) -> str:
    """Drop reasoning: closed think blocks, anything before a stray close tag, an unclosed open tag on."""
    text = _THINK_PAIR.sub("", text)
    closes = list(_THINK_CLOSE.finditer(text))
    if closes:
        text = text[closes[-1].end() :]
    opened = _THINK_OPEN.search(text)
    if opened:
        text = text[: opened.start()]
    return text


def _clean(text: str) -> str:
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    # Lone surrogates cannot be sent as JSON text; a split pair is rejoined.
    text = text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
    return _CONTROL.sub("", strip_think(text))


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _escape_attr(text: str) -> str:
    return _escape(text).replace('"', "&quot;")


# --- inline ---------------------------------------------------------------------------------


class _Inline:
    """Inline Markdown of one line, as Telegram HTML (or plain text when plain=True)."""

    def __init__(self, plain: bool):
        self.plain = plain
        self.store: list[tuple[str, str]] = []  # (rendered, plain-in-link rendering)

    def _ph(
        self,
        rendered: str,
        in_link: Optional[str] = None,
    ) -> str:
        self.store.append((rendered, rendered if in_link is None else in_link))
        return f"{_PH_OPEN}{len(self.store) - 1}{_PH_CLOSE}"

    def _restore(
        self,
        text: str,
        in_link: bool = False,
    ) -> str:
        def sub(match: re.Match) -> str:
            rendered, link_form = self.store[int(match.group(1))]
            return link_form if in_link else rendered

        # Placeholders nest (a link holds its text's code spans), so repeat until none is left.
        for _ in range(4):
            if _PH_OPEN not in text:
                break
            text = _PH.sub(sub, text)
        return text

    def _esc(self, text: str) -> str:
        return text if self.plain else _escape(text)

    def render(
        self,
        text: str,
        disabled: frozenset = frozenset(),
    ) -> str:
        text = _INLINE_TOKEN.sub(self._token, text)
        text = _LINK.sub(lambda m: self._link(m, disabled), text)
        return self._restore(self._emphasis(self._esc(text), disabled))

    def _token(self, match: re.Match) -> str:
        if match.group("esc") is not None:
            return self._ph(self._esc(match.group("esc")))
        body = match.group("body")
        if body.strip() and body.startswith(" ") and body.endswith(" "):
            body = body[1:-1]
        if self.plain:
            return self._ph(body)
        # Telegram does not allow code inside a link, so a link shows the span as text.
        return self._ph(f"<code>{_escape(body)}</code>", _escape(body))

    def _link(self, match: re.Match, disabled: frozenset) -> str:
        if match.group("auto") is not None:
            url, label, image = match.group("auto"), "", False
        else:
            url, label, image = match.group("url"), match.group("text"), bool(match.group("img"))
            if url.startswith("<") and url.endswith(">"):
                url = url[1:-1]
        url = (
            self._restore(url, in_link = True)
            if self.plain
            else _raw_from_placeholders(url, self.store)
        )
        label_out = self._emphasis(self._esc(label), disabled | {"a"}) if label.strip() else ""
        safe = (
            bool(url)
            and len(url) <= _MAX_URL
            and _SAFE_SCHEME.match(url)
            and not re.search(r"\s", url)
        )
        if not label_out:
            label_out = self._esc("image") if image and safe else self._esc(url if safe else label)
        if not safe:
            return self._ph(self._restore(label_out, in_link = True) if not self.plain else label_out)
        if self.plain:
            label_text = self._restore(label_out)
            return self._ph(url if label_text == url else f"{label_text} ({url})")
        anchor = f'<a href="{_escape_attr(url)}">{self._restore(label_out, in_link = True)}</a>'
        return self._ph(anchor)

    def _emphasis(self, text: str, disabled: frozenset) -> str:
        if len(text) > _MAX_EMPHASIS_LINE or not any(ch in text for ch in "*_~"):
            return text
        out: list[str] = []
        pos = 0
        cached: dict[int, Optional[re.Match]] = {}
        while True:
            best: Optional[tuple[int, re.Match]] = None
            for index, (_tag, pattern) in enumerate(_EMPHASIS):
                found = cached.get(index, False)
                if found is False or (found is not None and found.start() < pos):
                    found = pattern.search(text, pos)
                    cached[index] = found
                if found is not None and (best is None or found.start() < best[1].start()):
                    best = (index, found)
            if best is None:
                break
            index, match = best
            tag = _EMPHASIS[index][0]
            body = match.group(1)
            if index == 2 and _DUNDER_BODY.match(body):
                out.append(text[pos : match.start() + 2])
                pos = match.start() + 2
                continue
            tags = [t for t in ("b", "i") if t in tag] if tag == "bi" else [tag]
            inner = self._emphasis(body, disabled | set(tags))
            if not self.plain:
                for t in reversed([t for t in tags if t not in disabled]):
                    inner = f"<{t}>{inner}</{t}>"
            out.append(text[pos : match.start()])
            out.append(inner)
            pos = match.end()
        out.append(text[pos:])
        return "".join(out)


def _raw_from_placeholders(text: str, store: list[tuple[str, str]]) -> str:
    # A URL keeps its literal characters: an escape placeholder holds the escaped character.
    return _PH.sub(lambda m: html.unescape(re.sub(r"<[^>]+>", "", store[int(m.group(1))][0])), text)


def _strip_inline(text: str) -> str:
    return _Inline(plain = True).render(text)


# --- blocks ---------------------------------------------------------------------------------


def _display_width(text: str) -> int:
    width = 0
    for ch in text:
        if unicodedata.combining(ch):
            continue
        width += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return width


def _split_row(line: str) -> list[str]:
    row = line.strip()
    if row.startswith("|"):
        row = row[1:]
    if row.endswith("|") and not row.endswith("\\|"):
        row = row[:-1]
    return [cell.strip().replace("\\|", "|") for cell in _CELL_SPLIT.split(row)]


def _is_table_separator(line: str) -> bool:
    if "|" not in line or "-" not in line:
        return False
    cells = _split_row(line)
    return bool(cells) and all(_TABLE_SEP_CELL.match(cell) for cell in cells)


def _table_text(rows: list[list[str]]) -> str:
    cells = [[_strip_inline(cell) for cell in row] for row in rows]
    columns = max(len(row) for row in cells)
    for row in cells:
        row.extend([""] * (columns - len(row)))
    widths = [max(_display_width(row[c]) for row in cells) for c in range(columns)]

    def line(row: list[str]) -> str:
        padded = [cell + " " * (widths[c] - _display_width(cell)) for c, cell in enumerate(row)]
        return " | ".join(padded).rstrip()

    out = [line(cells[0]), "-+-".join("-" * w for w in widths)]
    out.extend(line(row) for row in cells[1:])
    return "\n".join(out)


def _render_line(line: str, inline: _Inline, plain: bool) -> str:
    if _HR_LINE.match(line):
        return _HR
    heading = _HEADING.match(line)
    if heading:
        text = (heading.group(2) or "").strip()
        if not text:
            return ""
        if plain:
            return inline.render(text)
        return f"<b>{inline.render(text, frozenset({'b'}))}</b>"
    expanded = line.expandtabs(4)
    bullet = _BULLET.match(expanded)
    if bullet:
        indent, body = bullet.group(1)[:12], bullet.group(2)
        task = _TASK.match(body)
        mark = "• "
        if task:
            mark += "☑ " if task.group(1) in "xX" else "☐ "
            body = body[task.end() :]
        return f"{indent}{mark}{inline.render(body)}"
    numbered = _NUMBERED.match(expanded)
    if numbered:
        return f"{numbered.group(1)[:12]}{numbered.group(2)} {inline.render(numbered.group(3))}"
    return inline.render(line.strip())


def _render(md: str, plain: bool) -> str:
    lines = _clean(md).split("\n")
    out: list[str] = []
    i = 0

    def add(piece: str) -> None:
        if piece == "":
            if out and out[-1] != "":
                out.append("")
        else:
            out.append(piece)

    while i < len(lines):
        line = lines[i]
        fence = _FENCE_OPEN.match(line)
        if fence:
            marker = fence.group("fence")
            closing = re.compile(
                r"^[ \t]*" + re.escape(marker[0]) + "{" + str(len(marker)) + r",}[ \t]*$"
            )
            indent = len(fence.group("indent"))
            body: list[str] = []
            i += 1
            while i < len(lines) and not closing.match(lines[i]):
                raw = lines[i]
                strip = min(indent, len(raw) - len(raw.lstrip(" ")))
                body.append(raw[strip:])
                i += 1
            i += 1  # the closing fence, or past the end when the block was never closed
            code = "\n".join(body).strip("\n")
            if not code.strip():
                continue
            lang = (
                (fence.group("info") or "").split()[0]
                if (fence.group("info") or "").strip()
                else ""
            )
            if plain:
                add(code)
            elif lang and _LANG.match(lang):
                add(f'<pre><code class="language-{lang}">{_escape(code)}</code></pre>')
            else:
                add(f"<pre>{_escape(code)}</pre>")
            continue
        if "|" in line and i + 1 < len(lines) and _is_table_separator(lines[i + 1]):
            rows = [_split_row(line)]
            i += 2
            while i < len(lines) and "|" in lines[i] and lines[i].strip():
                rows.append(_split_row(lines[i]))
                i += 1
            table = _table_text(rows)
            add(table if plain else f"<pre>{_escape(table)}</pre>")
            continue
        if _QUOTE.match(line):
            quoted: list[str] = []
            while i < len(lines) and _QUOTE.match(lines[i]):
                quoted.append(_QUOTE_MARKS.sub("", lines[i]))
                i += 1
            inline = _Inline(plain)
            rendered = [_render_line(q, inline, plain) for q in quoted]
            text = "\n".join(rendered).strip("\n")
            if text.strip():
                if plain:
                    add("\n".join(f"> {r}".rstrip() for r in text.split("\n")))
                else:
                    add(f"<blockquote>{text}</blockquote>")
            continue
        if not line.strip():
            add("")
            i += 1
            continue
        add(_render_line(line.rstrip(), _Inline(plain), plain))
        i += 1
    while out and out[-1] == "":
        out.pop()
    return "\n".join(out).strip("\n")


def markdown_to_telegram_html(md: str) -> str:
    """Markdown as Telegram HTML (parse_mode HTML); may exceed one message."""
    return _render(md, plain = False)


def markdown_to_plain(md: str) -> str:
    """Markdown with its markers stripped, for messages sent without parse_mode."""
    return _render(md, plain = True)


def plain_from_html(text: str) -> str:
    """Visible text of Telegram HTML: tags dropped, entities decoded."""
    return html.unescape(re.sub(r"<[^<>]*>", "", text))


# --- splitting ------------------------------------------------------------------------------


def _split(text: str, limit: int, is_html: bool) -> list[str]:
    if limit < _MIN_LIMIT:
        raise ValueError(f"limit must be at least {_MIN_LIMIT}")
    tokens = _TOKEN.findall(text) if is_html else list(text)
    n = len(tokens)
    width = [_u16(t) for t in tokens]
    kind = [0] * n  # 1 open tag, -1 close tag, 0 text or entity
    name: list[str] = [""] * n
    partner: dict[int, int] = {}
    if is_html:
        open_stack: list[int] = []
        for k, tok in enumerate(tokens):
            if len(tok) > 1 and tok[0] == "<":
                tag = _TAG_NAME.match(tok)
                name[k] = tag.group(1).lower() if tag else ""
                if tok.startswith("</"):
                    kind[k] = -1
                    if open_stack:
                        partner[open_stack.pop()] = k
                else:
                    kind[k] = 1
                    open_stack.append(k)
    skip: set[int] = set()

    def drop_pair(open_index: int) -> None:
        skip.add(open_index)
        if open_index in partner:
            skip.add(partner[open_index])

    def close_len(open_index: int) -> int:
        return len(name[open_index]) + 3

    chunks: list[str] = []
    i = 0
    stack: list[int] = []
    while i < n:
        prefix = "".join(tokens[k] for k in stack)
        length = sum(width[k] for k in stack)
        closers = sum(close_len(k) for k in stack)
        cur = list(stack)
        j = i
        best: dict[int, tuple[int, tuple[int, ...]]] = {}
        last: Optional[tuple[int, tuple[int, ...]]] = None
        blocked = -1
        while j < n:
            if j in skip:
                j += 1
                continue
            w = width[j]
            if kind[j] == 1:
                if length + w + closers + close_len(j) > limit:
                    blocked = j
                    break
                cur.append(j)
                closers += close_len(j)
            elif kind[j] == -1:
                if cur:
                    cur.pop()
                closers -= w
            elif length + w + closers > limit:
                blocked = j
                break
            length += w
            j += 1
            tok = tokens[j - 1]
            if kind[j - 1] == 1:
                continue  # never end a chunk on an empty open tag
            state = (j, tuple(cur))
            if tok == "\n":
                if cur:
                    best[2] = state
                else:
                    prev = j - 2
                    while prev >= i and prev in skip:
                        prev -= 1
                    best[4 if prev >= i and tokens[prev] == "\n" else 3] = state
            elif tok == " ":
                best[1] = state
            last = state
        if j >= n:
            body = "".join(tokens[k] for k in range(i, n) if k not in skip)
            tail = "".join(f"</{name[k]}>" for k in reversed(cur))
            _emit(chunks, prefix + body + tail, is_html)
            break
        choice = next((best[p] for p in (4, 3, 2, 1) if p in best), last)
        if choice is None:
            # No text fits beside the open tags: drop formatting rather than exceed the limit.
            if stack:
                drop_pair(stack.pop())
            elif cur:
                drop_pair(cur[-1])
            elif blocked >= 0 and kind[blocked] == 1:
                drop_pair(blocked)
            else:
                raise ValueError("limit too small for a single character")
            continue
        end, state_stack = choice
        cur = list(state_stack)
        # Close tags right after the cut cost nothing (they equal the closers), so keep them here.
        while end < n and (end in skip or kind[end] == -1):
            if end not in skip and cur:
                cur.pop()
            end += 1
        body = "".join(tokens[k] for k in range(i, end) if k not in skip)
        tail = "".join(f"</{name[k]}>" for k in reversed(cur))
        _emit(chunks, prefix + body + tail, is_html)
        i = end
        stack = cur
    return chunks


def _emit(chunks: list[str], chunk: str, is_html: bool) -> None:
    chunk = chunk.strip()
    visible = plain_from_html(chunk) if is_html else chunk
    if visible.strip():
        chunks.append(chunk)


def split_html(text: str, limit: int = MESSAGE_LIMIT) -> list[str]:
    """Split Telegram HTML into balanced chunks of at most limit UTF-16 units."""
    return _split(text, limit, True) if text.strip() else []


def split_plain(text: str, limit: int = MESSAGE_LIMIT) -> list[str]:
    """Split plain text into chunks of at most limit UTF-16 units, at blank lines, lines, spaces."""
    return _split(text, limit, False) if text and text.strip() else []


def render_chunks(md: str, limit: int = MESSAGE_LIMIT) -> list[str]:
    """Markdown as Telegram HTML messages, each valid on its own and within limit."""
    return split_html(markdown_to_telegram_html(md), limit)


def plain_chunks(md: str, limit: int = MESSAGE_LIMIT) -> list[str]:
    """Markdown as plain-text messages, for when Telegram rejects the HTML."""
    return split_plain(markdown_to_plain(md), limit)


def _boundaries(md: str) -> list[list[int]]:
    """Cut points in md, best first: blank lines and line ends outside code fences, then any line end,
    then spaces."""
    blank: list[int] = []
    lines: list[int] = []
    any_line: list[int] = []
    spaces = [m.start() for m in re.finditer(r" ", md)]
    in_fence: Optional[str] = None
    pos = 0
    for line in md.split("\n"):
        end = pos + len(line)
        fence = _FENCE_OPEN.match(line)
        if in_fence is None and fence:
            in_fence = fence.group("fence")[0]
        elif in_fence is not None and line.strip().startswith(in_fence * 3):
            in_fence = None
        if in_fence is None:
            (blank if not line.strip() else lines).append(end)
        any_line.append(end)
        pos = end + 1
    return [blank, lines, any_line, spaces]


def caption_html(md: str, limit: int = CAPTION_LIMIT) -> tuple[str, str]:
    """(caption HTML within limit, Markdown left over to send as a message after the file)."""
    md = _clean(md).strip()
    if not md:
        return "", ""
    full = markdown_to_telegram_html(md)
    if _u16(full) <= limit:
        return full, ""
    for tier in _boundaries(md):
        fitting = [cut for cut in tier if 0 < cut < len(md)]
        lo, hi, found = 0, len(fitting) - 1, None
        while lo <= hi:
            mid = (lo + hi) // 2
            head = markdown_to_telegram_html(md[: fitting[mid]])
            if head.strip() and _u16(head) <= limit:
                found = mid
                lo = mid + 1
            else:
                hi = mid - 1
        if found is not None:
            cut = fitting[found]
            return markdown_to_telegram_html(md[:cut]), md[cut:].strip()
    return "", md
