# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Model Markdown to Telegram Bot API HTML, split into messages Telegram accepts.

Markdown is parsed with markdown-it (CommonMark with tables and strikethrough), so a reply reads
on the phone as it does in Studio's chat. Telegram's HTML mode knows only a few tags, needs every
other `<`, `>` and `&` escaped, rejects unbalanced or wrongly nested tags, and caps a message at
4096 UTF-16 code units (captions at 1024). Every chunk this module returns is valid on its own:
splitting closes the open tags at the cut and reopens them in the next chunk.
"""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Optional

from markdown_it import MarkdownIt
from markdown_it.tree import SyntaxTreeNode

MESSAGE_LIMIT = 4096
CAPTION_LIMIT = 1024
_MIN_LIMIT = 16

_HR = "──────────"
_MARKDOWN = MarkdownIt("commonmark", {"html": False}).enable(["table", "strikethrough"])
_THINK_PAIR = re.compile(r"<think>.*?</think>", re.S | re.I)
_THINK_CLOSE = re.compile(r"</think>", re.I)
_THINK_OPEN = re.compile(r"<think>", re.I)
_CONTROL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_LANG = re.compile(r"^[A-Za-z0-9_+#.-]{1,32}$")
_SAFE_URL = re.compile(r"^(?:https?://|tg://|mailto:)[^\s<>]*$", re.I)
_TASK = re.compile(r"^\[([ xX])\][ \t]+")
_STYLE = {"strong": "b", "em": "i", "s": "s"}

_TOKEN = re.compile(r"<[^<>]*>|&(?:#\d+|#x[0-9a-fA-F]+|[a-zA-Z]+);|[\s\S]")
_TAG_NAME = re.compile(r"^</?([a-zA-Z-]+)")


def _u16(text: str) -> int:
    return len(text.encode("utf-16-le", "surrogatepass")) // 2


def utf16_len(text: str) -> int:
    """Length as Telegram counts it: UTF-16 code units."""
    return _u16(text)


def _strip_think(text: str) -> str:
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
    return _CONTROL.sub("", _strip_think(text))


def _escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def markdown_to_telegram_html(md: str) -> str:
    """Markdown as Telegram HTML (parse_mode HTML); may exceed one message."""
    return _join(SyntaxTreeNode(_MARKDOWN.parse(_clean(md))).children, lambda node: _block(node))


def _join(nodes: list[SyntaxTreeNode], render) -> str:
    """Rendered blocks with the spacing of the source: a blank line where it had one."""
    out, end = "", None
    for node in nodes:
        text = render(node)
        if not text:
            continue
        start = node.map[0] if node.map else None
        if out:
            out += "\n" if start is not None and start == end else "\n\n"
        out += text
        # Where its last line of content ends: a list's own range runs on over blank lines.
        while node.children and node.children[-1].map:
            node = node.children[-1]
        end = node.map[1] if node.map else None
    return out


def _block(node: SyntaxTreeNode, quoted: bool = False) -> str:
    kind = node.type
    if kind == "paragraph":
        return _inline(node.children[0])
    if kind == "heading":
        text = _inline(node.children[0], frozenset({"b"}))
        return f"<b>{text}</b>" if text else ""
    if kind in ("bullet_list", "ordered_list"):
        return _list(node, quoted)
    if kind == "blockquote":
        # Telegram cannot nest a quote in a quote: an inner one joins the outer.
        inner = _join(node.children, lambda child: _block(child, True))
        return inner if quoted or not inner else f"<blockquote>{inner}</blockquote>"
    if kind in ("fence", "code_block"):
        code = node.content.strip("\n")
        if not code.strip():
            return ""
        lang = (node.info or "").split()[0] if (node.info or "").strip() else ""
        if quoted:
            return _escape(code)
        if lang and _LANG.match(lang):
            return f'<pre><code class="language-{lang}">{_escape(code)}</code></pre>'
        return f"<pre>{_escape(code)}</pre>"
    if kind == "hr":
        return _HR
    if kind == "table":
        table = _table_text(
            [[_plain(cell.children[0]) for cell in row.children] for row in _rows(node)]
        )
        return _escape(table) if quoted else f"<pre>{_escape(table)}</pre>"
    return _escape(node.content)


def _list(
    node: SyntaxTreeNode,
    quoted: bool,
    depth: int = 0,
) -> str:
    def item(entry: SyntaxTreeNode) -> str:
        marker = "• " if node.type == "bullet_list" else f"{entry.info}{entry.markup} "
        body = _join(
            entry.children,
            lambda child: _list(child, quoted, depth + 1)
            if child.type in ("bullet_list", "ordered_list")
            else _block(child, quoted),
        )
        task = _TASK.match(body)
        if task:
            body = ("☑ " if task.group(1) in "xX" else "☐ ") + body[task.end() :]
        return "  " * depth + marker + body

    return _join(node.children, item)


def _inline(node: SyntaxTreeNode, open_tags: frozenset = frozenset()) -> str:
    out = []
    for child in node.children:
        kind = child.type
        if kind == "text":
            out.append(_escape(child.content))
        elif kind in ("softbreak", "hardbreak"):
            out.append("\n")
        elif kind == "code_inline":
            # Telegram allows no code inside a link: there it is plain text.
            code = _escape(child.content)
            out.append(code if "a" in open_tags else f"<code>{code}</code>")
        elif kind in _STYLE:
            tag = _STYLE[kind]
            inner = _inline(child, open_tags | {tag})
            out.append(inner if tag in open_tags else f"<{tag}>{inner}</{tag}>")
        elif kind in ("link", "image"):
            url = str(child.attrs.get("href") or child.attrs.get("src") or "")
            label = _inline(child, open_tags | {"a"}) or _escape(url)
            if _SAFE_URL.match(url) and "a" not in open_tags:
                out.append(f'<a href="{_escape(url).replace(chr(34), "&quot;")}">{label}</a>')
            else:
                out.append(label)
        else:
            out.append(_escape(child.content))
    return "".join(out)


def _plain(node: SyntaxTreeNode) -> str:
    """The visible text of an inline node, without formatting."""
    return html.unescape(re.sub(r"<[^<>]*>", "", _inline(node)))


def _rows(table: SyntaxTreeNode) -> list[SyntaxTreeNode]:
    return [row for section in table.children for row in section.children]


def _display_width(text: str) -> int:
    width = 0
    for ch in text:
        if unicodedata.combining(ch):
            continue
        width += 2 if unicodedata.east_asian_width(ch) in ("W", "F") else 1
    return width


def _table_text(rows: list[list[str]]) -> str:
    columns = max(len(row) for row in rows)
    cells = [row + [""] * (columns - len(row)) for row in rows]
    widths = [max(_display_width(row[c]) for row in cells) for c in range(columns)]

    def line(row: list[str]) -> str:
        padded = [cell + " " * (widths[c] - _display_width(cell)) for c, cell in enumerate(row)]
        return " | ".join(padded).rstrip()

    out = [line(cells[0]), "-+-".join("-" * w for w in widths)]
    out.extend(line(row) for row in cells[1:])
    return "\n".join(out)


def plain_from_html(text: str) -> str:
    """Visible text of Telegram HTML: tags dropped, entities decoded."""
    return html.unescape(re.sub(r"<[^<>]*>", "", text))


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


def quoted_chunks(
    label: str,
    text: str,
    limit: int = MESSAGE_LIMIT,
) -> list[str]:
    """The owner's own message from another channel, as the bot can post it: a bold label, then
    the text as typed (not read as Markdown) in a quote. Long text continues the quote."""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = text.encode("utf-16-le", "surrogatepass").decode("utf-16-le", "replace")
    body = _escape(_CONTROL.sub("", text).strip())
    head = f"<b>{_escape(label)}</b>"
    if not body:
        return [head]
    # Split without the label, so the cut never falls right after it and leaves it alone.
    chunks = split_html(f"<blockquote>{body}</blockquote>", limit - _u16(head) - 1)
    return [f"{head}\n{chunks[0]}", *chunks[1:]]
