# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Markdown to Telegram HTML: conversion rules, and chunks that Telegram's parser accepts."""

from __future__ import annotations

import random
import re

import pytest

from core.claw.telegram_format import (
    caption_html,
    markdown_to_telegram_html,
    plain_chunks,
    plain_from_html,
    render_chunks,
    split_plain,
    utf16_len,
)
from ._fake_telegram_api import _html_error

_ALLOWED = {"b", "i", "u", "s", "code", "pre", "a", "blockquote"}
_TAG = re.compile(r"<(/?)([a-zA-Z-]+)((?:\s[^<>]*)?)>")


def strict_error(text: str) -> str | None:
    """The fake's parser check plus the Bot API nesting rules and this module's own tag subset."""
    err = _html_error(text)
    if err:
        return err
    stack: list[str] = []
    for match in _TAG.finditer(text):
        closing, tag, attrs = match.group(1), match.group(2), match.group(3).strip()
        if tag not in _ALLOWED:
            return f"tag {tag} outside the subset"
        if closing:
            stack.pop()
            continue
        parent = stack[-1] if stack else None
        if tag == "a" and not re.fullmatch(r'href="[^"<>]*"', attrs):
            return f"bad a attributes {attrs!r}"
        if tag == "code" and parent == "pre":
            if attrs and not re.fullmatch(r'class="language-[A-Za-z0-9_+#.-]+"', attrs):
                return f"bad code attributes {attrs!r}"
        elif tag != "a" and attrs:
            return f"unexpected attributes on {tag}"
        if parent in ("code", "pre") and not (parent == "pre" and tag == "code"):
            return f"{tag} inside {parent}"
        if tag in ("pre", "blockquote") and stack:
            return f"block {tag} nested in {stack}"
        if tag in ("a", "code") and any(t in ("a", "code") for t in stack):
            return f"{tag} inside {stack}"
        stack.append(tag)
    return None


def assert_chunks_ok(chunks: list[str], limit: int = 4096) -> None:
    for chunk in chunks:
        assert chunk.strip()
        assert len(chunk) <= limit
        assert utf16_len(chunk) <= limit, (utf16_len(chunk), limit)
        err = strict_error(chunk)
        assert err is None, (err, chunk[:400])
        assert plain_from_html(chunk).strip(), chunk[:200]


def html(md: str) -> str:
    out = markdown_to_telegram_html(md)
    assert strict_error(out) is None, (strict_error(out), out)
    return out


# --- conversion -------------------------------------------------------------------------------


def test_escapes_text():
    assert html("a < b && c > d") == "a &lt; b &amp;&amp; c &gt; d"
    assert html("<script>alert(1)</script>") == "&lt;script&gt;alert(1)&lt;/script&gt;"
    assert html("&amp; stays literal") == "&amp;amp; stays literal"


def test_emphasis():
    assert html("**b** and __b2 words__") == "<b>b</b> and <b>b2 words</b>"
    assert html("*i* and _i_") == "<i>i</i> and <i>i</i>"
    assert html("~~gone~~") == "<s>gone</s>"
    assert html("***both***") == "<b><i>both</i></b>"
    assert html("**bold with *italic* inside**") == "<b>bold with <i>italic</i> inside</b>"


def test_no_false_italics():
    assert html("snake_case_name and my_var_x") == "snake_case_name and my_var_x"
    assert html("2*3*4 = 24") == "2*3*4 = 24"
    assert html("a * b * c") == "a * b * c"
    assert html("__init__ and __name__") == "__init__ and __name__"
    assert html("unbalanced **bold and *it") == "unbalanced **bold and *it"


def test_crossing_markers_stay_valid():
    for md in (
        "**a *b** c*",
        "*a **b* c**",
        "~~a **b~~ c**",
        "_a *b_ c*",
        "**a [x](https://e.com) b**",
    ):
        html(md)


def test_inline_code_is_literal():
    assert html("use `a<b> **not bold** &x`") == "use <code>a&lt;b&gt; **not bold** &amp;x</code>"
    assert html("``code with ` tick``") == "<code>code with ` tick</code>"
    assert html(r"\*not italic\* and \`no code\`") == "*not italic* and `no code`"


def test_fenced_code():
    out = html("```python\nif a < b:\n    print('&')\n```")
    assert (
        out == "<pre><code class=\"language-python\">if a &lt; b:\n    print('&amp;')</code></pre>"
    )
    assert html("```\nplain **x**\n```") == "<pre>plain **x**</pre>"
    # An unclosed fence runs to the end.
    assert (
        html("text\n```js\nlet x = 1")
        == 'text\n<pre><code class="language-js">let x = 1</code></pre>'
    )
    # A language name that is not a plain token is dropped.
    assert html('```bad"lang\nx\n```') == "<pre>x</pre>"


def test_links():
    assert (
        html("[site](https://example.com/a?b=1&c=2)")
        == '<a href="https://example.com/a?b=1&amp;c=2">site</a>'
    )
    assert html('[q](https://e.com/"x")') == '<a href="https://e.com/&quot;x&quot;">q</a>'
    assert html("[wiki](https://en.wikipedia.org/wiki/A_(b))") == (
        '<a href="https://en.wikipedia.org/wiki/A_(b)">wiki</a>'
    )
    assert html("[x](javascript:alert(1))") == "x"
    assert html("[x](ftp://e.com)") == "x"
    assert html("[mail](mailto:a@b.c) [tg](tg://resolve?domain=x)").count("<a href=") == 2
    assert html("<https://e.com>") == '<a href="https://e.com">https://e.com</a>'
    assert (
        html("[**bold** `code`](https://e.com)") == '<a href="https://e.com"><b>bold</b> code</a>'
    )
    assert html("![alt text](https://e.com/p.png)") == '<a href="https://e.com/p.png">alt text</a>'


def test_headings_lists_quotes_rules():
    assert html("# Title") == "<b>Title</b>"
    assert html("### **Already bold**") == "<b>Already bold</b>"
    assert html("- one\n* two\n+ three") == "• one\n• two\n• three"
    assert html("  - nested") == "  • nested"
    assert html("1. first\n2) second") == "1. first\n2) second"
    assert html("- [ ] todo\n- [x] done") == "• ☐ todo\n• ☑ done"
    assert html("> quoted **b**\n> more") == "<blockquote>quoted <b>b</b>\nmore</blockquote>"
    assert html(">> nested quote") == "<blockquote>nested quote</blockquote>"
    assert html("---") == "──────────"
    assert html("* * *") == "──────────"


def test_table():
    out = html("| name | qty |\n|---|--:|\n| apple | 3 |\n| **kiwi** | 12 |")
    assert out == "<pre>name  | qty\n------+----\napple | 3\nkiwi  | 12</pre>"
    # Pipes without a separator row are just text.
    assert html("a | b\nc | d") == "a | b\nc | d"


def test_think_stripped():
    assert html("<think>secret plan</think>Answer") == "Answer"
    assert html("leaked reasoning</think>\nAnswer") == "Answer"
    assert html("Answer<think>unfinished") == "Answer"
    assert render_chunks("<think>only thoughts</think>") == []


def test_blank_lines_collapse():
    assert html("a\n\n\n\nb") == "a\n\nb"
    assert render_chunks("") == []
    assert render_chunks("   \n\n  ") == []
    assert plain_chunks("") == []


# --- splitting --------------------------------------------------------------------------------


def test_split_prefers_blank_lines():
    paragraphs = [f"Paragraph {n} " + "word " * 150 for n in range(12)]
    chunks = render_chunks("\n\n".join(paragraphs))
    assert len(chunks) > 1
    assert_chunks_ok(chunks)
    for chunk in chunks:
        assert chunk.startswith("Paragraph")
    assert "".join(chunks).count("Paragraph") == 12


def test_long_code_block_is_reopened():
    code = "\n".join(f"line_{n} = {n} * 2  # <&>" for n in range(800))
    chunks = render_chunks(f"Intro\n\n```python\n{code}\n```\n\nOutro")
    assert len(chunks) >= 3
    assert_chunks_ok(chunks)
    code_chunks = [c for c in chunks if "line_" in c]
    for chunk in code_chunks:
        assert chunk.startswith('<pre><code class="language-python">'), chunk[:60]
        assert chunk.count("</code></pre>") == 1
    assert chunks[0] == "Intro" or chunks[0].startswith("Intro")
    assert chunks[-1].endswith("</code></pre>\n\nOutro")
    joined = "\n".join(plain_from_html(c) for c in code_chunks)
    assert joined.count("line_") == 800


def test_long_line_without_spaces_hard_cut():
    chunks = render_chunks("x" * 9000)
    assert [len(c) for c in chunks] == [4096, 4096, 808]
    chunks = render_chunks("**" + "x" * 1900 + "**", limit = 500)
    assert len(chunks) == 4
    assert_chunks_ok(chunks, 500)
    assert all(c.startswith("<b>") and c.endswith("</b>") for c in chunks)
    assert sum(len(plain_from_html(c)) for c in chunks) == 1900


def test_entities_never_cut():
    chunks = render_chunks("&" * 5000, limit = 100)
    assert_chunks_ok(chunks, 100)
    assert sum(len(plain_from_html(c)) for c in chunks) == 5000


def test_emoji_counted_as_utf16():
    chunks = render_chunks("😀" * 3000)
    assert_chunks_ok(chunks)
    assert len(chunks) == 2
    assert utf16_len(chunks[0]) == 4096


def test_small_limit_drops_formatting_that_cannot_fit():
    long_url = "https://e.com/" + "p" * 200
    chunks = render_chunks(f"[link]({long_url}) after", limit = 64)
    assert_chunks_ok(chunks, 64)
    assert "link" in "".join(chunks)


def test_plain_chunks():
    md = "# Head\n**bold** [site](https://e.com) `code`\n\n```\nx < y\n```"
    assert plain_chunks(md) == ["Head\nbold site (https://e.com) code\n\nx < y"]
    long = plain_chunks("word " * 3000)
    assert len(long) == 4
    assert all(utf16_len(c) <= 4096 for c in long)
    assert split_plain("a" * 100, 40) == ["a" * 40, "a" * 40, "a" * 20]


def test_caption_fits_or_overflows():
    assert caption_html("short **caption**") == ("short <b>caption</b>", "")
    md = "\n\n".join(f"Paragraph {n}: " + "text " * 60 for n in range(10))
    caption, overflow = caption_html(md)
    assert caption and utf16_len(caption) <= 1024
    assert strict_error(caption) is None
    assert overflow.startswith("Paragraph")
    assert caption.count("Paragraph") + overflow.count("Paragraph") == 10
    unbreakable = "y" * 3000
    caption, overflow = caption_html(unbreakable)
    assert caption == "" and overflow == unbreakable


# --- property-style ---------------------------------------------------------------------------

_PIECES = [
    "**",
    "*",
    "__",
    "_",
    "~~",
    "`",
    "```",
    "```python\n",
    "\n```\n",
    "[",
    "]",
    "(",
    ")",
    "](https://e.com/x?a=1&b=2)",
    "](javascript:x)",
    "<",
    ">",
    "&",
    "&amp;",
    "&#128512;",
    '"',
    "'",
    "<script>",
    "</b>",
    "<b>",
    "\n",
    "\n\n",
    " ",
    "# ",
    "## ",
    "- ",
    "* ",
    "1. ",
    "> ",
    ">> ",
    "---\n",
    "| a | b |\n|---|---|\n| 1 | 2 |\n",
    "😀",
    "👨‍👩‍👧",
    "日本語",
    "Ünïcödé",
    "\u200b",
    "\t",
    "\\*",
    "\\",
    "<think>",
    "</think>",
    "snake_case",
    "2*3*4",
    "word",
    "longword" * 30,
    "x" * 700,
    "<https://e.com>",
    "![img](https://e.com/i.png)",
    "~",
    "|",
    "\ue000",
    "\ud83d",
    "\x00",
]


def _random_markdown(rng: random.Random) -> str:
    parts = [rng.choice(_PIECES) for _ in range(rng.randint(1, 120))]
    if rng.random() < 0.15:
        parts.append(
            "```\n" + ("code line <&> " * rng.randint(50, 400) + "\n") * rng.randint(1, 20) + "```"
        )
    if rng.random() < 0.1:
        parts.append("z" * rng.randint(4000, 12000))
    if rng.random() < 0.1:
        parts.append("😀" * rng.randint(1000, 5000))
    return "".join(parts)


@pytest.mark.parametrize("seed", range(4))
def test_random_markdown_always_valid(seed):
    rng = random.Random(seed)
    for _ in range(150):
        md = _random_markdown(rng)
        for limit in (4096, 1000, 64):
            assert_chunks_ok(render_chunks(md, limit = limit), limit)
        for chunk in plain_chunks(md):
            assert utf16_len(chunk) <= 4096 and chunk.strip()
        caption, _overflow = caption_html(md)
        if caption:
            assert utf16_len(caption) <= 1024
            assert strict_error(caption) is None


def test_adversarial_inputs():
    cases = [
        "*" * 5000,
        "_" * 5000,
        "`" * 5000,
        "*a " * 3000,
        "[" * 2000 + "](" * 2000,
        "<" * 5000 + "&" * 5000,
        "> " + "**q** " * 2000,
        "| " * 3000 + "\n|---|\n",
        "- " * 5000,
        "\n".join("# h" for _ in range(3000)),
        "```\n" + "\n" * 5000 + "```",
        "😀" * 2047 + "a" + "😀" * 2047,
    ]
    for md in cases:
        assert_chunks_ok(render_chunks(md))
