# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Markdown to Telegram HTML: conversion rules and splitting."""

from __future__ import annotations

import random
import re

import pytest

from core.claw.telegram_format import (
    markdown_to_telegram_html,
    plain_from_html,
    render_chunks,
    utf16_len,
)
from ._fake_telegram_api import _html_error

_ALLOWED = {"b", "i", "u", "s", "code", "pre", "a", "blockquote"}
_TAG = re.compile(r"<(/?)([a-zA-Z-]+)((?:\s[^<>]*)?)>")


def strict_error(text: str) -> str | None:
    err = _html_error(text)
    if err:
        return err
    stack: list[str] = []
    for closing, tag, attrs in _TAG.findall(text):
        if closing:
            stack.pop()
            continue
        in_pre = tag == "code" and stack[-1:] == ["pre"]
        code_attrs = r'( class="language-[A-Za-z0-9_+#.-]+")?' if in_pre else ""
        expected_attrs = r' href="[^"<>]*"' if tag == "a" else code_attrs
        banned = {"code", "a"} if tag in ("code", "a") else {"code"}
        if (
            tag not in _ALLOWED
            or not re.fullmatch(expected_attrs, attrs)
            or (tag in ("pre", "blockquote") and stack)
            or (stack[-1:] == ["pre"] and not in_pre)
            or banned & set(stack)
        ):
            return f"<{tag}{attrs}> inside {stack}"
        stack.append(tag)
    return None


def chunks_of(md: str, limit: int = 4096) -> list[str]:
    chunks = render_chunks(md, limit = limit)
    for chunk in chunks:
        assert utf16_len(chunk) <= limit
        assert strict_error(chunk) is None, (strict_error(chunk), chunk[:400])
        assert plain_from_html(chunk).strip(), chunk[:200]
    return chunks


@pytest.mark.parametrize(
    "md, expected",
    [
        ("a < b && c > d", "a &lt; b &amp;&amp; c &gt; d"),
        ("<script>alert(1)</script>", "&lt;script&gt;alert(1)&lt;/script&gt;"),
        ("&amp; is an entity", "&amp; is an entity"),
        ("```c\na < b\n  &c\n```", '<pre><code class="language-c">a &lt; b\n  &amp;c</code></pre>'),
        ("```\nplain **x**\n```", "<pre>plain **x**</pre>"),
        ("a\n```js\nx = 1", 'a\n<pre><code class="language-js">x = 1</code></pre>'),
        ('```bad"lang\nx\n```', "<pre>x</pre>"),
        ("[site](https://e.com/?b=1&c=2)", '<a href="https://e.com/?b=1&amp;c=2">site</a>'),
        ('[q](https://e.com/"x")', '<a href="https://e.com/%22x%22">q</a>'),
        ("[wiki](https://e.org/A_(b))", '<a href="https://e.org/A_(b)">wiki</a>'),
        ("[x](ftp://e.com)", "x"),
        ("[x](javascript:alert(1))", "[x](javascript:alert(1))"),
        ("[mail](mailto:a@b.c)", '<a href="mailto:a@b.c">mail</a>'),
        ("[tg](tg://resolve?domain=x)", '<a href="tg://resolve?domain=x">tg</a>'),
        ("<https://e.com>", '<a href="https://e.com">https://e.com</a>'),
        ("[**bold** `code`](https://e.com)", '<a href="https://e.com"><b>bold</b> code</a>'),
        ("![alt text](https://e.com/p.png)", '<a href="https://e.com/p.png">alt text</a>'),
    ],
)
def test_markdown_to_html(md, expected):
    out = markdown_to_telegram_html(md)
    assert out == expected
    assert strict_error(out) is None


def test_split_prefers_blank_lines():
    chunks = chunks_of("\n\n".join(f"Paragraph {n} " + "word " * 150 for n in range(12)))
    assert len(chunks) > 1 and all(chunk.startswith("Paragraph") for chunk in chunks)
    assert "".join(chunks).count("Paragraph") == 12


def test_long_code_block_is_reopened():
    code = "\n".join(f"line_{n} = {n} * 2  # <&>" for n in range(800))
    chunks = chunks_of(f"Intro\n\n```python\n{code}\n```\n\nOutro")
    code_chunks = [c for c in chunks if "line_" in c]
    assert len(code_chunks) >= 2
    for chunk in code_chunks:
        assert chunk.startswith('<pre><code class="language-python">'), chunk[:60]
        assert chunk.count("</code></pre>") == 1
    assert chunks[0].startswith("Intro")
    assert chunks[-1].endswith("</code></pre>\n\nOutro")
    assert "".join(code_chunks).count("line_") == 800


def test_entities_are_never_cut_and_emoji_count_as_utf16():
    chunks = chunks_of("&" * 5000, 100)
    assert sum(len(plain_from_html(c)) for c in chunks) == 5000
    chunks = chunks_of("😀" * 3000)
    assert [utf16_len(c) for c in chunks] == [4096, 1904]


# fmt: off
_PIECES = [
    "**", "*", "__", "_", "~~", "`", "```", "```python\n", "\n```\n", "[", "]", "(", ")",
    "](https://e.com/x?a=1&b=2)", "](javascript:x)", "<", ">", "&", "&amp;", "&#128512;", '"', "'",
    "<script>", "</b>", "<b>", "\n", "\n\n", " ", "# ", "## ", "- ", "* ", "1. ", "> ", ">> ",
    "---\n", "| a | b |\n|---|---|\n| 1 | 2 |\n", "😀", "👨‍👩‍👧", "日本語", "Ünïcödé", "\u200b", "\t",
    "\\*", "\\", "<think>", "</think>", "snake_case", "2*3*4", "word", "longword" * 30, "x" * 700,
    "<https://e.com>", "![img](https://e.com/i.png)", "~", "|", "\ue000", "\ud83d", "\x00",
]
# fmt: on


def _random_markdown(rng: random.Random) -> str:
    parts = [rng.choice(_PIECES) for _ in range(rng.randint(1, 120))]
    if rng.random() < 0.15:
        line = "code line <&> " * rng.randint(50, 400) + "\n"
        parts.append("```\n" + line * rng.randint(1, 20) + "```")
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
            chunks_of(md, limit)


def test_adversarial_inputs():
    crossing = ("**a *b** c*", "*a **b* c**", "~~a **b~~ c**", "_a *b_ c*")
    for md in (
        *crossing,
        *(char * 5000 for char in "*_`"),
        "*a " * 3000,
        "[" * 2000 + "](" * 2000,
        "<" * 5000 + "&" * 5000,
        "> " + "**q** " * 2000,
        "| " * 3000 + "\n|---|\n",
        "- " * 5000,
        "# h\n" * 3000,
        "```\n" + "\n" * 5000 + "```",
        "😀" * 2047 + "a" + "😀" * 2047,
    ):
        chunks_of(md)
