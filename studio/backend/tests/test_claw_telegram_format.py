# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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

_TAG = re.compile(r"<(/?)([a-zA-Z-]+)((?:\s[^<>]*)?)>")
_ATTRS = {
    **dict.fromkeys(("b", "i", "u", "s", "pre", "blockquote"), ""),
    "a": r' href="[^"<>]*"',
    "code": r'( class="language-[A-Za-z0-9_+#.-]+")?',
}


def assert_valid(text: str) -> None:
    assert _html_error(text) is None, text[:400]
    stack: list[str] = []
    for closing, tag, attrs in _TAG.findall(text):
        if closing:
            stack.pop()
            continue
        where = f"<{tag}{attrs}> inside {stack}"
        assert tag in _ATTRS and re.fullmatch(_ATTRS[tag], attrs), where
        assert "code" not in stack and (tag == "code" or "pre" not in stack), where
        assert tag not in ("a", "code") or "a" not in stack, where
        assert tag not in ("pre", "blockquote") or not stack, where
        stack.append(tag)


def chunks_of(md: str, limit: int = 4096) -> list[str]:
    chunks = render_chunks(md, limit = limit)
    for chunk in chunks:
        assert utf16_len(chunk) <= limit
        assert_valid(chunk)
        assert plain_from_html(chunk).strip(), chunk[:200]
    return chunks


@pytest.mark.parametrize(
    "md, expected",
    [
        ("a < b && c > d", "a &lt; b &amp;&amp; c &gt; d"),
        ("<script>alert(1)</script>", "&lt;script&gt;alert(1)&lt;/script&gt;"),
        ("&amp; is an entity", "&amp; is an entity"),
        ("```c\na < b\n  &c\n```", '<pre><code class="language-c">a &lt; b\n  &amp;c</code></pre>'),
        ("a\n```js\nx = 1", 'a\n<pre><code class="language-js">x = 1</code></pre>'),
        ('```bad"lang\n**x**\n```', "<pre>**x**</pre>"),
        ("[site](https://e.com/?b=1&c=2)", '<a href="https://e.com/?b=1&amp;c=2">site</a>'),
        ('[q](https://e.com/"x")', '<a href="https://e.com/%22x%22">q</a>'),
        ("[wiki](https://e.org/A_(b))", '<a href="https://e.org/A_(b)">wiki</a>'),
        ("[x](ftp://e.com)", "x"),
        ("[x](javascript:alert(1))", "[x](javascript:alert(1))"),
        ("<https://e.com>", '<a href="https://e.com">https://e.com</a>'),
        ("[**bold** `code`](https://e.com)", '<a href="https://e.com"><b>bold</b> code</a>'),
        ("![alt text](https://e.com/p.png)", '<a href="https://e.com/p.png">alt text</a>'),
        (
            "Use `<think>` and `</think>`.",
            "Use <code>&lt;think&gt;</code> and <code>&lt;/think&gt;</code>.",
        ),
        ("<think>a ``` b</think>\n\nDone.", "Done."),
        ("a `b` c</think>Done.", "Done."),
        ("Done. <think>still", "Done."),
    ],
)
def test_markdown_to_html(md, expected):
    out = markdown_to_telegram_html(md)
    assert out == expected
    assert_valid(out)


def test_long_code_block_is_reopened():
    code = "\n".join(f"line_{n} = {n} * 2  # <&>" for n in range(800))
    chunks = chunks_of(f"Intro\n\n```python\n{code}\n```\n\nOutro")
    code_chunks = [c for c in chunks if "line_" in c]
    assert len(code_chunks) >= 2
    assert all('<pre><code class="language-python">' in chunk for chunk in code_chunks)
    assert chunks[0].startswith("Intro") and chunks[-1].endswith("</code></pre>\n\nOutro")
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


def test_random_markdown_always_valid():
    rng = random.Random(0)
    for _ in range(450):
        md = "".join(rng.choices(_PIECES, k = rng.randint(1, 120)))
        for limit in (4096, 1000, 64):
            chunks_of(md, limit)


@pytest.mark.parametrize(
    "md",
    [
        "**a *b** c*",
        "~~a **b~~ c**",
        "*" * 5000,
        "`" * 5000,
        "*a " * 3000,
        "[" * 2000 + "](" * 2000,
        "<" * 5000 + "&" * 5000,
        "> " + "**q** " * 2000,
        "| " * 3000 + "\n|---|\n",
        "- " * 5000,
        "```\n" + "\n" * 5000 + "```",
        "😀" * 2047 + "a" + "😀" * 2047,
    ],
    ids = range(12),
)
def test_adversarial_inputs(md):
    chunks_of(md)
