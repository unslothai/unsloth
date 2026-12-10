# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Each fast path in the tool-call parsers must give exactly what the slower form it replaced gave."""

from __future__ import annotations

import bisect
import random
import re

import pytest

from core import tool_healing
from core.inference import tool_call_parser

try:
    from re import _parser as sre_parse
except ImportError:  # Python < 3.11
    import sre_parse

_ALPHABET = [
    "call",
    "x",
    " ",
    "\t",
    "\n",
    ":",
    "{",
    "_",
    "a.b",
    "-",
    "ccall",
    "é",
    " ",
    "\x1c",
    "tool_call",
]


def _fuzz(
    seed: int,
    count: int,
    alphabet = _ALPHABET,
    size = 12,
):
    rng = random.Random(seed)
    return [
        "".join(rng.choice(alphabet) for _ in range(rng.randint(0, size))) for _ in range(count)
    ]


@pytest.mark.parametrize(
    "fast, slow",
    [
        (tool_call_parser._GEMMA_BARE_TC_RE, r"(?<!\w)call\s*:\s*([\w\.\-]+)\s*\{"),
        (tool_call_parser._GEMMA_BARE_TC_PREFIX_RE, r"(?<!\w)call\s*(?::\s*[\w\.\-]*)?$"),
    ],
)
def test_gemma_lookbehind_after_literal_matches_leading_lookbehind(fast, slow):
    slow = re.compile(slow)
    for text in _fuzz(0, 20000):
        for pos in range(0, len(text) + 1, 2):
            a, b = fast.search(text, pos), slow.search(text, pos)
            assert (a and (a.span(), a.groups())) == (b and (b.span(), b.groups())), (text, pos)
            a, b = fast.match(text, pos), slow.match(text, pos)
            assert (a and a.span()) == (b and b.span()), (text, pos)


def test_gemma_trigger_regex_matches_isspace_walk():
    def walk(text):
        at = text.find("call")
        while at >= 0:
            i = at + 4
            while i < len(text) and text[i].isspace():
                i += 1
            if i < len(text) and text[i] == ":":
                return True
            at = text.find("call", at + 1)
        return False

    for text in _fuzz(1, 20000):
        assert tool_call_parser._has_gemma_bare_trigger(text) is walk(text), text


def _first_items(pattern: re.Pattern) -> list:
    parsed = list(sre_parse.parse(pattern.pattern))
    op, arg = parsed[0]
    if op == sre_parse.BRANCH:
        return [branch[0] for branch in arg[1]]
    return [parsed[0]]


@pytest.mark.parametrize(
    "pattern", [tool_call_parser._ATTR_FUNC_OPEN_RE, tool_call_parser._EMBEDDED_MARKER_RE]
)
def test_foreign_signal_patterns_open_with_angle_bracket(pattern):
    # _first_foreign_tool_signal skips these searches when no "<" precedes the first literal signal.
    for op, arg in _first_items(pattern):
        assert (op, arg) == (sre_parse.LITERAL, ord("<"))


def test_first_foreign_tool_signal_bounded_scans_match_full_scans():
    alphabet = [
        "<tool_call>",
        "<|tool_call>",
        "<function=",
        "<|python_tag|>",
        '<function name="',
        "<|tool_call_begin|>",
        "<minimax:tool_call>",
        "x",
        "<",
        " ",
    ]

    def full(content):
        hits = [
            content.find(s) for s in ("<tool_call>", "<|tool_call>", "<function=", "<|python_tag|>")
        ]
        for rx in (tool_call_parser._ATTR_FUNC_OPEN_RE, tool_call_parser._EMBEDDED_MARKER_RE):
            m = rx.search(content)
            hits.append(m.start() if m else -1)
        hits = [h for h in hits if h >= 0]
        return min(hits) if hits else None

    for text in _fuzz(2, 20000, alphabet, 8):
        assert tool_call_parser._first_foreign_tool_signal(text) == full(text), text


def test_remember_last_keys_on_text_identity_and_set_contents():
    calls = []

    @tool_healing._remember_last
    def spans(text, names):
        calls.append(text)
        return [(0, len(text))]

    text = "abc" * 3
    first = spans(text, {"a"})
    first.append("mutated")
    assert spans(text, {"a"}) == [(0, 9)] and len(calls) == 1
    assert spans(text, {"b"}) == [(0, 9)] and len(calls) == 2
    assert spans((text + " ")[:-1], {"b"}) == [(0, 9)] and len(calls) == 3
    assert spans(text, ["b"]) == [(0, 9)] and len(calls) == 4
    assert spans(text, names = {"b"}) == [(0, 9)] and len(calls) == 5


def test_nesting_literal_matches_depth_definition():
    rng = random.Random(3)
    for _ in range(3000):
        tags = sorted(rng.sample(range(200), rng.randint(2, 30)))
        opens = sorted(rng.sample(tags, rng.randint(1, len(tags) - 1)))
        closes = [t for t in tags if t not in opens]
        nest = tool_healing._Nesting(opens, closes)
        positions = sorted(rng.sample(range(220), 20))
        limit = rng.randint(0, 220)
        bl = bisect.bisect_left
        depth = [bl(opens, p) - bl(closes, p) for p in positions]
        assert nest.deeper(positions) == [d > 0 for d in depth]
        assert nest.literal(positions, limit) == [
            d > 0 and bl(closes, limit) - bl(closes, p) >= d for p, d in zip(positions, depth)
        ]


def test_simple_example_fast_path_matches_tag_walk(monkeypatch):
    pieces = [
        "<function=foo>",
        "<parameter=a>",
        "</parameter>",
        "</function>",
        "</tool_call>",
        "\n",
        "x",
        "<|end_message|>",
        "<tool_call>",
        "<parameter=b>",
        " ",
        "<",
    ]
    texts = ["<function=foo>" + t for t in _fuzz(4, 20000, pieces, 10)]

    def examples(text):
        index = tool_healing._OpenParameterIndex(text)
        quoted = tool_healing._QuotedTags(text, index)
        quoted._add_example(0)
        return quoted.example_starts, quoted.example_ends, quoted._scanned_to

    fast = [examples(t) for t in texts]
    monkeypatch.setattr(tool_healing, "_SIMPLE_EXAMPLE_RE", re.compile(r"(?!)"))
    assert fast == [examples(t) for t in texts]
