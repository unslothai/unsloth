# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""UNSLOTH_STUDIO_STREAM_SCAN_FAST: the streaming strips keep three non-call trigger literals on the incremental
scan (``#include <functional>``, a ``call: dict`` annotation, an orphan ``</param>``). Every prefix must match the
old literal search (the kill switch) and the full strip, and the kill switch must restore the old path."""

import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from core.inference import tool_call_parser as parser  # noqa: E402
from routes import inference  # noqa: E402

NAMES = {"web_search", "python", "terminal", "write_file"}
GATES = (None, set(), NAMES)


def _set_fast(on: bool) -> None:
    parser._STREAM_SCAN_FAST = on
    inference._STREAM_SCAN_FAST = on


@pytest.fixture(autouse = True)
def _restore_flag():
    saved = (parser._STREAM_SCAN_FAST, inference._STREAM_SCAN_FAST)
    yield
    parser._STREAM_SCAN_FAST, inference._STREAM_SCAN_FAST = saved


def _run(
    seq,
    gate,
    heal,
    *,
    final = True,
    generator = False,
):
    """Outputs of one display strip (and the generator stripper) over a cumulative stream with rewinds."""
    display = inference._StreamingDisplayStrip(auto_heal_tool_calls = heal, enabled_tool_names = gate)
    prep = parser.StreamingMarkupStripper(gate, seg_final = final) if generator else None
    out, prev = [], ""
    for text in seq:
        if prep is not None and not text.startswith(prev):
            prep.reset()
        out.append((display.strip(text), prep.strip(text) if prep is not None else None))
        prev = text
    return out


def _compare(
    seq,
    gate,
    heal = True,
    *,
    final = True,
    generator = False,
    oracle = True,
):
    _set_fast(False)
    old = _run(seq, gate, heal, final = final, generator = generator)
    _set_fast(True)
    new = _run(seq, gate, heal, final = final, generator = generator)
    assert new == old, (seq, gate, heal)
    if oracle:
        for text, (shown, _) in zip(seq, new):
            assert shown == inference._strip_tool_xml_for_display(
                text, auto_heal_tool_calls = heal, enabled_tool_names = gate
            ), text
    return sum(shown != text for text, (shown, _) in zip(seq, new))


def _chunks(text, rng, hi):
    seq, end = [], 0
    while end < len(text):
        end += rng.randrange(1, hi)
        seq.append(text[:end])
    return seq


# Gemma ``call:`` prose (bare-call matcher needs a name plus ``{``).
_CALL_WORDS = [
    "call",
    "recall:",
    " c",
    "all:",
    "\t",
    "  ",
    "\n",
    "_",
    "\u03bb",
    "call:call",
    "a.",
    ".",
    "-",
    " :",
    "{",
    "}",
    "\u4e2d\u6587",
    "\u2000",
    "\u00a0",
    "\u200b",
    "\ue000",
    "\u2460",
    "call:",
    "  call: ",
    "call:web_search{q:1}",
    "web_search",
    "python",
    "x",
    ":",
    "call \t:\nweb_search \n {",
    "call: dict[str, Any]",
    "<think>",
    "</think>",
    "[THINK]",
    "[/THINK]",
    "<tool_call>",
    "</tool_call>",
    "<function=python>",
    "[ARGS]",
    "[TOOL_CALLS]",
    "[CALL_ID]",
    "`",
]


def test_call_prefix_every_prefix_matches_old_path():
    rng = random.Random(94106)
    for i in range(900):
        gate = GATES[i % 3]
        text = "".join(rng.choices(_CALL_WORDS, k = rng.randint(3, 21)))
        if i % 2 == 0:
            text = "call: dict) -> bool:\n" + text
        seq = [text[:j] for j in range(1, len(text) + 1)] if i % 4 == 0 else _chunks(text, rng, 8)
        if i % 5 == 0:
            seq += [
                "call   ",
                "call  :",
                "call  : web_search ",
                "call  : web_search {q:1}",
                "call  : web_search {q:1} </think>",
            ]
        _compare(seq, gate)


# C++ ``<functional>`` (an XML call needs ``=`` or whitespace after ``<function``); both strips.
_FUNCTION_FRAGMENTS = [
    "<function",
    "<functional>",
    "<function_ref>",
    "<function=python>",
    '<function name="python">',
    '<function\tname="python">',
    "</function>",
    '<function\u3000name="python">',
    "<function=foo",
    "<function9",
    "<function\u597d",
    "<function-foo>",
    "<parameter=a>",
    "</parameter>",
    "<tool_call>",
    "</tool_call>",
    '<tool_call>{"name":"python","arguments":{"a":"text"}}</tool_call>',
    "<think>",
    "</think>",
    "[THINK]",
    "[/THINK]",
    'python[ARGS]{"x":1}',
    "[TOOL_CALLS]",
    "call:python{a:0}",
    "<|tool_call>",
    "abc",
    "\n",
    "\n\n",
    "()",
    "\u200b",
    "\n```",
    "`",
    "</param",
    "",
    "\u597d",
    "\u00a0",
    "<functionality",
    "  #include <functional>\n",
]


def test_function_text_every_prefix_matches_old_path():
    rng = random.Random(71330)
    for prefix in (
        "",
        "#include <functional>\n",
        "x <functionality>\n",
        "<think><functional></think>",
        "```cpp\n#include <functional>\n```\n",
    ):
        for tail in _FUNCTION_FRAGMENTS:
            value = prefix + tail + "\nmore"
            _compare([value[:i] for i in range(1, len(value) + 1)], NAMES, generator = True)
    for _ in range(900):
        source = (
            "".join(rng.choices(_FUNCTION_FRAGMENTS, k = rng.randrange(0, 4)))
            + rng.choice(["<functional>", "<function", "<function1", "<function\u03b1>"])
            + "".join(rng.choices(_FUNCTION_FRAGMENTS, k = rng.randrange(1, 7)))
        )
        seq = _chunks(source, rng, 10)
        if rng.randrange(4) == 0:
            seq += [
                source[: len(source) // 2],
                "#include <functional>\n",
                "<function=python>ok</function>",
            ]
        heal = rng.choice([True, True, False])
        _compare(seq, rng.choice(GATES), heal, final = rng.choice([True, False]), generator = True)


# C# ``</param>`` (alone it only edits at the end of the buffer).
_PARAM_TAILS = [
    "</param>",
    "</parameter>",
    "</param",
    "</params>",
    "</par",
    "eter>",
    '/// <param name="x">x</param>\n',
    "`</param>`",
    "\u00a0",
    "\u001c",
    "\u2003" * 90,
    "call  ",
    ":python{code:1}",
    "<tool_call>text</tool_call>",
    "<function=write_file>",
    "</function>",
    "call:python{}",
    "[TOOL_CALLS]python[ARGS]{}",
    "[ARGS]",
    "<think>",
    "</think>",
    "[THINK]",
    "[/THINK]",
    "```",
    "\n",
    " x ",
    "\u03b1",
    "\ue000",
    "\x00",
    '{"name":"python","arguments":{"script":"hi"}}',
    "<|python_tag|>hello",
    "<seed:tool_call>",
    "<parameter=x>",
    "</parameter >",
    "<|tool_call_start|>",
    "<\uff5ctool\u2581calls\u2581begin\uff5c>",
]


def test_param_tail_every_prefix_matches_old_path():
    for start in ("", "prefix ", "call \t", "</param>", '/// <param name="a">', "<think>", "`"):
        for tag in ("</param>", "</parameter>"):
            for tail in _PARAM_TAILS:
                s = start + tag + tail + "\nDone"
                _compare([s[:i] for i in range(len(s) + 1)], NAMES)
    rng = random.Random(82016)
    for _ in range(1200):
        s = (
            "".join(rng.choices(_PARAM_TAILS, k = rng.randrange(4)))
            + rng.choice(_PARAM_TAILS[:8])
            + "".join(rng.choices(_PARAM_TAILS, k = rng.randrange(1, 8)))
        )
        seq = _chunks(s, rng, 11)
        if rng.random() < 0.4:
            seq += [
                s[: len(s) // 2],
                s,
                "new</param>",
                "new</param> suffix",
                "new</param> suffix<tool_call>abc",
            ]
        _compare(seq, rng.choice(GATES), rng.random() > 0.1)


def _three_trigger_answer(lines: int) -> str:
    body = "    total += step(i)  # keep a running sum\n"
    return (
        "```cpp\n#include <functional>\n```\n"
        "```python\ndef run(call: dict) -> int:\n" + body * (lines // 2) + "```\n"
        '```csharp\n/// <param name="x">value</param>\n' + body * (lines // 2) + "```\n"
    )


def _count_strips(monkeypatch, text, step):
    calls = [0, 0]
    real_display = inference._strip_tool_xml_for_display
    real_full = parser.StreamingMarkupStripper._full_strip

    def display(*args, **kwargs):
        calls[0] += 1
        return real_display(*args, **kwargs)

    def full(self, *args, **kwargs):
        calls[1] += 1
        return real_full(self, *args, **kwargs)

    monkeypatch.setattr(inference, "_strip_tool_xml_for_display", display)
    monkeypatch.setattr(parser.StreamingMarkupStripper, "_full_strip", full)
    strip = inference._StreamingDisplayStrip(auto_heal_tool_calls = True, enabled_tool_names = NAMES)
    prep = parser.StreamingMarkupStripper(NAMES)
    out = []
    for end in range(step, len(text) + step, step):
        prefix = text[:end]
        out.append((prep.strip(prefix), strip.strip(prefix)))
    monkeypatch.undo()
    return calls, out


def test_three_triggers_stay_incremental_and_kill_switch_rescans(monkeypatch):
    text = _three_trigger_answer(60)
    _set_fast(True)
    fast_calls, fast_out = _count_strips(monkeypatch, text, 4)
    _set_fast(False)
    old_calls, old_out = _count_strips(monkeypatch, text, 4)
    assert fast_out == old_out
    prefixes = [text[:end] for end in range(4, len(text) + 4, 4)]
    for prefix, (prepped, shown) in zip(prefixes, fast_out):
        assert prepped == prefix
        assert shown == inference._strip_tool_xml_for_display(
            prefix, auto_heal_tool_calls = True, enabled_tool_names = NAMES
        )
    # Only the prefixes that end in ``</param>`` (where the orphan arm can still edit) take the full strip.
    assert fast_calls[0] <= 2 and fast_calls[1] == 0
    # The old literal search marks the turn at ``<functional>`` and re-strips every later prefix.
    assert old_calls[0] > len(text) // 4 - 20
    assert old_calls[1] > len(text) // 4 - 20


def test_kill_switch_never_enters_the_fast_scan(monkeypatch):
    _set_fast(False)

    def boom(*args, **kwargs):
        raise AssertionError("fast scan ran with UNSLOTH_STUDIO_STREAM_SCAN_FAST=0")

    monkeypatch.setattr(inference._StreamingDisplayStrip, "_has_sentinel_fast", boom)
    strip = inference._StreamingDisplayStrip(auto_heal_tool_calls = True, enabled_tool_names = NAMES)
    text = _three_trigger_answer(4)
    for end in range(1, len(text) + 1):
        assert strip.strip(text[:end]) == inference._strip_tool_xml_for_display(
            text[:end], auto_heal_tool_calls = True, enabled_tool_names = NAMES
        )
    assert strip._marked
    assert strip._param_skips is None
    assert parser._stream_function_pos("#include <functional>", 0) == 9


def test_engagement_logged_once_per_turn(monkeypatch):
    _set_fast(True)
    lines = []

    class _Log:
        @staticmethod
        def debug(msg, *args, **kwargs):
            lines.append(msg)

    monkeypatch.setattr(inference, "logger", _Log)
    strip = inference._StreamingDisplayStrip(auto_heal_tool_calls = True, enabled_tool_names = NAMES)
    text = _three_trigger_answer(4)
    for end in range(1, len(text) + 1):
        strip.strip(text[:end])
    assert len(lines) == 1 and "Studio stream scan fast" in lines[0]
    strip.strip("plain prose with no trigger at all")
    assert len(lines) == 1
    for end in range(1, len(text) + 1):
        strip.strip(text[:end])
    assert len(lines) == 2
    _set_fast(False)
    strip = inference._StreamingDisplayStrip(auto_heal_tool_calls = True, enabled_tool_names = NAMES)
    for end in range(1, len(text) + 1):
        strip.strip(text[:end])
    assert len(lines) == 2


@pytest.mark.parametrize(
    "value, expected", [(None, True), ("1", True), ("", True), ("0", False), (" 0 ", False)]
)
def test_kill_switch_env(value, expected):
    env = {k: v for k, v in os.environ.items() if k != "UNSLOTH_STUDIO_STREAM_SCAN_FAST"}
    if value is not None:
        env["UNSLOTH_STUDIO_STREAM_SCAN_FAST"] = value
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "from core.inference import tool_call_parser as p; print(p._STREAM_SCAN_FAST)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, str(BACKEND_ROOT)],
        env = env,
        capture_output = True,
        text = True,
        check = True,
    )
    assert out.stdout.strip() == str(expected)
