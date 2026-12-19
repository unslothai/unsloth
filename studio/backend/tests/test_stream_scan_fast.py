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


@pytest.mark.parametrize("expression", ["named", "legacy"])
def test_call_prefix_every_prefix_matches_old_path(monkeypatch, expression):
    _use_expression(monkeypatch, expression == "named")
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


@pytest.mark.parametrize("gate", GATES)
def test_plain_args_resumes_original_strip_on_markup(monkeypatch, gate):
    head = "Usage: kt [OPTIONS] COMMAND [ARGS]...\n"
    for tail in (
        'web_search[ARGS]{"q":"hello"}',
        'α-x[ARGS] \n {"k":1}',
        '[TOOL_CALLS]web_search[CALL_ID]id[ARGS]{"q":1}',
        "call" + " " * 60 + ":web_search{q:1}",
        "<think>web_search[ARGS]{}</think>text",
        "<tool_call><function=web_search>q</function></tool_call>",
        "</param>\n\ue000",
    ):
        text = head + tail
        seq = [text[:i] for i in range(len(text) + 1)] + [head, "rewind", text]
        for enabled in (False, True):
            monkeypatch.setattr(parser, "_STREAM_PLAIN_ARGS", enabled)
            monkeypatch.setattr(inference, "_STREAM_PLAIN_ARGS", enabled)
            _set_fast(True)
            actual = _run(seq, gate, True, generator = True)
            if not enabled:
                expected = actual
            else:
                assert actual == expected
                for raw, (display, _) in zip(seq, actual):
                    assert display == inference._strip_tool_xml_for_display(
                        raw, auto_heal_tool_calls = True, enabled_tool_names = gate
                    )


def test_plain_args_avoids_both_full_scans(monkeypatch):
    text = "kt [OPTIONS] COMMAND [ARGS]...\n" + "option --threads N\n" * 30
    for master, enabled in ((True, False), (False, True), (True, True)):
        _set_fast(master)
        with monkeypatch.context() as m:
            m.setattr(parser, "_STREAM_PLAIN_ARGS", enabled)
            m.setattr(inference, "_STREAM_PLAIN_ARGS", enabled)
            with m.context() as spies:
                counts, snapshots = _count_strips(spies, text, 3)
            assert all(a == b == text[: 3 * i] for i, (a, b) in enumerate(snapshots, 1))
            if master and enabled:
                assert counts == [0, 0]
            else:
                assert min(counts) > 100


def _set_plain_args(monkeypatch, on: bool) -> None:
    monkeypatch.setattr(parser, "_STREAM_PLAIN_ARGS", on)
    monkeypatch.setattr(inference, "_STREAM_PLAIN_ARGS", on)


def _flags_in_child(env_updates):
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_STUDIO_STREAM_SCAN_FAST", "UNSLOTH_STUDIO_STREAM_PLAIN_ARGS")
    }
    env.update(env_updates)
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "from core.inference import tool_call_parser as p;"
        "s = p.StreamingMarkupStripper(None);"
        "print(p._STREAM_SCAN_FAST, p._STREAM_PLAIN_ARGS, s._args_checked)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, str(BACKEND_ROOT)],
        env = env,
        capture_output = True,
        text = True,
        check = True,
    )
    return out.stdout.split()


@pytest.mark.parametrize(
    "env, expected",
    [
        ({}, ["True", "True", "0"]),
        ({"UNSLOTH_STUDIO_STREAM_PLAIN_ARGS": "1"}, ["True", "True", "0"]),
        ({"UNSLOTH_STUDIO_STREAM_PLAIN_ARGS": ""}, ["True", "True", "0"]),
        ({"UNSLOTH_STUDIO_STREAM_PLAIN_ARGS": "0"}, ["True", "False", "-1"]),
        ({"UNSLOTH_STUDIO_STREAM_PLAIN_ARGS": " 0 "}, ["True", "False", "-1"]),
        ({"UNSLOTH_STUDIO_STREAM_SCAN_FAST": "0"}, ["False", "True", "-1"]),
        (
            {"UNSLOTH_STUDIO_STREAM_SCAN_FAST": "0", "UNSLOTH_STUDIO_STREAM_PLAIN_ARGS": "1"},
            ["False", "True", "-1"],
        ),
    ],
)
def test_plain_args_default_on_and_switches(env, expected):
    assert _flags_in_child(env) == expected


_SYNOPSIS = "Usage: kt [OPTIONS] COMMAND [ARGS]...\n\nOptions:\n  --help  Show this message.\n"


def _args_may_strip(text, gate) -> bool:
    if not (parser._STREAM_SCAN_FAST and parser._STREAM_NONCALL_MARKERS):
        return True
    return any(
        parser._args_prefix_may_promote(m.start(), text, gate)
        for m in parser._PLAIN_ARGS_WORD_PREFIX_RE.finditer(text)
    )


def _plain_args_states(seq, gate):
    display = inference._StreamingDisplayStrip(auto_heal_tool_calls = True, enabled_tool_names = gate)
    prep = parser.StreamingMarkupStripper(gate)
    out = []
    for text in seq:
        out.append((display.strip(text), prep.strip(text)))
    return out, display._args_checked, prep._args_checked


@pytest.mark.parametrize("gate", GATES)
def test_plain_args_default_on_skips_full_scans(monkeypatch, gate):
    _set_fast(True)
    _set_plain_args(monkeypatch, True)
    text = _SYNOPSIS + "Commands:\n  run   Start a server.\n" * 20
    seq = [text[:end] for end in range(1, len(text) + 1)]
    out, display_checked, prep_checked = _plain_args_states(seq, gate)
    assert [shown for shown, _ in out] == seq
    assert [prepped for _, prepped in out] == seq
    assert display_checked == prep_checked == len(text)


@pytest.mark.parametrize("gate", GATES)
def test_plain_args_kill_switch_and_master_off_match_shortcut(monkeypatch, gate):
    text = _SYNOPSIS + "Examples:\n  kt run --threads 8\n" * 10
    seq = [text[:end] for end in range(1, len(text) + 1)]
    results = []
    for master, enabled in ((True, True), (True, False), (False, True), (False, False)):
        _set_fast(master)
        _set_plain_args(monkeypatch, enabled)
        out, display_checked, prep_checked = _plain_args_states(seq, gate)
        if master and enabled:
            assert display_checked == prep_checked == len(text)
        else:
            assert display_checked == prep_checked == -1
        results.append(out)
    assert all(r == results[0] for r in results)


@pytest.mark.parametrize("gate", GATES)
@pytest.mark.parametrize(
    "tail",
    [
        '\nweb_search[ARGS]{"query": "kt cli"}',
        '\n[TOOL_CALLS]web_search[ARGS]{"query": "kt cli"}',
        '\n<tool_call>\n{"name": "web_search", "arguments": {"query": "kt"}}\n</tool_call>',
        "\n<function=web_search><parameter=query>kt</parameter></function>",
    ],
)
def test_plain_args_real_call_after_synopsis(monkeypatch, gate, tail):
    text = _SYNOPSIS + tail
    seq = [text[:end] for end in range(1, len(text) + 1)]
    _set_fast(True)
    _set_plain_args(monkeypatch, False)
    expected, _, _ = _plain_args_states(seq, gate)
    _set_plain_args(monkeypatch, True)
    actual, display_checked, prep_checked = _plain_args_states(seq, gate)
    assert actual == expected
    if not tail.startswith("\nweb_search[ARGS]") or _args_may_strip(text, gate):
        assert display_checked == prep_checked == -1
    else:
        assert display_checked == prep_checked == len(text)
    for raw, (shown, _) in zip(seq, actual):
        assert shown == inference._strip_tool_xml_for_display(
            raw, auto_heal_tool_calls = True, enabled_tool_names = gate
        )
    if gate:
        assert actual[-1][0] != text


@pytest.mark.parametrize("gate", GATES)
@pytest.mark.parametrize("word", ["foo[ARGS]", "kt-x[ARGS]", "α[ARGS]", "_[ARGS]"])
def test_plain_args_adjacent_word_falls_back(monkeypatch, gate, word):
    text = _SYNOPSIS + "Run " + word + ' {"k": 1} then more text.\n'
    seq = [text[:end] for end in range(1, len(text) + 1)]
    _set_fast(True)
    _set_plain_args(monkeypatch, False)
    expected, _, _ = _plain_args_states(seq, gate)
    _set_plain_args(monkeypatch, True)
    actual, display_checked, prep_checked = _plain_args_states(seq, gate)
    assert actual == expected
    if _args_may_strip(text, gate):
        assert display_checked == prep_checked == -1
    else:
        assert display_checked == prep_checked == len(text)
    assert parser._stream_plain_args_until(0, "Run " + word) == -1
    assert parser._stream_plain_args_until(0, "kt COMMAND [ARGS]...") == len("kt COMMAND [ARGS]...")


@pytest.mark.parametrize("gate", GATES)
@pytest.mark.parametrize(
    "tail",
    [
        "web_search[ARGS]{}",
        "<tool_call>",
        "</param>",
        "<|tool_call>call:web_search{}<tool_call|>",
        "[TOOL_CALLS]",
        "call:web_search{q:1}",
        "<think>x</think>",
        "",
    ],
)
def test_plain_args_split_literal_across_deltas(monkeypatch, gate, tail):
    text = _SYNOPSIS + "see " + tail + " end"
    at = len(_SYNOPSIS) + len("see ")
    rng = random.Random(len(tail))
    seqs = []
    for cut in range(at + 1, at + len(tail)):
        seqs.append([text[:at], text[:cut], text])
    for _ in range(20):
        seqs.append(_chunks(text, rng, 6))
    _set_fast(True)
    for seq in seqs:
        _set_plain_args(monkeypatch, False)
        expected, _, _ = _plain_args_states(seq, gate)
        _set_plain_args(monkeypatch, True)
        actual, display_checked, prep_checked = _plain_args_states(seq, gate)
        assert actual == expected, seq
        if tail == "web_search[ARGS]{}" and not _args_may_strip(text, gate):
            assert display_checked == prep_checked == len(text), seq
        elif tail:
            assert display_checked == -1 and prep_checked == -1, seq
        else:
            assert display_checked == prep_checked == len(text), seq


def _use_expression(monkeypatch, named: bool) -> None:
    monkeypatch.setattr(
        inference,
        "_DISPLAY_GEMMA_STREAM_RE",
        inference._DISPLAY_GEMMA_NAMED_RE if named else inference._DISPLAY_GEMMA_LEGACY_RE,
    )


def test_nameless_brace_stays_incremental_and_named_call_still_strips(monkeypatch):
    _set_fast(True)
    _use_expression(monkeypatch, True)
    text = 'return f"Tool call: {name}({args})"\ncall \t:\n {x}\n' + "body " * 20 + "\n"
    strip = inference._StreamingDisplayStrip(auto_heal_tool_calls = True, enabled_tool_names = NAMES)
    for j in range(1, len(text) + 1):
        assert strip.strip(text[:j]) == text[:j]
        assert not strip._marked
    for suffix in (
        "call: web_search {q:1}",
        "call:\u2000\u03bb-1.x\n {q:2}",
        "call: {call: web_search{q:1}}",
        "call: {x}<tool_call>{}</tool_call>",
        "call: {x}</parameter>",
    ):
        answer = text + suffix
        seq = [answer[:j] for j in range(1, len(answer) + 1)]
        for gate in GATES:
            _compare(seq + ["reset", "call :", "call : web_search ", "call : web_search {"], gate)
    assert strip.strip(text + "call: web_search {q:1}") == text
    assert strip._marked


def test_long_fstring_fixture_needs_no_full_scan(monkeypatch):
    source = (BACKEND_ROOT / "core" / "inference" / "api_monitor.py").read_text(encoding = "utf-8")
    trigger = source.index('f"Tool call: {name}"')
    text = source[: trigger + 6000]
    _set_fast(True)
    results = {}
    for named in (True, False):
        with monkeypatch.context() as m:
            _use_expression(m, named)
            with m.context() as spies:
                results[named] = _count_strips(spies, text, 8)
    (named_calls, named_out), (legacy_calls, legacy_out) = results[True], results[False]
    assert named_out == legacy_out
    assert all(
        prepped == shown == text[:end]
        for end, (prepped, shown) in zip(range(8, len(text) + 8, 8), named_out)
    )
    assert named_calls == [0, 0]
    assert legacy_calls[0] > 6000 // 8 - 20
    assert legacy_calls[1] == 0


@pytest.mark.parametrize(
    "env, expected",
    [
        ({}, "True"),
        ({"UNSLOTH_STUDIO_STREAM_NAMED_CALL": "1"}, "True"),
        ({"UNSLOTH_STUDIO_STREAM_NAMED_CALL": ""}, "True"),
        ({"UNSLOTH_STUDIO_STREAM_NAMED_CALL": "0"}, "False"),
        ({"UNSLOTH_STUDIO_STREAM_NAMED_CALL": " 0 "}, "False"),
    ],
)
def test_named_call_default_on_and_kill_switch(env, expected):
    child_env = {k: v for k, v in os.environ.items() if k != "UNSLOTH_STUDIO_STREAM_NAMED_CALL"}
    child_env.update(env)
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "from routes import inference as i;"
        "print(i._DISPLAY_GEMMA_STREAM_RE is i._DISPLAY_GEMMA_NAMED_RE)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, str(BACKEND_ROOT)],
        env = child_env,
        capture_output = True,
        text = True,
        check = True,
    )
    assert out.stdout.strip().splitlines()[-1] == expected


def test_stream_function_repr(monkeypatch):
    _set_fast(True)
    prose = "Exception ignored in: <function BatchGenerator.__del__ at 0x7f>" + " text" * 50
    results = {}
    for on in (False, True):
        with monkeypatch.context() as m:
            _xml_prefix_switch(m, True)
            m.setattr(parser, "_STREAM_FUNCTION_REPR", on)
            results[on] = _count_strips(m, prose, 1)
    assert results[True][1] == results[False][1]
    assert min(results[False][0]) > 200
    assert results[True][0] == [0, 0]

    _xml_prefix_switch(monkeypatch, True)
    monkeypatch.setattr(parser, "_STREAM_FUNCTION_REPR", True)
    for tail in (
        "<function=web_search>q</function>",
        '<function name="web_search">q</function>',
        '<function\u3000name="web_search">q</function>',
        "<function" + " " * 80 + 'name="web_search">q</function>',
        "<function name=foo>note</function>",
        "<tool_call>{}</tool_call>",
    ):
        text = "<function f at 0x7f>" + tail
        prefixes = [text[:i] for i in range(1, len(text) + 1)] + ["reset", "reset<function "]
        for gate in GATES:
            _compare(prefixes, gate, generator = True)


def _xml_prefix_switch(monkeypatch, on):
    monkeypatch.setattr(parser, "_STREAM_XML_PREFIX", on)
    monkeypatch.setattr(inference, "_STREAM_XML_PREFIX", on)


@pytest.mark.parametrize(
    "literal",
    (
        "<level> <component> <function>:",
        "<function-name>",
        "<function::type>",
        "<tool_calls></tool_calls>",
        "<tool_call_id>",
    ),
)
def test_xml_prefix_plain_text_cost(monkeypatch, literal):
    _set_fast(True)
    answer = "Log form: " + literal + "\n" + "kept " * 50
    results = {}
    for on in (False, True):
        with monkeypatch.context() as m:
            _xml_prefix_switch(m, on)
            results[on] = _count_strips(m, answer, 1)
    assert results[True][1] == results[False][1]
    assert min(results[False][0]) > 200
    assert results[True][0] == [0, 0]


@pytest.mark.parametrize(
    "suffix",
    (
        "<function=web_search><parameter=q>q</parameter></function>",
        '<function name="web_search"><parameter name="q">q</parameter></function>',
        '<function\u3000name="web_search">x</function>',
        "<function" + " " * 80 + 'name="web_search">x</function>',
        '<tool_call>{"name":"web_search","arguments":{}}</tool_call>',
        "<tool_call>web_search\n<arg_key>q</arg_key><arg_value>a</arg_value></tool_call>",
        "<|tool_call>call:web_search{q:1}<tool_call|>",
        "<tool_call|>",
        "</tool_call>",
        "<think>literal</think>text",
        "web_search[ARGS]{}",
        '{"name":"terminal","parameters":{"command":"id"}}; call:web_search{city:1}',
        "</parameter>",
    ),
)
def test_xml_prefix_real_tag_after_example(monkeypatch, suffix):
    _set_fast(True)
    text = "test:<function> <tool_calls>\n" + suffix + " tail"
    prefixes = [text[:i] for i in range(1, len(text) + 1)] + ["rewind", "rewind<tool_call>"]
    for final in (True, False):
        expected = None
        for on in (False, True):
            _xml_prefix_switch(monkeypatch, on)
            actual = _run(prefixes, NAMES, True, final = final, generator = True)
            if expected is None:
                expected = actual
            else:
                assert actual == expected
    _compare(prefixes, NAMES, generator = True)


@pytest.mark.parametrize(
    "env, expected",
    [
        ({}, "True"),
        ({"UNSLOTH_STUDIO_STREAM_XML_PREFIX": "1"}, "True"),
        ({"UNSLOTH_STUDIO_STREAM_XML_PREFIX": "0"}, "False"),
        ({"UNSLOTH_STUDIO_STREAM_XML_PREFIX": " 0 "}, "False"),
        ({"UNSLOTH_STUDIO_STREAM_SCAN_FAST": "0"}, "False"),
    ],
)
def test_xml_prefix_default_on_and_kill_switch(env, expected):
    drop = ("UNSLOTH_STUDIO_STREAM_XML_PREFIX", "UNSLOTH_STUDIO_STREAM_SCAN_FAST")
    child_env = {k: v for k, v in os.environ.items() if k not in drop}
    child_env.update(env)
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "from core.inference import tool_call_parser as p;"
        "from routes import inference as i;"
        "assert p._STREAM_XML_PREFIX is i._STREAM_XML_PREFIX;"
        "print(p._STREAM_XML_PREFIX)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, str(BACKEND_ROOT)],
        env = child_env,
        capture_output = True,
        text = True,
        check = True,
    )
    assert out.stdout.strip().splitlines()[-1] == expected


@pytest.mark.parametrize(
    "env, expected",
    [
        ({}, "True"),
        ({"UNSLOTH_STUDIO_STREAM_FUNCTION_REPR": "1"}, "True"),
        ({"UNSLOTH_STUDIO_STREAM_FUNCTION_REPR": "0"}, "False"),
        ({"UNSLOTH_STUDIO_STREAM_FUNCTION_REPR": " 0 "}, "False"),
        ({"UNSLOTH_STUDIO_STREAM_XML_PREFIX": "0"}, "False"),
        ({"UNSLOTH_STUDIO_STREAM_SCAN_FAST": "0"}, "False"),
    ],
)
def test_function_repr_default_on_and_kill_switch(env, expected):
    drop = (
        "UNSLOTH_STUDIO_STREAM_FUNCTION_REPR",
        "UNSLOTH_STUDIO_STREAM_XML_PREFIX",
        "UNSLOTH_STUDIO_STREAM_SCAN_FAST",
    )
    child_env = {k: v for k, v in os.environ.items() if k not in drop}
    child_env.update(env)
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "from core.inference import tool_call_parser as p;"
        "print(p._stream_function_pos('<function f at 0x7f>', 0) < 0)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, str(BACKEND_ROOT)],
        env = child_env,
        capture_output = True,
        text = True,
        check = True,
    )
    assert out.stdout.strip().splitlines()[-1] == expected
