# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""_StreamingDisplayStrip must return exactly what _strip_tool_xml_for_display returns for every prefix of a
streamed turn, while skipping the full rescan on turns with no tool markup."""

import random

import pytest

from routes import inference
from routes.inference import _StreamingDisplayStrip, _strip_tool_xml_for_display

_NAMES = {"web_search", "python", "terminal"}
_PROSE = (
    "A hash map stores keys in buckets chosen by a hash function. Collisions chain or probe; when the load factor "
    "grows past a threshold the table resizes and rehashes. `dict[str, int]` lookups stay O(1) on average. "
)
_TRANSCRIPTS = [
    "<think>" + _PROSE * 3 + "</think>" + _PROSE * 4,
    _PROSE
    + '<tool_call>{"name": "python", "arguments": {"code": "print(1)"}}</tool_call>'
    + _PROSE,
    _PROSE + "<function=python><parameter=code>print(2)</parameter></function>" + _PROSE,
    _PROSE + '[TOOL_CALLS]python[ARGS]{"code": "print(3)"}' + _PROSE,
    _PROSE + "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>python" + _PROSE,
    _PROSE
    + '<|tool_calls_section_begin|><|tool_call_begin|>functions.python:0 {"code": "x"}'
    + _PROSE,
    _PROSE + "<|python_tag|>print(4)" + _PROSE,
    _PROSE + 'call:python{code: "print(5)"}' + _PROSE,
    _PROSE + "so we call : python with args" + _PROSE,
    _PROSE + "recall: this is prose, not a call" + _PROSE,
    "<think>" + _PROSE + '<tool_call>{"name": "python"}</tool_call></think>' + _PROSE,
    _PROSE
    + '<minimax:tool_call>\n<invoke name="python">\n<parameter name="code">print(6)</parameter>\n</invoke>\n'
    + "</minimax:tool_call>"
    + _PROSE,
    _PROSE + "<|tool_call_start|>[python(code='print(7)')]<|tool_call_end|>" + _PROSE,
]


def _replay(strip, text, rng):
    cut = 0
    while cut < len(text):
        cut = min(len(text), cut + rng.randint(1, 16))
        yield text[:cut], strip.strip(text[:cut])


@pytest.mark.parametrize("names", [None, set(), _NAMES])
@pytest.mark.parametrize("auto_heal", [True, False])
@pytest.mark.parametrize("seed", range(5))
def test_every_prefix_matches_the_full_strip(names, auto_heal, seed):
    rng = random.Random(seed)
    strip = _StreamingDisplayStrip(auto_heal_tool_calls = auto_heal, enabled_tool_names = names)
    # One instance across turns, as a tool loop restarts its cumulative text every iteration.
    for text in rng.sample(_TRANSCRIPTS, len(_TRANSCRIPTS)):
        for prefix, got in _replay(strip, text, rng):
            assert got == _strip_tool_xml_for_display(
                prefix, auto_heal_tool_calls = auto_heal, enabled_tool_names = names
            ), prefix


def test_a_call_split_across_tokens_is_still_stripped():
    strip = _StreamingDisplayStrip(auto_heal_tool_calls = True, enabled_tool_names = _NAMES)
    text = _PROSE + 'call:python{code: "print(5)"}'
    for prefix in (_PROSE + "ca", _PROSE + "call", _PROSE + "call :", text):
        assert strip.strip(prefix) == _strip_tool_xml_for_display(
            prefix, auto_heal_tool_calls = True, enabled_tool_names = _NAMES
        )


@pytest.mark.parametrize("gap", ["", " " * 70, "\n" * 70], ids = ["no-gap", "spaces", "newlines"])
def test_a_call_with_a_long_gap_before_its_colon_is_still_stripped(gap):
    strip = _StreamingDisplayStrip(auto_heal_tool_calls = True, enabled_tool_names = _NAMES)
    text = "call" + gap + ":web_search{query: x} tail"
    for cut in range(1, len(text) + 1):
        assert strip.strip(text[:cut]) == _strip_tool_xml_for_display(
            text[:cut], auto_heal_tool_calls = True, enabled_tool_names = _NAMES
        ), cut


def test_prose_turns_skip_the_full_rescan(monkeypatch):
    calls = []
    original = inference._strip_tool_xml_for_display

    def counting(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(inference, "_strip_tool_xml_for_display", counting)
    strip = _StreamingDisplayStrip(auto_heal_tool_calls = True, enabled_tool_names = _NAMES)
    text = _TRANSCRIPTS[0]
    for cut in range(1, len(text) + 1, 4):
        assert strip.strip(text[:cut]) == text[:cut]
    assert calls == []
    marked = _TRANSCRIPTS[1]
    strip.strip(marked)
    assert len(calls) == 1


def test_function_close_requires_the_whole_tag(monkeypatch):
    monkeypatch.setattr(inference, "_STREAM_SCAN_FAST", True)
    monkeypatch.setattr(inference, "_STREAM_FUNCTION_CLOSE", True)
    prefix = "<functions>schema</functions>\n<function_results>data</function_results>"
    for names in (None, set(), _NAMES):
        strip = _StreamingDisplayStrip(auto_heal_tool_calls = True, enabled_tool_names = names)
        for tail in ("</function>after", "<function=python>x</function>", "</param>  more"):
            for end in range(1, len(prefix + tail) + 1):
                buf = (prefix + tail)[:end]
                assert strip.strip(buf) == _strip_tool_xml_for_display(
                    buf, auto_heal_tool_calls = True, enabled_tool_names = names
                )
                if end <= len(prefix) or buf == prefix + "</function":
                    assert not strip._marked
            assert strip.strip("reset") == "reset"
    monkeypatch.setattr(inference, "_STREAM_FUNCTION_CLOSE", False)
    assert strip.strip(prefix) == prefix
    assert strip._marked


def test_orphan_parameter_only_needs_a_tail_check(monkeypatch):
    monkeypatch.setattr(inference, "_STREAM_SCAN_FAST", True)
    for names in (None, set(), _NAMES):
        strip = _StreamingDisplayStrip(auto_heal_tool_calls = True, enabled_tool_names = names)
        for text in (
            '/// <param name="x">value</param>\n    public int X;',
            "orphan</parameter>\u2003\r\n" + " " * 100 + "rest</param>",
            "x </params> call " + " " * 80 + ":python{code:1}",
            "a </param> <think>ok</think> <tool_call>body</tool_call>next",
            "b </param> <function=python><parameter=code>1</parameter></function>",
            "c </param> [TOOL_CALLS]python[ARGS]{}",
            "d </param> \ue000 \u6279 `</param>`",
        ):
            for end in range(1, len(text) + 1):
                buf = text[:end]
                assert strip.strip(buf) == _strip_tool_xml_for_display(
                    buf, auto_heal_tool_calls = True, enabled_tool_names = names
                ), buf


def test_mid_answer_parameter_resumes_incremental_scan(monkeypatch):
    monkeypatch.setattr(inference, "_STREAM_SCAN_FAST", True)
    strip = _StreamingDisplayStrip(auto_heal_tool_calls = True, enabled_tool_names = _NAMES)
    assert strip.strip("abc</param>") == "abc"
    text = "abc</param>"
    for _ in range(100):
        text += " next"
        assert strip.strip(text) == text
    assert strip._param_skips == 100
    assert strip.strip("new turn") == "new turn"
    assert strip._param_skips is None
