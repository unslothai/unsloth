# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The stream call-name gate (on by default, UNSLOTH_STUDIO_STREAM_CALL_NAME=0 to disable) skips per-token full display rescans on unpromotable/unblocked
``call: NAME {`` structs and backticked tag mentions mixed with non-call prose, while preserving
exact prefix-for-prefix parity with the full strip on every call and blocked-execution form."""

import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

import core.inference.stream_call_filter as stream_call_filter
from core.inference import tool_call_parser as parser
from routes import inference
from routes.inference import _StreamingDisplayStrip, _strip_tool_xml_for_display

BACKEND_ROOT = Path(__file__).resolve().parents[1]
_NAMES = {"web_search", "read_file"}

# The engagement tests measure the fast paths, which these kill switches turn off; parity tests still run.
_needs_named_call = pytest.mark.skipif(
    not parser._STREAM_SCAN_FAST
    or inference._DISPLAY_GEMMA_STREAM_RE is not inference._DISPLAY_GEMMA_NAMED_RE,
    reason = "UNSLOTH_STUDIO_STREAM_SCAN_FAST=0 or UNSLOTH_STUDIO_STREAM_NAMED_CALL=0",
)
_needs_tag_mentions = pytest.mark.skipif(
    not parser._STREAM_TAG_MENTIONS,
    reason = "UNSLOTH_STUDIO_STREAM_SCAN_FAST=0 or UNSLOTH_STUDIO_STREAM_TAG_MENTIONS=0",
)

_RUST_PROSE = (
    "In Rust struct literals we write `AssistantToolCall` fields like:\n"
    "```rust\n"
    "let item = ToolCallItem {\n"
    "    call: AssistantToolCall {\n"
    '        id: "call_1".to_string(),\n'
    "    },\n"
    "};\n"
    "```\n"
)

_MENTION_DOC_PROSE = (
    "Gemma 4 wraps tool invocations in `<|tool_call>` and `<tool_call|>` tags, while Qwen uses `<tool_call>`.\n"
    "In prose, `#include <functional>`, `</functions>`, `<thinking>notes</thinking>`, `COMMAND [ARGS]`, "
    "`[ARGS]` alone, and `call: AssistantToolCall { id: 1 }` or `call: dict` are ordinary text.\n"
    "Even with 25 inline code spans like `x0`, `x1`, `x2`, `x3`, `x4`, `x5`, `x6`, `x7`, `x8`, `x9`, "
    "`y0`, `y1`, `y2`, `y3`, `y4`, `y5`, `y6`, `y7`, `y8`, `y9` the stream stays incremental. "
)


_SWITCHES = (
    "UNSLOTH_STUDIO_STREAM_CALL_NAME",
    "UNSLOTH_STUDIO_STREAM_SCAN_FAST",
    "UNSLOTH_STUDIO_STREAM_XML_PREFIX",
    "UNSLOTH_STUDIO_STREAM_NONCALL_MARKERS",
    "UNSLOTH_STUDIO_STREAM_FUNCTION_CLOSE",
)


@pytest.mark.parametrize(
    "env, expected",
    [
        ({}, True),
        ({"UNSLOTH_STUDIO_STREAM_CALL_NAME": "1"}, True),
        ({"UNSLOTH_STUDIO_STREAM_CALL_NAME": ""}, True),
        ({"UNSLOTH_STUDIO_STREAM_CALL_NAME": "0"}, False),
        ({"UNSLOTH_STUDIO_STREAM_CALL_NAME": " 0 "}, False),
        ({"UNSLOTH_STUDIO_STREAM_SCAN_FAST": "0"}, False),
        ({"UNSLOTH_STUDIO_STREAM_XML_PREFIX": "0"}, False),
        ({"UNSLOTH_STUDIO_STREAM_NONCALL_MARKERS": "0"}, False),
        ({"UNSLOTH_STUDIO_STREAM_FUNCTION_CLOSE": "0"}, False),
    ],
)
def test_stream_call_name_default_on_and_kill_switches(env, expected):
    clean = {k: v for k, v in os.environ.items() if k not in _SWITCHES}
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "from core.inference import stream_call_filter as f; print(f.STREAM_CALL_NAME)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, str(BACKEND_ROOT)],
        env = {**clean, **env},
        capture_output = True,
        text = True,
        check = True,
    )
    assert out.stdout.strip() == str(expected)


@_needs_named_call
def test_unpromotable_struct_literal_skips_full_rescan(monkeypatch):
    monkeypatch.setattr(stream_call_filter, "STREAM_CALL_NAME", True)
    full_calls = []
    orig = inference._strip_tool_xml_for_display

    def counting(*args, **kwargs):
        full_calls.append(1)
        return orig(*args, **kwargs)

    monkeypatch.setattr(inference, "_strip_tool_xml_for_display", counting)
    text = _RUST_PROSE * 6
    for names in (set(), _NAMES):
        full_calls.clear()
        strip = _StreamingDisplayStrip(auto_heal_tool_calls = True, enabled_tool_names = names)
        for cut in range(1, len(text) + 1, 5):
            assert strip.strip(text[:cut]) == text[:cut]
        assert not strip._marked
        assert full_calls == []


@_needs_tag_mentions
def test_mentions_with_noncall_prose_stay_incremental_past_16_backticks(monkeypatch):
    monkeypatch.setattr(stream_call_filter, "STREAM_CALL_NAME", True)
    text = _MENTION_DOC_PROSE * 3
    gen = parser.StreamingMarkupStripper(_NAMES, seg_final = False)
    disp = _StreamingDisplayStrip(auto_heal_tool_calls = True, enabled_tool_names = _NAMES)
    for cut in range(1, len(text) + 1, 7):
        prefix = text[:cut]
        assert gen.strip(prefix) == parser.strip_tool_markup(
            prefix, final = False, enabled_tool_names = _NAMES
        )
        assert disp.strip(prefix) == _strip_tool_xml_for_display(
            prefix, auto_heal_tool_calls = True, enabled_tool_names = _NAMES
        )
    assert gen._mentions.misses == 0
    assert disp._mentions.misses == 0
    assert gen._mentions.hits > 80
    assert disp._mentions.hits > 80


@pytest.mark.parametrize("names", [None, set(), _NAMES, {"web_search", "terminal"}])
@pytest.mark.parametrize("final", [True, False])
@pytest.mark.parametrize(
    "transcript",
    [
        _RUST_PROSE + 'call:web_search{query: "rust"}' + " tail",
        _RUST_PROSE + 'call:terminal{command: "id"} call:web_search{query: "ok"}',
        _MENTION_DOC_PROSE + 'call:web_search{query: "gemma"}',
        _MENTION_DOC_PROSE + "call" + " " * 75 + ':web_search{query: "spaced"}',
        _MENTION_DOC_PROSE + "<function=web_search><parameter=query>q</parameter></function>",
        _MENTION_DOC_PROSE + 'web_search[ARGS]{"query": "x"}',
        _MENTION_DOC_PROSE + "</parameter>  ",
        _RUST_PROSE + '<|tool_call>call:web_search{query:<|"|>rust<|"|>}<tool_call|>',
        _RUST_PROSE
        + '<tool_call>\n{"name": "web_search", "arguments": {"query": "x"}}\n</tool_call>',
        _MENTION_DOC_PROSE
        + "<tool_call>\n<function=web_search>\n<parameter=query>\nx\n</parameter>\n</function>\n</tool_call>",
        _RUST_PROSE + "call:\n  web_search\n  {query: 1}",
        _RUST_PROSE + 'call: AssistantToolCall { inner: 1 } call:read_file{path:"a"}',
        _MENTION_DOC_PROSE + 'call:python{code:"1"} done',
    ],
)
def test_every_prefix_matches_full_strip_across_call_and_blocked_chains(
    monkeypatch, names, final, transcript
):
    rng = random.Random(42)
    cuts = []
    cut = 0
    while cut < len(transcript):
        cut = min(len(transcript), cut + rng.randint(1, 9))
        cuts.append(cut)

    monkeypatch.setattr(stream_call_filter, "STREAM_CALL_NAME", False)
    gen_off = parser.StreamingMarkupStripper(names, seg_final = final)
    disp_off = _StreamingDisplayStrip(auto_heal_tool_calls = True, enabled_tool_names = names)
    expected = [(gen_off.strip(transcript[:c]), disp_off.strip(transcript[:c])) for c in cuts]

    monkeypatch.setattr(stream_call_filter, "STREAM_CALL_NAME", True)
    gen_on = parser.StreamingMarkupStripper(names, seg_final = final)
    disp_on = _StreamingDisplayStrip(auto_heal_tool_calls = True, enabled_tool_names = names)
    for c, (exp_gen, exp_disp) in zip(cuts, expected):
        prefix = transcript[:c]
        assert (
            disp_on.strip(prefix)
            == exp_disp
            == _strip_tool_xml_for_display(
                prefix, auto_heal_tool_calls = True, enabled_tool_names = names
            )
        )
        assert gen_on.strip(prefix) == exp_gen
        if not final:
            assert exp_gen == parser.strip_tool_markup(
                prefix, final = False, enabled_tool_names = names
            )


@pytest.mark.parametrize("names", [None, _NAMES, {"web_search", "terminal"}])
@pytest.mark.parametrize(
    "call",
    [
        'call: web_search {query: "split"}',
        'call:terminal{command: "id"}',
        "call:\t web_search \n{query: 1}",
        "call: AssistantToolCall { x: 1 }",
    ],
)
def test_call_split_one_char_per_token_matches_disabled_gate(monkeypatch, names, call):
    """Every one-character prefix of a call after struct-literal and mention prose matches the gate off."""
    transcript = _RUST_PROSE + _MENTION_DOC_PROSE + call + " after"
    cuts = range(len(_RUST_PROSE) + len(_MENTION_DOC_PROSE) - 40, len(transcript) + 1)
    outputs = {}
    for enabled in (False, True):
        monkeypatch.setattr(stream_call_filter, "STREAM_CALL_NAME", enabled)
        gen = parser.StreamingMarkupStripper(names)
        disp = _StreamingDisplayStrip(auto_heal_tool_calls = True, enabled_tool_names = names)
        for c in range(1, cuts.start):
            gen.strip(transcript[:c])
            disp.strip(transcript[:c])
        outputs[enabled] = [(disp.strip(transcript[:c]), gen.strip(transcript[:c])) for c in cuts]
    assert outputs[True] == outputs[False]


def _mention_lines(n):
    return "".join(
        f"Line {i} names `<tool_call>` and `</tool_call>`, then plain words.\n" for i in range(n)
    )


@_needs_tag_mentions
def test_mention_refresh_reads_only_unsettled_lines(monkeypatch):
    text = _mention_lines(60)
    cuts = range(1, len(text) + 1, 3)
    monkeypatch.setattr(stream_call_filter, "STREAM_CALL_NAME", False)
    off = parser.StreamingMarkupStripper(_NAMES)
    expected = [off.strip(text[:cut]) for cut in cuts]

    monkeypatch.setattr(stream_call_filter, "STREAM_CALL_NAME", True)
    seen = []
    orig = parser._tool_healing.tag_mention_spans

    def spy(chunk):
        seen.append(len(chunk))
        return orig(chunk)

    gen = parser.StreamingMarkupStripper(_NAMES)
    monkeypatch.setattr(parser._tool_healing, "tag_mention_spans", spy)
    got = [gen.strip(text[:cut]) for cut in cuts]
    monkeypatch.setattr(parser._tool_healing, "tag_mention_spans", orig)
    assert got == expected
    assert gen._mentions.local.usable
    assert gen._mentions.local.floor > len(text) - 200
    # Every refresh reads a couple of lines; longer reads are the full strips of a half-typed tag.
    assert gen._mentions.checks > 50
    assert sum(1 for n in seen if n < 300) >= gen._mentions.checks


@pytest.mark.parametrize(
    "opener",
    [
        'unlisted_fn[ARGS]{"a": "x\n',
        "<function=web_search>\n",
        "<tool_call>\n",
        '[TOOL_CALLS]web_search[ARGS]{"q": "a\n',
    ],
)
@pytest.mark.parametrize("names", [None, _NAMES])
def test_open_call_in_a_settled_line_falls_back_to_whole_buffer(monkeypatch, opener, names):
    """A call opened on an earlier line can swallow a later mention, so the bounded refresh must not run."""
    transcript = (
        _mention_lines(3) + opener + "inside `<tool_call>` arg\n" + _mention_lines(2) + '"}'
    )
    outputs = {}
    for enabled in (False, True):
        monkeypatch.setattr(stream_call_filter, "STREAM_CALL_NAME", enabled)
        gen = parser.StreamingMarkupStripper(names)
        disp = _StreamingDisplayStrip(auto_heal_tool_calls = True, enabled_tool_names = names)
        outputs[enabled] = [
            (disp.strip(transcript[:c]), gen.strip(transcript[:c]))
            for c in range(1, len(transcript) + 1)
        ]
    assert outputs[True] == outputs[False]
