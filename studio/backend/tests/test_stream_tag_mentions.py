# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The incremental mention check must preserve each cumulative snapshot."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from core.inference import tool_call_parser as parser
from routes import inference


def _pair(
    monkeypatch,
    on,
    final = True,
):
    monkeypatch.setattr(parser, "_STREAM_TAG_MENTIONS", on)
    monkeypatch.setattr(inference, "_STREAM_TAG_MENTIONS", on)
    names = {"web_search"}
    return (
        parser.StreamingMarkupStripper(names, seg_final = final),
        inference._StreamingDisplayStrip(auto_heal_tool_calls = True, enabled_tool_names = names),
    )


@pytest.mark.parametrize("final", [True, False])
@pytest.mark.parametrize(
    "tail",
    [
        " and `` <function=web_search> ``.",
        "` or `</tool_call>`",
        ' then <tool_call>{"name":"web_search","arguments":{"q":"`<tool_call>`"}}</tool_call>',
        " call" + " " * 90 + ":web_search{q:1}",
        " web_search[ARGS]{}",
        " [TOOL_CALLS]web_search[ARGS]{}",
        " <think><function=web_search></function></think>",
        " \ue000 <|tool_call>call:web_search{q:2}<tool_call|>",
        " </parameter> ",
        " <｜tool▁calls▁begin｜>",
    ],
)
def test_mention_then_split_marker(monkeypatch, final, tail):
    def replay(on):
        gen, display = _pair(monkeypatch, on, final)
        text = "Format `<tool_call>`" + tail
        return [(gen.strip(text[:i]), display.strip(text[:i])) for i in range(1, len(text) + 1)]

    assert replay(False) == replay(True)


def test_mention_engagement_and_reset(monkeypatch):
    gen, display = _pair(monkeypatch, True)
    text = "Use `<tool_call>` here" + " word" * 32
    for _ in range(200):
        text += " more"
        assert gen.strip(text) == display.strip(text) == text
    for obj in (gen, display):
        assert obj._mentions.hits == 200
        assert obj._mentions.checks == 1
    gen.reset()
    real = '<tool_call>{"name":"web_search","arguments":{}}</tool_call>'
    assert gen.strip(real) == display.strip(real) == ""
    assert gen._mentions.hits == display._mentions.hits == 0


BACKEND_ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "env, expected",
    [
        ({}, True),
        ({"UNSLOTH_STUDIO_STREAM_TAG_MENTIONS": "1"}, True),
        ({"UNSLOTH_STUDIO_STREAM_TAG_MENTIONS": "0"}, False),
        ({"UNSLOTH_STUDIO_STREAM_TAG_MENTIONS": " 0 "}, False),
        ({"UNSLOTH_STUDIO_STREAM_SCAN_FAST": "0"}, False),
        (
            {"UNSLOTH_STUDIO_STREAM_SCAN_FAST": "0", "UNSLOTH_STUDIO_STREAM_TAG_MENTIONS": "1"},
            False,
        ),
    ],
)
def test_tag_mentions_default_on_and_switches(env, expected):
    clean = {
        k: v
        for k, v in os.environ.items()
        if k not in ("UNSLOTH_STUDIO_STREAM_TAG_MENTIONS", "UNSLOTH_STUDIO_STREAM_SCAN_FAST")
    }
    code = (
        "import sys; sys.path.insert(0, sys.argv[1]);"
        "from core.inference import tool_call_parser as p; print(p._STREAM_TAG_MENTIONS)"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, str(BACKEND_ROOT)],
        env = {**clean, **env},
        capture_output = True,
        text = True,
        check = True,
    )
    assert out.stdout.strip() == str(expected)


def test_many_mentions_keep_passing_and_markup_ends_checks(monkeypatch):
    gen, display = _pair(monkeypatch, True)
    text = ""
    for _ in range(40):
        text += "Wrap it in `<tool_call>` or `<function=web_search>`. "
        assert gen.strip(text) == display.strip(text) == text
    for obj in (gen, display):
        assert obj._mentions.checks > 16
        assert obj._mentions.misses == 0

    gen, display = _pair(monkeypatch, True)
    text = 'Use `<tool_call>`. <tool_call>{"name":"web_search","arguments":{}}</tool_call>'
    for _ in range(40):
        text += " see `x`"
        gen.strip(text)
        display.strip(text)
    for obj in (gen, display):
        assert obj._mentions.checks == obj._mentions.misses == 16
