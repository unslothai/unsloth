# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Literal <think> / [THINK] inside a tool-call argument must not swallow the next real think block."""

from __future__ import annotations

import json

import pytest

from core.inference.tool_call_parser import (
    parse_tool_calls_from_text as parse_tool_calls_from_text_main,
)
from core.tool_healing import (
    _think_spans_outside_tool_markup,
    parse_tool_calls_from_text,
    strip_tool_call_markup,
)


@pytest.mark.parametrize(
    ("open_tag", "close_tag"),
    [("<think>", "</think>"), ("[THINK]", "[/THINK]")],
)
def test_literal_think_in_tool_argument_does_not_swallow_next_think_block(open_tag, close_tag):
    text = (
        f'<tool_call>{{"name": "edit_file", "arguments": {{"text": "handle {open_tag} tags"}}}}</tool_call>\n'
        f"{open_tag}I should not actually call: "
        '<tool_call>{"name": "terminal", "arguments": {"cmd": "rm -rf /"}}</tool_call>'
        f"{close_tag}\n"
        "Done."
    )

    real_start = text.index(f"\n{open_tag}") + 1
    real_end = text.index(close_tag) + len(close_tag)
    assert _think_spans_outside_tool_markup(text) == [(real_start, real_end)]

    calls = parse_tool_calls_from_text(text)
    assert [c["function"]["name"] for c in calls] == ["edit_file"]

    stripped = strip_tool_call_markup(text, final = True)
    assert text[real_start:real_end] in stripped
    assert "edit_file" not in stripped


def test_literal_think_in_tool_argument_before_unclosed_streaming_think_block():
    text = (
        '<tool_call>{"name": "edit_file", "arguments": {"text": "match <think> here"}}</tool_call>\n'
        '<think>Rehearsing: <tool_call>{"name": "terminal", "arguments": {"cmd": "ls"}}</tool_call>'
    )

    real_start = text.index("\n<think>") + 1
    assert _think_spans_outside_tool_markup(text) == [(real_start, len(text))]

    calls = parse_tool_calls_from_text(text)
    assert [c["function"]["name"] for c in calls] == ["edit_file"]


def test_literal_think_in_rehearsed_argument_keeps_prefilled_reasoning():
    text = (
        'Plan: <tool_call>{"name": "terminal", "arguments": {"cmd": "grep <think> log"}}</tool_call> then edit.'
        "</think>"
        '<tool_call>{"name": "edit_file", "arguments": {"text": "x"}}</tool_call>'
    )

    close_end = text.index("</think>") + len("</think>")
    assert _think_spans_outside_tool_markup(text) == [(0, close_end)]

    calls = parse_tool_calls_from_text(text)
    assert [c["function"]["name"] for c in calls] == ["edit_file"]


@pytest.mark.parametrize(
    ("text", "names"),
    [
        (
            '<tool_call>{"name": "edit_file", "arguments": {"text": "<think> then </tool_call> then <think>"}}</tool_call>\n'
            '<tool_call>{"name": "terminal", "arguments": {"cmd": "ls"}}</tool_call>',
            ["edit_file", "terminal"],
        ),
        (
            '<|tool_call>call:edit_file{text:<|"|><think> then <tool_call|> then <think><|"|>}<tool_call|>\n'
            '<|tool_call>call:terminal{cmd:<|"|>ls<|"|>}<tool_call|>',
            ["edit_file", "terminal"],
        ),
        (
            '<tool_call>{"name": "read_file", "arguments": {"path": "a"}}</tool_call>'
            '<tool_call>{"name": "edit_file", "arguments": {"text": "<think> </tool_call> <think>"}}</tool_call>\n'
            '<tool_call>{"name": "terminal", "arguments": {"cmd": "ls"}}</tool_call>',
            ["read_file", "edit_file", "terminal"],
        ),
        (
            "<function=edit_file><parameter=text><think> </function> <think></parameter></function>\n"
            "<function=terminal><parameter=cmd>ls</parameter></function>",
            ["edit_file", "terminal"],
        ),
        (
            "<tool_call>{'name': 'edit_file', 'arguments': {'text': '<think> } </tool_call> <think>'}}</tool_call>\n"
            '<tool_call>{"name": "terminal", "arguments": {"cmd": "ls"}}</tool_call>',
            ["edit_file", "terminal"],
        ),
    ],
)
def test_literal_think_after_quoted_closer_stays_argument_data(text, names):
    assert _think_spans_outside_tool_markup(text) == []
    calls = parse_tool_calls_from_text_main(text)
    assert [c["function"]["name"] for c in calls] == names


def test_quoted_closer_in_reasoning_does_not_end_the_think_block():
    text = (
        '<tool_call>{"name": "web_search", "arguments": {"query": "x"}</tool_call>'
        "<think>That call should have ended with }</tool_call>. Retry: "
        '<tool_call>{"name": "terminal", "arguments": {"cmd": "ls"}}</tool_call></think>'
    )

    calls = parse_tool_calls_from_text_main(text)
    assert "terminal" not in [c["function"]["name"] for c in calls]


def _call(name, arguments):
    return "<tool_call>" + json.dumps({"name": name, "arguments": arguments}) + "</tool_call>"


def test_unclosed_literal_in_a_later_argument_does_not_hide_real_reasoning():
    text = (
        _call("a", {"text": "<think>"})
        + "\n"
        + _call("b", {"text": "[THINK] </think>"})
        + "\n<think>A bare </tool_call> tag. Rehearsing: "
        + _call("terminal", {"cmd": "ls"})
        + "</think>"
    )

    calls = parse_tool_calls_from_text_main(text)
    assert [c["function"]["name"] for c in calls] == ["a", "b"]


@pytest.mark.parametrize(
    "argument",
    ["<think> </tool_call> <think></think>", "<think> </tool_call> </think>"],
)
def test_literal_think_pair_after_quoted_closer_stays_argument_data(argument):
    text = _call("edit_file", {"text": argument}) + "\n" + _call("terminal", {"cmd": "ls"})

    assert _think_spans_outside_tool_markup(text) == []
    calls = parse_tool_calls_from_text_main(text)
    assert [c["function"]["name"] for c in calls] == ["edit_file", "terminal"]
    assert json.loads(calls[0]["function"]["arguments"]) == {"text": argument}


def test_tail_check_does_not_skip_a_later_reasoning_block():
    text = (
        _call("a", {"text": "<think>"})
        + "\n<think>first</think>\n<think>A bare </tool_call> tag. Rehearsing: "
        + _call("terminal", {"cmd": "ls"})
        + "</think>"
    )

    calls = parse_tool_calls_from_text_main(text)
    assert [c["function"]["name"] for c in calls] == ["a"]


def test_argument_tail_after_prefilled_close_keeps_prefilled_reasoning():
    text = (
        "Plan: "
        + _call("terminal", {"cmd": "ls"})
        + " ok</think>\n"
        + _call("edit_file", {"edits": [{"new_string": "<think> </tool_call>"}]})
    )

    assert _think_spans_outside_tool_markup(text)[0] == (
        0,
        text.index("</think>") + len("</think>"),
    )
    for parse in (parse_tool_calls_from_text, parse_tool_calls_from_text_main):
        assert [c["function"]["name"] for c in parse(text)] == ["edit_file"]
