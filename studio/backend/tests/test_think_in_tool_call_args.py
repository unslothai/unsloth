# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Literal <think> / [THINK] inside a tool-call argument must not swallow the next real think block."""

from __future__ import annotations

import pytest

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
