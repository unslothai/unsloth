# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A connected model with Browser on must not answer one message again and again (#28572)."""

import json

import pytest

from core.inference.repeat_gate import RepeatGate
from test_studio_tool_loop import (
    _DONE,
    WEB,
    FakeTransport,
    _run,
    _sse,
    _visible_text,
    executed,  # noqa: F401
)

ANSWER = "Sure, I'll send the report tomorrow. Let me know if there's anything else I need to do."
AGAIN = "I'll send the report tomorrow. Let me know if there's anything else I need to do."


def _reply(text, *, finish_extra = None):
    words = [_sse({"content": part}) for part in text.replace(" ", " \0").split("\0")]
    return [*words, _sse(finish = "stop", **(finish_extra or {})), _DONE]


def _call(call_id):
    call = {"index": 0, "id": call_id, "function": {"name": "web_search", "arguments": "{}"}}
    return [_sse({"tool_calls": [call]}), _sse(finish = "tool_calls"), _DONE]


@pytest.mark.parametrize("second", [ANSWER, AGAIN])
def test_a_repeated_answer_is_shown_once(executed, second):  # noqa: F811
    transport = FakeTransport([_reply(ANSWER), _reply(second), _reply(ANSWER), _reply("More")])
    lines = _run(transport, tools = [WEB], nudge_tool_calls = True)

    assert _visible_text(lines) == ANSWER
    assert len(transport.requests) == 2


def test_an_answer_in_other_words_ends_the_reply(executed):  # noqa: F811
    other = "I'll get that report over to them in the morning."
    transport = FakeTransport([_reply(ANSWER), _reply(other), _reply(ANSWER)])
    lines = _run(transport, tools = [WEB], nudge_tool_calls = True)

    assert _visible_text(lines) == ANSWER + other
    assert len(transport.requests) == 2


def test_each_stalled_step_is_still_nudged(executed):  # noqa: F811
    stall = "I'll open the next page now."
    transport = FakeTransport(
        [_reply(stall), _call("a"), _reply(stall), _call("b"), _reply("All pages read.")]
    )
    lines = _run(transport, tools = [WEB], nudge_tool_calls = True, deduplicate_tool_calls = False)

    assert len(executed) == 2
    assert _visible_text(lines).endswith("All pages read.")


def test_the_same_answer_between_tool_calls_stops_being_nudged(executed):  # noqa: F811
    turns = [turn for n in range(20) for turn in (_reply(ANSWER), _call(f"c{n}"))]
    transport = FakeTransport(turns)
    _run(transport, tools = [WEB], nudge_tool_calls = True, deduplicate_tool_calls = False)

    assert len(executed) == 3
    assert len(transport.requests) == 7


def test_usage_on_the_finish_chunk_of_a_repeat_is_counted(executed):  # noqa: F811
    usage = {"usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12}}
    transport = FakeTransport(
        [_reply(ANSWER, finish_extra = usage), _reply(ANSWER, finish_extra = usage)]
    )
    lines = _run(transport, tools = [WEB], nudge_tool_calls = True)

    totals = [json.loads(line[5:])["usage"] for line in lines if '"usage"' in line]
    assert totals[-1]["completion_tokens"] == 14


def _gate(shown, *pieces):
    gate = RepeatGate(shown)
    out = [gate.feed(_sse({"content": piece})) for piece in pieces]
    return gate, out


@pytest.mark.parametrize(
    "shown, second",
    [
        ("I'll check that. The total is 5.", "The total is 6."),
        ("Is it 4 or 5? Let me check whether it is 4 or 5.", "5."),
        ("I will not send it.", "I will send it."),
        ("I'll look it up.", "The capital is Paris."),
        ("I'll send it.", "Okay."),
        ("I'll send it tomorrow morning.", "I'll send it"),
    ],
)
def test_an_answer_that_says_something_else_is_kept(shown, second):
    gate, out = _gate(shown, *second)
    kept = [line for lines in out for line in lines] + gate.finish()

    assert not gate.repeated
    said = "".join(json.loads(line[5:])["choices"][0]["delta"]["content"] for line in kept)
    assert said == second


def test_new_words_are_not_held_back():
    _, out = _gate("I'll look it up.", "The", " capital", " is")
    assert [len(lines) for lines in out] == [1, 1, 1]


def test_a_repeat_before_an_error_is_shown():
    gate, _ = _gate("I'll send it.", "I'll")
    assert len(gate.feed('data: {"error": {"message": "gone"}}')) == 2
