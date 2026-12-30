# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A connected model with Browser on must not answer one message again and again (#28572)."""

import json
from types import SimpleNamespace

import pytest

import core.inference.repeat_gate as repeat_gate
import core.inference.studio_tool_loop as loop_mod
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


def _call(*call_ids):
    calls = [
        {"index": n, "id": call_id, "function": {"name": "web_search", "arguments": "{}"}}
        for n, call_id in enumerate(call_ids)
    ]
    return [_sse({"tool_calls": calls}), _sse(finish = "tool_calls"), _DONE]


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


def test_the_same_stall_on_each_new_page_is_nudged_every_time(executed, monkeypatch):  # noqa: F811
    pages = iter(range(6))
    monkeypatch.setattr(loop_mod, "execute_tool", lambda *a, **k: f"page {next(pages)}")
    turns = [
        turn for n in range(6) for turn in (_reply("I'll open the next page."), _call(f"c{n}"))
    ]
    transport = FakeTransport([*turns, _reply("All pages read.")])
    lines = _run(transport, tools = [WEB], nudge_tool_calls = True, deduplicate_tool_calls = False)

    assert next(pages, None) is None
    assert _visible_text(lines).endswith("All pages read.")


def test_a_new_page_counts_when_a_later_call_returns_the_same_as_before(executed, monkeypatch):  # noqa: F811
    results = iter([result for n in range(6) for result in (f"page {n}", "Memory updated")])
    monkeypatch.setattr(loop_mod, "execute_tool", lambda *a, **k: next(results))
    stall = "I'll open the next page."
    turns = [turn for n in range(6) for turn in (_reply(stall), _call(f"p{n}", f"m{n}"))]
    transport = FakeTransport([*turns, _reply("All pages read.")])
    lines = _run(transport, tools = [WEB], nudge_tool_calls = True, deduplicate_tool_calls = False)

    assert next(results, None) is None
    assert _visible_text(lines).endswith("All pages read.")


def test_the_same_answer_between_tool_calls_stops_being_nudged(executed):  # noqa: F811
    turns = [turn for n in range(20) for turn in (_reply(ANSWER), _call(f"c{n}"))]
    transport = FakeTransport(turns)
    _run(transport, tools = [WEB], nudge_tool_calls = True, deduplicate_tool_calls = False)

    assert len(executed) == 4
    assert len(transport.requests) == 9


def test_usage_on_the_finish_chunk_of_a_repeat_is_counted(executed):  # noqa: F811
    usage = {"usage": {"prompt_tokens": 5, "completion_tokens": 7, "total_tokens": 12}}
    transport = FakeTransport(
        [_reply(ANSWER, finish_extra = usage), _reply(ANSWER, finish_extra = usage)]
    )
    lines = _run(transport, tools = [WEB], nudge_tool_calls = True)

    totals = [json.loads(line[5:])["usage"] for line in lines if '"usage"' in line]
    assert totals[-1]["completion_tokens"] == 14


@pytest.mark.parametrize("second", ["I'll send it.", "I'll send a letter."])
def test_the_newest_usage_count_wins_after_text_is_held(executed, second):  # noqa: F811
    def usage(count):
        return {
            "usage": {"prompt_tokens": 5, "completion_tokens": count, "total_tokens": 5 + count}
        }

    def turn(text):
        parts = [_sse({"content": text[:9]}, **usage(2)), _sse({"content": text[9:]}, **usage(5))]
        final = "data: " + json.dumps({"choices": [], **usage(7)})
        return [*parts, _sse(finish = "stop"), final, _DONE]

    lines = _run(
        FakeTransport([turn("I'll send it."), turn(second)]), tools = [WEB], nudge_tool_calls = True
    )

    totals = [json.loads(line[5:])["usage"] for line in lines if '"usage"' in line]
    assert totals[-1]["completion_tokens"] == 14


@pytest.mark.parametrize("extra", [{}, {"usage": {"completion_tokens": 7}}])
def test_a_slow_repeat_keeps_the_stream_alive(executed, monkeypatch, extra):  # noqa: F811
    clock = iter(range(0, 10_000, 4))
    monkeypatch.setattr(repeat_gate, "time", SimpleNamespace(monotonic = lambda: next(clock)))
    again = [_sse({"content": part}, **extra) for part in ANSWER.replace(" ", " \0").split("\0")]
    transport = FakeTransport([_reply(ANSWER), [*again, _sse(finish = "stop"), _DONE]])
    lines = _run(transport, tools = [WEB], nudge_tool_calls = True)

    assert _visible_text(lines) == ANSWER
    assert 1 < sum(line.startswith(":") for line in lines) < len(ANSWER.split())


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
        ("No, I'll keep the old name.", "Yes, I'll keep the old name."),
        ("No, I'll keep the old name.", "Sure, I'll keep the old name."),
        ("I'll answer: don't use the red wire.", "Use the red wire."),
        ("I'll call `foo()`.", "I'll call `foo`."),
        ("I'll press Start.", "I'll press start."),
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


@pytest.mark.parametrize(
    "shown, pieces",
    [
        ("I'll send it (the final one).", ["I'll send it", " (", "the final one", ")."]),
        ("I'll run `ls` now.", ["I'll run", " `", "ls", "`", " now."]),
        ("I'll look. The total is 5.", ["The", " total", " is", " 5", "."]),
        ("Sure, here is what I'll do.", ["Ok", "ay", ".", " Here is", " what I'll do."]),
    ],
)
def test_a_repeat_is_hidden_however_it_is_split(shown, pieces):
    gate, out = _gate(shown, *pieces)
    gate.finish()

    assert gate.repeated
    assert not any(out)


def test_new_words_are_not_held_back():
    _, out = _gate("I'll look it up.", "The", " capital", " is")
    assert [len(lines) for lines in out] == [1, 1, 1]


def test_a_repeat_before_an_error_is_shown():
    gate, _ = _gate("I'll send it.", "I'll")
    assert len(gate.feed('data: {"error": {"message": "gone"}}')) == 2
