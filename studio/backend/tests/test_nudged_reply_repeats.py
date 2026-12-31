# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A connected model with Browser on must not answer one message again and again (#28572)."""

import json

import pytest

from test_studio_tool_loop import (
    _DONE,
    WEB,
    FakeTransport,
    _run,
    _sse,
    _visible_text,
    executed,  # noqa: F401
)

ANSWER = "I'll send the report (the final one) tomorrow. Let me know if there's anything else."


def _reply(
    text,
    *,
    finish = "stop",
    **chunk,
):
    """One character per chunk: a model may split its text anywhere."""
    lines = [_sse({"content": char}, **chunk) for char in text]
    return [*lines, *([_sse(finish = finish)] if finish else []), _DONE]


def _call(call_id):
    call = {"index": 0, "id": call_id, "function": {"name": "web_search", "arguments": "{}"}}
    return [_sse({"tool_calls": [call]}), _sse(finish = "tool_calls"), _DONE]


def _nudged(*turns, **kwargs):
    transport = FakeTransport([*turns])
    transport.sanitizes_provider_frames = True
    return _run(transport, tools = [WEB], nudge_tool_calls = True, **kwargs), transport


@pytest.mark.parametrize("finish", ["stop", None])
def test_a_repeated_answer_is_shown_once(executed, finish):  # noqa: F811
    lines, transport = _nudged(_reply(ANSWER), _reply(ANSWER, finish = finish), _reply(ANSWER))

    assert _visible_text(lines) == ANSWER
    assert len(transport.requests) == 2


@pytest.mark.parametrize("finish", ["stop", None])
@pytest.mark.parametrize(
    "first, second",
    [
        (ANSWER, "I'll get that report over to them in the morning."),
        ("I'll send it tomorrow.", "I'll send it"),
        ("No, I'll keep the old name.", "Yes, I'll keep the old name."),
        ("I'll call `foo()`.", "I'll call `foo`."),
    ],
)
def test_any_other_answer_is_shown_and_ends_the_reply(executed, first, second, finish):  # noqa: F811
    lines, transport = _nudged(_reply(first), _reply(second, finish = finish), _reply(first))

    assert _visible_text(lines) == first + second
    assert len(transport.requests) == 2


def test_each_stalled_step_is_still_nudged(executed):  # noqa: F811
    stall = "I'll open the next page now."
    steps = [turn for n in range(6) for turn in (_reply(stall), _call(f"c{n}"))]
    lines, _ = _nudged(*steps, _reply("All pages read."), deduplicate_tool_calls = False)

    assert len(executed) == 6
    assert _visible_text(lines).endswith("All pages read.")


@pytest.mark.parametrize("dropped", ["", ", as it is the more affordable option"])
def test_an_answer_that_comes_back_after_tools_is_not_nudged_again(executed, dropped):  # noqa: F811
    """Qwen3 4B browsed on after the nudge, then gave its finished answer again, and again."""
    answer = (
        "I can see two kettles: the Swift 1.7L at $39 and the Oslo 1.2L at $54. I will assume that "
        "the Swift is the one to send, as it is the more affordable option. Here is a draft reply: "
        '"Thank you for your inquiry. I will be sending you the Swift 1.7L kettle, which is priced '
        'at $39 and has a 4.6 stars rating. If you have any questions, please feel free to ask."'
    )
    again = answer.replace(dropped, "")
    lines, transport = _nudged(
        _reply(answer),
        _call("a"),
        _call("b"),
        _reply(again),
        _call("c"),
        _reply(answer),
        deduplicate_tool_calls = False,
    )

    assert _visible_text(lines) == answer + again
    assert len(executed) == 2
    assert len(transport.requests) == 4


def test_thinking_parts_of_a_repeat_are_kept(executed):  # noqa: F811
    """Mistral streams content as a list of thinking and text parts."""
    thought = {"type": "thinking", "thinking": [{"type": "text", "text": "Hm."}]}
    alone = _sse({"content": [thought]})
    lines, _ = _nudged(_reply(ANSWER), [alone, *_reply(ANSWER)])
    assert alone in lines
    assert _visible_text(lines) == ANSWER

    mixed = _sse({"content": [thought, {"type": "text", "text": ANSWER}]})
    lines, _ = _nudged(_reply(ANSWER), [mixed, _sse(finish = "stop"), _DONE])
    assert mixed in lines


def test_text_before_a_tool_call_is_kept(executed):  # noqa: F811
    stall = "I'll look it up."
    lines, transport = _nudged(
        _reply(stall), [*_reply(stall, finish = None)[:-1], *_call("a")], _reply("It is 5.")
    )

    assert len(executed) == 1
    assert _visible_text(lines) == stall + stall + "It is 5."
    called = next(m for m in transport.requests[-1]["messages"] if m.get("tool_calls"))
    assert called["content"] == stall


def test_a_thinking_only_reply_is_nudged_before_and_after_a_stall(executed):  # noqa: F811
    thought = [_sse({"reasoning_content": "Let me search."}), _sse({"content": "\n\n"})]
    thought += [_sse(finish = "stop"), _DONE]
    for turns in ([thought, _reply(ANSWER)], [_reply(ANSWER), thought]):
        lines, _ = _nudged(*turns, _reply("It is 5."))
        assert _visible_text(lines).endswith("It is 5.")


def test_replay_metadata_does_not_bring_a_repeat_back(executed):  # noqa: F811
    """Gemini signs text chunks and Anthropic sends its blocks before the finish."""
    signed = [
        _sse({"content": c, "extra_content": {"google": {"answer_part": {"text": c}}}})
        for c in ANSWER
    ]
    blocks = _sse({"extra_content": {"anthropic": {"content": [{"type": "text", "text": ANSWER}]}}})
    lines, _ = _nudged(_reply(ANSWER), [*signed, blocks, _sse(finish = "stop"), _DONE])

    assert _visible_text(lines) == ANSWER


@pytest.mark.parametrize("skipped_call", [False, True])
def test_a_step_after_a_hosted_tool_is_nudged_again(executed, skipped_call):  # noqa: F811
    events = [
        {"type": "tool_start", "tool_name": "web_search", "tool_call_id": "h1", "arguments": {}},
        {"type": "tool_end", "tool_call_id": "h1", "result": "Flights: 3"},
    ]
    hosted = [_sse({}, _toolEvent = event) for event in events]
    stall = _reply("Next I'll check the hotel prices.")
    unknown = {"index": 0, "id": "u1", "function": {"name": "unknown", "arguments": "{}"}}
    skipped = [*hosted, _sse({"tool_calls": [unknown]}), _sse(finish = "tool_calls"), _DONE]
    steps = [skipped, stall] if skipped_call else [[*hosted, *stall]]
    lines, _ = _nudged(
        _reply("I'll search for flights."), *steps, _reply("The hotel is 90 a night.")
    )

    assert _visible_text(lines).endswith("The hotel is 90 a night.")


def test_usage_of_a_repeat_is_counted_once(executed):  # noqa: F811
    def usage(count):
        return {
            "usage": {"prompt_tokens": 5, "completion_tokens": count, "total_tokens": 5 + count}
        }

    turn = _reply(ANSWER, **usage(5))
    turn.insert(-1, "data: " + json.dumps({"choices": [], **usage(7)}))
    lines, _ = _nudged(turn, turn)

    totals = [json.loads(line[5:])["usage"] for line in lines if '"usage"' in line]
    assert totals[-1]["completion_tokens"] == 14
