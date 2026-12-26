# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A call that fills most of the window still shows the model what it returned."""

from __future__ import annotations

import json

import pytest

from core.inference import tools as tools_module

from .test_no_progress_tool_results import _WEB_SEARCH_TOOL, _done, _make_backend, _sse

_CTX = 4096
_ERROR = (
    "Error: edit 1's 'old_string' was found 3 times in game.html. Add the lines around it, "
    "or set replace_all. The matches are at lines 12, 48 and 90."
)
_LINE = "x = compute_step(12345)\n"


def _count(messages, *_args, **_kwargs):
    return sum(
        20
        + (
            len(str(message.get("content") or ""))
            + len(str(message.get("reasoning_content") or ""))
            + len(json.dumps(message.get("tool_calls") or ""))
        )
        // 4
        for message in messages
    )


def _call(
    name,
    arguments,
    thought = "",
):
    function = {"name": name, "arguments": json.dumps(arguments)}
    return [
        *([_sse({"reasoning_content": thought})] if thought else []),
        _sse({"tool_calls": [{"index": 0, "id": "c1", "function": function}]}),
        _done(),
    ]


def _run(
    monkeypatch,
    lines,
    result,
    *,
    tool = "terminal",
    overflow = "truncate_oldest",
    thought = "",
    history = (),
):
    rooms, payloads = [], []

    def execute(_name, _arguments, **kwargs):
        rooms.append(kwargs.get("result_budget_tokens"))
        token = tools_module._REQUEST_RESULT_BUDGET.set(rooms[-1])
        try:
            return tools_module._fit_result_to_room(result, tool)
        finally:
            tools_module._REQUEST_RESULT_BUDGET.reset(token)

    key = "command" if tool == "terminal" else "code"
    backend = _make_backend(
        monkeypatch,
        [_call(tool, {key: _LINE * lines}, thought), [_sse({"content": "Done."}), _done()]],
        payloads,
    )
    backend._effective_context_length = _CTX
    monkeypatch.setattr(backend, "count_chat_tokens", _count)
    monkeypatch.setattr("core.inference.tools.execute_tool", execute)
    offered = {**_WEB_SEARCH_TOOL, "function": {**_WEB_SEARCH_TOOL["function"], "name": tool}}
    events = list(
        backend.generate_chat_completion_with_tools(
            messages = [*history, {"role": "user", "content": "Fix the game."}],
            tools = [offered],
            max_tool_iterations = 4,
            context_overflow = overflow,
        )
    )
    shown = next(event["result"] for event in events if event.get("type") == "tool_end")
    sent = payloads[-1]["messages"]
    call = next(message for message in sent if message.get("tool_calls"))["tool_calls"][0]
    return rooms[0], shown, call["function"]["arguments"], sent


@pytest.mark.parametrize("lines", [440, 480, 520])
@pytest.mark.parametrize("tool", ["terminal", "python"])
def test_a_short_error_reaches_the_model_after_a_large_call(monkeypatch, lines, tool):
    room, shown, _, sent = _run(monkeypatch, lines, _ERROR, tool = tool)

    assert room > 256
    assert _ERROR in shown and "no context room left" not in shown
    assert any(_ERROR in str(message.get("content")) for message in sent)


def test_a_call_whose_result_fits_beside_it_keeps_its_text(monkeypatch):
    _, shown, arguments, _ = _run(monkeypatch, 440, _ERROR)

    assert _ERROR in shown
    assert _LINE * 3 in json.loads(str(arguments))["command"]


def test_a_call_gives_up_its_text_for_a_result_that_does_not_fit_beside_it(monkeypatch):
    _, shown, arguments, sent = _run(monkeypatch, 480, _ERROR)

    assert _ERROR in shown
    assert "the call already ran" in str(arguments) and _LINE * 3 not in str(arguments)
    assert _count(sent) < _CTX - _CTX // 4


def test_a_result_beside_shortened_older_calls_does_not_cost_the_older_turn(monkeypatch):
    function = {"name": "terminal", "arguments": json.dumps({"command": _LINE * 90})}
    history = [
        {"role": "user", "content": "Old."},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c0", "type": "function", "function": function}],
        },
        {"role": "tool", "name": "terminal", "tool_call_id": "c0", "content": "Fine."},
        {"role": "assistant", "content": "Did it."},
    ]
    _, shown, _, sent = _run(monkeypatch, 440, _LOG, history = history)

    assert _LOG.strip() in shown
    assert [message["content"] for message in sent if message["role"] == "user"][0] == "Old."
    assert _count(sent) < _CTX - _CTX // 4


@pytest.mark.parametrize("overflow", ["error", "truncate_middle", None])
def test_a_large_call_runs_without_automatic_compaction(monkeypatch, overflow):
    history = [{"role": "user", "content": "word " * 1900}, {"role": "assistant", "content": "Ok."}]
    room, shown, _, _ = _run(monkeypatch, 180, _ERROR, history = history, overflow = overflow)

    # Shortened, it still leaves less than a page: no preview of a fit that never runs.
    assert 256 < room < _CTX * tools_module._PAGE_CONTEXT_SHARE
    assert _ERROR in shown


def test_a_call_with_room_for_a_short_result_is_priced_as_before(monkeypatch):
    room, shown, arguments, _ = _run(monkeypatch, 380, "line of output\n" * 400)

    # Half of what the window has left (#25568): less than the output, so the output is cut.
    assert 256 <= room < 800
    assert len(shown) < 4 * room
    assert _LINE * 3 in json.loads(str(arguments))["command"]


def test_a_small_call_in_a_full_window_has_nothing_to_give_up(monkeypatch):
    room, _, arguments, _ = _run(monkeypatch, 1, _ERROR)

    assert room > 2000
    assert json.loads(str(arguments))["command"] == _LINE


def _thinks(words):
    return " ".join(f"step{n}" for n in range(words)) + " so I run the tests."


def _own_thought(sent):
    return next(m for m in sent if m.get("tool_calls")).get("reasoning_content") or ""


_LOG = "".join(f"FAILED test_{n}: expected {n * 7}, got {n * 7 + 1}\n" for n in range(24))


def test_a_long_thought_gives_way_to_the_result_of_its_call(monkeypatch):
    _, shown, arguments, sent = _run(monkeypatch, 2, _LOG, thought = _thinks(1600))

    assert _LOG.strip() in shown
    assert json.loads(str(arguments))["command"] == _LINE * 2
    thought = _own_thought(sent)
    assert thought.endswith("so I run the tests.") and 300 < len(thought) <= 600
    assert _count(sent) < _CTX - _CTX // 4


def test_a_thought_stays_whole_beside_a_result_that_fits(monkeypatch):
    _, shown, _, sent = _run(monkeypatch, 2, "OK\n", thought = _thinks(1350))

    assert "OK" in shown and _own_thought(sent) == _thinks(1350)


def test_a_result_no_longer_than_what_would_be_said_instead_is_kept():
    token = tools_module._REQUEST_RESULT_BUDGET.set(0)
    try:
        assert tools_module._fit_result_to_room(_ERROR, "terminal") == _ERROR
        assert "no context room left" in tools_module._fit_result_to_room(_LOG, "terminal")
    finally:
        tools_module._REQUEST_RESULT_BUDGET.reset(token)


def test_a_shortened_thought_knows_its_source_and_has_its_own_calls():
    from core.inference.context_window import source_of, without_own_text

    call = {"id": "c1", "function": {"name": "terminal", "arguments": "{}"}}
    message = {"role": "assistant", "reasoning_content": _thinks(900), "tool_calls": [call]}
    copy = without_own_text([message], "c1")[0]
    assert copy is not message and source_of(copy) is message and source_of(message) is message
    # The next call of a batch is added to both.
    assert copy["tool_calls"] == [call] and copy["tool_calls"] is not message["tool_calls"]
