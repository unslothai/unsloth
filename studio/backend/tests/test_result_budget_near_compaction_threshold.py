# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A tool result may cross the auto-compaction threshold (#25533)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)
_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import pytest  # noqa: E402

from core.inference import llama_cpp, tools as tools_module  # noqa: E402
from core.inference.context_window import _reply_floor  # noqa: E402
from core.inference.turn_record import TurnRecord  # noqa: E402
from core.rag import conversation_archive  # noqa: E402
from test_no_progress_tool_results import (  # noqa: E402
    _WEB_SEARCH_TOOL,
    _done,
    _make_backend,
    _sse,
)

_CTX = 160_000
# With Max output tokens, the quarter reserve leaves 120K, the 75% threshold.
_THRESHOLD = _CTX - _CTX // 4
_PYTHON_TOOL = "python"
_CODE = "import json\n" + "rows.append({'k': 1})\n" * 75


def _tool(name):
    return {**_WEB_SEARCH_TOOL, "function": {**_WEB_SEARCH_TOOL["function"], "name": name}}


def _call(
    name,
    arguments,
    call_id = "call_0",
):
    return _sse(
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": call_id,
                    "function": {"name": name, "arguments": json.dumps(arguments)},
                }
            ]
        }
    )


def _run(
    monkeypatch,
    *,
    spent,
    output,
    messages = None,
    max_tokens = _CTX,
):
    received: list[object] = []
    payloads: list[dict] = []

    def _execute(_name, _args, **kwargs):
        budget = kwargs.get("result_budget_tokens")
        received.append(budget)
        token = tools_module._REQUEST_RESULT_BUDGET.set(budget)
        try:
            return tools_module._fit_result_to_room(output, _PYTHON_TOOL)
        finally:
            tools_module._REQUEST_RESULT_BUDGET.reset(token)

    backend = _make_backend(
        monkeypatch,
        [
            [_call(_PYTHON_TOOL, {"code": "print(len(rows))"}, "call_new"), _done()],
            [_sse({"content": "Done."}), _done()],
        ],
        payloads,
    )
    backend._effective_context_length = _CTX
    monkeypatch.setattr(backend, "count_chat_tokens", lambda *_a, **_k: spent)
    monkeypatch.setattr("core.inference.tools.execute_tool", _execute)

    events = list(
        backend.generate_chat_completion_with_tools(
            messages = messages or [{"role": "user", "content": "Run the script"}],
            tools = [_WEB_SEARCH_TOOL, _tool(_PYTHON_TOOL)],
            max_tool_iterations = 4,
            max_tokens = max_tokens,
            context_overflow = "truncate_oldest",
        )
    )
    results = [e.get("result", "") for e in events if e.get("type") == "tool_end"]
    assert received, "the tool never ran"
    return received[0], results, payloads


def _floor_budget(spent):
    return int((_CTX - _reply_floor(_CTX)) * 0.99) - spent


def test_a_result_below_the_threshold_may_cross_it(monkeypatch):
    spent = _THRESHOLD - 2_000
    output = "x = 1  # value\n" * 800
    budget, results, _ = _run(monkeypatch, spent = spent, output = output)

    assert budget == _floor_budget(spent) // 2
    assert results and output in results[0]
    assert "no context room left" not in results[0]


def test_a_prompt_at_the_threshold_keeps_earlier_tool_arguments(monkeypatch):
    history = [
        {"role": "user", "content": "Build the table"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_old",
                    "type": "function",
                    "function": {"name": _PYTHON_TOOL, "arguments": json.dumps({"code": _CODE})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_old", "content": "table built"},
        {"role": "user", "content": "Now count the rows"},
    ]
    spent = _THRESHOLD - 500
    budget, results, payloads = _run(monkeypatch, spent = spent, output = "75", messages = history)

    assert budget == _floor_budget(spent) // 2
    assert results == ["75"]
    sent = payloads[-1]["messages"]
    old = next(
        call["function"]["arguments"]
        for message in sent
        for call in message.get("tool_calls") or ()
        if call["id"] == "call_old"
    )
    assert json.loads(old) == {"code": _CODE}


def test_a_smaller_output_cap_still_bounds_the_result(monkeypatch):
    # min() keeps the caller's cap when it is below the reply floor.
    spent = _THRESHOLD - 5_000
    budget, _, _ = _run(monkeypatch, spent = spent, output = "ok", max_tokens = 4096)

    assert budget == int((_CTX - 4096) * 0.99) - spent


def test_a_checkpoint_reset_compacts_instead_of_eliding_arguments(monkeypatch):
    payloads: list[dict] = []
    backend = _make_backend(
        monkeypatch,
        [
            [_call(_PYTHON_TOOL, {"code": "print(len(rows))"}, "call_new"), _done()],
            [_sse({"content": "Done."}), _done()],
        ],
        payloads,
    )
    monkeypatch.setattr(llama_cpp, "_can_reset_epoch", lambda *_a, **_k: True)
    monkeypatch.setattr(llama_cpp, "_archive_is_degraded", lambda: False)
    monkeypatch.setattr(
        llama_cpp,
        "_archive_and_recall",
        lambda messages, *_a, **_k: dict(conversation = messages, counts = {}, recalled = False),
    )

    def count(messages, *_a, **_k):
        return sum(
            len(str(message.get("content") or ""))
            + sum(len(call["function"]["arguments"]) for call in message.get("tool_calls") or ())
            for message in messages
        )

    monkeypatch.setattr(backend, "count_chat_tokens", count)
    monkeypatch.setattr("core.inference.tools.execute_tool", lambda *_a, **_k: "75")
    old_call = {"name": _PYTHON_TOOL, "arguments": json.dumps({"code": _CODE})}
    history = [
        {"role": "user", "content": "Build the table"},
        {"role": "assistant", "content": "x" * 1240},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "call_old", "type": "function", "function": old_call}],
        },
        {"role": "tool", "tool_call_id": "call_old", "content": "table built"},
        {"role": "user", "content": "Now count the rows"},
    ]
    # Just under the 3072-token threshold of the default 4096 window.
    assert 2950 < count(history) < 3072

    list(
        backend.generate_chat_completion_with_tools(
            messages = history,
            tools = [_WEB_SEARCH_TOOL, _tool(_PYTHON_TOOL)],
            thread_id = "threshold",
            max_tool_iterations = 3,
            context_overflow = "truncate_oldest",
            context_policy = "checkpoint",
        )
    )

    sent = payloads[-1]["messages"]
    assert "elided to save room" not in json.dumps(sent)
    assert any(
        call["function"]["arguments"] == old_call["arguments"]
        for message in sent
        for call in message.get("tool_calls") or ()
    )


def _count(messages, *_a, **_k):
    return (
        sum(
            20
            + len(str(message.get("content") or ""))
            + sum(
                60 + len(call["function"]["arguments"]) for call in message.get("tool_calls") or ()
            )
            for message in messages
        )
        // 4
    )


def _long_loop(
    monkeypatch,
    *,
    mode,
    ctx,
    percent = None,
    tool = _PYTHON_TOOL,
    per_turn = 1,
    rounds = 30,
):
    """Returns (payloads, budgets, compactions)."""
    code = "x = 1\n" * (ctx * 4 // 25 // per_turn // 6)
    streams = [
        [
            _sse(
                {
                    "tool_calls": [
                        {
                            "index": index,
                            "id": f"c{turn}_{index}",
                            "function": {
                                "name": tool,
                                "arguments": json.dumps({"code": f"# {turn} {index}\n{code}"}),
                            },
                        }
                        for index in range(per_turn)
                    ]
                }
            ),
            _done(),
        ]
        for turn in range(rounds)
    ]
    payloads: list[dict] = []
    backend = _make_backend(
        monkeypatch, [*streams, [_sse({"content": "Done."}), _done()]], payloads
    )
    backend._effective_context_length = ctx
    backend._is_vision = backend._mmproj_accepts_image = tool != _PYTHON_TOOL
    monkeypatch.setattr(backend, "count_chat_tokens", _count)
    monkeypatch.setattr(llama_cpp, "_can_reset_epoch", lambda *_a, **_k: mode == "checkpoint")
    monkeypatch.setattr(llama_cpp, "_archive_is_degraded", lambda: False)
    monkeypatch.setattr(
        llama_cpp,
        "_archive_and_recall",
        lambda messages, *_a, **_k: dict(conversation = messages, counts = {}, recalled = False),
    )
    budgets: list[int] = []

    def execute(*_a, **kwargs):
        budgets.append(kwargs["result_budget_tokens"])
        return f"result {len(budgets)} " + "ok " * min(ctx // 40, budgets[-1])

    monkeypatch.setattr("core.inference.tools.execute_tool", execute)
    policy = (
        dict(context_overflow = "error")
        if mode == "off"
        else dict(
            context_overflow = "truncate_oldest",
            context_policy = mode,
            compaction_percent = percent,
        )
    )
    events = list(
        backend.generate_chat_completion_with_tools(
            messages = [{"role": "user", "content": "Do the work"}],
            tools = [_tool(tool)],
            thread_id = "loop" if mode == "checkpoint" else None,
            max_tool_iterations = rounds + 1,
            max_tokens = ctx,
            **policy,
        )
    )
    assert len(budgets) == rounds * per_turn
    return (
        [payload["messages"] for payload in payloads],
        budgets,
        [event for event in events if event.get("dropped_messages")],
    )


@pytest.mark.parametrize(
    "tool, per_turn", [(_PYTHON_TOOL, 1), (_PYTHON_TOOL, 3), ("mcp__x__run", 1)]
)
@pytest.mark.parametrize("percent", [None, 50, 75, 95])
@pytest.mark.parametrize("ctx", [8192, 262_144])
@pytest.mark.parametrize("mode", ["checkpoint", "rolling"])
def test_a_long_loop_compacts_and_never_shows_a_placeholder(
    monkeypatch, mode, ctx, percent, tool, per_turn
):
    notes = set()
    keep = TurnRecord._keep
    monkeypatch.setattr(
        TurnRecord,
        "_keep",
        lambda self, made: (notes.update(m["content"] for m in made), keep(self, made))[1],
    )
    sent, budgets, compactions = _long_loop(
        monkeypatch, mode = mode, ctx = ctx, percent = percent, tool = tool, per_turn = per_turn
    )

    # Notes of removed results name calls in short; a call still present must be whole.
    for messages in sent:
        for message, reply in zip(messages, messages[1:]):
            assert "elided to save room" not in json.dumps(message) or reply["content"] in notes
    assert any(message["content"] in notes for message in sent[-1])
    assert min(budgets) >= llama_cpp._MIN_USEFUL_RESULT_TOKENS
    assert max(map(_count, sent)) <= ctx * min(percent or 75, 90) // 100
    # Only a compaction rewrites sent messages.
    rewrites = sum(new[: len(old)] != old for old, new in zip(sent, sent[1:]))
    assert 1 <= rewrites == len(compactions) <= len(sent) // 2


@pytest.mark.parametrize("headroom", [None, 0.0])
@pytest.mark.parametrize(
    "ctx, call_percent", [(8192, 0), (65_536, 0), (8192, 60), (8192, 75), (65_536, 75)]
)
def test_a_page_gets_its_share_where_the_next_fit_can_drop_more(
    monkeypatch, ctx, headroom, call_percent
):
    # The two large calls give up their own text first.
    code = "x = 1\n" * (ctx * call_percent * 4 // 100 // 6) or "1"
    payloads: list[dict] = []
    backend = _make_backend(
        monkeypatch,
        [[_call(_PYTHON_TOOL, {"code": code}, "new"), _done()], [_sse({"content": "ok"}), _done()]],
        payloads,
    )
    backend._effective_context_length = ctx
    monkeypatch.setattr(backend, "count_chat_tokens", _count)
    page = ctx * 35 // 100
    budgets: list[int] = []

    def execute(*_a, **kwargs):
        room = kwargs["result_budget_tokens"]
        # A tool asks for more only when its result would be cut.
        budgets.append(room.grown() if isinstance(room, tools_module.LaterRoom) else room)
        return "fact " * (min(budgets[-1], page) * 4 // 5)

    monkeypatch.setattr("core.inference.tools.execute_tool", execute)
    history = [{"role": "user", "content": "Report the fee"}]
    for index in range(6):
        call = {"name": _PYTHON_TOOL, "arguments": json.dumps({"code": f"p({index})"})}
        history += [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": f"o{index}", "type": "function", "function": call}],
            },
            {"role": "tool", "tool_call_id": f"o{index}", "content": "line\n" * (ctx * 11 // 150)},
        ]
    list(
        backend.generate_chat_completion_with_tools(
            messages = history,
            tools = [_tool(_PYTHON_TOOL)],
            max_tool_iterations = 3,
            max_tokens = ctx,
            context_overflow = "truncate_oldest",
            compaction_headroom_ratio = headroom,
        )
    )

    assert budgets[0] >= page
    sent = payloads[-1]["messages"]
    assert _count(sent) <= ctx * 3 // 4
    assert sent[-1]["content"].count("fact") == page * 4 // 5


def test_a_short_result_does_not_try_out_the_next_fit(monkeypatch):
    ctx = 65_536
    backend = _make_backend(
        monkeypatch,
        [[_call(_PYTHON_TOOL, {"code": "1"}, "new"), _done()], [_sse({"content": "ok"}), _done()]],
        [],
    )
    backend._effective_context_length = ctx
    monkeypatch.setattr(backend, "count_chat_tokens", _count)
    tried, rooms = [], []
    fit = llama_cpp._fit_without_reset
    monkeypatch.setattr(
        llama_cpp, "_fit_without_reset", lambda *a, **k: tried.append(1) or fit(*a, **k)
    )

    def execute(*_a, **kwargs):
        before = len(tried)
        room = kwargs["result_budget_tokens"]
        rooms.append((int(room), before, room.grown(), len(tried)))
        return "short"

    monkeypatch.setattr("core.inference.tools.execute_tool", execute)
    history = [{"role": "user", "content": "Report the fee"}]
    for index in range(6):
        call = {"name": _PYTHON_TOOL, "arguments": json.dumps({"code": f"p({index})"})}
        history += [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": f"o{index}", "type": "function", "function": call}],
            },
            {"role": "tool", "tool_call_id": f"o{index}", "content": "line\n" * (ctx * 11 // 150)},
        ]
    list(
        backend.generate_chat_completion_with_tools(
            messages = history,
            tools = [_tool(_PYTHON_TOOL)],
            max_tool_iterations = 3,
            context_overflow = "truncate_oldest",
        )
    )

    ((room, before, grown, after),) = rooms
    assert tools_module.ROOM_FOR_MOST <= room < grown
    assert before == 0 < after


def test_compaction_off_keeps_arguments_past_three_quarters_of_the_window(monkeypatch):
    sent, _, compactions = _long_loop(monkeypatch, mode = "off", ctx = 65_536, rounds = 13)

    assert not compactions
    assert 0.8 * 65_536 < _count(sent[-1]) < 65_536
    assert "elided to save room" not in json.dumps(sent)


def test_a_call_past_the_reply_floor_waits_for_the_compaction_too(monkeypatch):
    ctx = 65_536
    payloads: list[dict] = []
    big = {"code": "y" * (ctx * 4 // 4)}
    backend = _make_backend(
        monkeypatch,
        [[_call(_PYTHON_TOOL, big, "call_new"), _done()], [_sse({"content": "Done."}), _done()]],
        payloads,
    )
    backend._effective_context_length = ctx
    monkeypatch.setattr(backend, "count_chat_tokens", _count)
    ran: list[int] = []

    def execute(*_a, **kwargs):
        ran.append(kwargs["result_budget_tokens"])
        return "75"

    monkeypatch.setattr("core.inference.tools.execute_tool", execute)
    history = [{"role": "user", "content": "Build the table"}]
    for index in range(7):
        code = {"code": "z" * (ctx * 4 // 10)}
        history += [
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"old{index}",
                        "type": "function",
                        "function": {"name": _PYTHON_TOOL, "arguments": json.dumps(code)},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": f"old{index}", "content": "built"},
        ]
    history.append({"role": "user", "content": "Now count the rows"})
    list(
        backend.generate_chat_completion_with_tools(
            messages = history,
            tools = [_tool(_PYTHON_TOOL)],
            max_tool_iterations = 3,
            context_overflow = "truncate_oldest",
        )
    )

    assert ran and ran[0] >= llama_cpp._MIN_USEFUL_RESULT_TOKENS
    sent = payloads[-1]["messages"]
    assert "elided to save room" not in json.dumps(sent)
    assert json.loads(sent[-2]["tool_calls"][0]["function"]["arguments"]) == big
    assert _count(sent) <= ctx * 3 // 4


@pytest.mark.parametrize("filler, query", [(100, 4), (2800, 4400)])
def test_recall_is_priced_after_the_reset_without_loading_the_embedder(monkeypatch, filler, query):
    tool = "search_conversation"
    backend = _make_backend(
        monkeypatch,
        [[_call(tool, {"query": "q" * query}), _done()], [_sse({"content": "Done."}), _done()]],
        [],
    )
    monkeypatch.setattr(backend, "count_chat_tokens", _count)
    monkeypatch.setattr(llama_cpp, "_can_reset_epoch", lambda *_a, **_k: True)
    monkeypatch.setattr(
        llama_cpp,
        "_archive_and_recall",
        lambda messages, *_a, **_k: dict(conversation = messages, counts = {}, recalled = False),
    )
    probed: list[bool] = []
    monkeypatch.setattr(conversation_archive, "reachable", lambda: bool(probed.append(True)))
    seen: list[tuple] = []

    def execute(*_a, **kwargs):
        rooms = (kwargs["conversation_budget_tokens"], kwargs["result_budget_tokens"])
        seen.append((min(rooms), bool(probed)))
        return "found"

    monkeypatch.setattr("core.inference.tools.execute_tool", execute)
    list(
        backend.generate_chat_completion_with_tools(
            messages = [
                {"role": "user", "content": "a"},
                {"role": "assistant", "content": "x" * 4 * filler},
                {"role": "user", "content": "b"},
            ],
            tools = [_tool(tool)],
            thread_id = "recall",
            max_tool_iterations = 3,
            max_tokens = 4096,
            context_overflow = "truncate_oldest",
            context_policy = "checkpoint",
        )
    )

    ((room, probed_first),) = seen
    assert room > 600
    assert not probed_first
