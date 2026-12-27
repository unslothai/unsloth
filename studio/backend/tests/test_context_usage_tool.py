# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json
from types import SimpleNamespace

import pytest

from core.inference import tools

NAME = "get_context_usage"


def _catalog(
    monkeypatch,
    enabled,
    on = True,
):
    from routes import inference

    monkeypatch.setattr(inference, "_enabled_agent_skills", lambda: [])
    payload = SimpleNamespace(
        enabled_tools = enabled,
        rag_scope = None,
        thread_id = None,
        bypass_permissions = False,
        deep_research_armed = None,
    )
    return asyncio.run(
        inference._select_request_tools(
            payload,
            tools_on = on,
            mcp_allowed = False,
            ui_events = False,
        )
    )


def test_opt_in_only(monkeypatch):
    assert [t["function"]["name"] for t in _catalog(monkeypatch, [NAME])] == [NAME]
    for enabled, on in [(None, True), ([], True), (["web_search"], True), ([NAME], False)]:
        assert NAME not in [t["function"]["name"] for t in _catalog(monkeypatch, enabled, on)]
    assert tools.never_needs_approval(NAME) and tools.is_always_safe_tool(NAME)


@pytest.mark.parametrize(
    "used,status",
    [
        (0, "healthy"),
        (5999, "healthy"),
        (6000, "warning"),
        (7999, "warning"),
        (8000, "critical"),
        (9999, "critical"),
        (10000, "overflow"),
        (12500, "overflow"),
    ],
)
def test_status(used, status):
    result = tools.execute_tool(
        NAME, {}, context_usage = {"context_window": 10000, "tokens_used": used}
    )
    report = json.loads(result)
    assert report["status"] == status
    assert report["tokens_remaining"] == max(0, 10000 - used)
    assert report["percent_used"] == round(used / 100, 1)
    assert report["recommendation"]


@pytest.mark.parametrize(
    "threshold,critical",
    [
        (0.9, 90),
        (90, 90),
        (0.1, 25),
        (1.5, 25),
        (150, 80),
        (True, 80),
        ("0.5", 80),
        (None, 80),
    ],
)
def test_threshold(threshold, critical):
    from core.inference.context_usage_tool import context_usage_report

    usage = {"context_window": 100, "tokens_used": 80}
    report = json.loads(context_usage_report(usage, {"threshold": threshold}))
    assert report["critical_at_percent"] == critical
    assert report["warning_at_percent"] == critical - 20
    assert report["status"] == ("warning" if critical == 90 else "critical")


@pytest.mark.parametrize("window,used", [(0, 1), (4096, None), (4096, -1), (True, 1), ("4096", 1)])
def test_invalid_count(window, used):
    from core.inference.context_usage_tool import context_usage_report
    assert context_usage_report({"context_window": window, "tokens_used": used}).startswith(
        "Error:"
    )


def test_report_too_large_for_remaining_budget():
    result = tools.execute_tool(
        NAME,
        {},
        result_budget_tokens = 2,
        context_tokens = 8192,
        context_usage = {"context_window": 8192, "tokens_used": 8190},
    )
    assert json.loads(result) == {"status": "critical", "tokens_remaining": 2}


def test_archive_for_current_thread(monkeypatch):
    from core.rag import conversation_archive
    monkeypatch.setattr(conversation_archive, "has_archive", lambda thread: thread == "t1")
    for thread in ("t1", "t2"):
        result = tools.execute_tool(
            NAME, {}, thread_id = thread, context_usage = {"context_window": 100, "tokens_used": 42}
        )
        assert json.loads(result)["earlier_turns_archived"] == (thread == "t1")


def _call(call_id):
    return {"index": 0, "id": call_id, "function": {"name": NAME, "arguments": "{}"}}


@pytest.mark.parametrize(
    "overflow,auto", [("truncate_oldest", True), (None, False), ("error", False)]
)
def test_gguf(monkeypatch, overflow, auto):
    from test_no_progress_tool_results import _done, _make_backend, _sse

    payloads = []
    backend = _make_backend(
        monkeypatch,
        [
            [_sse({"tool_calls": [_call("c1")]}), _done()],
            [_sse({"content": "Done."}), _done()],
        ],
        payloads,
    )
    backend._effective_context_length = 32768
    monkeypatch.setattr(backend, "count_chat_tokens", lambda *a, **k: 21000)
    list(
        backend.generate_chat_completion_with_tools(
            messages = [{"role": "user", "content": "How full is your context?"}],
            tools = _catalog(monkeypatch, [NAME]),
            context_overflow = overflow,
            context_policy = "checkpoint",
        )
    )
    report = json.loads(next(m["content"] for m in payloads[-1]["messages"] if m["role"] == "tool"))
    assert report["context_window_tokens"] == 32768
    assert report["tokens_used"] == 21000 and "estimated" not in report
    assert report["status"] == "warning" and report["message_count"] >= 2
    assert report["auto_compaction"] is auto
    assert report.get("compaction") == ("checkpoint" if auto else None)


@pytest.mark.parametrize("count", [None, 7000])
def test_safetensors(monkeypatch, count):
    from core.inference.safetensors_agentic import run_safetensors_tool_loop

    replies = iter(['<tool_call>{"name":"get_context_usage","arguments":{}}</tool_call>', "Done."])
    events = list(
        run_safetensors_tool_loop(
            single_turn = lambda messages: iter([next(replies)]),
            messages = [{"role": "user", "content": "Check the window."}],
            tools = _catalog(monkeypatch, [NAME]),
            execute_tool = tools.execute_tool,
            context_length = 8192,
            generation_stats_holder = {"stats": {"usage": {"prompt_tokens": 6100}}},
            count_prompt = lambda *_: count,
        )
    )
    report = json.loads(next(e["result"] for e in events if e["type"] == "tool_end"))
    assert report.get("estimated", False) is (count is None)
    assert report["tokens_used"] >= 6100 if count is None else report["tokens_used"] == count


def test_provider_refreshes_usage_on_identical_calls(monkeypatch):
    from test_external_tool_result_fits_window import (
        _ANSWER_TURN,
        _DONE,
        _forwarded,
        _results,
        _serves,
        _sse,
    )

    turns = []
    for prompt in (6100, 6700):
        usage = {"prompt_tokens": prompt, "completion_tokens": 12}
        turns.append(
            [
                _sse({"tool_calls": [_call(str(prompt))]}),
                _sse(finish = "tool_calls"),
                "data: " + json.dumps({"choices": [], "usage": usage}),
                _DONE,
            ]
        )
    messages = _forwarded(
        [*turns, _ANSWER_TURN], catalog = _catalog(monkeypatch, [NAME]), served_window = _serves(8192)
    )
    reports = list(map(json.loads, _results(messages)))
    assert [r["tokens_used"] for r in reports] == [6112, 6712]
    assert [r["status"] for r in reports] == ["warning", "critical"]
    assert all("estimated" not in r for r in reports)


@pytest.mark.parametrize("window", [8192, None])
def test_provider_without_counts(monkeypatch, window):
    from test_external_tool_result_fits_window import (
        _ANSWER_TURN,
        _DONE,
        _forwarded,
        _results,
        _serves,
        _sse,
    )

    turn = [_sse({"tool_calls": [_call("c1")]}), _sse(finish = "tool_calls"), _DONE]
    messages = _forwarded(
        [turn, _ANSWER_TURN], catalog = _catalog(monkeypatch, [NAME]), served_window = _serves(window)
    )
    (result,) = _results(messages)
    if window:
        assert json.loads(result)["estimated"] is True
    else:
        assert result.startswith("Error:") and "not measured" in result
