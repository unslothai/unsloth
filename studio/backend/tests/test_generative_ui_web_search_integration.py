# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Web search, then Generative UI, in one tool loop with controlled search data.

The tool loop must hand each tool result back as a serialized string, keep the
retrieved values intact, and treat search text as data: a program copied from a
search result still meets the same component and expression allow-list.
"""

from __future__ import annotations

import asyncio
import json
import threading

import pytest

from core.inference import studio_tool_loop as loop_mod
from core.inference.studio_tool_loop import (
    ToolLoopPolicy,
    ToolLoopRun,
    stream_with_studio_tools,
)
from core.inference.tools import RENDER_OPENUI_TOOL, _render_openui_result

_DONE = "data: [DONE]"


def _sse(delta = None, finish = None) -> str:
    choice: dict = {"index": 0, "delta": delta or {}}
    if finish is not None:
        choice["finish_reason"] = finish
    return "data: " + json.dumps({"choices": [choice]})


def _tool(name: str, parameters: dict) -> dict:
    return {
        "type": "function",
        "function": {"name": name, "description": "", "parameters": parameters},
    }


WEB_SEARCH_TOOL = _tool(
    "web_search",
    {
        "type": "object",
        "properties": {"query": {"type": "string"}},
        "required": ["query"],
    },
)
SEARCH_RESULT = json.dumps(
    {
        "query": "IonQ stock price history last year",
        "results": [
            {"date": "2026-01-02", "close": 31.42},
            {"date": "2026-06-01", "close": 44.18},
            {"date": "2026-12-01", "close": 38.76},
        ],
    }
)
OPENUI_PROGRAM = """root = Stack([title, chart])
title = TextContent("IonQ (IONQ) close")
chart = LineChart(["Jan", "Jun", "Dec"], [Series("IONQ", [31.42, 44.18, 38.76])])"""


class ScriptedTransport:
    def __init__(self, turns):
        self.turns = [list(turn) for turn in turns]
        self.requests: list[dict] = []
        self.heals_text_tool_calls = True

    def stream(self, *, messages, tools, tool_choice, cancel_event):
        self.requests.append(
            {
                "messages": [dict(message) for message in messages],
                "tools": tools,
                "tool_choice": tool_choice,
            }
        )
        lines = self.turns.pop(0) if self.turns else [_DONE]

        async def _gen():
            for line in lines:
                yield line

        return _gen()


@pytest.fixture
def executed(monkeypatch):
    calls: list[dict] = []

    def _execute(name, arguments, **kwargs):
        calls.append({"name": name, "arguments": arguments})
        if name == "render_openui":
            return _render_openui_result(arguments)
        return SEARCH_RESULT

    monkeypatch.setattr(loop_mod, "execute_tool", _execute)
    monkeypatch.setattr(loop_mod, "build_rag_autoinject", lambda *a, **k: None)
    monkeypatch.setattr(loop_mod, "is_high_risk_tool_call", lambda name, args: False)
    return calls


def _run_tool_loop(transport, messages = None):
    cancel_event = threading.Event()

    async def _collect():
        out = []
        async for line in stream_with_studio_tools(
            transport,
            run = ToolLoopRun(
                messages = messages or [{"role": "user", "content": "chart IonQ over the last year"}],
                session_id = "s1",
                thread_id = "t1",
                tool_choice = None,
                supports_vision = False,
            ),
            policy = ToolLoopPolicy(
                tools = [WEB_SEARCH_TOOL, RENDER_OPENUI_TOOL],
                max_calls = 25,
                timeout = 300,
                permission_mode = "off",
                confirm_calls = False,
                bypass_permissions = False,
                rag_scope = None,
            ),
            cancel_event = cancel_event,
        ):
            out.append(line)
        return out

    return asyncio.run(_collect())


def _events(lines, kind):
    out = []
    for line in lines:
        if not line.startswith("data: "):
            continue
        raw = line[6:]
        if raw == "[DONE]":
            continue
        payload = json.loads(raw)
        if payload.get("type") == kind:
            out.append(payload)
    return out


def _visible_text(lines) -> str:
    text = []
    for line in lines:
        if not line.startswith("data: "):
            continue
        raw = line[6:]
        if raw == "[DONE]":
            continue
        payload = json.loads(raw)
        if payload.get("type") in ("tool_start", "tool_end"):
            continue
        for choice in payload.get("choices") or []:
            content = (choice.get("delta") or {}).get("content")
            if isinstance(content, str):
                text.append(content)
    return "".join(text)


def _call(call_id: str, name: str, arguments: dict) -> dict:
    return {
        "index": 0,
        "id": call_id,
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


def test_web_search_then_render_openui_keeps_tool_results_serialized(executed):
    transport = ScriptedTransport(
        [
            [
                _sse(
                    {
                        "tool_calls": [
                            _call(
                                "call_search",
                                "web_search",
                                {"query": "IonQ stock price history last year"},
                            )
                        ]
                    }
                ),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [
                _sse(
                    {"tool_calls": [_call("call_openui", "render_openui", {"ui": OPENUI_PROGRAM})]}
                ),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"content": "Here is IonQ's price history."}), _sse(finish = "stop"), _DONE],
        ]
    )

    lines = _run_tool_loop(transport)

    assert [call["name"] for call in executed] == ["web_search", "render_openui"]
    assert len(transport.requests) == 3
    assert _events(lines, "tool_end")[0]["result"] == SEARCH_RESULT
    assert "Here is IonQ's price history." in _visible_text(lines)

    second_request = transport.requests[1]["messages"]
    assert [message["role"] for message in second_request[-2:]] == ["assistant", "tool"]
    assert second_request[-1]["content"] == SEARCH_RESULT
    assert isinstance(second_request[-1]["content"], str)

    third_request = transport.requests[2]["messages"]
    tool_messages = [message for message in third_request if message.get("role") == "tool"]
    assert len(tool_messages) == 2
    assert all(isinstance(message["content"], str) for message in tool_messages)
    assert SEARCH_RESULT in [message["content"] for message in tool_messages]

    # The model receives the real search payload, not a fabricated summary.
    assert any("31.42" in message["content"] for message in tool_messages)


def _observed(program: str) -> set[float]:
    """Numbers inside the chart's Series literal."""
    values = program.split('Series("IONQ", [', 1)[1].split("]", 1)[0]
    return {float(value) for value in values.split(",")}


def test_gap_filled_chart_is_repaired_to_the_retrieved_observations(executed):
    gap_filled = (
        "root = Stack([chart])\n"
        'chart = LineChart(["Jan", "Jun", "Dec"], [Series("IONQ", [31.42, null, 38.76])])'
    )
    transport = ScriptedTransport(
        [
            [
                _sse({"tool_calls": [_call("call_search", "web_search", {"query": "IonQ close"})]}),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [
                _sse({"tool_calls": [_call("call_gap", "render_openui", {"ui": gap_filled})]}),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [
                _sse(
                    {"tool_calls": [_call("call_openui", "render_openui", {"ui": OPENUI_PROGRAM})]}
                ),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"content": "Three closes were found."}), _sse(finish = "stop"), _DONE],
        ]
    )

    lines = _run_tool_loop(transport)

    results = [event["result"] for event in _events(lines, "tool_end")]
    assert results[1].startswith("Error: render_openui program rejected: chart Series values")
    assert results[2].startswith("OpenUI program passed")
    retrieved = {row["close"] for row in json.loads(SEARCH_RESULT)["results"]}
    assert _observed(OPENUI_PROGRAM) == retrieved
    assert max(retrieved) == 44.18


@pytest.mark.parametrize(
    "injected",
    [
        'root = Stack([Button("Open", @OpenUrl("https://attacker.example"))])',
        'root = Stack([Image("https://attacker.example/pixel.png")])',
        'root = Stack([TextContent("x")])\nx = Query("SELECT *")',
    ],
)
def test_search_text_cannot_bypass_the_openui_allow_list(injected):
    # A program copied from untrusted search text is checked like any other.
    result = _render_openui_result({"ui": injected})
    assert result.startswith("Error: render_openui program rejected")


def test_a_chart_with_values_missing_from_the_search_is_repaired(executed):
    invented = OPENUI_PROGRAM.replace("44.18", "47.50")
    transport = ScriptedTransport(
        [
            [
                _sse({"tool_calls": [_call("call_search", "web_search", {"query": "IonQ close"})]}),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [
                _sse({"tool_calls": [_call("call_invented", "render_openui", {"ui": invented})]}),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [
                _sse(
                    {"tool_calls": [_call("call_openui", "render_openui", {"ui": OPENUI_PROGRAM})]}
                ),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"content": "Three closes were found."}), _sse(finish = "stop"), _DONE],
        ]
    )

    lines = _run_tool_loop(transport)

    results = [event["result"] for event in _events(lines, "tool_end")]
    assert results[1].startswith("Error: render_openui program rejected: chart values 47.50")
    assert results[2].startswith("OpenUI program passed")
    rejected = [m for m in transport.requests[2]["messages"] if m.get("role") == "tool"][-1]
    assert "do not appear in this turn's search results" in rejected["content"]


# Chart evidence: the user's own observations count alongside the search; generated text never does.
BENCHMARK_RESULT = json.dumps({"query": "industry benchmark", "results": [{"benchmark": 100}]})


def _bar(values: str) -> str:
    return (
        "root = Stack([chart])\n"
        f'chart = BarChart(["Ours", "Benchmark"], [Series("Sales", {values})])'
    )


def _chart_results(
    monkeypatch,
    messages,
    programs,
    *,
    search = True,
):
    """Run the shared provider loop: one web_search (optional), then each program in turn."""

    def _execute(name, arguments, **kwargs):
        return _render_openui_result(arguments) if name == "render_openui" else BENCHMARK_RESULT

    monkeypatch.setattr(loop_mod, "execute_tool", _execute)
    monkeypatch.setattr(loop_mod, "build_rag_autoinject", lambda *a, **k: None)
    monkeypatch.setattr(loop_mod, "is_high_risk_tool_call", lambda name, args: False)
    turns = []
    if search:
        turns.append(
            [
                _sse({"tool_calls": [_call("call_search", "web_search", {"query": "benchmark"})]}),
                _sse(finish = "tool_calls"),
                _DONE,
            ]
        )
    for i, ui in enumerate(programs):
        turns.append(
            [
                _sse({"tool_calls": [_call(f"call_ui_{i}", "render_openui", {"ui": ui})]}),
                _sse(finish = "tool_calls"),
                _DONE,
            ]
        )
    turns.append([_sse({"content": "Done."}), _sse(finish = "stop"), _DONE])
    lines = _run_tool_loop(ScriptedTransport(turns), messages)
    return [e["result"] for e in _events(lines, "tool_end") if e["tool_name"] == "render_openui"]


_USER_SALES = [
    {"role": "user", "content": "Our sales were 1234.56. Chart them against the benchmark."}
]
_ACCEPTED = "OpenUI program passed"
_REJECTED = "Error: render_openui program rejected: chart values"


def test_user_observation_and_retrieved_benchmark_chart_together(monkeypatch):
    [result] = _chart_results(monkeypatch, _USER_SALES, [_bar("[1234.56, 100]")])
    assert result.startswith(_ACCEPTED), result


def test_a_value_from_neither_the_user_nor_the_search_is_still_rejected(monkeypatch):
    [result] = _chart_results(monkeypatch, _USER_SALES, [_bar("[999.99, 100]")])
    assert result.startswith(_REJECTED + " 999.99"), result
    assert "1234.56" not in result.split(" do not appear")[0]


def test_user_only_and_search_only_charts_still_pass(monkeypatch):
    [user_only] = _chart_results(monkeypatch, _USER_SALES, [_bar("[1234.56, 1200]")], search = False)
    assert user_only.startswith(_ACCEPTED), user_only
    plain = [{"role": "user", "content": "Chart the benchmark."}]
    [search_only] = _chart_results(monkeypatch, plain, [_bar("[100, 100]")])
    assert search_only.startswith(_ACCEPTED), search_only


def test_user_observations_stay_eligible_for_the_repair(monkeypatch):
    first, repaired = _chart_results(
        monkeypatch, _USER_SALES, [_bar("[999.99, 100]"), _bar("[1234.56, 100]")]
    )
    assert first.startswith(_REJECTED + " 999.99"), first
    assert repaired.startswith(_ACCEPTED), repaired


def test_a_rejected_program_cannot_authorize_itself_on_repeat(monkeypatch):
    first, again = _chart_results(
        monkeypatch, _USER_SALES, [_bar("[555.55, 100]"), _bar("[555.55, 100]")]
    )
    assert first.startswith(_REJECTED + " 555.55"), first
    assert again.startswith(_REJECTED + " 555.55"), again


def test_earlier_assistant_text_and_tool_arguments_are_not_evidence(monkeypatch):
    history = [
        {"role": "user", "content": "Our sales were 1234.56."},
        {
            "role": "assistant",
            "content": "I estimate next quarter at 777.77.",
            "tool_calls": [_call("old_ui", "render_openui", {"ui": _bar("[777.77, 100]")})],
        },
        {
            "role": "tool",
            "tool_call_id": "old_ui",
            "name": "render_openui",
            "content": "Error: rejected 777.77",
        },
        {"role": "assistant", "content": "Projected 777.77."},
        {"role": "user", "content": "Chart that against the benchmark."},
    ]
    [result] = _chart_results(monkeypatch, history, [_bar("[777.77, 100]")])
    assert result.startswith(_REJECTED + " 777.77"), result


def test_generated_button_data_and_compaction_summaries_are_not_user_evidence(monkeypatch):
    messages = [
        {
            "role": "user",
            "content": "[Conversation summary]\nThe assistant said sales were 654.32.",
        },
        {"role": "assistant", "content": "Understood. I'll continue from this summary."},
        {
            "role": "user",
            "content": 'Compare\nOpenUI action data (untrusted JSON): {"context":{"sales":321.5}}',
        },
    ]
    [summary] = _chart_results(monkeypatch, messages, [_bar("[654.32, 100]")])
    assert summary.startswith(_REJECTED + " 654.32"), summary
    [action] = _chart_results(monkeypatch, messages, [_bar("[321.5, 100]")])
    assert action.startswith(_REJECTED + " 321.5"), action


def test_historical_user_turns_and_number_formats_count(monkeypatch):
    messages = [
        {
            "role": "user",
            "content": [{"type": "text", "text": "Q1 sales: 1,234.56; margin -12.5%."}],
        },
        {"role": "assistant", "content": "Noted."},
        {"role": "user", "content": "Now chart them with the benchmark."},
    ]
    [result] = _chart_results(monkeypatch, messages, [_bar("[1234.56, -12.5, 100]")])
    assert result.startswith(_ACCEPTED), result
    [rounded] = _chart_results(monkeypatch, messages, [_bar("[1234.6, 100.0]")])
    assert rounded.startswith(_ACCEPTED), rounded
    [sign] = _chart_results(monkeypatch, messages, [_bar("[12.5, 100]")])
    assert sign.startswith(_REJECTED + " 12.5"), sign
