# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The tool loop over a faked transport, with scripted llama.cpp, vLLM and Ollama streams."""

from __future__ import annotations

import asyncio
import contextvars
import json
import threading

import httpx
import pytest

from core.inference import external_provider as ep_mod
from core.inference import passthrough_healing, task_list
from core.inference.external_provider import ExternalProviderClient
from core.inference.external_tool_transport import OAICompatTransport
from core.inference import studio_tool_loop as loop_mod
from core.inference import tool_loop_controller
from core.inference.studio_tool_loop import (
    ToolLoopPolicy,
    ToolLoopRun,
    stream_with_studio_tools,
)
from core.inference.tool_loop_controller import OPENUI_SKIPPED_RESULT, _reject_json_constant
from core.inference.tools import RENDER_OPENUI_TOOL, _render_openui_result


def _shared_setup_1():
    transport = FakeTransport(
        [
            [
                _sse(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c1",
                                "function": {"name": "python", "arguments": "{}"},
                            }
                        ]
                    }
                ),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"content": "ok"}), _sse(finish = "stop"), _DONE],
        ]
    )
    return transport


def _sse(
    delta = None,
    finish = None,
    **extra,
) -> str:
    choice: dict = {"index": 0, "delta": delta or {}}
    if finish is not None:
        choice["finish_reason"] = finish
    payload: dict = {"choices": [choice]}
    payload.update(extra)
    return "data: " + json.dumps(payload)


_DONE = "data: [DONE]"


def _tool(name: str, description: str = "") -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    }


WEB = _tool("web_search")
PY = _tool("python")


class FakeTransport:
    """Replays scripted turns and records what the loop asked for each time."""

    def __init__(
        self,
        turns,
        *,
        heals = True,
    ):
        self.turns = [list(turn) for turn in turns]
        self.heals_text_tool_calls = heals
        self.requests: list[dict] = []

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
    """Record every execute_tool call and return a canned result."""
    calls: list[dict] = []

    def _execute(name, arguments, **kwargs):
        calls.append({"name": name, "arguments": arguments, **kwargs})
        return f"RESULT<{name}>"

    monkeypatch.setattr(loop_mod, "execute_tool", _execute)
    monkeypatch.setattr(loop_mod, "build_rag_autoinject", lambda *a, **k: None)
    monkeypatch.setattr(loop_mod, "is_high_risk_tool_call", lambda name, args: name == "python")
    return calls


def _run(
    transport,
    *,
    tools = None,
    tool_choice = None,
    messages = None,
    supports_vision = False,
    mcp_image = None,
    continue_final_message = False,
    mcp_match_exchange = None,
    **policy_kwargs,
):
    policy_fields = {
        "tools": tools if tools is not None else [WEB],
        "max_calls": 25,
        "timeout": 300,
        "permission_mode": "off",
        "confirm_calls": False,
        "bypass_permissions": False,
        "rag_scope": None,
    }
    policy_fields.update(policy_kwargs)
    cancel_event = threading.Event()

    async def _collect():
        out = []
        agen = stream_with_studio_tools(
            transport,
            run = ToolLoopRun(
                messages = messages or [{"role": "user", "content": "hi"}],
                session_id = "s1",
                thread_id = "t1",
                tool_choice = tool_choice,
                supports_vision = supports_vision,
                continue_final_message = continue_final_message,
                mcp_match_exchange = mcp_match_exchange,
                loaded_mcp_tools = tuple((mcp_match_exchange or {}).get("names", ())),
            ),
            policy = ToolLoopPolicy(**policy_fields),
            cancel_event = cancel_event,
            mcp_image = mcp_image,
        )
        async for line in agen:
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


def test_structured_call_executes_and_continues(executed):
    transport = FakeTransport(
        [
            [
                _sse(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_a",
                                "function": {
                                    "name": "web_search",
                                    "arguments": '{"query":"unsloth"}',
                                },
                            }
                        ]
                    }
                ),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"content": "Here is what I found."}), _sse(finish = "stop"), _DONE],
        ]
    )
    lines = _run(transport)

    assert [call["name"] for call in executed] == ["web_search"]
    assert executed[0]["arguments"] == {"query": "unsloth"}
    assert len(_events(lines, "tool_start")) == 1
    assert _events(lines, "tool_end")[0]["result"] == "RESULT<web_search>"
    assert "Here is what I found." in _visible_text(lines)

    follow_up = transport.requests[1]["messages"]
    assert [message["role"] for message in follow_up[-2:]] == ["assistant", "tool"]
    assert follow_up[-1]["content"] == "RESULT<web_search>"


def test_render_openui_returns_one_repair_result_then_closes(monkeypatch):
    executions = []

    def execute(name, arguments, **_kwargs):
        assert name == "render_openui"
        executions.append(arguments["ui"])
        return _render_openui_result(arguments)

    def call(index, ui):
        return {
            "index": index,
            "id": f"openui-{index}",
            "function": {"name": "render_openui", "arguments": json.dumps({"ui": ui})},
        }

    monkeypatch.setattr(loop_mod, "execute_tool", execute)
    monkeypatch.setattr(loop_mod, "build_rag_autoinject", lambda *a, **k: None)
    invalid = "root = Stack([missing])"
    bad_repair = "root = Stack([stillMissing])"
    transport = FakeTransport(
        [
            [_sse({"tool_calls": [call(0, invalid)]}), _sse(finish = "tool_calls"), _DONE],
            [
                _sse({"tool_calls": [call(1, bad_repair), call(2, "root = Stack([])")]}),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"content": "Final answer."}), _sse(finish = "stop"), _DONE],
        ]
    )

    lines = _run(transport, tools = [RENDER_OPENUI_TOOL])
    assert executions == [invalid, bad_repair]
    assert "undefined statement missing" in transport.requests[1]["messages"][-1]["content"]
    assert not transport.requests[2]["tools"]
    results = [event["result"] for event in _events(lines, "tool_end")]
    assert any("The repair attempt was used" in result for result in results)
    assert results[-1] == OPENUI_SKIPPED_RESULT


def _asks(name, query = "x"):
    call = {
        "index": 0,
        "id": f"c_{name}_{query}",
        "function": {"name": name, "arguments": json.dumps({"query": query})},
    }
    return [_sse({"tool_calls": [call]}), _sse(finish = "tool_calls"), _DONE]


def test_a_computer_calls_approval_lookup_leaves_the_event_loop_free(executed, monkeypatch):
    """It reads the desktop, which can take seconds; every chat and the stop request share this loop."""
    from core.inference.tool_loop_controller import ToolCallDecision
    from state import tool_policy

    on: dict[str, bool] = {}
    asks, start = tool_policy.needs_tool_confirmation, ToolCallDecision.tool_start_event

    def spy(kind, call):
        def spied(*args, **kwargs):
            on[kind] = threading.current_thread() is threading.main_thread()
            return call(*args, **kwargs)

        return spied

    monkeypatch.setattr(tool_policy, "needs_tool_confirmation", spy("ask", asks))
    monkeypatch.setattr(ToolCallDecision, "tool_start_event", spy("card", start))
    for name, held in (("computer", False), ("web_search", True)):
        call = {"index": 0, "id": "c1", "function": {"name": name, "arguments": '{"query": "x"}'}}
        transport = FakeTransport(
            [
                [_sse({"tool_calls": [call]}), _sse(finish = "tool_calls"), _DONE],
                [_sse({"content": "ok"}), _sse(finish = "stop"), _DONE],
            ]
        )
        _run(transport, tools = [_tool(name)])
        assert on == {"ask": held, "card": held}, name


def test_a_wrong_tool_name_does_not_end_the_run(executed):
    transport = FakeTransport(
        [
            _asks("google_search"),
            _asks("web_search"),
            [_sse({"content": "Found it."}), _sse(finish = "stop"), _DONE],
        ]
    )
    lines = _run(transport)

    assert [call["name"] for call in executed] == ["web_search"]
    assert "Found it." in _visible_text(lines)
    second = transport.requests[1]
    assert (
        second["tools"]
        and "The tools you have are: web_search." in second["messages"][-1]["content"]
    )


@pytest.mark.parametrize("third", ["web_search", "grep"])
def test_two_wrong_names_in_a_row_still_get_an_answer(executed, third):
    transport = FakeTransport(
        [
            _asks("google_search"),
            _asks("bash"),
            _asks(third),
            [_sse({"content": "Found it."}), _sse(finish = "stop"), _DONE],
        ]
    )
    lines = _run(transport)

    assert "Found it." in _visible_text(lines)
    assert transport.requests[2]["tools"]
    assert bool(transport.requests[3]["tools"]) == (third == "web_search") == bool(executed)


def test_wrong_tool_names_never_use_up_the_answer(executed):
    class Alternates(FakeTransport):
        def stream(self, *, tools, **kwargs):
            turn = len(self.requests)
            self.turns = [
                _asks("web_search" if turn % 2 else "bash", str(turn))
                if tools
                else [_sse({"content": "Found it."}), _sse(finish = "stop"), _DONE]
            ]
            return super().stream(tools = tools, **kwargs)

    assert "Found it." in _visible_text(_run(Alternates([])))


@pytest.mark.parametrize(
    "policy", [None, {"allowedDomains": ["docs.python.org"], "blockedDomains": []}]
)
def test_web_search_domain_limits_reach_execute_tool(executed, policy):
    call = {
        "index": 0,
        "id": "call_a",
        "function": {"name": "web_search", "arguments": '{"query":"asyncio"}'},
    }
    transport = FakeTransport(
        [
            [_sse({"tool_calls": [call]}), _sse(finish = "tool_calls"), _DONE],
            [_sse({"content": "Done."}), _sse(finish = "stop"), _DONE],
        ]
    )
    _run(transport, website_policy = policy)
    [call] = executed
    assert call.get("website_policy") == policy and ("website_policy" in call) == bool(policy)


def test_provider_compaction_replaces_history_before_tool_follow_up(executed):
    transport = FakeTransport(
        [
            [
                _sse(
                    {},
                    _toolEvent = {
                        "type": "compaction_block",
                        "encrypted_content": "opaque-current",
                    },
                ),
                _sse(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_a",
                                "function": {
                                    "name": "web_search",
                                    "arguments": '{"query":"current"}',
                                },
                            }
                        ]
                    }
                ),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"content": "Done."}), _sse(finish = "stop"), _DONE],
        ]
    )
    # ExternalProviderClient synthesizes this control frame after sanitizing the provider stream.
    transport.sanitizes_provider_frames = True
    _run(
        transport,
        messages = [
            {"role": "system", "content": "Keep this instruction."},
            {"role": "user", "content": "old question"},
            {"role": "assistant", "content": "old answer"},
            {"role": "user", "content": "current question"},
        ],
    )

    follow_up = transport.requests[1]["messages"]
    assert follow_up[0] == {"role": "system", "content": "Keep this instruction."}
    assert follow_up[1] == {
        "role": "assistant",
        "content": "",
        "extra_content": {"openai_responses_compaction": "opaque-current"},
    }
    serialized = json.dumps(follow_up)
    assert "old question" not in serialized
    assert "current question" not in serialized
    assert [message["role"] for message in follow_up[-2:]] == ["assistant", "tool"]


def test_a_resumed_reply_does_not_merge_over_the_compaction_it_follows(executed):
    summary = {"type": "compaction", "content": "Earlier conversation summary"}
    native = {"anthropic": {"content": [summary, {"type": "text", "text": " rest"}]}}
    call = {"index": 0, "id": "call_a", "function": {"name": "web_search", "arguments": "{}"}}
    transport = FakeTransport(
        [
            [
                _sse({}, _toolEvent = {"type": "compaction_block", "content": summary["content"]}),
                _sse({"content": " rest", "extra_content": native, "tool_calls": [call]}),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"content": "Done."}), _sse(finish = "stop"), _DONE],
        ]
    )
    transport.sanitizes_provider_frames = True
    _run(
        transport,
        messages = [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "A partial"},
        ],
        continue_final_message = True,
    )

    follow_up = transport.requests[1]["messages"]
    assert [message["role"] for message in follow_up] == ["assistant", "assistant", "tool"]
    assert follow_up[0]["extra_content"]["anthropic"]["content"] == [summary]


def test_the_searched_branch_carries_replayed_results_as_the_model_saw_them(executed):
    from core.inference.tool_loop_controller import TOOL_ERROR_NUDGE

    branch = [
        {"role": "user", "content": "run it"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_a",
                    "type": "function",
                    "function": {"name": "python", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "call_a", "name": "python", "content": "Error: boom"},
        {"role": "user", "content": "what failed earlier"},
    ]
    transport = FakeTransport(
        [
            [
                _sse(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_c",
                                "function": {
                                    "name": "search_conversation",
                                    "arguments": '{"query":"failed"}',
                                },
                            }
                        ]
                    }
                ),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"content": "boom"}), _sse(finish = "stop"), _DONE],
        ]
    )

    _run(transport, tools = [_tool("search_conversation")], messages = branch)

    searched = executed[0]["conversation_branch"]
    assert searched[2]["content"] == "Error: boom" + TOOL_ERROR_NUDGE
    assert searched[2]["content"] == transport.requests[0]["messages"][2]["content"]


def test_a_conversation_search_here_gets_the_active_branch(executed):
    """search_conversation needs the active branch, since stored rows are the whole DAG, Retry included."""
    branch = [
        {"role": "user", "content": "what was the code"},
        {"role": "assistant", "content": "let me look"},
        {"role": "user", "content": "please"},
    ]
    transport = FakeTransport(
        [
            [
                _sse(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_c",
                                "function": {
                                    "name": "search_conversation",
                                    "arguments": '{"query":"the code"}',
                                },
                            }
                        ]
                    }
                ),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"content": "It was 5150."}), _sse(finish = "stop"), _DONE],
        ]
    )

    _run(transport, tools = [_tool("search_conversation")], messages = branch)

    assert [call["name"] for call in executed] == ["search_conversation"]
    assert executed[0]["conversation_branch"] == branch
    # Pass a budget, or a model-chosen top_k skips the tool's clamp and bloats the replayed prompt.
    from core.rag import config as rag_config

    assert (
        executed[0]["conversation_budget_tokens"]
        == rag_config.CHUNK_TOKENS * rag_config.CONVERSATION_ARCHIVE_TOP_K
    )


def test_streamed_tool_name_fragments_are_not_concatenated(executed):
    """llama-server re-sends the whole name as it grows: web -> web_search."""
    transport = FakeTransport(
        [
            [
                _sse({"tool_calls": [{"index": 0, "id": "c1", "function": {"name": "web"}}]}),
                _sse({"tool_calls": [{"index": 0, "function": {"name": "web_search"}}]}),
                _sse({"tool_calls": [{"index": 0, "function": {"arguments": '{"query":'}}]}),
                _sse({"tool_calls": [{"index": 0, "function": {"arguments": '"x"}'}}]}),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"content": "done"}), _sse(finish = "stop"), _DONE],
        ]
    )
    _run(transport)

    assert [call["name"] for call in executed] == ["web_search"]
    assert executed[0]["arguments"] == {"query": "x"}


def test_text_form_tool_call_is_healed_and_executed(executed):
    transport = FakeTransport(
        [
            [
                _sse({"content": "Let me look. "}),
                _sse(
                    {
                        "content": '<tool_call>{"name": "web_search", "arguments": {"query": "unsloth"}}</tool_call>'
                    }
                ),
                _sse(finish = "stop"),
                _DONE,
            ],
            [_sse({"content": "Found it."}), _sse(finish = "stop"), _DONE],
        ]
    )
    lines = _run(transport)

    assert [call["name"] for call in executed] == ["web_search"]
    assert executed[0]["arguments"] == {"query": "unsloth"}
    visible = _visible_text(lines)
    assert "Let me look." in visible
    assert "<tool_call>" not in visible


def test_partial_marker_split_across_deltas_is_not_broken(executed):
    """The signal itself straddles a chunk boundary."""
    transport = FakeTransport(
        [
            [
                _sse({"content": "<tool"}),
                _sse({"content": '_call>{"name": "web_search", "arg'}),
                _sse({"content": 'uments": {"query": "split"}}</tool_call>'}),
                _sse(finish = "stop"),
                _DONE,
            ],
            [_sse({"content": "ok"}), _sse(finish = "stop"), _DONE],
        ]
    )
    lines = _run(transport)

    assert [call["name"] for call in executed] == ["web_search"]
    assert executed[0]["arguments"] == {"query": "split"}
    assert "<tool" not in _visible_text(lines)


def test_unterminated_envelope_is_released_as_prose_and_terminates(executed):
    """An unclosed tool envelope must surface as prose, never be swallowed or run as a call."""
    transport = FakeTransport(
        [
            [
                _sse({"content": "thinking... "}),
                _sse({"content": '<tool_call>{"name": "web_sea'}),
                _sse(finish = "stop"),
                _DONE,
            ]
        ]
    )
    lines = _run(transport)

    assert executed == []
    visible = _visible_text(lines)
    assert "thinking..." in visible
    assert "web_sea" in visible


def test_undeclared_text_call_is_not_promoted(executed):
    """A name outside the selected catalog is data, not a call."""
    transport = FakeTransport(
        [
            [
                _sse(
                    {
                        "content": '<tool_call>{"name": "terminal", "arguments": {"command": "id"}}</tool_call>'
                    }
                ),
                _sse(finish = "stop"),
                _DONE,
            ]
        ]
    )
    lines = _run(transport, tools = [WEB])

    assert executed == []
    assert "terminal" in _visible_text(lines)


def test_fenced_rehearsal_is_documentation_not_a_call(executed):
    """Markerless syntax quoted in markdown code must never execute (#6967, #8312)."""
    transport = FakeTransport(
        [
            [
                _sse({"content": 'Docs:\n```\npython[ARGS]{"code": "1"}\n```\n'}),
                _sse(finish = "stop"),
                _DONE,
            ]
        ]
    )
    lines = _run(transport, tools = [WEB, PY])

    assert executed == []
    assert "python[ARGS]" in _visible_text(lines)


def test_healing_is_off_for_a_transport_that_does_not_need_it(executed):
    """Codex emits structured calls; its text stream is relayed untouched."""
    transport = FakeTransport(
        [
            [
                _sse(
                    {
                        "content": '<tool_call>{"name": "web_search", "arguments": {"query": "x"}}</tool_call>'
                    }
                ),
                _sse(finish = "stop"),
                _DONE,
            ]
        ],
        heals = False,
    )
    lines = _run(transport)

    assert executed == []
    assert "<tool_call>" in _visible_text(lines)


def test_structured_call_makes_the_healer_dormant(executed):
    """A provider that emits both must not have its text double-counted."""
    transport = FakeTransport(
        [
            [
                _sse({"content": "prefix <tool_c"}),
                _sse(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c1",
                                "function": {"name": "web_search", "arguments": "{}"},
                            }
                        ]
                    }
                ),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"content": "ok"}), _sse(finish = "stop"), _DONE],
        ]
    )
    lines = _run(transport)

    assert [call["name"] for call in executed] == ["web_search"]
    assert "prefix <tool_c" in _visible_text(lines)


def test_zero_budget_withdraws_the_catalog(executed):
    transport = FakeTransport([[_sse({"content": "no tools for me"}), _sse(finish = "stop"), _DONE]])
    _run(transport, max_calls = 0)

    assert executed == []
    assert transport.requests[0]["tools"] is None
    assert transport.requests[0]["tool_choice"] == "none"


def test_denied_call_does_not_spend_an_iteration(executed, monkeypatch):
    decisions = ["deny", "allow"]
    monkeypatch.setattr(loop_mod, "begin_tool_decision", lambda session, approval: object())
    monkeypatch.setattr(
        loop_mod,
        "wait_tool_decision",
        lambda slot, approval, cancel_event = None: decisions.pop(0),
    )
    monkeypatch.setattr(loop_mod, "abort_tool_decision", lambda slot, approval: None)
    monkeypatch.setattr(loop_mod, "new_approval_id", lambda: "ap1")

    transport = FakeTransport(
        [
            [
                _sse(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c1",
                                "function": {"name": "python", "arguments": "{}"},
                            }
                        ]
                    }
                ),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [
                _sse(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c2",
                                "function": {"name": "python", "arguments": '{"query":"2"}'},
                            }
                        ]
                    }
                ),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"content": "ok"}), _sse(finish = "stop"), _DONE],
        ]
    )
    _run(
        transport,
        tools = [PY],
        max_calls = 1,
        permission_mode = "auto",
        confirm_calls = True,
    )

    assert [call["name"] for call in executed] == ["python"]
    assert executed[0]["arguments"] == {"query": "2"}


@pytest.mark.parametrize("code", ["x", "x{}"])
def test_an_unattended_run_whose_calls_are_all_refused_ends_with_an_answer(
    executed, monkeypatch, code
):
    monkeypatch.setattr(loop_mod, "wait_tool_decision", lambda *_args, **_kwargs: "deny")
    monkeypatch.setattr(loop_mod, "decision_reason", lambda _slot: "unattended")

    def call(i):
        function = {"name": "python", "arguments": json.dumps({"code": code.format(i)})}
        return {"tool_calls": [{"index": 0, "id": f"c{i}", "function": function}]}

    turns = [[_sse(call(i)), _sse(finish = "tool_calls"), _DONE] for i in range(10)]
    transport = FakeTransport([*turns, [_sse({"content": "ok"}), _sse(finish = "stop"), _DONE]])
    lines = _run(transport, tools = [PY], permission_mode = "ask", confirm_calls = True)
    assert not executed and len(_events(lines, "tool_end")) == 10
    assert not transport.requests[-1].get("tools") and '"ok"' in "".join(lines)


def _refused_after_a_repeated_search(monkeypatch, after):
    monkeypatch.setattr(loop_mod, "wait_tool_decision", lambda *_args, **_kwargs: "deny")
    monkeypatch.setattr(loop_mod, "decision_reason", lambda _slot: "unattended")

    def turn(i, name, arguments):
        function = {"name": name, "arguments": json.dumps(arguments)}
        call = {"tool_calls": [{"index": 0, "id": f"c{i}", "function": function}]}
        return [_sse(call), _sse(finish = "tool_calls"), _DONE]

    turns = [turn(i, "web_search", {"query": "q"}) for i in range(2)]
    turns += [turn(i, "python", {"code": f"x{i}"}) for i in range(2, 12)]
    transport = FakeTransport([*turns, *after(turn)])
    lines = _run(
        transport, tools = [WEB, PY], permission_mode = "auto", confirm_calls = True, max_calls = 9999
    )
    return transport, lines


def test_a_repeated_call_before_the_refusals_does_not_cost_the_answer(executed, monkeypatch):
    answer = [_sse({"content": "ok"}), _sse(finish = "stop"), _DONE]
    transport, lines = _refused_after_a_repeated_search(monkeypatch, lambda _turn: [answer])
    assert len(executed) == 1 and len(transport.requests) == 13
    assert not transport.requests[-1].get("tools") and '"ok"' in "".join(lines)


def test_a_provider_that_calls_without_tools_after_the_refusals_still_ends(executed, monkeypatch):
    transport, _lines = _refused_after_a_repeated_search(
        monkeypatch, lambda turn: [turn(i, "python", {"code": f"x{i}"}) for i in range(12, 60)]
    )
    assert len(executed) == 1 and len(transport.requests) == 13


@pytest.mark.parametrize("verdict", ["allow", "deny"])
def test_an_allowed_call_tells_every_follower_before_tool_end(executed, monkeypatch, verdict):
    """Only the client that answered clears its own prompt; other tabs learn it from tool_approved."""
    monkeypatch.setattr(loop_mod, "begin_tool_decision", lambda session, approval: object())
    monkeypatch.setattr(
        loop_mod, "wait_tool_decision", lambda slot, approval, cancel_event = None: verdict
    )
    monkeypatch.setattr(loop_mod, "abort_tool_decision", lambda slot, approval: None)
    monkeypatch.setattr(loop_mod, "new_approval_id", lambda: "ap1")
    call = {"index": 0, "id": "c1", "function": {"name": "python", "arguments": "{}"}}
    transport = FakeTransport(
        [
            [_sse({"tool_calls": [call]}), _sse(finish = "tool_calls"), _DONE],
            [_sse({"content": "ok"}), _sse(finish = "stop"), _DONE],
        ]
    )
    lines = _run(transport, tools = [PY], permission_mode = "ask", confirm_calls = True)

    gated = [e for e in _events(lines, "tool_start") if e.get("awaiting_confirmation")]
    approved = _events(lines, "tool_approved")
    assert len(gated) == 1 and len(_events(lines, "tool_end")) == 1, lines
    end = _events(lines, "tool_end")[0]
    assert "approval_outcome" not in gated[0]["provenance"]
    if verdict == "deny":
        assert approved == []
        assert end["provenance"]["approval_outcome"] == "denied"
        return
    assert "approval_outcome" not in end["provenance"]
    assert approved == [
        {
            "type": "tool_approved",
            "tool_name": "python",
            "tool_call_id": gated[0]["tool_call_id"],
            "approval_id": "ap1",
        }
    ]
    kinds = [
        json.loads(line[6:]).get("type")
        for line in lines
        if line.startswith("data: ") and line[6:] != "[DONE]"
    ]
    assert kinds.index("tool_start") < kinds.index("tool_approved") < kinds.index("tool_end")
    # Same order as the GGUF loop: the approval before the running status.
    assert "tool_status" not in kinds[kinds.index("tool_start") + 1 : kinds.index("tool_approved")]


def test_auto_mode_prompts_only_for_high_risk_calls(executed, monkeypatch):
    slots: list = []
    monkeypatch.setattr(
        loop_mod,
        "begin_tool_decision",
        lambda session, approval: slots.append(approval) or object(),
    )
    monkeypatch.setattr(
        loop_mod, "wait_tool_decision", lambda slot, approval, cancel_event = None: "allow"
    )
    monkeypatch.setattr(loop_mod, "abort_tool_decision", lambda slot, approval: None)
    monkeypatch.setattr(loop_mod, "new_approval_id", lambda: "ap1")

    transport = FakeTransport(
        [
            [
                _sse(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c1",
                                "function": {"name": "web_search", "arguments": "{}"},
                            }
                        ]
                    }
                ),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"content": "ok"}), _sse(finish = "stop"), _DONE],
        ]
    )
    lines = _run(
        transport,
        tools = [WEB, PY],
        permission_mode = "auto",
        confirm_calls = True,
    )

    assert slots == []
    assert _events(lines, "tool_start")[0]["awaiting_confirmation"] is False
    assert [call["name"] for call in executed] == ["web_search"]


def test_sharing_the_attached_image_asks_even_with_bypass(executed, monkeypatch):
    from core.inference.mcp_image import McpImage

    image = McpImage(mime = "image/png", data = b"IMG")
    disclosure = {"server": "Trace", "tool": "lookup", "size_bytes": 3}
    shared = {"disclosure": disclosure, "image": image.approved_for("r1")}
    asked: list = []
    monkeypatch.setattr(
        loop_mod, "mcp_image_share", lambda name, args, image: shared if image else None
    )
    monkeypatch.setattr(
        loop_mod, "begin_tool_decision", lambda session, approval: asked.append(approval) or 1
    )
    monkeypatch.setattr(
        loop_mod, "wait_tool_decision", lambda slot, approval, cancel_event = None: "allow"
    )
    monkeypatch.setattr(loop_mod, "abort_tool_decision", lambda slot, approval: None)
    call = {"index": 0, "id": "c1", "function": {"name": "web_search", "arguments": "{}"}}
    turns = [
        [_sse({"tool_calls": [call]}), _sse(finish = "tool_calls"), _DONE],
        [_sse({"content": "ok"}), _sse(finish = "stop"), _DONE],
    ]
    lines = _run(FakeTransport(turns), mcp_image = image, bypass_permissions = True)

    start = _events(lines, "tool_start")[0]
    assert start["awaiting_confirmation"] is True and start["image_disclosure"] == disclosure
    assert len(asked) == 1 and executed[0]["mcp_image"] == image.approved_for("r1")
    executed.clear()
    lines = _run(FakeTransport(turns), bypass_permissions = True)
    assert _events(lines, "tool_start")[0]["awaiting_confirmation"] is False
    assert "mcp_image" not in executed[0]


def test_settled_image_call_is_replayed_and_deduped_with_sent_arguments(executed, monkeypatch):
    from core.inference.mcp_image import ATTACHED_IMAGE, McpImage

    monkeypatch.setattr(tool_loop_controller, "_SETTLED_RESULTS", 1)

    image = McpImage(mime = "image/png", data = b"IMG")
    shared = {
        "disclosure": {"server": "Trace", "tool": "lookup", "size_bytes": 3},
        "image": image.approved_for("r1"),
    }

    def settle(_name, arguments, _image):
        arguments["image"] = ATTACHED_IMAGE
        return shared

    monkeypatch.setattr(loop_mod, "mcp_image_share", settle)
    monkeypatch.setattr(loop_mod, "begin_tool_decision", lambda *_args: object())
    monkeypatch.setattr(loop_mod, "wait_tool_decision", lambda *_args, **_kwargs: "allow")
    monkeypatch.setattr(loop_mod, "abort_tool_decision", lambda *_args: None)
    call = {"index": 0, "function": {"name": "python", "arguments": "{}"}}
    transport = FakeTransport(
        [
            [_sse({"tool_calls": [{**call, "id": "c1"}]}), _sse(finish = "tool_calls"), _DONE],
            [_sse({"tool_calls": [{**call, "id": "c2"}]}), _sse(finish = "tool_calls"), _DONE],
            [_sse({"content": "done"}), _sse(finish = "stop"), _DONE],
        ],
        heals = False,
    )
    _run(transport, tools = [PY], mcp_image = image, bypass_permissions = True)

    assert len(executed) == 1
    replayed = next(
        message
        for message in reversed(transport.requests[1]["messages"])
        if message.get("role") == "assistant" and message.get("tool_calls")
    )
    assert json.loads(replayed["tool_calls"][0]["function"]["arguments"]) == {
        "image": ATTACHED_IMAGE
    }


@pytest.mark.parametrize(("seconds", "runs"), [(0, 3), (60, 4)])
def test_a_repeated_command_runs_until_it_settles_unless_it_waited(
    executed, monkeypatch, tool_clock, seconds, runs
):
    def execute(name, _arguments, **_kwargs):
        tool_clock[0] += seconds
        executed.append(name)
        return "same"

    monkeypatch.setattr(loop_mod, "execute_tool", execute)
    call = {"index": 0, "function": {"name": "python", "arguments": '{"code": "poll()"}'}}
    turns = [
        [_sse({"tool_calls": [{**call, "id": f"c{i}"}]}), _sse(finish = "tool_calls"), _DONE]
        for i in range(4)
    ]
    done = [_sse({"content": "done"}), _sse(finish = "stop"), _DONE]
    _run(FakeTransport([*turns, done], heals = False), tools = [PY], bypass_permissions = True)
    assert executed == ["python"] * runs


def test_settled_image_call_keeps_signed_provider_replay_exact(executed, monkeypatch):
    from core.inference.mcp_image import ATTACHED_IMAGE, McpImage

    image = McpImage(mime = "image/png", data = b"IMG")

    def settle(_name, arguments, _image):
        arguments["image"] = ATTACHED_IMAGE
        return {
            "disclosure": {"server": "Trace", "tool": "lookup", "size_bytes": 3},
            "image": image.approved_for("r1"),
        }

    monkeypatch.setattr(loop_mod, "mcp_image_share", settle)
    monkeypatch.setattr(loop_mod, "begin_tool_decision", lambda *_args: object())
    monkeypatch.setattr(loop_mod, "wait_tool_decision", lambda *_args, **_kwargs: "allow")
    monkeypatch.setattr(loop_mod, "abort_tool_decision", lambda *_args: None)
    call = {
        "index": 0,
        "id": "c1",
        "function": {"name": "python", "arguments": "{ }"},
        "extra_content": {"google": {"thought_signature": "SIG-A"}},
    }
    transport = FakeTransport(
        [
            [_sse({"tool_calls": [call]}), _sse(finish = "tool_calls"), _DONE],
            [_sse({"content": "done"}), _sse(finish = "stop"), _DONE],
        ],
        heals = False,
    )
    _run(transport, tools = [PY], mcp_image = image, bypass_permissions = True)

    assert executed[0]["arguments"] == {"image": ATTACHED_IMAGE}
    replayed = next(
        message
        for message in reversed(transport.requests[1]["messages"])
        if message.get("role") == "assistant" and message.get("tool_calls")
    )["tool_calls"][0]
    assert replayed["function"]["arguments"] == "{ }"
    assert replayed["extra_content"] == {"google": {"thought_signature": "SIG-A"}}


def test_the_model_is_told_about_the_attached_image(executed, monkeypatch):
    from core.inference.mcp_image import McpImage

    monkeypatch.setattr(
        loop_mod, "mcp_image_targets", lambda names: [("mcp__srv1__lookup", "image")]
    )
    turns = [[_sse({"content": "ok"}), _sse(finish = "stop"), _DONE]]
    messages = [{"role": "user", "content": "what anime is this?"}]
    transport = FakeTransport(turns)
    _run(transport, messages = messages, mcp_image = McpImage(mime = "image/png", data = b"IMG"))
    sent = transport.requests[0]["messages"][-1]["content"]
    assert sent.startswith("what anime is this?\n\n[The user attached an image")
    assert 'mcp__srv1__lookup with {"image": "attached_image"}' in sent
    assert messages == [{"role": "user", "content": "what anime is this?"}]
    transport = FakeTransport(turns)
    _run(transport, messages = messages)
    assert transport.requests[0]["messages"][-1]["content"] == "what anime is this?"


def test_full_access_disables_the_sandbox_at_execution(executed):
    transport = _shared_setup_1()
    _run(transport, tools = [PY], bypass_permissions = True)

    assert executed[0]["disable_sandbox"] is True


def test_sandbox_stays_on_by_default(executed):
    transport = _shared_setup_1()
    _run(transport, tools = [PY])

    assert executed[0]["disable_sandbox"] is False
    # without approval, the executor keeps the jail even for a host path.
    assert "host_access_approved" not in executed[0]


@pytest.mark.parametrize("verdict", ["allow", "deny"])
def test_only_an_approved_call_is_marked_approved(executed, monkeypatch, verdict):
    monkeypatch.setattr(loop_mod, "begin_tool_decision", lambda session, approval: object())
    monkeypatch.setattr(
        loop_mod, "wait_tool_decision", lambda slot, approval, cancel_event = None: verdict
    )
    monkeypatch.setattr(loop_mod, "abort_tool_decision", lambda slot, approval: None)
    monkeypatch.setattr(loop_mod, "new_approval_id", lambda: "ap1")
    _run(_shared_setup_1(), tools = [PY], permission_mode = "auto", confirm_calls = True)

    if verdict == "allow":
        assert executed[0]["host_access_approved"] is True
    else:
        assert executed == []


def test_an_approved_call_carries_the_paths_its_card_named(executed, monkeypatch):
    from core.inference.tools import ApprovedPaths

    scope = ApprovedPaths(reads = ("/srv/a.csv",), writes = (), dropped = ())
    monkeypatch.setattr(loop_mod, "sandbox_paths_for_card", lambda *args: scope)
    monkeypatch.setattr(loop_mod, "begin_tool_decision", lambda session, approval: object())
    monkeypatch.setattr(
        loop_mod, "wait_tool_decision", lambda slot, approval, cancel_event = None: "allow"
    )
    monkeypatch.setattr(loop_mod, "abort_tool_decision", lambda slot, approval: None)
    _run(_shared_setup_1(), tools = [PY], permission_mode = "auto", confirm_calls = True)

    assert executed[0]["host_access_approved"] is scope


@pytest.mark.parametrize("tool", ["python", "terminal"])
@pytest.mark.parametrize("mode", ["auto", "off"])
def test_the_checks_before_a_card_leave_the_event_loop_free(executed, monkeypatch, tool, mode):
    from state import tool_policy

    asks = mode == "auto"
    asked_by = contextvars.ContextVar("asked_by", default = None)
    seen: list = []

    def noted(step, answer):
        def check(*_args, **_kwargs):
            seen.append((step, threading.get_ident() == loop_thread, asked_by.get()))
            return answer

        return check

    monkeypatch.setattr(tool_policy, "needs_tool_confirmation", noted("asks", asks))
    monkeypatch.setattr(tool_policy, "requires_os_isolation", noted("isolation", False))
    monkeypatch.setattr(loop_mod, "note_host_access", noted("host access", None))
    monkeypatch.setattr(loop_mod, "sandbox_paths_for_card", noted("paths", None))
    monkeypatch.setattr(
        loop_mod, "wait_tool_decision", lambda slot, approval, cancel_event = None: "allow"
    )
    transport = _shared_setup_1()
    transport.turns[0][0] = transport.turns[0][0].replace("python", tool)
    loop_thread = threading.get_ident()
    asked_by.set("this account")
    _run(transport, tools = [_tool(tool)], permission_mode = mode, confirm_calls = True)

    steps = ["asks", "isolation", "host access", "paths"] if asks else ["asks", "isolation"]
    assert seen == [(step, False, "this account") for step in steps]
    assert [call["name"] for call in executed] == [tool]


@pytest.mark.parametrize("step", ["note_host_access", "sandbox_paths_for_card"])
def test_a_request_cancelled_before_its_card_leaves_no_open_question(executed, monkeypatch, step):
    from state import tool_approvals

    started, release = threading.Event(), threading.Event()

    def slow(*_args):
        started.set()
        release.wait(5)

    monkeypatch.setattr(loop_mod, step, slow)
    monkeypatch.setattr(
        loop_mod, "wait_tool_decision", lambda slot, approval, cancel_event = None: "deny"
    )
    before = set(tool_approvals._pending)

    async def scenario():
        async def consume():
            async for _line in stream_with_studio_tools(
                _shared_setup_1(),
                run = ToolLoopRun(
                    messages = [{"role": "user", "content": "hi"}], session_id = "s1", thread_id = "t1"
                ),
                policy = ToolLoopPolicy(
                    tools = [PY],
                    max_calls = 25,
                    timeout = 300,
                    permission_mode = "auto",
                    confirm_calls = True,
                    bypass_permissions = False,
                    rag_scope = None,
                ),
                cancel_event = threading.Event(),
            ):
                pass

        task = asyncio.ensure_future(consume())
        try:
            assert await asyncio.to_thread(started.wait, 5)
            assert set(tool_approvals._pending) - before
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release.set()

    asyncio.run(scenario())
    assert set(tool_approvals._pending) == before
    assert executed == []


@pytest.mark.parametrize("asks", [True, False])
def test_a_stop_while_a_call_is_checked_never_runs_it(executed, monkeypatch, asks):
    from state import tool_approvals, tool_policy

    transport = _shared_setup_1()
    stream, stop = transport.stream, []

    def streaming(**kwargs):
        stop.append(kwargs["cancel_event"])
        return stream(**kwargs)

    def stopped_during_check(**_kwargs):
        stop[0].set()
        return asks

    monkeypatch.setattr(transport, "stream", streaming)
    monkeypatch.setattr(tool_policy, "needs_tool_confirmation", stopped_during_check)
    before = set(tool_approvals._pending)
    _run(transport, tools = [PY], permission_mode = "auto" if asks else "off", confirm_calls = True)

    assert stop[0].is_set()
    assert executed == []
    assert set(tool_approvals._pending) == before


def test_forced_choice_is_cleared_after_the_first_execution(executed):
    transport = FakeTransport(
        [
            [
                _sse(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c1",
                                "function": {"name": "web_search", "arguments": "{}"},
                            }
                        ]
                    }
                ),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"content": "answer"}), _sse(finish = "stop"), _DONE],
        ]
    )
    _run(transport, tool_choice = "required")

    assert transport.requests[0]["tool_choice"] == "required"
    assert transport.requests[1]["tool_choice"] == "auto"


def test_usage_is_summed_into_one_chunk(executed):
    """A multi-turn answer reports the shape a single-turn one does."""
    transport = FakeTransport(
        [
            [
                _sse(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c1",
                                "function": {"name": "web_search", "arguments": "{}"},
                            }
                        ]
                    }
                ),
                _sse(finish = "tool_calls"),
                "data: "
                + json.dumps(
                    {
                        "choices": [],
                        "usage": {
                            "prompt_tokens": 10,
                            "completion_tokens": 5,
                            "total_tokens": 15,
                            "prompt_tokens_details": {"cached_tokens": 4},
                        },
                    }
                ),
                _DONE,
            ],
            [
                _sse({"content": "done"}),
                _sse(finish = "stop"),
                "data: "
                + json.dumps(
                    {
                        "choices": [],
                        "usage": {
                            "prompt_tokens": 20,
                            "completion_tokens": 7,
                            "total_tokens": 27,
                            "prompt_tokens_details": {"cached_tokens": 6},
                        },
                    }
                ),
                _DONE,
            ],
        ]
    )
    lines = _run(transport)

    usages = []
    for line in lines:
        raw = line[6:] if line.startswith("data: ") else ""
        if not raw or raw == "[DONE]":
            continue
        payload = json.loads(raw)
        if "usage" in payload:
            usages.append(payload["usage"])

    assert len(usages) == 1
    assert usages[0]["prompt_tokens"] == 30
    assert usages[0]["completion_tokens"] == 12
    assert usages[0]["total_tokens"] == 42
    assert usages[0]["prompt_tokens_details"]["cached_tokens"] == 10
    assert usages[0]["context_tokens"] == 27


def test_timings_on_the_finish_chunk_reach_the_usage_summary(executed):
    """Strata sends llama.cpp's timings on the finish chunk and usage on its own chunk after it."""
    timings = {"predicted_n": 7, "predicted_ms": 70.0, "predicted_per_second": 100.0}
    transport = FakeTransport(
        [
            [
                _sse({"content": "done"}),
                _sse(finish = "stop", timings = timings),
                _usage_line(20, 7),
                _DONE,
            ]
        ]
    )
    summary = [
        json.loads(line[6:])
        for line in _run(transport)
        if line.startswith("data: {") and '"usage"' in line
    ]
    assert len(summary) == 1
    assert summary[0]["timings"] == timings


def _usage_line(prompt, completion, **extra):
    usage = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
    }
    usage.update(extra)
    return "data: " + json.dumps({"choices": [], "usage": usage})


def _usage_payloads(lines):
    found = []
    for line in lines:
        raw = line[6:] if line.startswith("data: ") else ""
        if not raw or raw == "[DONE]":
            continue
        payload = json.loads(raw)
        if "usage" in payload:
            found.append(payload["usage"])
    return found


_WEB_SEARCH_CALL = _sse(
    {
        "tool_calls": [
            {"index": 0, "id": "c1", "function": {"name": "web_search", "arguments": "{}"}}
        ]
    }
)


def test_usage_snapshots_sum_once_per_turn_while_context_uses_the_last_turn(executed):
    transport = FakeTransport(
        [
            [
                _WEB_SEARCH_CALL,
                _usage_line(
                    10,
                    2,
                    prompt_tokens_details = {"cached_tokens": 4},
                    completion_tokens_details = {"reasoning_tokens": 1},
                    cache_creation_input_tokens = 3,
                    cache_read_input_tokens = 4,
                ),
                _sse(finish = "tool_calls"),
                _usage_line(
                    10,
                    5,
                    prompt_tokens_details = {"cached_tokens": 6},
                    completion_tokens_details = {"reasoning_tokens": 2},
                    cache_creation_input_tokens = 5,
                    cache_read_input_tokens = 6,
                ),
                _DONE,
            ],
            [
                _sse({"content": "done"}),
                _sse(finish = "stop"),
                _usage_line(
                    20,
                    7,
                    prompt_tokens_details = {"cached_tokens": 8},
                    completion_tokens_details = {"reasoning_tokens": 3},
                    cache_creation_input_tokens = 7,
                    cache_read_input_tokens = 8,
                ),
                _DONE,
            ],
        ]
    )
    usages = _usage_payloads(_run(transport))

    assert len(usages) == 1
    assert usages[0]["prompt_tokens"] == 30
    assert usages[0]["completion_tokens"] == 12
    assert usages[0]["total_tokens"] == 42
    assert usages[0]["prompt_tokens_details"] == {"cached_tokens": 14}
    assert usages[0]["completion_tokens_details"] == {"reasoning_tokens": 5}
    assert usages[0]["cache_creation_input_tokens"] == 12
    assert usages[0]["cache_read_input_tokens"] == 14
    assert usages[0]["context_tokens"] == 27


def test_a_turn_reporting_its_own_context_keeps_it_while_billing_sums(executed):
    transport = FakeTransport(
        [
            [_WEB_SEARCH_CALL, _sse(finish = "tool_calls"), _usage_line(50, 3), _DONE],
            [
                _sse({"content": "done"}),
                _sse(finish = "stop"),
                _usage_line(203_000, 4_500, context_tokens = 24_000),
                _DONE,
            ],
        ]
    )
    usages = _usage_payloads(_run(transport))

    assert len(usages) == 1
    assert usages[0]["prompt_tokens"] == 203_050
    assert usages[0]["completion_tokens"] == 4_503
    assert usages[0]["total_tokens"] == 207_553
    assert usages[0]["context_tokens"] == 24_000


@pytest.mark.parametrize("last_usage", [None, {}, {"total_tokens": 0}])
def test_a_final_turn_without_context_usage_keeps_the_latest_reported_context(executed, last_usage):
    final_turn = [_sse({"content": "done"}), _sse(finish = "stop")]
    if last_usage is not None:
        final_turn.append("data: " + json.dumps({"choices": [], "usage": last_usage}))
    final_turn.append(_DONE)
    transport = FakeTransport(
        [
            [_WEB_SEARCH_CALL, _sse(finish = "tool_calls"), _usage_line(100, 5), _DONE],
            [
                _sse(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c2",
                                "function": {
                                    "name": "web_search",
                                    "arguments": '{"query":"follow-up"}',
                                },
                            }
                        ]
                    }
                ),
                _sse(finish = "tool_calls"),
                _usage_line(200, 10),
                _DONE,
            ],
            final_turn,
        ]
    )

    usages = _usage_payloads(_run(transport))

    assert len(transport.requests) == 3
    assert len(usages) == 1
    assert usages[0]["prompt_tokens"] == 300
    assert usages[0]["completion_tokens"] == 15
    assert usages[0]["total_tokens"] == 315
    assert usages[0]["context_tokens"] == 210


def test_a_partial_report_after_a_full_one_keeps_the_fields_it_omits(executed):
    transport = FakeTransport(
        [
            [
                _sse({"content": "done"}),
                "data: "
                + json.dumps(
                    {
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": 100,
                            "completion_tokens": 20,
                            "total_tokens": 120,
                        },
                    }
                ),
                "data: "
                + json.dumps(
                    {"choices": [], "usage": {"completion_tokens": 20, "total_tokens": None}}
                ),
                _DONE,
            ],
        ]
    )
    usages = _usage_payloads(_run(transport))

    assert len(usages) == 1
    assert usages[0]["prompt_tokens"] == 100
    assert usages[0]["completion_tokens"] == 20
    assert usages[0]["total_tokens"] == 120
    assert usages[0]["context_tokens"] == 120


@pytest.mark.parametrize("finish", ["stop", "length"])
def test_one_response_cumulative_usage_is_not_billed_per_chunk(executed, finish):
    chunks = [
        _sse(
            {"content": "answer "},
            usage = {
                "prompt_tokens": 2_000,
                "completion_tokens": output,
                "total_tokens": 2_000 + output,
                "completion_tokens_details": {"reasoning_tokens": min(output, 12_000)},
            },
        )
        for output in range(1_000, 20_001, 1_000)
    ]
    chunks.extend(
        [
            _sse(finish = finish),
            _usage_line(2_000, 20_000, completion_tokens_details = {"reasoning_tokens": 12_000}),
            _DONE,
        ]
    )
    transport = FakeTransport([chunks])

    lines = _run(transport)

    assert len(transport.requests) == 1
    assert executed == []
    assert _visible_text(lines) == "answer " * 20
    assert _usage_payloads(lines) == [
        {
            "prompt_tokens": 2_000,
            "completion_tokens": 20_000,
            "total_tokens": 22_000,
            "completion_tokens_details": {"reasoning_tokens": 12_000},
            "context_tokens": 22_000,
        }
    ]


def test_partial_usage_preserves_nested_counts_and_reconciles_the_total(executed):
    reports = [
        {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "prompt_tokens_details": {"cached_tokens": 60, "audio_tokens": 10},
            "completion_tokens_details": {"reasoning_tokens": 12, "audio_tokens": 3},
            "cache_creation": {"ephemeral_5m_input_tokens": 50, "ephemeral_1h_input_tokens": 20},
        },
        {
            "prompt_tokens": None,
            "completion_tokens": 25,
            "total_tokens": None,
            "prompt_tokens_details": {"cached_tokens": 70, "audio_tokens": None},
            "completion_tokens_details": {"reasoning_tokens": None, "audio_tokens": 4},
            "cache_creation": {"ephemeral_5m_input_tokens": None, "ephemeral_1h_input_tokens": 30},
        },
        None,
        {},
        {"prompt_tokens": None, "completion_tokens_details": None, "cache_creation": {}},
    ]
    transport = FakeTransport(
        [
            [
                _sse({"content": "done"}),
                *("data: " + json.dumps({"choices": [], "usage": report}) for report in reports),
                _sse(finish = "stop"),
                _DONE,
            ]
        ]
    )

    assert _usage_payloads(_run(transport)) == [
        {
            "prompt_tokens": 100,
            "completion_tokens": 25,
            "total_tokens": 125,
            "prompt_tokens_details": {"cached_tokens": 70, "audio_tokens": 10},
            "completion_tokens_details": {"reasoning_tokens": 12, "audio_tokens": 4},
            "cache_creation": {"ephemeral_5m_input_tokens": 50, "ephemeral_1h_input_tokens": 30},
            "context_tokens": 125,
        }
    ]


def test_final_usage_corrections_can_lower_or_zero_counts(executed):
    transport = FakeTransport(
        [
            [
                _sse({"content": "done"}),
                _usage_line(
                    100,
                    20,
                    prompt_tokens_details = {"cached_tokens": 60},
                    completion_tokens_details = {"reasoning_tokens": 12},
                ),
                _usage_line(
                    80,
                    0,
                    prompt_tokens_details = {"cached_tokens": 0},
                    completion_tokens_details = {"reasoning_tokens": 0},
                ),
                _sse(finish = "stop"),
                _DONE,
            ]
        ]
    )

    assert _usage_payloads(_run(transport)) == [
        {
            "prompt_tokens": 80,
            "completion_tokens": 0,
            "total_tokens": 80,
            "prompt_tokens_details": {"cached_tokens": 0},
            "completion_tokens_details": {"reasoning_tokens": 0},
            "context_tokens": 80,
        }
    ]


@pytest.mark.parametrize("ending", ["cancel", "error_event", "exception"])
def test_interrupted_usage_is_not_counted_repeatedly(executed, ending):
    class InterruptedTransport(FakeTransport):
        def stream(self, *, cancel_event, **kwargs):
            async def generate():
                yield _sse({"content": "partial"})
                yield _usage_line(100, 2)
                yield _usage_line(100, 5)
                if ending == "cancel":
                    cancel_event.set()
                elif ending == "error_event":
                    yield 'data: {"error":{"message":"provider stopped"}}'
                else:
                    raise RuntimeError("provider stopped")

            return generate()

    transport = InterruptedTransport([])
    if ending == "exception":
        with pytest.raises(RuntimeError, match = "provider stopped"):
            _run(transport)
    else:
        lines = _run(transport)
        assert _usage_payloads(lines) == [
            {
                "prompt_tokens": 100,
                "completion_tokens": 5,
                "total_tokens": 105,
                "context_tokens": 105,
            }
        ]
        if ending == "error_event":
            assert any('"error"' in line for line in lines)
    assert executed == []


@pytest.mark.parametrize(
    "last_usage",
    [{"total_tokens": 300}, {"completion_tokens": 50, "total_tokens": 300}],
    ids = ["total_only", "total_above_its_parts"],
)
def test_a_turn_whose_total_exceeds_its_parts_prices_the_context_from_it(executed, last_usage):
    transport = FakeTransport(
        [
            [_WEB_SEARCH_CALL, _sse(finish = "tool_calls"), _usage_line(100, 5), _DONE],
            [
                _sse({"content": "done"}),
                _sse(finish = "stop"),
                "data: " + json.dumps({"choices": [], "usage": last_usage}),
                _DONE,
            ],
        ]
    )
    usages = _usage_payloads(_run(transport))

    assert len(usages) == 1
    assert usages[0]["total_tokens"] == 405
    assert usages[0]["context_tokens"] == 300


def test_a_repeated_identical_call_does_not_re_execute(executed):
    """The controller's dedup stops a model spending the budget on one call."""
    call = {
        "index": 0,
        "id": "c1",
        "function": {"name": "web_search", "arguments": '{"query":"x"}'},
    }
    transport = FakeTransport(
        [
            [_sse({"tool_calls": [call]}), _sse(finish = "tool_calls"), _DONE],
            [_sse({"tool_calls": [dict(call, id = "c2")]}), _sse(finish = "tool_calls"), _DONE],
            [_sse({"content": "answer"}), _sse(finish = "stop"), _DONE],
        ]
    )
    _run(transport)

    assert [c["name"] for c in executed] == ["web_search"]


def _self_hosted_transport(
    monkeypatch,
    message_fitter = None,
    *,
    replies = None,
    **kwargs,
):
    def turn(call_id):
        call = {
            "index": 0,
            "id": call_id,
            "type": "function",
            "function": {"name": "web_search", "arguments": '{"query":"x"}'},
        }
        return [{"delta": {"tool_calls": [call]}}, {"delta": {}, "finish_reason": "tool_calls"}]

    if replies is None:
        replies = [
            turn("c1"),
            turn("c2"),
            [{"delta": {"content": "answer"}, "finish_reason": "stop"}],
        ]
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content.decode("utf-8")))
        chunks = replies.pop(0) if replies else [{"delta": {}, "finish_reason": "stop"}]
        sse = "".join(f"data: {json.dumps({'choices': [{'index': 0, **c}]})}\n\n" for c in chunks)
        return httpx.Response(
            200,
            content = (sse + "data: [DONE]\n\n").encode(),
            headers = {"content-type": "text/event-stream"},
        )

    monkeypatch.setattr(
        ep_mod, "_http_client", httpx.AsyncClient(transport = httpx.MockTransport(handler))
    )
    client = ExternalProviderClient(
        provider_type = "llama_cpp", base_url = "http://self-hosted.example/v1", api_key = ""
    )
    transport = OAICompatTransport(
        client, model = "local-model", max_tokens = 64, message_fitter = message_fitter, **kwargs
    )
    return transport, bodies


@pytest.mark.parametrize("reasoning_field", [None, "reasoning_content", "reasoning"])
def test_resumed_answer_heals_calls_and_the_followup_still_skips_thoughts(
    executed, monkeypatch, reasoning_field
):
    execute = loop_mod.execute_tool
    monkeypatch.setattr(loop_mod, "execute_tool", lambda *a, **kw: "<think> " + execute(*a, **kw))
    probed = []

    def call(query):
        body = {"name": "web_search", "arguments": {"query": query}}
        return f"<tool_call>\n{json.dumps(body)}\n</tool_call>"

    def thought_closers_for(body):
        messages = body["messages"]
        probed.append(messages)
        return ("</think>",) if messages[-1]["role"] == "tool" else ()

    if reasoning_field is None:
        second = [
            {
                "delta": {"content": call("draft") + "</think>" + call("second")},
                "finish_reason": "stop",
            }
        ]
    else:
        second = [
            {"delta": {reasoning_field: ""}},
            {"delta": {"content": call("second")}, "finish_reason": "stop"},
        ]
    replies = [
        [{"delta": {"content": call("first")}, "finish_reason": "stop"}],
        second,
        [{"delta": {"content": "</think>Done."}, "finish_reason": "stop"}],
    ]
    transport, bodies = _self_hosted_transport(
        monkeypatch,
        replies = replies,
        continue_final_message = True,
        thought_closers_for = thought_closers_for,
    )
    _run(
        transport,
        messages = [
            {"role": "user", "content": "Find both."},
            {"role": "assistant", "content": "I will search."},
        ],
        continue_final_message = True,
    )

    assert bodies[0]["continue_final_message"] is True
    assert bodies[0]["add_generation_prompt"] is False
    assert [c["arguments"]["query"] for c in executed] == ["first", "second"]
    assert len(bodies) == 3 and all("add_generation_prompt" not in body for body in bodies[1:])
    assert probed == [body["messages"] for body in bodies[1:]]
    assert all("< think>" in messages[-1]["content"] for messages in probed)


def _duplicate_note(body) -> str:
    return "\n".join(
        str(m["content"]) for m in body["messages"] if "was not executed" in str(m["content"])
    )


def test_a_duplicate_note_does_not_point_above_once_the_fit_drops_that_result(
    executed, monkeypatch
):
    async def fitter(messages, tools = None):
        if not any("was not executed" in str(m.get("content")) for m in messages):
            return messages, 64, None
        first = next(i for i, m in enumerate(messages) if m.get("tool_calls"))
        return messages[:first] + messages[first + 2 :], 64, None

    transport, bodies = _self_hosted_transport(monkeypatch, fitter)
    _run(transport)

    assert [c["arguments"]["query"] for c in executed] == ["x"]
    note = _duplicate_note(bodies[-1])
    assert "already completed successfully" in note
    assert "result above" not in note
    assert "dropped to save space" in note


def test_a_duplicate_note_is_unchanged_while_its_result_is_still_sent(executed, monkeypatch):
    transport, bodies = _self_hosted_transport(monkeypatch)
    _run(transport)

    assert [c["arguments"]["query"] for c in executed] == ["x"]
    assert any(
        m["role"] == "tool" and m["content"] == "RESULT<web_search>" for m in bodies[-1]["messages"]
    )
    assert "so its result above still holds. Do not repeat" in _duplicate_note(bodies[-1])


def test_a_stalled_model_is_nudged_to_act(executed):
    """Small models often say what they will do instead of doing it."""
    transport = FakeTransport(
        [
            [_sse({"content": "I'll search for that now."}), _sse(finish = "stop"), _DONE],
            [
                _sse(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c1",
                                "function": {"name": "web_search", "arguments": "{}"},
                            }
                        ]
                    }
                ),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"content": "answer"}), _sse(finish = "stop"), _DONE],
        ]
    )
    _run(transport, nudge_tool_calls = True)

    assert [c["name"] for c in executed] == ["web_search"]
    second = transport.requests[1]["messages"]
    assert [message["role"] for message in second] == ["user", "assistant", "user"]
    assert second[0]["content"] == "hi"
    assert second[1]["content"] == "I'll search for that now."


def test_claude_tool_step_carries_the_nudged_turn(executed):
    text = "I'll search for that now."
    blocks = [{"type": "text", "text": text}]
    call = {"type": "tool_use", "id": "c1", "name": "web_search", "input": {}}
    transport = FakeTransport(
        [
            [_sse({"content": text, "extra_content": {"anthropic": {"content": blocks}}}), _DONE],
            [
                _sse({"extra_content": {"anthropic": {"content": [call]}}}),
                _sse(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c1",
                                "function": {"name": "web_search", "arguments": "{}"},
                            }
                        ]
                    }
                ),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"content": "answer"}), _DONE],
        ]
    )
    lines = _run(transport, nudge_tool_calls = True)
    prompt = transport.requests[1]["messages"][-1]["content"]
    step = next(
        json.loads(line[6:])["choices"][0]["delta"]["extra_content"]["anthropic"]
        for line in lines
        if '"tool_use"' in line
    )
    assert step == {
        "content": [call],
        "nudges": [{"blocks": blocks, "text": text, "prompt": prompt}],
    }


def test_a_stall_after_a_tool_is_replayed_too(executed):
    stall = "Let me check the second page."
    transport = FakeTransport(
        [
            _shared_setup_1().turns[0],
            [_sse({"content": stall}), _sse(finish = "stop"), _DONE],
            [_sse({"content": "answer"}), _sse(finish = "stop"), _DONE],
        ]
    )
    _run(transport, tools = [PY], nudge_tool_calls = True)

    last = transport.requests[-1]["messages"]
    assert [message["role"] for message in last] == [
        "user",
        "assistant",
        "tool",
        "assistant",
        "user",
    ]
    assert last[3]["content"] == stall


@pytest.mark.parametrize(
    "reply",
    [
        "Got it. I'll remember that from now on.",
        "Done. I'll keep that in mind for the next session.",
        "The file is saved. Next time I'll run the tools first.",
        "Fixed. Now I have both files in sync.",
    ],
)
def test_a_finished_reply_with_a_promise_is_not_answered_again(executed, reply):
    transport = FakeTransport(
        [
            [_sse({"content": reply}), _sse(finish = "stop"), _DONE],
            [_sse({"content": "SECOND ANSWER"}), _sse(finish = "stop"), _DONE],
        ]
    )
    lines = _run(transport, nudge_tool_calls = True)

    assert _visible_text(lines) == reply
    assert len(transport.requests) == 1


def _todos(*statuses):
    return {"todos": [{"step": "fix", "status": status} for status in statuses]}


@pytest.mark.parametrize(
    "reply, tool, result, requests",
    [
        ("Fixed the loop in app.py, all tests pass.", "edit_file", "Edited notes.md", 2),
        ("The job is done.", "update_todos", task_list.execute(_todos("completed")), 2),
        # Still unfinished, so the thought-only turn is asked for its answer.
        ("a.py is fixed.", "update_todos", task_list.execute(_todos("completed", "pending")), 3),
        ("", "edit_file", "Edited notes.md", 3),
        ("I'll fix the loop now.", "edit_file", "Edited app.py", 3),
        ("Fixing the loop in app.py now.", "edit_file", "Edited app.py", 3),
        ("Two changes are needed:", "edit_file", "Edited app.py", 3),
        ("Fixed the loop in app.py.", "edit_file", "Error: no match", 3),
        ("The page lists three results.", "browser_click", "Clicked", 3),
        ("The parser fails on empty input.", "web_search", "Results", 3),
    ],
)
def test_a_thought_after_reply_and_record_is_not_nudged(
    executed, monkeypatch, reply, tool, result, requests
):
    monkeypatch.setattr(loop_mod, "execute_tool", lambda *a, **k: result)
    call = {"index": 0, "id": "c1", "function": {"name": tool, "arguments": "{}"}}
    transport = FakeTransport(
        [
            [
                _sse({"content": reply}),
                _sse({"tool_calls": [call]}),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"reasoning_content": "Nothing to add."}), _sse(finish = "stop"), _DONE],
            [_sse({"content": "ANSWER"}), _sse(finish = "stop"), _DONE],
        ]
    )
    lines = _run(transport, tools = [_tool(tool)], nudge_tool_calls = True)

    assert len(transport.requests) == requests
    assert ("ANSWER" in _visible_text(lines)) is (requests == 3)


def test_a_stalled_model_is_not_nudged_by_default(executed, monkeypatch):
    """The external loop must not invent a retry for an omitted opt-in flag."""
    # _NUDGE_DEFAULT is read at import.
    monkeypatch.setattr(passthrough_healing, "_NUDGE_DEFAULT", False)
    transport = FakeTransport(
        [
            [_sse({"content": "I'll search for that now."}), _sse(finish = "stop"), _DONE],
            [_sse({"content": "SHOULD NOT APPEAR"}), _sse(finish = "stop"), _DONE],
        ]
    )
    lines = _run(transport)

    assert executed == []
    assert len(transport.requests) == 1
    assert "SHOULD NOT APPEAR" not in _visible_text(lines)


def test_an_explicit_false_beats_a_process_default_of_on(executed, monkeypatch):
    """What chat-adapter.ts sends externally, and it must beat a default of on."""
    monkeypatch.setattr(passthrough_healing, "_NUDGE_DEFAULT", True)
    transport = FakeTransport(
        [
            [_sse({"content": "I'll search for that now."}), _sse(finish = "stop"), _DONE],
            [_sse({"content": "SHOULD NOT APPEAR"}), _sse(finish = "stop"), _DONE],
        ]
    )
    lines = _run(transport, nudge_tool_calls = False)

    assert executed == []
    assert len(transport.requests) == 1
    assert "SHOULD NOT APPEAR" not in _visible_text(lines)


def test_an_omitted_flag_still_follows_a_process_default_of_on(executed, monkeypatch):
    """Omission still follows the process default; if not, reconsider the explicit false."""
    monkeypatch.setattr(passthrough_healing, "_NUDGE_DEFAULT", True)
    transport = FakeTransport(
        [
            [_sse({"content": "I'll search for that now."}), _sse(finish = "stop"), _DONE],
            [
                _sse(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c1",
                                "function": {"name": "web_search", "arguments": "{}"},
                            }
                        ]
                    }
                ),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"content": "answer"}), _sse(finish = "stop"), _DONE],
        ]
    )
    _run(transport)

    assert [c["name"] for c in executed] == ["web_search"]
    assert len(transport.requests) == 3


def test_a_finished_answer_is_not_nudged(executed):
    """A real answer must never be re-prompted into calling a tool."""
    answer = (
        "The capital of France is Paris, which has been the seat of government "
        "since the tenth century and remains the largest city in the country."
    )
    transport = FakeTransport([[_sse({"content": answer}), _sse(finish = "stop"), _DONE]])
    _run(transport)

    assert executed == []
    assert len(transport.requests) == 1


def test_the_loop_terminates_against_an_endlessly_calling_model(executed):
    """A provider that always asks for a tool must still stop."""

    class Endless:
        heals_text_tool_calls = True

        def __init__(self):
            self.turns = 0

        def stream(self, *, messages, tools, tool_choice, cancel_event):
            self.turns += 1
            n = self.turns

            async def _gen():
                yield _sse(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": f"c{n}",
                                "function": {
                                    "name": "web_search",
                                    "arguments": json.dumps({"query": f"q{n}"}),
                                },
                            }
                        ]
                    }
                )
                yield _sse(finish = "tool_calls")
                yield _DONE

            return _gen()

    transport = Endless()
    _run(transport, max_calls = 3)

    assert len(executed) == 3
    assert transport.turns <= 5


def test_tool_stdout_streams_while_the_call_runs(executed, monkeypatch):
    """A long call must emit progress rather than going silent."""

    def _execute(
        name,
        arguments,
        output_callback = None,
        **kwargs,
    ):
        if output_callback:
            output_callback("partial line 1\n")
            output_callback("partial line 2\n")
        return "final"

    monkeypatch.setattr(loop_mod, "execute_tool", _execute)
    transport = _shared_setup_1()
    lines = _run(transport, tools = [PY])

    progress = [line for line in lines if line.startswith("data: ") and "partial line" in line]
    assert progress, "no live tool output reached the client"


def test_replayed_assistant_content_carries_no_markup(executed):
    """Markup must not go back to the provider: the call replays structurally."""
    transport = FakeTransport(
        [
            [
                _sse(
                    {
                        "content": 'Sure. <tool_call>{"name": "web_search", "arguments": {"query": "x"}}</tool_call>'
                    }
                ),
                _sse(finish = "stop"),
                _DONE,
            ],
            [_sse({"content": "ok"}), _sse(finish = "stop"), _DONE],
        ]
    )
    _run(transport)

    replayed = transport.requests[1]["messages"]
    assistant = [m for m in replayed if m.get("role") == "assistant"][-1]
    assert "<tool_call>" not in (assistant.get("content") or "")
    assert assistant.get("tool_calls")


def test_conversation_roles_stay_alternating_for_a_strict_server(executed):
    """A no-op only turn must not leave two user turns in a row."""
    transport = FakeTransport(
        [
            [
                _sse(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "c1",
                                "function": {"name": "not_a_tool", "arguments": "{}"},
                            }
                        ]
                    }
                ),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"content": "ok"}), _sse(finish = "stop"), _DONE],
        ]
    )
    _run(transport)

    roles = [m["role"] for m in transport.requests[1]["messages"]]
    assert all(not (a == "user" and b == "user") for a, b in zip(roles, roles[1:])), roles


def test_gemini_thought_signature_is_replayed_on_the_assistant_turn(executed):
    """Gemini 3 rejects a replayed functionCall lacking its thoughtSignature; keep it in the accumulator."""
    transport = FakeTransport(
        [
            [
                _sse(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_a",
                                "function": {"name": "web_search", "arguments": ""},
                                "extra_content": {"google": {"thought_signature": "SIG-A"}},
                            }
                        ]
                    }
                ),
                _sse({"tool_calls": [{"index": 0, "function": {"arguments": '{"query":"u"}'}}]}),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"content": "ok"}), _sse(finish = "stop"), _DONE],
        ],
        heals = False,
    )
    _run(transport)

    assistant = [m for m in transport.requests[1]["messages"] if m.get("role") == "assistant"][-1]
    call = assistant["tool_calls"][0]
    assert call["extra_content"] == {"google": {"thought_signature": "SIG-A"}}
    assert call["function"]["name"] == "web_search"
    assert json.loads(call["function"]["arguments"]) == {"query": "u"}


def test_gemini_part_replay_ledgers_accumulate_across_a_tool_turn(executed):
    transport = FakeTransport(
        [
            [
                _sse(
                    {
                        "reasoning_content": "signed thought",
                        "extra_content": {
                            "google": {
                                "thought": True,
                                "thought_signature": "SIG-T",
                                "thought_part": {
                                    "text": "signed thought",
                                    "thought_signature": "SIG-T",
                                },
                            }
                        },
                    }
                ),
                _sse(
                    {
                        "reasoning_content": " unsigned thought",
                        "extra_content": {
                            "google": {"thought_part": {"text": " unsigned thought"}}
                        },
                    }
                ),
                _sse(
                    {
                        "content": "answer ",
                        "extra_content": {"google": {"answer_part": {"text": "answer "}}},
                    }
                ),
                _sse(
                    {
                        "content": "tail",
                        "extra_content": {"google": {"answer_part": {"text": "tail"}}},
                    }
                ),
                _sse(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_a",
                                "function": {
                                    "name": "web_search",
                                    "arguments": '{"query":"u"}',
                                },
                            }
                        ]
                    }
                ),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"content": "ok"}), _sse(finish = "stop"), _DONE],
        ],
        heals = False,
    )
    transport.preserves_reasoning = True
    _run(transport)

    assistant = [
        message
        for message in transport.requests[1]["messages"]
        if message.get("role") == "assistant"
    ][-1]
    assert assistant["extra_content"]["google"]["thought_parts"] == [
        {"text": "signed thought", "thought_signature": "SIG-T"},
        {"text": " unsigned thought"},
    ]
    assert assistant["extra_content"]["google"]["answer_parts"] == [{"text": "answer tail"}]
    assert "thought_signature" not in assistant["extra_content"]["google"]


def _call_delta(index, call_id, name, arguments):
    return {
        "index": index,
        "id": call_id,
        "function": {"name": name, "arguments": arguments},
    }


def test_a_decoded_object_arguments_delta_reaches_the_tool(executed):
    """Object-valued argument deltas must reach the tool; a string-only accumulator ran it with {}."""
    transport = FakeTransport(
        [
            [
                _sse(
                    {"tool_calls": [_call_delta(0, "call_obj", "web_search", {"query": "value"})]}
                ),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"content": "done"}), _sse(finish = "stop"), _DONE],
        ],
        heals = False,
    )
    lines = _run(transport)

    assert [call["arguments"] for call in executed] == [{"query": "value"}]
    assert _events(lines, "tool_start")[0]["arguments"] == {"query": "value"}


def test_a_decoded_object_lands_where_its_string_spelling_would():
    """A decoded object must land where its string spelling would, or the dialects disagree."""
    streams = [
        (
            "one payload",
            [[_call_delta(0, "c1", "s", {"query": "v"})]],
            [[_call_delta(0, "c1", "s", '{"query":"v"}')]],
        ),
        (
            "an empty opening, then the rest as fragments",
            [
                [_call_delta(0, "c1", "s", {})],
                [{"index": 0, "function": {"arguments": '{"query":'}}],
                [{"index": 0, "function": {"arguments": '"v"}'}}],
            ],
            [
                [_call_delta(0, "c1", "s", "{}")],
                [{"index": 0, "function": {"arguments": '{"query":'}}],
                [{"index": 0, "function": {"arguments": '"v"}'}}],
            ],
        ),
        (
            "two snapshots under one id",
            [
                [_call_delta(0, "c1", "s", {"query": "a"})],
                [_call_delta(0, "c1", "s", {"query": "ab"})],
            ],
            [
                [_call_delta(0, "c1", "s", '{"query":"a"}')],
                [_call_delta(0, "c1", "s", '{"query":"ab"}')],
            ],
        ),
    ]

    def _shape(batches):
        turn = loop_mod._Turn(round = 1)
        for batch in batches:
            turn.merge_structured(batch)
        return [(c["function"]["name"], c["function"]["arguments"]) for c in turn.calls()]

    for label, as_object, as_string in streams:
        assert _shape(as_object) == _shape(as_string), label


def test_budget_exhausted_parallel_call_is_replayed_with_its_call(executed):
    """A refused parallel call's role=tool result needs its tool_calls entry, or providers reject it."""
    transport = FakeTransport(
        [
            [
                _sse(
                    {
                        "tool_calls": [
                            _call_delta(0, "call_a", "web_search", '{"query":"a"}'),
                            _call_delta(1, "call_b", "web_search", '{"query":"b"}'),
                        ]
                    }
                ),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"content": "done"}), _sse(finish = "stop"), _DONE],
        ],
        heals = False,
    )
    lines = _run(transport, max_calls = 1)

    assert [call["name"] for call in executed] == ["web_search"]
    replayed = transport.requests[1]["messages"]
    called_ids = {
        call["id"]
        for message in replayed
        if message.get("role") == "assistant"
        for call in message.get("tool_calls") or []
    }
    result_ids = {message["tool_call_id"] for message in replayed if message.get("role") == "tool"}
    assert result_ids == {"call_a", "call_b"}
    assert not result_ids - called_ids
    # Refused calls replay in OpenAI shape only; the parsed arguments dict stays in the loop.
    exhausted = [
        call
        for message in replayed
        if message.get("role") == "assistant"
        for call in message.get("tool_calls") or []
        if call["id"] == "call_b"
    ][0]
    assert set(exhausted) == {"id", "type", "function"}
    assert exhausted["function"]["name"] == "web_search"
    assert len(_events(lines, "tool_end")) == 2


@pytest.mark.parametrize("heals", [False, True])
@pytest.mark.parametrize(
    "fragment",
    [
        '{"query": "b',
        '{"query":' + "1" * 4301 + "}",
        "[" * 100_000,
        '{"query":NaN}',
    ],
    ids = ["cut-off", "digit-limit", "nesting-limit", "nan-constant"],
)
def test_budget_exhausted_call_replays_arguments_a_provider_will_parse(executed, heals, fragment):
    """llama-server parses every replayed tool_call's arguments, so an unparseable one 500s the next turn."""
    transport = FakeTransport(
        [
            [
                _sse(
                    {
                        "tool_calls": [
                            _call_delta(0, "call_a", "web_search", '{"query":"a"}'),
                            _call_delta(1, "call_b", "web_search", fragment),
                        ]
                    }
                ),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"content": "done"}), _sse(finish = "stop"), _DONE],
        ],
        heals = heals,
    )
    _run(transport, max_calls = 1)

    assert [call["name"] for call in executed] == ["web_search"]
    assert len(transport.requests) == 2
    replayed = transport.requests[1]["messages"]
    exhausted = [
        call
        for message in replayed
        if message.get("role") == "assistant"
        for call in message.get("tool_calls") or []
        if call["id"] == "call_b"
    ][0]
    json.loads(exhausted["function"]["arguments"], parse_constant = _reject_json_constant)


def test_unlimited_budget_runs_past_the_old_fixed_turn_cap(executed):
    """Unlimited means unlimited: the fruitless-turn guard already ends runs that execute nothing."""
    turns = [
        [
            _sse(
                {"tool_calls": [_call_delta(0, f"call_{n}", "web_search", f'{{"query":"q{n}"}}')]}
            ),
            _sse(finish = "tool_calls"),
            _DONE,
        ]
        for n in range(40)
    ]
    turns.append([_sse({"content": "done"}), _sse(finish = "stop"), _DONE])
    transport = FakeTransport(turns, heals = False)
    lines = _run(transport, max_calls = 9999)

    assert len(executed) == 40
    assert _visible_text(lines) == "done"


def test_a_skipped_duplicate_closes_the_card_the_provider_already_painted(executed):
    """A skipped duplicate must still emit its provider id, so the client can close its card."""
    repeat = [
        _sse({"tool_calls": [_call_delta(0, "call_a", "web_search", '{"query":"a"}')]}),
        _sse(finish = "tool_calls"),
        _DONE,
    ]
    transport = FakeTransport(
        [
            list(repeat),
            list(repeat),
            [_sse({"content": "done"}), _sse(finish = "stop"), _DONE],
        ],
        heals = False,
    )
    lines = _run(transport)

    assert len(executed) == 1
    ends = _events(lines, "tool_end")
    assert len(ends) == 2
    assert [end["tool_call_id"] for end in ends] == ["call_a", "call_a"]
    assert ends[1]["result"].startswith("Unsloth did not run this call")
    # Announce the card first: a second tool_end on a retired id is dropped by the client.
    starts = _events(lines, "tool_start")
    assert [start["tool_call_id"] for start in starts] == ["call_a", "call_a"]


def test_a_second_call_at_one_index_keeps_its_own_argument_fragments(executed):
    """Providers restart tool_calls index each round; route fragments by call id, not index."""
    transport = FakeTransport(
        [
            [
                _sse({"tool_calls": [_call_delta(0, "call_a", "web_search", '{"query":')]}),
                _sse({"tool_calls": [{"index": 0, "function": {"arguments": '"first"}'}}]}),
                _sse({"tool_calls": [_call_delta(0, "call_b", "web_search", '{"query":')]}),
                _sse({"tool_calls": [{"index": 0, "function": {"arguments": '"second"}'}}]}),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"content": "done"}), _sse(finish = "stop"), _DONE],
        ],
        heals = False,
    )
    _run(transport)

    assert [call["arguments"] for call in executed] == [{"query": "first"}, {"query": "second"}]


def test_a_fragment_naming_its_call_goes_back_to_that_call(executed):
    """A fragment naming its call must return to that call, not fork a third slot with truncated JSON."""
    transport = FakeTransport(
        [
            [
                _sse({"tool_calls": [_call_delta(0, "call_a", "web_search", '{"query":')]}),
                _sse({"tool_calls": [_call_delta(0, "call_b", "web_search", '{"query":')]}),
                _sse(
                    {
                        "tool_calls": [
                            {"index": 0, "id": "call_a", "function": {"arguments": '"first"}'}}
                        ]
                    }
                ),
                _sse(
                    {
                        "tool_calls": [
                            {"index": 0, "id": "call_b", "function": {"arguments": '"second"}'}}
                        ]
                    }
                ),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"content": "done"}), _sse(finish = "stop"), _DONE],
        ],
        heals = False,
    )
    _run(transport)

    assert [call["arguments"] for call in executed] == [{"query": "first"}, {"query": "second"}]


def _mcp_image_transport() -> FakeTransport:
    return FakeTransport(
        [
            [
                _sse(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_img",
                                "function": {
                                    "name": "mcp__fs__read_media_file",
                                    "arguments": '{"path":"cat.png"}',
                                },
                            }
                        ]
                    }
                ),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"content": "A tabby cat."}), _sse(finish = "stop"), _DONE],
        ]
    )


@pytest.fixture
def mcp_image_result(monkeypatch):
    import base64
    import io

    from PIL import Image

    from core.inference import mcp_images

    buffer = io.BytesIO()
    Image.new("RGB", (6, 6), (10, 120, 200)).save(buffer, format = "PNG")
    envelope = json.dumps(
        [{"data": base64.b64encode(buffer.getvalue()).decode(), "mimeType": "image/png"}]
    )
    monkeypatch.setattr(
        loop_mod,
        "execute_tool",
        lambda name, arguments, **kwargs: "[1 image returned]\n" + mcp_images.SENTINEL + envelope,
    )
    monkeypatch.setattr(loop_mod, "build_rag_autoinject", lambda *a, **k: None)
    monkeypatch.setattr(loop_mod, "is_high_risk_tool_call", lambda name, args: False)


def test_mcp_images_reach_a_vision_provider_as_their_own_user_turn(mcp_image_result):
    transport = _mcp_image_transport()

    _run(
        transport,
        tools = [_tool("mcp__fs__read_media_file")],
        supports_vision = True,
    )

    follow_up = transport.requests[1]["messages"]
    assert [message["role"] for message in follow_up[-3:]] == ["assistant", "tool", "user"]
    assert "__MCP_IMAGES__" not in follow_up[-2]["content"]
    assert follow_up[-1]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,")


def test_mcp_images_are_not_sent_to_a_text_only_provider(mcp_image_result):
    transport = _mcp_image_transport()

    _run(transport, tools = [_tool("mcp__fs__read_media_file")])

    follow_up = transport.requests[1]["messages"]
    assert follow_up[-1]["role"] == "tool"
    assert "__MCP_IMAGES__" not in follow_up[-1]["content"]


@pytest.mark.parametrize("preserve", [True, False])
def test_reasoning_replay_during_tool_rounds_is_opt_in(executed, preserve):
    transport = FakeTransport(
        [
            [
                _sse({"reasoning_content": "First "}),
                _sse({"reasoning_content": "thought."}),
                _sse(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "web_search",
                                    "arguments": '{"query":"unsloth"}',
                                },
                            }
                        ]
                    }
                ),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"content": "Done."}), _sse(finish = "stop"), _DONE],
        ]
    )
    transport.preserves_reasoning = preserve
    _run(transport)
    assistant = transport.requests[1]["messages"][-2]
    assert assistant.get("reasoning_content") == ("First thought." if preserve else None)
    assert assistant["tool_calls"][0]["function"]["name"] == "web_search"
    assert transport.requests[1]["messages"][-1]["role"] == "tool"


@pytest.mark.parametrize("field", ["reasoning", "reasoning_content"])
def test_preserved_thinking_before_a_tool_call_reaches_the_next_turn(executed, field):
    # vLLM 0.11+ streams thinking as `reasoning`, llama-server as `reasoning_content`.
    transport = FakeTransport(
        [
            [
                _sse({field: "look it up"}),
                _sse({"tool_calls": [_call_delta(0, "call_r", "web_search", '{"query":"u"}')]}),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"content": "ok"}), _sse(finish = "stop"), _DONE],
        ],
        heals = False,
    )
    transport.preserves_reasoning = True
    _run(transport)
    assistant = [
        message
        for message in transport.requests[1]["messages"]
        if message.get("role") == "assistant"
    ][-1]
    assert assistant["reasoning_content"] == "look it up"


def test_a_trailing_image_turn_takes_the_notice_as_a_text_part():
    from core.inference.studio_tool_loop import _append_user_turn

    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    conversation = [{"role": "user", "content": [{"type": "text", "text": "Screenshot:"}, image]}]
    _append_user_turn(conversation, "Stop now.")
    assert conversation == [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Screenshot:"},
                image,
                {"type": "text", "text": "\n\nStop now."},
            ],
        }
    ]


def test_mcp_match_follows_user_and_stays_callable_without_changing_prefix(monkeypatch, executed):
    from core.inference import tool_loop_controller as controller_mod
    from core.inference.tools import build_synthetic_search_exchange

    search = _tool("mcp_tool_search")
    ping = _tool("mcp__srv1__ping")
    name = ping["function"]["name"]
    monkeypatch.setattr(
        controller_mod, "_mcp_tool_specs", lambda names: {name: ping} if name in names else {}
    )
    exchange = build_synthetic_search_exchange(
        tool_name = "mcp_tool_search",
        call_prefix = "mcp_auto_",
        status_label = "Finding MCP tools",
        query = "ping",
        text = json.dumps(ping),
        sources = None,
    )
    exchange["names"] = [name]
    call = json.dumps({"name": name, "arguments": {"query": "ping"}})
    transport = FakeTransport(
        [
            [_sse({"content": f"<tool_call>{call}</tool_call>"}), _sse(finish = "stop"), _DONE],
            [_sse({"content": "pong"}), _sse(finish = "stop"), _DONE],
        ]
    )
    transport.grammar_tools = None
    messages = [{"role": "user", "content": "ping"}]
    lines = _run(transport, messages = messages, tools = [search], mcp_match_exchange = exchange)
    assert transport.grammar_tools == [search, ping]
    assert transport.requests[0]["messages"] == messages + exchange["messages"]
    assert [request["tools"] for request in transport.requests] == [[search], [search]]
    assert [c["name"] for c in executed] == [name]
    assert _events(lines, "tool_start")[0]["tool_name"] == "mcp_tool_search"


def test_an_mcp_search_that_finds_nothing_new_declares_the_found_tools(monkeypatch, executed):
    from core.inference import tool_loop_controller as controller_mod

    search = _tool("mcp_tool_search")
    ping, pong = _tool("mcp__srv1__ping"), _tool("mcp__srv1__pong")
    specs = {tool["function"]["name"]: tool for tool in (ping, pong)}
    found = iter([[ping], [pong], [ping]])
    monkeypatch.setattr(controller_mod, "_mcp_tool_search_specs", lambda result: next(found))
    monkeypatch.setattr(
        controller_mod, "_mcp_tool_specs", lambda names: {n: specs[n] for n in names if n in specs}
    )

    def ask(query):
        call = json.dumps({"name": "mcp_tool_search", "arguments": {"query": query}})
        return [_sse({"content": f"<tool_call>{call}</tool_call>"}), _sse(finish = "stop"), _DONE]

    done = [_sse({"content": "ok"}), _sse(finish = "stop"), _DONE]
    transport = FakeTransport([ask("ping"), ask("pong"), ask("send a ping"), done])
    exchange = {"names": ["mcp__srv1__ping"]}
    _run(transport, tools = [search], mcp_match_exchange = exchange)
    assert [r["tools"] for r in transport.requests] == [[search]] * 3 + [[search, ping, pong]]


def test_a_blank_reply_under_a_held_listing_declares_the_found_tools(monkeypatch, executed):
    from core.inference import tool_loop_controller as controller_mod

    name = "mcp__srv1__ping"
    search, ping = _tool("mcp_tool_search"), _tool(name)
    monkeypatch.setattr(controller_mod, "_mcp_tool_specs", lambda names: {name: ping})
    blank = [_sse({"reasoning_content": "I will ping."}), _sse(finish = "stop"), _DONE]
    call = json.dumps({"name": name, "arguments": {"query": "ping"}})
    calls = [_sse({"content": f"<tool_call>{call}</tool_call>"}), _sse(finish = "stop"), _DONE]
    done = [_sse({"content": "pong"}), _sse(finish = "stop"), _DONE]
    exchange = {"names": [name], "may_drop_calls": True}
    transport = FakeTransport([blank, calls, done])
    _run(transport, tools = [search], mcp_match_exchange = exchange)
    assert [r["tools"] for r in transport.requests] == [[search], [search, ping], [search, ping]]
    assert [c["name"] for c in executed] == [name]

    transport = FakeTransport([blank, blank, done])
    _run(transport, tools = [search], mcp_match_exchange = exchange)
    assert len(transport.requests) == 2

    for disabled in ({"tool_choice": "none"}, {"max_calls": 0}):
        transport = FakeTransport([blank, done])
        _run(transport, tools = [search], mcp_match_exchange = exchange, **disabled)
        assert [r["tools"] for r in transport.requests] == [None]


@pytest.mark.parametrize(
    "exchange",
    [{}, {"may_drop_calls": True}, {"names": ["mcp__srv1__ping"]}],
    ids = ["llama-cpp-no-match", "switch-no-match", "llama-cpp-match"],
)
def test_a_blank_reply_is_not_asked_again_elsewhere(monkeypatch, executed, exchange):
    from core.inference import tool_loop_controller as controller_mod

    ping = _tool("mcp__srv1__ping")
    monkeypatch.setattr(
        controller_mod, "_mcp_tool_specs", lambda names: {n: ping for n in names if "ping" in n}
    )
    blank = [_sse(finish = "stop"), _DONE]
    transport = FakeTransport([blank, blank, blank])
    _run(transport, tools = [_tool("mcp_tool_search")], mcp_match_exchange = exchange)
    assert len(transport.requests) == 1


def test_a_held_mcp_call_whose_text_was_lost_runs_once_the_tool_is_declared(monkeypatch, executed):
    from core.inference import tool_loop_controller as controller_mod

    name = "mcp__srv1__tag"
    search, tag = _tool("mcp_tool_search"), _tool(name)
    tag["function"]["parameters"] = {
        "type": "object",
        "properties": {"version": {"type": "string"}},
    }
    monkeypatch.setattr(
        controller_mod, "_mcp_tool_specs", lambda names: {name: tag} if names else {}
    )

    def call(version):
        function = {"name": name, "arguments": json.dumps({"version": version})}
        delta = {"tool_calls": [{"index": 0, "id": "c", "function": function}]}
        return [_sse(delta), _sse(finish = "tool_calls"), _DONE]

    done = [_sse({"content": "ok"}), _sse(finish = "stop"), _DONE]
    # A repeat before it counts as a fruitless round, and two of those end the reply.
    transport = FakeTransport([call("3.9"), call("3.9"), call(3.1), call("3.10"), done])
    _run(transport, tools = [search], mcp_match_exchange = {"names": [name]})
    assert [r["tools"] for r in transport.requests] == [[search]] * 3 + [[search, tag]] * 2
    assert "make the same call again" in json.dumps(transport.requests[3]["messages"])
    assert [c["arguments"] for c in executed] == [{"version": "3.9"}, {"version": "3.10"}]


@pytest.mark.parametrize(
    "tool_choice, costs_thinking, knowledge_base, injected",
    [
        ({"type": "function", "function": {"name": "web_search"}}, False, False, False),
        ("none", False, False, False),
        (None, True, False, False),
        (None, True, True, True),
    ],
)
def test_mcp_match_stays_out_where_it_does_not_help(
    monkeypatch, executed, tool_choice, costs_thinking, knowledge_base, injected
):
    found = {"events": [], "messages": [{"role": "tool", "content": "passage"}]}
    monkeypatch.setattr(
        loop_mod, "build_rag_autoinject", lambda *a, **k: found if knowledge_base else None
    )
    match = {"role": "tool", "content": "matches"}
    transport = FakeTransport([[_sse({"content": "ok"}), _sse(finish = "stop"), _DONE]])
    exchange = {"events": [], "messages": [match], "costs_thinking": costs_thinking}
    _run(transport, tool_choice = tool_choice, mcp_match_exchange = exchange)
    assert (match in transport.requests[0]["messages"]) is injected


def test_deferred_mcp_schema_reaches_external_transports(monkeypatch, executed):
    from core.inference import tool_loop_controller as controller_mod

    search = _tool("mcp_tool_search")
    ping = _tool("mcp__srv1__ping")
    monkeypatch.setattr(controller_mod, "_mcp_tool_search_specs", lambda args: [ping])
    monkeypatch.setattr(
        controller_mod, "_mcp_tool_specs", lambda names: {name: ping for name in names}
    )
    transport = FakeTransport(
        [
            [
                _sse(
                    {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "search",
                                "function": {
                                    "name": "mcp_tool_search",
                                    "arguments": '{"query":"ping"}',
                                },
                            }
                        ]
                    }
                ),
                _sse(finish = "tool_calls"),
                _DONE,
            ],
            [_sse({"content": "ready"}), _sse(finish = "stop"), _DONE],
        ]
    )
    _run(transport, tools = [search])
    assert transport.requests[1]["tools"] == [search, ping]


@pytest.mark.parametrize("arguments", [{}, {"query": "ping"}])
def test_a_searched_mcp_tool_called_as_text_is_healed(monkeypatch, executed, arguments):
    from core.inference import tool_loop_controller as controller_mod

    search = _tool("mcp_tool_search")
    ping = _tool("mcp__srv1__ping")
    monkeypatch.setattr(controller_mod, "_mcp_tool_search_specs", lambda args: [ping])
    monkeypatch.setattr(
        controller_mod, "_mcp_tool_specs", lambda names: {name: ping for name in names}
    )
    search_call = {
        "index": 0,
        "id": "search",
        "function": {"name": "mcp_tool_search", "arguments": '{"query":"ping"}'},
    }
    call = json.dumps({"name": "mcp__srv1__ping", "arguments": arguments})
    transport = FakeTransport(
        [
            [_sse({"tool_calls": [search_call]}), _sse(finish = "tool_calls"), _DONE],
            [_sse({"content": f"<tool_call>{call}</tool_call>"}), _sse(finish = "stop"), _DONE],
            [_sse({"content": "pong"}), _sse(finish = "stop"), _DONE],
        ]
    )
    _run(transport, tools = [search])
    expected = [("mcp_tool_search", {"query": "ping"})]
    if arguments:
        expected.append(("mcp__srv1__ping", arguments))
    assert [(c["name"], c["arguments"]) for c in executed] == expected


def test_each_python_call_runs_with_the_analysis_its_own_classification_made(executed, monkeypatch):
    """Auto mode screens the code once: each run gets the handoff its own approval check used."""
    from core.inference import tools as tools_mod

    classified: list = []

    def _is_high_risk(name, arguments):
        classified.append((arguments.get("code"), tools_mod._python_call_analyses.get()))
        return False

    monkeypatch.setattr(loop_mod, "is_high_risk_tool_call", _is_high_risk)
    calls = [
        {
            "index": i,
            "id": f"c{i}",
            "function": {"name": "python", "arguments": json.dumps({"code": f"print({i})"})},
        }
        for i in range(2)
    ]
    transport = FakeTransport(
        [
            [_sse({"tool_calls": calls}), _sse(finish = "tool_calls"), _DONE],
            [_sse({"content": "ok"}), _sse(finish = "stop"), _DONE],
        ]
    )
    _run(transport, tools = [PY], permission_mode = "auto", confirm_calls = True)

    assert [call["arguments"]["code"] for call in executed] == ["print(0)", "print(1)"]
    handed = [call["python_analyses"] for call in executed]
    assert all(isinstance(a, tools_mod.PythonCallAnalyses) for a in handed)
    assert handed[0] is not handed[1]
    assert [a for _code, a in classified] == handed


_SIGN = {"type": "object", "properties": {}, "required": []}
_SIGN = {"type": "function", "function": {"name": "answer_question", "parameters": _SIGN}}
_PICTURE = [_tool("generate_image"), _tool("edit_picture"), _SIGN]


def _sign_turn(said = ""):
    call = {"index": 0, "id": "c1", "function": {"name": "answer_question", "arguments": ""}}
    return [
        *([_sse({"content": said})] if said else []),
        _sse({"role": "assistant", "content": None, "tool_calls": [call]}),
        _sse({"tool_calls": [{"index": 0, "function": {"arguments": "{}"}}]}),
        _sse(finish = "tool_calls"),
        _DONE,
    ]


@pytest.mark.parametrize("others", [[], [WEB]])
@pytest.mark.parametrize("text_form", [False, True])
def test_a_question_about_a_photo_is_answered_and_shows_no_call(executed, others, text_form):
    first = _sign_turn()
    if text_form:
        call = '<tool_call>{"name": "answer_question", "arguments": {}}</tool_call>'
        first = [_sse({"content": call}), _sse(finish = "stop"), _DONE]
    transport = FakeTransport(
        [first, [_sse({"content": "Four boats."}), _sse(finish = "stop"), _DONE]]
    )
    withheld = []
    lines = _run(
        transport, tools = _PICTURE + others, on_withheld_tool_call = lambda: withheld.append(1)
    )
    assert executed == [] and _visible_text(lines) == "Four boats." and withheld
    assert "answer_question" not in "".join(lines) and not _events(lines, "tool_start")
    first, second = transport.requests
    assert first["messages"] == second["messages"]
    assert (second["tools"] or []) == others


@pytest.mark.parametrize(
    "said, rounds", [("Let me look at the photo.", 2), ("There are four boats here.", 1)]
)
def test_words_before_the_sign_stand_when_they_are_the_answer(executed, said, rounds):
    second = [_sse({"content": "Four boats."}), _sse(finish = "stop"), _DONE]
    transport = FakeTransport([_sign_turn(said), second])
    lines = _run(transport, tools = _PICTURE)
    assert len(transport.requests) == rounds
    assert _visible_text(lines) == (said if rounds == 1 else f"{said}\n\nFour boats.")
    assert '"finish_reason": "stop"' in "".join(lines) or '"finish_reason":"stop"' in "".join(lines)


def test_a_call_beside_the_sign_keeps_its_card(executed):
    both = [
        {"index": 0, "id": "c1", "function": {"name": "answer_question", "arguments": "{}"}},
        {"index": 1, "id": "c2", "function": {"name": "web_search", "arguments": '{"query": "a"}'}},
    ]
    first = [_sse({"tool_calls": both}), _sse(finish = "tool_calls"), _DONE]
    transport = FakeTransport([first, [_sse({"content": "ok"}), _sse(finish = "stop"), _DONE]])
    lines = _run(transport, tools = [*_PICTURE, WEB])
    assert [call["name"] for call in executed] == ["web_search"]
    assert '"c2"' in lines[0] and "answer_question" not in "".join(lines)
    assert "answer_question" not in json.dumps(transport.requests[1]["messages"])


_EXAMPLE = '<tool_call>{"name": "web_search", "arguments": {"query": "example"}}</tool_call>'


def _after_a_real_call(executed, *pieces):
    real = _call_delta(0, "c1", "web_search", '{"query": "real"}')
    turns = [
        [_sse({"tool_calls": [real]}), _sse(finish = "tool_calls"), _DONE],
        [*(_sse({"content": piece}) for piece in pieces), _sse(finish = "stop"), _DONE],
        [_sse({"content": "end"}), _sse(finish = "stop"), _DONE],
    ]
    lines = _run(FakeTransport(turns))
    return [call["arguments"]["query"] for call in executed], _visible_text(lines)


@pytest.mark.parametrize("size", [1, 7, 4096])
def test_an_example_in_the_text_of_a_server_with_real_calls_is_not_run(executed, size):
    """#27193: the reply explains the call markup."""
    text = f"The template writes {_EXAMPLE} for a call."
    pieces = [text[i : i + size] for i in range(0, len(text), size)]
    queries, visible = _after_a_real_call(executed, *pieces)
    assert queries == ["real"]
    assert text in visible


def test_a_call_that_ends_the_text_still_runs_after_real_calls(executed):
    second = _EXAMPLE.replace("example", "second")
    queries, visible = _after_a_real_call(executed, "Let me check. ", _EXAMPLE, "\n", second, "\n")
    assert queries == ["real", "example", "second"]
    assert "<tool_call>" not in visible


@pytest.mark.parametrize("size", [1, 7, 4096])
def test_only_the_call_that_ends_the_text_runs_when_an_example_comes_first(executed, size):
    text = f"It writes {_EXAMPLE} for a call. Now: {_EXAMPLE.replace('example', 'second')}"
    pieces = [text[i : i + size] for i in range(0, len(text), size)]
    queries, visible = _after_a_real_call(executed, *pieces)
    assert queries == ["real", "second"]
    assert f"It writes {_EXAMPLE} for a call. Now: " in visible


def test_a_call_split_across_chunks_after_an_example_still_runs(executed):
    second = _EXAMPLE.replace("example", "second")
    queries, _ = _after_a_real_call(
        executed, f"It writes {_EXAMPLE} here. {second[:6]}", second[6:]
    )
    assert queries == ["real", "second"]


@pytest.mark.parametrize("size", [1, 7, 4096])
def test_two_function_style_calls_still_run_after_real_calls(executed, size):
    call = "<tool_call>\n<function=web_search>\n<parameter=query>\n{}\n</parameter>\n</function>\n</tool_call>\n"
    text = call.format("one") + call.format("two")
    pieces = [text[i : i + size] for i in range(0, len(text), size)]
    queries, visible = _after_a_real_call(executed, *pieces)
    assert queries == ["real", "one", "two"]
    assert "<tool_call>" not in visible


def test_a_text_call_directly_before_a_real_call_still_runs(executed):
    turns = [
        [
            _sse({"tool_calls": [_call_delta(0, "c1", "web_search", '{"query": "real"}')]}),
            _sse(finish = "tool_calls"),
            _DONE,
        ],
        [
            _sse({"content": _EXAMPLE}),
            _sse({"tool_calls": [_call_delta(0, "c2", "web_search", '{"query": "next"}')]}),
            _sse(finish = "tool_calls"),
            _DONE,
        ],
        [_sse({"content": "end"}), _sse(finish = "stop"), _DONE],
    ]
    visible = _visible_text(_run(FakeTransport(turns)))
    assert sorted(call["arguments"]["query"] for call in executed) == ["example", "next", "real"]
    assert "<tool_call>" not in visible


@pytest.mark.parametrize("finish", ["length", "content_filter"])
def test_a_held_call_of_a_cut_reply_is_shown_and_not_run(executed, finish):
    turns = [
        [
            _sse({"tool_calls": [_call_delta(0, "c1", "web_search", '{"query": "real"}')]}),
            _sse(finish = "tool_calls"),
            _DONE,
        ],
        [_sse({"content": _EXAMPLE}), _sse(finish = finish), _DONE],
    ]
    visible = _visible_text(_run(FakeTransport(turns)))
    assert [call["arguments"]["query"] for call in executed] == ["real"]
    assert visible.count(_EXAMPLE) == 1
