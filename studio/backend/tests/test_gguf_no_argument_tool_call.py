# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""#21976: a structured GGUF call whose arguments stream as "" runs a no-argument tool with {}."""

from __future__ import annotations

import json

import pytest

from .test_gguf_client_tools_beside_studio_tools import _backend, _done, _sse


def _tool(name: str, parameters) -> dict:
    return {
        "type": "function",
        "function": {"name": name, "description": name, "parameters": parameters},
    }


CLOSED = {"type": "object", "additionalProperties": False, "properties": {}}
NO_SCHEMA = {"type": "object", "properties": {}}
OPTIONAL = {"type": "object", "properties": {"verbose": {"type": "boolean"}}}
REQUIRED = {
    "type": "object",
    "properties": {"prefix": {"type": "string"}},
    "required": ["prefix"],
}
REF = {"$ref": "#/definitions/args", "definitions": {"args": REQUIRED}}


def _bare_call(name: str, finish_reason: str | None = "tool_calls") -> list[str]:
    chunks = [
        _sse(
            {
                "tool_calls": [
                    {"index": 0, "id": "call_1", "type": "function", "function": {"name": name}}
                ]
            }
        )
    ]
    if finish_reason is not None:
        chunks.append(
            "data: "
            + json.dumps({"choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}]})
            + "\n"
        )
        chunks.append(_done())
    return chunks


def _run(
    monkeypatch,
    parameters,
    stream,
    *,
    heal = True,
):
    backend, _payloads = _backend(monkeypatch, [stream, [_sse({"content": "done"}), _done()]])
    seen: list = []

    def fake_execute_tool(name, arguments, **_kwargs):
        seen.append((name, dict(arguments)))
        return "ok"

    monkeypatch.setattr("core.inference.tools.execute_tool", fake_execute_tool)
    list(
        backend.generate_chat_completion_with_tools(
            messages = [{"role": "user", "content": "status?"}],
            tools = [_tool("mcp__studio__studio_status", parameters)],
            max_tool_iterations = 3,
            permission_mode = "off",
            auto_heal_tool_calls = heal,
        )
    )
    return seen


@pytest.mark.parametrize("heal", [True, False])
@pytest.mark.parametrize("parameters", [CLOSED, NO_SCHEMA, OPTIONAL, None])
def test_a_bare_name_call_runs_a_tool_that_needs_no_arguments_with_an_empty_object(
    monkeypatch, parameters, heal
):
    seen = _run(monkeypatch, parameters, _bare_call("mcp__studio__studio_status"), heal = heal)
    assert seen == [("mcp__studio__studio_status", {})]


@pytest.mark.parametrize("parameters", [REQUIRED, REF])
def test_a_bare_name_call_to_a_tool_with_required_arguments_is_unchanged(monkeypatch, parameters):
    seen = _run(monkeypatch, parameters, _bare_call("mcp__studio__studio_status"), heal = False)
    assert seen == [("mcp__studio__studio_status", {"raw": ""})]


def test_a_stream_cut_before_a_finish_reason_is_not_normalized(monkeypatch):
    seen = _run(monkeypatch, CLOSED, _bare_call("mcp__studio__studio_status", None), heal = False)
    assert seen == [("mcp__studio__studio_status", {"raw": ""})]


@pytest.mark.parametrize("parameters, expected", [(CLOSED, "{}"), (REQUIRED, "")])
def test_a_deferred_mcp_tool_is_judged_by_its_own_schema(monkeypatch, parameters, expected):
    import core.inference.tool_loop_controller as controller_module

    spec = _tool("mcp__srv__status", parameters)
    monkeypatch.setattr(controller_module, "_mcp_tool_spec", lambda name: spec)
    controller = controller_module.ToolLoopController(tools = [_tool("mcp_tool_search", CLOSED)])
    calls = [{"id": "c1", "function": {"name": "mcp__srv__status", "arguments": ""}}]
    controller.fill_empty_arguments(calls)
    assert calls[0]["function"]["arguments"] == expected
