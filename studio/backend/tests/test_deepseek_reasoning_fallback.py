# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present The Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""DeepSeek answers 400 to a replayed tool call without reasoning_content; an empty string passes."""

import asyncio
import json
import threading
from types import SimpleNamespace

import httpx
import pytest

from core.inference import external_provider as ep_mod
from core.inference import studio_tool_loop as loop_mod
from core.inference.external_provider import ExternalProviderClient
from core.inference.external_tool_transport import OAICompatTransport
from core.inference.studio_tool_loop import ToolLoopPolicy, ToolLoopRun, stream_with_studio_tools

DEEPSEEK_URL = "https://api.deepseek.com/v1"
USER_KEY = "sk-test-harness"
REFUSAL = "The `reasoning_content` in the thinking mode must be passed back to the API."
CALL = {"id": "call_1", "type": "function", "function": {"name": "echo", "arguments": "{}"}}


def _sse(delta, finish = None) -> bytes:
    choice = {"index": 0, "delta": delta, "finish_reason": finish}
    return f"data: {json.dumps({'choices': [choice]})}\n\n".encode()


ANSWER = _sse({"content": "ok"}) + _sse({}, "stop")


@pytest.fixture()
def deepseek(monkeypatch):
    """Enforces DeepSeek's rule and records each chat body; `turns` are the replies, then ANSWER."""
    bodies, turns = [], []

    def handler(request: httpx.Request) -> httpx.Response:
        if not request.url.path.endswith("/chat/completions"):
            return httpx.Response(404)
        body = json.loads(request.content)
        bodies.append(body)
        if any(
            m.get("tool_calls") and not isinstance(m.get("reasoning_content"), str)
            for m in body["messages"]
        ):
            return httpx.Response(400, json = {"error": {"message": REFUSAL}})
        return httpx.Response(
            200,
            content = (turns.pop(0) if turns else ANSWER) + b"data: [DONE]\n\n",
            headers = {"content-type": "text/event-stream"},
        )

    monkeypatch.setattr(
        ep_mod, "_http_client", httpx.AsyncClient(transport = httpx.MockTransport(handler))
    )
    return SimpleNamespace(bodies = bodies, turns = turns)


def _assistants(body):
    return [m for m in body["messages"] if m["role"] == "assistant"]


@pytest.mark.parametrize(
    "provider, base_url, filled",
    [
        ("deepseek", DEEPSEEK_URL, True),
        ("custom", DEEPSEEK_URL, True),
        ("custom", "http://127.0.0.1:1234/v1", False),
        ("mistral", "https://api.mistral.ai/v1", False),
        ("minimax", "https://api.minimax.io/v1", False),
        ("llama_cpp", "http://127.0.0.1:8080/v1", False),
    ],
)
def test_only_deepseek_tool_turns_without_reasoning_are_filled(
    deepseek, provider, base_url, filled
):
    result = {"role": "tool", "tool_call_id": "call_1", "content": "hi"}
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Noted."},
        {"role": "user", "content": "echo"},
        {"role": "assistant", "content": "", "tool_calls": [CALL]},
        result,
        {"role": "assistant", "content": "", "tool_calls": [CALL], "reasoning_content": "why"},
        result,
    ]
    given = json.loads(json.dumps(messages))
    client = ExternalProviderClient(provider_type = provider, base_url = base_url, api_key = "k")

    async def run():
        async for _ in client.stream_chat_completion(messages = messages, model = "deepseek-flash"):
            pass

    asyncio.run(run())
    expected = json.loads(json.dumps(given))
    if filled:
        expected[3]["reasoning_content"] = ""
    assert deepseek.bodies[0]["messages"] == expected
    assert messages == given


def test_studio_tool_round_without_reasoning_reaches_the_answer(deepseek, monkeypatch):
    call = {"index": 0, **CALL, "function": {"name": "web_search", "arguments": '{"query":"x"}'}}
    deepseek.turns.append(_sse({"tool_calls": [call]}) + _sse({}, "tool_calls"))
    monkeypatch.setattr(loop_mod, "execute_tool", lambda name, arguments, **kwargs: "result x")
    monkeypatch.setattr(loop_mod, "build_rag_autoinject", lambda *a, **k: None)
    client = ExternalProviderClient(provider_type = "deepseek", base_url = DEEPSEEK_URL, api_key = "k")
    tool = {
        "type": "function",
        "function": {
            "name": "web_search",
            "parameters": {"type": "object", "properties": {"query": {"type": "string"}}},
        },
    }

    async def run():
        return [
            line
            async for line in stream_with_studio_tools(
                OAICompatTransport(client, model = "deepseek-flash"),
                run = ToolLoopRun(
                    messages = [{"role": "user", "content": "find x"}],
                    session_id = "s1",
                    thread_id = "t1",
                    tool_choice = None,
                    supports_vision = False,
                ),
                policy = ToolLoopPolicy(
                    tools = [tool],
                    max_calls = 25,
                    timeout = 300,
                    permission_mode = "off",
                    confirm_calls = False,
                    bypass_permissions = False,
                    rag_scope = None,
                ),
                cancel_event = threading.Event(),
            )
        ]

    lines = "".join(asyncio.run(run()))
    assert REFUSAL not in lines and '"ok"' in lines
    assert [m["reasoning_content"] for m in _assistants(deepseek.bodies[1])] == [""]


@pytest.fixture()
def v1(monkeypatch, deepseek):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import auth.authentication as authentication
    import routes.inference as inf
    from utils.api_errors import install_api_error_handlers

    provider = {
        "provider_type": "deepseek",
        "base_url": DEEPSEEK_URL,
        "api_type": "chat_completions",
        "display_name": "DeepSeek",
        "is_enabled": True,
        "reasoning_config": None,
    }
    monkeypatch.setattr(inf.providers_db, "get_provider", lambda pid: {"id": pid, **provider})
    monkeypatch.setattr(inf, "resolve_provider_api_key_or_400", lambda *a, **k: "saved-key")
    monkeypatch.setattr(inf.auth_storage, "is_internal_api_key", lambda raw: False)
    monkeypatch.setattr(
        inf.auth_storage,
        "validate_api_key_account",
        lambda raw, touch = True: (
            ({"role": "owner", "key_name": "harness"}, "s") if raw == USER_KEY else None
        ),
    )
    monkeypatch.setattr(authentication, "request_admitted_without_credential", lambda r: False)
    app = FastAPI()
    app.include_router(inf.router, prefix = "/v1")
    install_api_error_handlers(app)
    app.dependency_overrides[inf.get_current_subject] = lambda: "owner"
    return TestClient(app, headers = {"Authorization": f"Bearer {USER_KEY}"})


@pytest.mark.parametrize("thinking", [None, "", "real thought"])
def test_messages_route_replays_a_tool_turn(v1, deepseek, thinking):
    blocks = [{"type": "tool_use", "id": "toolu_01", "name": "echo", "input": {}}]
    if thinking is not None:
        blocks.insert(0, {"type": "thinking", "thinking": thinking, "signature": ""})
    result = {"type": "tool_result", "tool_use_id": "toolu_01", "content": "hi"}
    resp = v1.post(
        "/v1/messages",
        json = {
            "model": "external::c1::deepseek-flash",
            "max_tokens": 64,
            "stream": True,
            "tools": [{"name": "echo", "input_schema": {"type": "object", "properties": {}}}],
            "messages": [
                {"role": "user", "content": "echo"},
                {"role": "assistant", "content": blocks},
                {"role": "user", "content": [result]},
            ],
        },
    )
    assert resp.status_code == 200 and "message_stop" in resp.text, resp.text
    assert [m["reasoning_content"] for m in _assistants(deepseek.bodies[-1])] == [thinking or ""]


@pytest.mark.parametrize("stream", [True, False])
def test_chat_completions_route_replays_a_tool_turn(v1, deepseek, stream):
    resp = v1.post(
        "/v1/chat/completions",
        json = {
            "model": "external::c1::deepseek-flash",
            "stream": stream,
            "tools": [{"type": "function", "function": {"name": "echo", "parameters": {}}}],
            "messages": [
                {"role": "user", "content": "echo"},
                {"role": "assistant", "content": None, "tool_calls": [CALL]},
                {"role": "tool", "tool_call_id": "call_1", "content": "hi"},
            ],
        },
    )
    assert resp.status_code == 200 and REFUSAL not in resp.text, resp.text
    assert [m["reasoning_content"] for m in _assistants(deepseek.bodies[-1])] == [""]
