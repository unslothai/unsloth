# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present The Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Regression tests for the DeepSeek reasoning_content fallback in _build_external_messages.

Run against the patched backend copy first, then against the installed backend.
No cloud calls: the external client is faked.
"""

import json

import pytest

USER_KEY = "sk-test-harness"
TOOL = {
    "name": "echo",
    "description": "Return the text it is given",
    "input_schema": {"type": "object", "properties": {"text": {"type": "string"}}},
}
TC = [
    {
        "id": "call_1",
        "type": "function",
        "function": {"name": "echo", "arguments": '{"text": "hi"}'},
    }
]


class RecordingClient:
    calls: list = []

    def __init__(self, **kwargs):
        RecordingClient.calls.append({"ctor": kwargs})

    async def ask_ahead(self, model, **questions):
        return None

    def stream_chat_completion(self, **kwargs):
        RecordingClient.calls[-1]["stream"] = kwargs

        async def gen():
            yield "data: " + json.dumps({"choices": [{"index": 0, "delta": {"content": "ok"}}]})
            yield "data: " + json.dumps(
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            )
            yield "data: [DONE]"

        return gen()

    async def served_context_window(self, model):
        return None

    async def served_chat_template(self, model):
        return None

    async def served_engine(self, model):
        return None, None

    async def close(self):
        return None


class NoLocalBackend:
    def __getattr__(self, name):
        raise AssertionError(f"local GGUF touched ({name})")


def _msgs(history):
    from models.inference import ChatMessage
    return [ChatMessage(**m) for m in history]


def _build(
    provider_type,
    base_url = None,
    api_type = None,
    model = None,
    **kw,
):
    import routes.inference as inf
    history = kw.pop("history")
    return inf._build_external_messages(
        _msgs(history),
        False,
        provider_type = provider_type,
        base_url = base_url,
        api_type = api_type,
        model = model,
        **kw,
    )


HISTORY_NO_REASONING = [
    {"role": "user", "content": "please echo hi"},
    {"role": "assistant", "content": None, "tool_calls": TC},
    {"role": "tool", "tool_call_id": "call_1", "content": "hi"},
]


# 1. DeepSeek tool-call turn without reasoning gets an explicit empty string.
def test_deepseek_tool_turn_without_reasoning_gets_empty_string():
    out = _build("deepseek", "https://api.deepseek.com/v1", history = HISTORY_NO_REASONING)
    assistant = [m for m in out if m["role"] == "assistant"][0]
    assert assistant["reasoning_content"] == ""
    assert "reasoning_content" in assistant
    # the tool result stays untouched
    assert "reasoning_content" not in [m for m in out if m["role"] == "tool"][0]


# 2. Existing non-empty reasoning is preserved exactly.
def test_deepseek_preserves_existing_reasoning_exactly():
    history = [
        {"role": "user", "content": "please echo hi"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": TC,
            "reasoning_content": "the exact original reasoning",
        },
        {"role": "tool", "tool_call_id": "call_1", "content": "hi"},
    ]
    out = _build("deepseek", "https://api.deepseek.com/v1", history = history)
    assistant = [m for m in out if m["role"] == "assistant"][0]
    assert assistant["reasoning_content"] == "the exact original reasoning"


# 3. Assistant messages without tool calls never get the field.
def test_deepseek_plain_assistant_turn_gets_nothing():
    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "Noted."},
        {"role": "user", "content": "please echo hi"},
    ]
    out = _build("deepseek", "https://api.deepseek.com/v1", history = history)
    assistant = [m for m in out if m["role"] == "assistant"][0]
    assert "reasoning_content" not in assistant


# 4. Other providers are unchanged.
@pytest.mark.parametrize(
    "provider_type,base_url,model",
    [
        ("llama_cpp", None, None),
        ("gemini", "https://generativelanguage.googleapis.com/v1beta", None),
        ("anthropic", None, None),
        ("minimax", None, None),
        ("kimi", None, "kimi-k3"),
        ("openai", None, None),
        ("mistral", None, None),
        ("custom", "http://127.0.0.1:1234/v1", None),
    ],
)
def test_other_providers_unchanged(provider_type, base_url, model):
    out = _build(provider_type, base_url, model = model, history = HISTORY_NO_REASONING)
    assistant = [m for m in out if m["role"] == "assistant"][0]
    assert "reasoning_content" not in assistant


# 4b. A custom provider pointed at api.deepseek.com counts as DeepSeek.
def test_custom_provider_on_deepseek_host_gets_empty_string():
    out = _build("custom", "https://api.deepseek.com/v1", history = HISTORY_NO_REASONING)
    assistant = [m for m in out if m["role"] == "assistant"][0]
    assert assistant["reasoning_content"] == ""


@pytest.fixture()
def v1(monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import auth.authentication as authentication
    import routes.inference as inf
    from auth.authentication import get_current_subject
    from utils.api_errors import install_api_error_handlers

    RecordingClient.calls = []
    inf._CONNECTION_TOOL_EXTRAS.clear()
    monkeypatch.setattr(
        inf.providers_db,
        "get_provider",
        lambda pid: {
            "id": pid,
            "provider_type": "deepseek",
            "base_url": "https://api.deepseek.com/v1",
            "api_type": "chat_completions",
            "display_name": "DeepSeek",
            "is_enabled": True,
            "reasoning_config": None,
        },
    )
    monkeypatch.setattr(inf, "resolve_provider_api_key_or_400", lambda *a, **k: "saved-key")
    monkeypatch.setattr(inf, "ExternalProviderClient", RecordingClient)
    monkeypatch.setattr(inf, "get_llama_cpp_backend", lambda: NoLocalBackend())
    monkeypatch.setattr(inf, "current_date_prompt_line", lambda **_kwargs: "")
    monkeypatch.setattr(inf.auth_storage, "is_internal_api_key", lambda raw: False)
    monkeypatch.setattr(
        inf.auth_storage,
        "validate_api_key_account",
        lambda raw, touch = True: {USER_KEY: ({"role": "owner", "key_name": "harness"}, "s")}.get(
            raw
        ),
    )
    monkeypatch.setattr(authentication, "request_admitted_without_credential", lambda r: False)

    app = FastAPI()
    app.include_router(inf.router, prefix = "/v1")
    install_api_error_handlers(app)
    app.dependency_overrides[get_current_subject] = lambda: "owner"
    client = TestClient(app)
    client.headers["Authorization"] = f"Bearer {USER_KEY}"
    return client


# 5 + 6. Both API routes: a replayed tool turn without thinking no longer errors and
# carries reasoning_content == "" on the DeepSeek payload.
def _anthropic_history():
    return [
        {"role": "user", "content": "please echo hi"},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "toolu_01", "name": "echo", "input": {"text": "hi"}},
            ],
        },
        {
            "role": "user",
            "content": [{"type": "tool_result", "tool_use_id": "toolu_01", "content": "hi"}],
        },
    ]


def test_anthropic_route_sends_empty_reasoning_content(v1):
    body = {
        "model": "external::c1::deepseek-flash",
        "max_tokens": 64,
        "stream": True,
        "tools": [TOOL],
        "messages": _anthropic_history(),
    }
    resp = v1.post("/v1/messages", json = body)
    assert resp.status_code == 200, resp.text
    assert "reasoning_content" not in resp.text  # no provider error in the stream
    sent = RecordingClient.calls[-1]["stream"]
    assistant = [m for m in sent["messages"] if m["role"] == "assistant"][0]
    assert assistant["reasoning_content"] == ""


def test_chat_completions_route_sends_empty_reasoning_content(v1):
    body = {
        "model": "external::c1::deepseek-flash",
        "max_tokens": 64,
        "stream": True,
        "tools": [TOOL],
        "messages": [
            {"role": "user", "content": "please echo hi"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "echo", "arguments": '{"text": "hi"}'},
                    },
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "hi"},
        ],
    }
    resp = v1.post("/v1/chat/completions", json = body)
    assert resp.status_code == 200, resp.text
    sent = RecordingClient.calls[-1]["stream"]
    assistant = [m for m in sent["messages"] if m["role"] == "assistant"][0]
    assert assistant["reasoning_content"] == ""


def test_anthropic_route_with_reasoning_is_unchanged(v1):
    history = _anthropic_history()
    history[1]["content"].insert(
        0, {"type": "thinking", "thinking": "real thought", "signature": ""}
    )
    body = {
        "model": "external::c1::deepseek-flash",
        "max_tokens": 64,
        "stream": True,
        "tools": [TOOL],
        "messages": history,
    }
    resp = v1.post("/v1/messages", json = body)
    assert resp.status_code == 200, resp.text
    sent = RecordingClient.calls[-1]["stream"]
    assistant = [m for m in sent["messages"] if m["role"] == "assistant"][0]
    assert assistant["reasoning_content"] == "real thought"
