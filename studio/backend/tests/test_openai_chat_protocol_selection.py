# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""One resolved wire protocol per connection: OpenAI presets route to Responses only on
managed cloud hosts or an explicit opt-in, and chat messages/reasoning/usage follow that
same decision."""

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from core.inference import external_provider as ep
from core.inference.external_provider import ExternalProviderClient
from models.inference import ChatCompletionRequest, ChatMessage
from routes.inference import _build_external_messages


def _client(
    provider_type: str,
    base_url: str,
    api_type: str = "chat_completions",
    **kwargs,
):
    return ExternalProviderClient(
        provider_type = provider_type,
        base_url = base_url,
        api_key = "sk-test",
        api_type = api_type,
        **kwargs,
    )


def _exchange(
    provider_type: str,
    base_url: str,
    api_type: str = "chat_completions",
    *,
    client_kwargs: dict | None = None,
    messages: list | None = None,
    **kwargs,
):
    """Run one streamed turn and return the outgoing URL path and JSON body."""
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content.decode("utf-8"))
        if request.url.path.endswith("/responses"):
            content = (
                b"event: response.completed\n"
                b'data: {"type":"response.completed","response":{"output":[],'
                b'"usage":{"input_tokens":0,"output_tokens":0}}}\n\n'
            )
        else:
            content = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n'
        return httpx.Response(200, content = content, headers = {"content-type": "text/event-stream"})

    async def run() -> None:
        transport = httpx.AsyncClient(transport = httpx.MockTransport(handler))
        client = _client(provider_type, base_url, api_type, **(client_kwargs or {}))
        previous = ep._http_client
        ep._http_client = transport
        try:
            async for _ in client.stream_chat_completion(
                messages = messages or [{"role": "user", "content": "hi"}], model = "m", **kwargs
            ):
                pass
        finally:
            await client.close()
            await transport.aclose()
            ep._http_client = previous

    asyncio.run(run())
    return captured


@pytest.mark.parametrize(
    "provider_type,base_url,api_type,expected",
    [
        # Managed cloud keeps Responses even though the saved default is chat.
        ("openai", "https://api.openai.com/v1", "chat_completions", "responses"),
        ("openai", "https://my.openai.azure.com/openai/v1", "chat_completions", "responses"),
        # Self-hosted OpenAI preset defaults to the Chat Completions shim it actually serves.
        ("openai", "http://127.0.0.1:8090/v1", "chat_completions", "chat_completions"),
        # An explicit Responses gateway keeps its opt-in.
        ("openai", "http://127.0.0.1:8090/v1", "responses", "responses"),
        ("openai", "https://gateway.example/v1", "responses", "responses"),
        # Other native presets are not affected by the OpenAI opt-in.
        ("vllm", "http://127.0.0.1:8000/v1", "chat_completions", "chat_completions"),
        ("azure", "https://my.openai.azure.com/openai/v1", "chat_completions", "chat_completions"),
        ("custom", "https://gateway.example/v1", "responses", "responses"),
        ("custom", "https://gateway.example/v1", "chat_completions", "chat_completions"),
    ],
)
def test_effective_api_type(provider_type, base_url, api_type, expected):
    client = _client(provider_type, base_url, api_type)
    try:
        assert client.api_type == expected
    finally:
        asyncio.run(client.close())


def test_saved_openai_responses_opt_in_survives_the_configuration_pipeline(tmp_path, monkeypatch):
    from models.providers import ProviderCreate
    from storage import providers_db

    monkeypatch.setattr(providers_db, "studio_db_path", lambda: tmp_path / "studio.db")
    providers_db.reset_schema_state_for_tests()
    payload = ProviderCreate(
        provider_type = "openai",
        display_name = "Gateway",
        base_url = "http://127.0.0.1:8090/v1",
        api_type = "responses",
    )
    providers_db.create_provider(id = "gateway", **payload.model_dump(exclude = {"encrypted_api_key"}))
    config = providers_db.get_provider("gateway")

    client = _client(config["provider_type"], config["base_url"], config["api_type"])
    try:
        assert client.api_type == "responses"
    finally:
        asyncio.run(client.close())
    providers_db.reset_schema_state_for_tests()


def test_explicit_responses_on_self_hosted_openai_hits_responses_endpoint():
    captured = _exchange("openai", "http://127.0.0.1:8090/v1", "responses")
    assert captured["path"] == "/v1/responses"
    assert "messages" not in captured["body"]


def test_self_hosted_openai_default_hits_chat_completions_endpoint():
    captured = _exchange("openai", "http://127.0.0.1:8090/v1")
    assert captured["path"] == "/v1/chat/completions"


def _assistant_with_reasoning_part() -> ChatMessage:
    return ChatMessage(
        role = "assistant",
        content = [
            {"type": "text", "text": "checking"},
            {"type": "reasoning", "id": "rs_1", "summary": []},
        ],
        tool_calls = [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "lookup", "arguments": "{}"},
            }
        ],
    )


def _user_with_document() -> ChatMessage:
    return ChatMessage(
        role = "user",
        content = [
            {"type": "text", "text": "summarise"},
            {
                "type": "input_document",
                "file_data": "data:application/pdf;base64,AA==",
                "filename": "paper.pdf",
            },
        ],
    )


def test_chat_completions_drops_native_responses_parts_and_documents():
    built = _build_external_messages(
        [_assistant_with_reasoning_part()],
        supports_vision = True,
        provider_type = "openai",
        base_url = "http://127.0.0.1:8090/v1",
        api_type = "chat_completions",
    )
    parts = built[0]["content"]
    assert [part["type"] for part in parts] == ["text"]
    assert built[0]["tool_calls"][0]["id"] == "call_1"

    document = _build_external_messages(
        [_user_with_document()],
        supports_vision = True,
        provider_type = "openai",
        base_url = "http://127.0.0.1:8090/v1",
        api_type = "chat_completions",
    )
    assert [part["type"] for part in document[0]["content"]] == ["text"]


def test_the_wire_body_follows_the_resolved_protocol():
    built = _build_external_messages(
        [
            _assistant_with_reasoning_part(),
            ChatMessage(role = "tool", tool_call_id = "call_1", content = "result"),
            _user_with_document(),
        ],
        supports_vision = True,
        provider_type = "openai",
        base_url = "http://127.0.0.1:8090/v1",
        api_type = "chat_completions",
    )
    captured = _exchange(
        "openai",
        "http://127.0.0.1:8090/v1",
        messages = built,
        reasoning_effort = "high",
    )
    assert captured["path"] == "/v1/chat/completions"
    wire = json.dumps(captured["body"]["messages"])
    assert '"reasoning"' not in wire
    assert '"input_document"' not in wire
    assert "extra_content" not in wire
    assert captured["body"]["messages"][0]["tool_calls"][0]["id"] == "call_1"
    assert captured["body"]["messages"][1]["tool_call_id"] == "call_1"
    assert captured["body"]["reasoning_effort"] == "high"
    assert captured["body"]["stream_options"] == {"include_usage": True}


def test_openai_chat_rejects_documents_instead_of_dropping_them():
    from fastapi import HTTPException
    from routes import inference

    payload = ChatCompletionRequest(
        messages = [_user_with_document()],
        stream = False,
        provider_type = "openai",
        provider_base_url = "http://127.0.0.1:8090/v1",
        external_model = "qwen4",
    )
    request = SimpleNamespace(
        headers = {},
        state = SimpleNamespace(skip_api_monitor = True),
        url = SimpleNamespace(path = "/v1/chat/completions"),
        method = "POST",
        is_disconnected = lambda: asyncio.sleep(0, result = False),
    )
    with pytest.raises(HTTPException) as exc:
        asyncio.run(inference._proxy_to_external_provider(payload, request))
    assert exc.value.status_code == 400
    assert "cannot carry document parts" in exc.value.detail


def test_responses_keeps_native_openai_parts_and_documents():
    cloud = _build_external_messages(
        [_assistant_with_reasoning_part()],
        supports_vision = True,
        provider_type = "openai",
        base_url = "https://api.openai.com/v1",
        api_type = "chat_completions",
    )
    assert [part["type"] for part in cloud[0]["content"]] == ["text", "reasoning"]

    opt_in = _build_external_messages(
        [_user_with_document()],
        supports_vision = True,
        provider_type = "openai",
        base_url = "http://127.0.0.1:8090/v1",
        api_type = "responses",
    )
    assert [part["type"] for part in opt_in[0]["content"]] == ["text", "input_document"]


def test_chat_completions_drops_responses_reasoning_extra_content():
    message = ChatMessage(
        role = "assistant",
        content = "done",
        tool_calls = [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "lookup", "arguments": "{}"},
            }
        ],
        extra_content = {
            "openai_responses_reasoning": [{"type": "reasoning", "id": "rs_1"}],
            "google": {"x": 1},
        },
    )
    built = _build_external_messages(
        [message],
        supports_vision = False,
        provider_type = "openai",
        base_url = "http://127.0.0.1:8090/v1",
        api_type = "chat_completions",
    )
    assert "extra_content" not in built[0]


@pytest.mark.parametrize(
    "kwargs,expected",
    [
        ({"reasoning_effort": "high"}, "high"),
        ({"reasoning_effort": "low"}, "low"),
        ({"enable_thinking": False}, "none"),
        ({"reasoning_effort": "none"}, "none"),
        # Not a level the standard field defines; send the server default rather than a 400.
        ({"reasoning_effort": "bogus"}, None),
    ],
)
def test_chat_completions_forwards_supported_reasoning_controls(kwargs, expected):
    body = _exchange("openai", "http://127.0.0.1:8090/v1", **kwargs)["body"]
    if expected is None:
        assert "reasoning_effort" not in body
    else:
        assert body["reasoning_effort"] == expected


def test_chat_completions_leaves_default_reasoning_alone():
    body = _exchange("openai", "http://127.0.0.1:8090/v1")["body"]
    assert "reasoning_effort" not in body
    # enable_thinking=True without an effort is the server default, not a field to invent.
    body = _exchange("openai", "http://127.0.0.1:8090/v1", enable_thinking = True)["body"]
    assert "reasoning_effort" not in body


def test_chat_completions_requests_streamed_usage():
    body = _exchange("openai", "http://127.0.0.1:8090/v1")["body"]
    assert body["stream_options"] == {"include_usage": True}


def test_unsupported_reasoning_control_surfaces_the_upstream_error():
    lines: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json = {"error": {"message": "unknown field reasoning_effort"}})

    async def run() -> None:
        transport = httpx.AsyncClient(transport = httpx.MockTransport(handler))
        client = _client("openai", "http://127.0.0.1:8090/v1")
        previous = ep._http_client
        ep._http_client = transport
        try:
            async for line in client.stream_chat_completion(
                messages = [{"role": "user", "content": "hi"}],
                model = "m",
                reasoning_effort = "high",
            ):
                lines.append(line)
        finally:
            await client.close()
            await transport.aclose()
            ep._http_client = previous

    asyncio.run(run())
    assert any("unknown field reasoning_effort" in line for line in lines)
    assert any('"error"' in line for line in lines)


def test_non_streaming_and_custom_requests_do_not_force_usage():
    assert (
        "stream_options"
        not in _exchange("openai", "http://127.0.0.1:8090/v1", stream = False)["body"]
    )
    # Custom still opts in through request_usage because some gateways reject the field.
    assert (
        "stream_options"
        not in _exchange(
            "custom",
            "https://gateway.example/v1",
            client_kwargs = {"request_usage": False},
        )["body"]
    )
