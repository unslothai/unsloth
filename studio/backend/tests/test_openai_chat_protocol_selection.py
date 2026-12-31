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
        captured["headers"] = request.headers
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


@pytest.mark.parametrize(
    "base_url,api_type,expected",
    [
        # Global and every documented data-residency host keep the managed Responses path.
        ("https://api.openai.com/v1", "chat_completions", "responses"),
        ("https://eu.api.openai.com/v1", "chat_completions", "responses"),
        ("https://us.api.openai.com/v1", "chat_completions", "responses"),
        ("https://au.api.openai.com/v1", "chat_completions", "responses"),
        ("https://in.api.openai.com/v1", "chat_completions", "responses"),
        ("https://jp.api.openai.com/v1", "chat_completions", "responses"),
        ("https://ca.api.openai.com/v1", "chat_completions", "responses"),
        ("https://sg.api.openai.com/v1", "chat_completions", "responses"),
        ("https://kr.api.openai.com/v1", "chat_completions", "responses"),
        ("https://gb.api.openai.com/v1", "chat_completions", "responses"),
        ("https://ae.api.openai.com/v1", "chat_completions", "responses"),
        # Case and the DNS root dot normalize; the default HTTPS port is not part of the host.
        ("https://API.OPENAI.COM/v1", "chat_completions", "responses"),
        ("https://api.openai.com./v1", "chat_completions", "responses"),
        ("https://api.openai.com:443/v1", "chat_completions", "responses"),
        ("https://EU.API.OPENAI.COM./v1", "chat_completions", "responses"),
        # Existing Azure hosts stay supported.
        ("https://my.openai.azure.com/openai/v1", "chat_completions", "responses"),
        ("https://my.services.ai.azure.com/openai/v1", "chat_completions", "responses"),
        # Local and private endpoints serve Chat Completions.
        ("http://127.0.0.1:8090/v1", "chat_completions", "chat_completions"),
        ("http://localhost:8090/v1", "chat_completions", "chat_completions"),
        ("http://192.168.1.5:8090/v1", "chat_completions", "chat_completions"),
        ("http://10.0.0.5:8090/v1", "chat_completions", "chat_completions"),
        # Self-hosted custom domains are not cloud.
        ("https://gateway.example/v1", "chat_completions", "chat_completions"),
        ("https://llm.internal.corp/v1", "chat_completions", "chat_completions"),
        # Anchored hostname matching: no suffix, substring, path, fragment or userinfo lookalike passes.
        ("https://notapi.openai.com/v1", "chat_completions", "chat_completions"),
        ("https://api.openai.com.evil.example/v1", "chat_completions", "chat_completions"),
        ("https://eu.api.openai.com.evil.example/v1", "chat_completions", "chat_completions"),
        ("https://eu-api.openai.com/v1", "chat_completions", "chat_completions"),
        ("https://api.openai.co/v1", "chat_completions", "chat_completions"),
        ("https://openai.com/v1", "chat_completions", "chat_completions"),
        ("https://api.openai.com@evil.example/v1", "chat_completions", "chat_completions"),
        ("https://evil.example#@api.openai.com/v1", "chat_completions", "chat_completions"),
        ("https://evil.example/api.openai.com/v1", "chat_completions", "chat_completions"),
        ("https://eu.api.openai.com.evil.example:443/v1", "chat_completions", "chat_completions"),
        # An explicit opt-in never depends on the host.
        ("http://127.0.0.1:8090/v1", "responses", "responses"),
        ("https://gateway.example/v1", "responses", "responses"),
        ("https://api.openai.com.evil.example/v1", "responses", "responses"),
    ],
)
def test_cloud_host_detection_is_exact(base_url, api_type, expected):
    client = _client("openai", base_url, api_type)
    try:
        assert client.api_type == expected
    finally:
        asyncio.run(client.close())


@pytest.mark.parametrize(
    "base_url",
    [
        "https://eu.api.openai.com/v1",
        "https://us.api.openai.com/v1",
        "https://au.api.openai.com/v1",
        "https://in.api.openai.com/v1",
        "https://jp.api.openai.com/v1",
        "https://ca.api.openai.com/v1",
        "https://sg.api.openai.com/v1",
        "https://kr.api.openai.com/v1",
        "https://gb.api.openai.com/v1",
        "https://ae.api.openai.com/v1",
    ],
)
def test_regional_openai_hosts_keep_responses_wire_behavior(base_url):
    captured = _exchange("openai", base_url)
    assert captured["path"] == "/v1/responses"
    assert "messages" not in captured["body"]

    built = _build_external_messages(
        [_assistant_with_reasoning_part(), _user_with_document()],
        supports_vision = True,
        provider_type = "openai",
        base_url = base_url,
        api_type = "chat_completions",
    )
    assistant, interrupted, user = built
    assert [message["role"] for message in built] == ["assistant", "tool", "user"]
    assert interrupted["tool_call_id"] == assistant["tool_calls"][0]["id"] == "call_1"
    assert [part["type"] for part in assistant["content"]] == ["text", "reasoning"]
    assert [part["type"] for part in user["content"]] == ["text", "input_document"]


@pytest.mark.parametrize("suffix", ["openai.azure.com", "services.ai.azure.com"])
@pytest.mark.parametrize("root_dot", ["", "."])
def test_azure_responses_auth_and_sampling_ignore_the_dns_root_dot(suffix, root_dot):
    base = f"https://team.{suffix}{root_dot}/openai/v1"
    sent = _exchange("custom", base, "responses", temperature = 0.5, top_p = 0.9)
    assert sent["path"] == "/openai/v1/responses"
    assert sent["headers"].get("api-key") == "sk-test"
    assert "Authorization" not in sent["headers"]
    assert "temperature" not in sent["body"] and "top_p" not in sent["body"]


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


@pytest.mark.parametrize(
    "base_url",
    [
        "https://eu.api.openai.com/v1",
        "https://us.api.openai.com/v1",
        "https://au.api.openai.com/v1",
        "https://in.api.openai.com/v1",
        "https://jp.api.openai.com/v1",
        "https://ca.api.openai.com/v1",
        "https://sg.api.openai.com/v1",
        "https://kr.api.openai.com/v1",
        "https://gb.api.openai.com/v1",
        "https://ae.api.openai.com/v1",
    ],
)
def test_saved_regional_provider_keeps_responses(tmp_path, monkeypatch, base_url):
    from models.providers import ProviderCreate
    from storage import providers_db

    monkeypatch.setattr(providers_db, "studio_db_path", lambda: tmp_path / "studio.db")
    providers_db.reset_schema_state_for_tests()
    payload = ProviderCreate(
        provider_type = "openai",
        display_name = "Regional",
        base_url = base_url,
        api_type = "chat_completions",
    )
    providers_db.create_provider(id = "regional", **payload.model_dump(exclude = {"encrypted_api_key"}))
    config = providers_db.get_provider("regional")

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
    captured = _exchange("openai", "http://127.0.0.1:8090/v1", max_tokens = 64)
    assert captured["path"] == "/v1/chat/completions"
    assert captured["body"]["max_tokens"] == 64
    assert "max_completion_tokens" not in captured["body"]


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


@pytest.mark.parametrize("supports_vision", [False, True])
def test_chat_completions_keeps_tool_pair_when_reasoning_is_the_only_part(supports_vision):
    assistant = _assistant_with_reasoning_part()
    assistant.content = assistant.content[1:]
    built = _build_external_messages(
        [assistant, ChatMessage(role = "tool", tool_call_id = "call_1", content = "42")],
        supports_vision = supports_vision,
        provider_type = "openai",
        base_url = "http://127.0.0.1:8090/v1",
    )
    assert [msg["role"] for msg in built] == ["assistant", "tool"]
    assert not built[0]["content"]
    assert built[0]["tool_calls"][0]["id"] == built[1]["tool_call_id"] == "call_1"
    assert built[1]["content"] == "42"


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


def test_non_streaming_openai_chat_keeps_upstream_streaming():
    # Studio frames external replies as SSE, so the OpenAI chat path always streams upstream.
    body = _exchange("openai", "http://127.0.0.1:8090/v1", stream = False)["body"]
    assert body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
    # Custom keeps the caller's non-streaming request; some gateways reject the usage option.
    custom = _exchange(
        "custom",
        "https://gateway.example/v1",
        client_kwargs = {"request_usage": False},
        stream = False,
    )["body"]
    assert custom["stream"] is False
    assert "stream_options" not in custom


def _route_request():
    return SimpleNamespace(
        headers = {},
        state = SimpleNamespace(skip_api_monitor = True),
        url = SimpleNamespace(path = "/v1/chat/completions"),
        method = "POST",
        is_disconnected = lambda: asyncio.sleep(0, result = False),
    )


def _route_stream(
    handler,
    *,
    stream = False,
    base_url = "http://127.0.0.1:8090/v1",
):
    """Call the real external proxy route and collect the response body it produces."""
    from routes import inference

    payload = ChatCompletionRequest(
        messages = [ChatMessage(role = "user", content = "hi")],
        stream = stream,
        provider_type = "openai",
        provider_base_url = base_url,
        external_model = "qwen4",
    )

    async def run():
        transport = httpx.AsyncClient(transport = httpx.MockTransport(handler))
        previous = ep._http_client
        ep._http_client = transport
        try:
            response = await inference._proxy_to_external_provider(payload, _route_request())
            chunks = [chunk async for chunk in response.body_iterator]
            return response, "".join(
                chunk if isinstance(chunk, str) else chunk.decode("utf-8") for chunk in chunks
            )
        finally:
            await transport.aclose()
            ep._http_client = previous

    return asyncio.run(run())


TEXT_CHUNK_SSE = (
    b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk",'
    b'"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":null}]}\n\n'
    b"data: [DONE]\n\n"
)
TOOL_CALL_SSE = (
    b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","choices":[{"index":0,'
    b'"delta":{"tool_calls":[{"index":0,"id":"call_1","type":"function",'
    b'"function":{"name":"lookup","arguments":"{}"}}]},"finish_reason":null}]}\n\n'
    b"data: [DONE]\n\n"
)
USAGE_ONLY_THEN_TEXT_SSE = (
    b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk",'
    b'"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":null}]}\n\n'
    b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk","choices":[],'
    b'"usage":{"prompt_tokens":3,"completion_tokens":2,"total_tokens":5}}\n\n'
    b"data: [DONE]\n\n"
)
EMPTY_SSE = b"data: [DONE]\n\n"


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "upstream_sse,expect_content,expect_tool",
    [
        (TEXT_CHUNK_SSE, True, False),
        (TOOL_CALL_SSE, False, True),
        (EMPTY_SSE, False, False),
    ],
)
def test_openai_chat_sse_framing_matrix(stream, upstream_sse, expect_content, expect_tool):
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200, content = upstream_sse, headers = {"content-type": "text/event-stream"}
        )

    response, body = _route_stream(handler, stream = stream)
    assert captured["body"]["stream"] is True
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [event for event in body.split("\n\n") if event.strip()]
    assert all(event.startswith("data: ") for event in events)
    assert events[-1] == "data: [DONE]"
    parsed = [json.loads(event.removeprefix("data: ")) for event in events[:-1]]
    delta = parsed[0]["choices"][0]["delta"] if parsed else {}
    assert ("content" in delta) is expect_content
    assert ("tool_calls" in delta) is expect_tool


def test_openai_chat_non_streaming_hides_usage_unless_requested():
    response, body = _route_stream(
        lambda request: httpx.Response(
            200, content = USAGE_ONLY_THEN_TEXT_SSE, headers = {"content-type": "text/event-stream"}
        ),
        stream = False,
    )
    assert response.headers["content-type"].startswith("text/event-stream")
    assert '"usage"' not in body
    assert body.rstrip().endswith("data: [DONE]")


def test_openai_chat_upstream_error_stays_sse_framed():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, json = {"error": {"message": "bad request"}})

    response, body = _route_stream(handler, stream = False)
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [event for event in body.split("\n\n") if event.strip()]
    assert events[0].startswith("data: ")
    assert json.loads(events[0].removeprefix("data: "))["error"]["message"] == "bad request"
    assert events[-1] == "data: [DONE]"


def test_official_regional_hosts_keep_responses_framing_through_the_route():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["path"] = request.url.path
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            content = (
                b"event: response.completed\n"
                b'data: {"type":"response.completed","response":{"output":[],'
                b'"usage":{"input_tokens":1,"output_tokens":1}}}\n\n'
            ),
            headers = {"content-type": "text/event-stream"},
        )

    response, body = _route_stream(handler, stream = False, base_url = "https://eu.api.openai.com/v1")
    assert captured["path"] == "/v1/responses"
    assert "input" in captured["body"] and "messages" not in captured["body"]
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [event for event in body.split("\n\n") if event.strip()]
    assert all(event.startswith("data: ") for event in events)
    assert events[-1] == "data: [DONE]"


def test_non_streaming_openai_chat_keeps_the_sse_contract():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content.decode("utf-8"))
        # A real upstream answers JSON to stream=false and SSE to stream=true.
        if captured["body"]["stream"]:
            return httpx.Response(
                200,
                content = (
                    b'data: {"id":"chatcmpl-1","object":"chat.completion.chunk",'
                    b'"choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":null}]}\n\n'
                    b"data: [DONE]\n\n"
                ),
                headers = {"content-type": "text/event-stream"},
            )
        return httpx.Response(
            200,
            json = {
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    response, body = _route_stream(handler)
    # Studio's external proxy answers SSE even when the caller asked stream=false, as the
    # Responses path always did. The upstream turn must therefore stream too.
    assert captured["body"]["stream"] is True
    assert response.headers["content-type"].startswith("text/event-stream")
    events = [event for event in body.split("\n\n") if event.strip()]
    assert events[0].startswith("data: {")
    assert json.loads(events[0].removeprefix("data: "))["choices"][0]["delta"]["content"] == "ok"
    assert events[-1] == "data: [DONE]"
    assert not body.lstrip().startswith("{")


# Route-level configuration matrix: the provider type, effective base URL and protocol must
# be settled before any protocol-dependent guard, message build or credential lookup runs.
def _tool_turn_with_document() -> list[ChatMessage]:
    return [
        _user_with_document(),
        _assistant_with_reasoning_part(),
        ChatMessage(role = "tool", tool_call_id = "call_1", content = "42"),
    ]


def _route_capture(
    monkeypatch,
    *,
    messages = None,
    stream = True,
    **routing,
):
    """Run the real external proxy route; return (captured upstream requests, key lookups, body)."""
    from routes import inference

    requests: list = []
    key_lookups: list = []

    def lookup_key(*args, **kwargs):
        key_lookups.append(args)
        return "sk-route-test"

    monkeypatch.setattr(inference, "resolve_provider_api_key_or_400", lookup_key)

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append(
            {
                "url": str(request.url),
                "auth": request.headers.get("authorization"),
                "body": json.loads(request.content.decode("utf-8")),
            }
        )
        if request.url.path.endswith("/responses"):
            content = (
                b"event: response.completed\n"
                b'data: {"type":"response.completed","response":{"output":[],'
                b'"usage":{"input_tokens":1,"output_tokens":1}}}\n\n'
            )
        else:
            content = TEXT_CHUNK_SSE + b"data: [DONE]\n\n"
        return httpx.Response(200, content = content, headers = {"content-type": "text/event-stream"})

    payload = ChatCompletionRequest(
        messages = messages or [ChatMessage(role = "user", content = "hi")],
        stream = stream,
        external_model = "qwen4",
        **routing,
    )

    async def run():
        transport = httpx.AsyncClient(transport = httpx.MockTransport(handler))
        previous = ep._http_client
        ep._http_client = transport
        try:
            response = await inference._proxy_to_external_provider(payload, _route_request())
            chunks = [chunk async for chunk in response.body_iterator]
            return "".join(c if isinstance(c, str) else c.decode("utf-8") for c in chunks)
        finally:
            await transport.aclose()
            ep._http_client = previous

    body = asyncio.run(run())
    return requests, key_lookups, body


def _assert_responses_turn_keeps_documents_reasoning_and_tools(requests, url):
    assert [r["url"] for r in requests] == [url]
    sent = requests[0]["body"]
    assert "messages" not in sent and sent["stream"] is True
    items = sent["input"]
    user_parts = items[0]["content"]
    assert [part["type"] for part in user_parts] == ["input_text", "input_file"]
    assert user_parts[1]["filename"] == "paper.pdf"
    # Reasoning parts are replayed only for image-generation turns; never as message content.
    assert all(
        part.get("type") != "reasoning" for item in items for part in item.get("content") or []
    )
    call = next(item for item in items if item.get("type") == "function_call")
    output = next(item for item in items if item.get("type") == "function_call_output")
    assert call["call_id"] == output["call_id"] == "call_1"
    assert output["output"] == "42"


@pytest.mark.parametrize(
    "routing, url",
    [
        # Ad-hoc preset without a URL: the registry default is the official Responses host.
        ({"provider_type": "openai"}, "https://api.openai.com/v1/responses"),
        (
            {"provider_type": "openai", "provider_base_url": ""},
            "https://api.openai.com/v1/responses",
        ),
        (
            {"provider_type": "openai", "provider_base_url": "https://api.openai.com/v1"},
            "https://api.openai.com/v1/responses",
        ),
        (
            {"provider_type": "openai", "provider_base_url": " https://api.openai.com/v1/ "},
            "https://api.openai.com/v1/responses",
        ),
        (
            {"provider_type": "openai", "provider_base_url": "https://eu.api.openai.com/v1"},
            "https://eu.api.openai.com/v1/responses",
        ),
        (
            {
                "provider_type": "openai",
                "provider_base_url": "http://127.0.0.1:8090/v1",
                "provider_api_type": "responses",
            },
            "http://127.0.0.1:8090/v1/responses",
        ),
    ],
)
def test_responses_routes_carry_documents_after_url_defaults(monkeypatch, routing, url):
    requests, key_lookups, body = _route_capture(
        monkeypatch, messages = _tool_turn_with_document(), **routing
    )
    _assert_responses_turn_keeps_documents_reasoning_and_tools(requests, url)
    assert requests[0]["auth"] == "Bearer sk-route-test"
    assert len(key_lookups) == 1
    assert body.rstrip().endswith("data: [DONE]")


def test_self_hosted_route_uses_chat_completions_and_keeps_tool_history(monkeypatch):
    messages = _tool_turn_with_document()[1:]
    requests, _, body = _route_capture(
        monkeypatch,
        messages = messages,
        provider_type = "openai",
        provider_base_url = "http://127.0.0.1:8090/v1",
    )
    assert [r["url"] for r in requests] == ["http://127.0.0.1:8090/v1/chat/completions"]
    sent = requests[0]["body"]
    assert sent["stream"] is True and sent["stream_options"] == {"include_usage": True}
    assistant, tool = [m for m in sent["messages"] if m["role"] != "system"]
    # Chat Completions carries no Responses reasoning items; the tool exchange stays paired.
    assert assistant["content"] == [{"type": "text", "text": "checking"}]
    assert assistant["tool_calls"][0]["id"] == tool["tool_call_id"] == "call_1"
    assert tool["content"] == "42"
    assert body.rstrip().endswith("data: [DONE]")


@pytest.mark.parametrize(
    "routing, status, detail",
    [
        (
            {"provider_type": "openai", "provider_base_url": "http://127.0.0.1:8090/v1"},
            400,
            "cannot carry document parts",
        ),
        ({"provider_type": "custom"}, 400, "Base URL is required for provider type: custom"),
        ({"provider_type": "vllm", "provider_base_url": ""}, 400, "Base URL is required"),
        ({"provider_type": "no_such_provider"}, 400, "Unknown provider type: no_such_provider"),
        (
            {"provider_type": "openai", "provider_base_url": "ftp://api.openai.com/v1"},
            400,
            "",
        ),
        (
            {"provider_type": "openai", "provider_base_url": "http://169.254.169.254/v1"},
            400,
            "",
        ),
        ({"provider_type": "openai", "provider_base_url": "http://"}, 400, ""),
    ],
)
def test_rejected_routes_never_reach_upstream_or_credentials(monkeypatch, routing, status, detail):
    from fastapi import HTTPException

    with pytest.raises(HTTPException) as exc:
        _route_capture(monkeypatch, messages = [_user_with_document()], **routing)
    assert exc.value.status_code == status
    assert detail in str(exc.value.detail)


def test_rejected_route_skips_upstream_and_key_lookup(monkeypatch):
    from fastapi import HTTPException
    from routes import inference

    calls: list = []
    monkeypatch.setattr(
        inference, "resolve_provider_api_key_or_400", lambda *a, **k: calls.append(a) or "sk"
    )
    payload = ChatCompletionRequest(
        messages = [ChatMessage(role = "user", content = "hi")],
        stream = True,
        provider_type = "openai",
        provider_base_url = "http://169.254.169.254/v1",
        external_model = "qwen4",
    )
    with pytest.raises(HTTPException):
        asyncio.run(inference._proxy_to_external_provider(payload, _route_request()))
    assert calls == []


def test_saved_official_openai_preset_routes_documents_to_responses(tmp_path, monkeypatch):
    from models.providers import ProviderCreate
    from routes import inference
    from storage import providers_db

    monkeypatch.setattr(providers_db, "studio_db_path", lambda: tmp_path / "studio.db")
    providers_db.reset_schema_state_for_tests()
    monkeypatch.setattr(inference, "_request_may_use_saved_provider_key", lambda request: True)
    # Saved rows always store a URL; the UI persists the preset default.
    saved = ProviderCreate(
        provider_type = "openai", display_name = "OpenAI", base_url = "https://api.openai.com/v1"
    )
    providers_db.create_provider(id = "saved", **saved.model_dump(exclude = {"encrypted_api_key"}))
    try:
        requests, key_lookups, _ = _route_capture(
            monkeypatch, messages = _tool_turn_with_document(), provider_id = "saved"
        )
    finally:
        providers_db.reset_schema_state_for_tests()
    _assert_responses_turn_keeps_documents_reasoning_and_tools(
        requests, "https://api.openai.com/v1/responses"
    )
    assert len(key_lookups) == 1
