# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json

import httpx
import pytest
from fastapi import FastAPI, Request
from starlette.responses import StreamingResponse

from auth import authentication
from core.inference import external_provider
from models.inference import ChatCompletionRequest, ResponsesRequest
from routes import inference


def _wire(events):
    return "".join(f"data: {json.dumps(event)}\n\n" for event in events) + "data: [DONE]\n\n"


def _refusal_events():
    return [
        {"choices": [{"index": 0, "delta": {"role": "assistant", "refusal": None}}]},
        {"choices": [{"index": 0, "delta": {"refusal": "The provider declined "}}]},
        {"choices": [{"index": 0, "delta": {"refusal": ""}}]},
        {"choices": [{"index": 0, "delta": {"refusal": "this response."}}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        {"choices": [], "usage": {"prompt_tokens": 3, "completion_tokens": 6, "total_tokens": 9}},
    ]


_REFUSAL = "I can't provide a verified total without the source data."


def _native_refusal_events():
    part = {"type": "refusal", "refusal": _REFUSAL}
    message = {"type": "message", "id": "msg_1", "role": "assistant", "content": [part]}
    response = {"id": "resp_1", "object": "response", "status": "completed", "output": [message]}
    at = {"item_id": "msg_1", "output_index": 0, "content_index": 0}
    return [
        {"type": "response.created", "response": {**response, "output": []}},
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {**message, "content": []},
        },
        {"type": "response.content_part.added", **at, "part": {"type": "refusal", "refusal": ""}},
        {"type": "response.refusal.delta", **at, "delta": _REFUSAL[:20]},
        {"type": "response.refusal.delta", **at, "delta": _REFUSAL[20:]},
        {"type": "response.refusal.done", **at, "refusal": _REFUSAL},
        {"type": "response.content_part.done", **at, "part": part},
        {"type": "response.output_item.done", "output_index": 0, "item": message},
        {"type": "response.completed", "response": response},
    ]


def _chat_refusal_events():
    return [
        {
            "choices": [
                {"index": 0, "delta": {"role": "assistant", "content": None, "refusal": _REFUSAL}}
            ]
        },
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
    ]


@pytest.fixture
def connection_app(monkeypatch, request):
    monkeypatch.setattr(
        inference.providers_db,
        "get_provider",
        lambda pid: {
            "id": pid,
            "provider_type": getattr(request, "param", "custom"),
            "base_url": "https://api.openai.com/v1",
            "api_type": "chat_completions",
            "display_name": "Test connection",
            "is_enabled": True,
            "reasoning_config": None,
        },
    )
    monkeypatch.setattr(
        inference, "resolve_provider_api_key_or_400", lambda *args, **kwargs: "test-provider-key"
    )
    monkeypatch.setattr(inference.auth_storage, "is_internal_api_key", lambda raw: False)
    monkeypatch.setattr(
        inference.auth_storage,
        "validate_api_key_account",
        lambda raw, touch = True: (
            {"role": "owner", "key_name": "Coding agents", "key_purpose": "unsloth_start"},
            "test-subject",
        ),
    )
    monkeypatch.setattr(
        authentication, "request_admitted_without_credential", lambda request: False
    )
    app = FastAPI()

    @app.post("/v1/chat/completions")
    async def endpoint(payload: ChatCompletionRequest, request: Request):
        request.state.skip_api_monitor = True
        return await inference.openai_chat_completions(payload, request, "test-subject")

    @app.post("/v1/responses")
    async def responses_endpoint(payload: ResponsesRequest, request: Request):
        request.state.skip_api_monitor = True
        return await inference.openai_responses(payload, request, "test-subject")

    return app


def _post(
    monkeypatch,
    app,
    events,
    stream,
    route = "/v1/chat/completions",
    upstream = "/v1/chat/completions",
):
    def handle(request):
        if request.method == "GET" and request.url.path == "/v1/models":
            # A custom connection may read the model listing before streaming (served context
            # window, prompt-progress support): answer like a plain OpenAI-compatible server.
            return httpx.Response(200, json = {"object": "list", "data": []})
        assert request.method == "POST" and request.url.path == upstream
        assert json.loads(request.content)["stream"] is True
        if upstream == "/v1/responses":
            text = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
        else:
            text = _wire(events)
        return httpx.Response(200, text = text, headers = {"content-type": "text/event-stream"})

    if route == "/v1/responses":
        body = {"model": "external::c1::test-model", "input": "Hello", "max_output_tokens": 32}
    else:
        body = {
            "model": "external::c1::test-model",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 32,
        }
    if stream is not None:
        body["stream"] = stream

    async def run():
        async with httpx.AsyncClient(transport = httpx.MockTransport(handle)) as provider:
            monkeypatch.setattr(external_provider, "_http_client", provider)
            async with httpx.AsyncClient(
                transport = httpx.ASGITransport(app = app), base_url = "http://test"
            ) as client:
                return await client.post(
                    route,
                    headers = {"Authorization": "Bearer sk-unsloth-test"},
                    json = body,
                )

    return asyncio.run(run())


@pytest.mark.parametrize("stream", [None, False], ids = ["omitted", "false"])
def test_nonstream_connection_preserves_refusal(monkeypatch, connection_app, stream):
    response = _post(monkeypatch, connection_app, _refusal_events(), stream)

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["choices"] == [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": None,
                "refusal": "The provider declined this response.",
            },
            "finish_reason": "stop",
        }
    ]
    assert body["usage"] == {"prompt_tokens": 3, "completion_tokens": 6, "total_tokens": 9}


def test_streaming_connection_preserves_refusal_deltas(monkeypatch, connection_app):
    response = _post(monkeypatch, connection_app, _refusal_events(), True)

    assert response.status_code == 200, response.text
    chunks = [
        json.loads(line[5:].strip())
        for line in response.text.splitlines()
        if line.startswith("data:") and line[5:].strip() != "[DONE]"
    ]
    assert (
        "".join(
            choice.get("delta", {}).get("refusal") or ""
            for chunk in chunks
            for choice in chunk.get("choices", [])
        )
        == "The provider declined this response."
    )


def _sse_data(text):
    return [
        json.loads(line[5:].strip())
        for line in text.splitlines()
        if line.startswith("data:") and line[5:].strip() != "[DONE]"
    ]


@pytest.mark.parametrize("connection_app", ["openai"], indirect = True)
def test_native_responses_refusal_stays_typed_on_chat_completions(monkeypatch, connection_app):
    events = _native_refusal_events()
    streamed = _post(monkeypatch, connection_app, events, True, upstream = "/v1/responses")
    assert streamed.status_code == 200, streamed.text
    deltas = [c["delta"] for chunk in _sse_data(streamed.text) for c in chunk.get("choices", [])]
    assert "".join(d.get("refusal") or "" for d in deltas) == _REFUSAL
    assert not "".join(d.get("content") or "" for d in deltas)

    collected = _post(monkeypatch, connection_app, events, False, upstream = "/v1/responses")
    assert collected.status_code == 200, collected.text
    message = collected.json()["choices"][0]["message"]
    assert message["refusal"] == _REFUSAL
    assert message["content"] is None


@pytest.mark.parametrize(
    "connection_app, upstream, events",
    [
        ("custom", "/v1/chat/completions", _chat_refusal_events()),
        ("openai", "/v1/responses", _native_refusal_events()),
    ],
    indirect = ["connection_app"],
    ids = ["chat-format", "native-responses"],
)
@pytest.mark.parametrize("stream", [True, False], ids = ["stream", "nonstream"])
def test_responses_route_returns_typed_refusal(
    monkeypatch, connection_app, upstream, events, stream
):
    response = _post(
        monkeypatch, connection_app, events, stream, route = "/v1/responses", upstream = upstream
    )
    assert response.status_code == 200, response.text
    if stream:
        frames = _sse_data(response.text)
        types = [frame["type"] for frame in frames]
        assert "response.output_text.delta" not in types
        refusal_deltas = [f["delta"] for f in frames if f["type"] == "response.refusal.delta"]
        assert "".join(refusal_deltas) == _REFUSAL
        assert [f["refusal"] for f in frames if f["type"] == "response.refusal.done"] == [_REFUSAL]
        body = frames[-1]["response"]
    else:
        body = response.json()
    assert body["status"] == "completed"
    assert [item["content"] for item in body["output"] if item["type"] == "message"] == [
        [{"type": "refusal", "refusal": _REFUSAL}]
    ]


def _collect(events):
    async def chunks():
        yield _wire(events)

    response = asyncio.run(
        inference._chat_completion_from_connection_stream(StreamingResponse(chunks()), "test-model")
    )
    return json.loads(response.body)


def test_collector_keeps_refusal_separate_from_text_and_reasoning():
    body = _collect(
        [
            {
                "choices": [
                    {"delta": {"content": "Partial answer. ", "reasoning_content": "Thought."}}
                ]
            },
            {"choices": [{"delta": {"refusal": "I cannot "}}]},
            {"choices": [{"delta": {"refusal": "continue."}, "finish_reason": "content_filter"}]},
        ]
    )

    assert body["choices"] == [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "Partial answer. ",
                "reasoning_content": "Thought.",
                "refusal": "I cannot continue.",
            },
            "finish_reason": "content_filter",
        }
    ]


@pytest.mark.parametrize("delta", [{}, {"refusal": None}, {"refusal": ""}])
def test_absent_or_empty_refusal_retains_existing_message_shape(delta):
    body = _collect(
        [
            {"choices": [{"delta": delta}]},
            {"choices": [{"delta": {"content": "Hello"}, "finish_reason": "stop"}]},
        ]
    )

    assert body["choices"][0]["message"] == {"role": "assistant", "content": "Hello"}


def test_anthropic_relay_keeps_refusal_text():
    async def lines():
        for line in _wire(_refusal_events()).splitlines(keepends = True):
            yield line

    async def run():
        return [
            event
            async for event in inference._anthropic_events_from_openai_sse(lines(), "msg_1", "m")
        ]

    message = inference._anthropic_message_from_events(asyncio.run(run()))
    assert message["content"] == [{"type": "text", "text": "The provider declined this response."}]


def test_monitor_records_streamed_refusal(monkeypatch):
    from core.inference.api_monitor import ApiMonitor

    monitor = ApiMonitor(max_entries = 3)
    monkeypatch.setattr(inference, "api_monitor", monitor)
    monitor_id = monitor.start(
        endpoint = "/v1/chat/completions", method = "POST", model = "m", prompt = "hi"
    )
    for chunk in _refusal_events():
        inference._monitor_openai_chunk(monitor_id, chunk, streaming = True)

    entry = monitor.get(monitor_id)
    assert entry["reply"] == "The provider declined this response."
    assert entry["ttft_ms"] is not None
