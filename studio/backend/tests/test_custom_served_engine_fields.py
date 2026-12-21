# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json

import httpx
import pytest

from core.inference import external_provider
from core.inference.external_provider import ExternalProviderClient

LLAMA_PROPS = {"default_generation_settings": {"n_ctx": 4096}, "build_info": "b13361"}
MESSAGES = [
    {"role": "user", "content": "Tell me a story."},
    {"role": "assistant", "content": "Once upon a", "reasoning_content": "plan"},
]


def _send(
    monkeypatch,
    routes,
    *,
    reasoning_config = None,
    **kwargs,
):
    sent = {}
    probes = []

    def handle(request):
        if request.method == "GET":
            probes.append(request.url.path)
            body = routes.get(request.url.path)
            return httpx.Response(200, json = body) if body is not None else httpx.Response(404)
        sent.update(json.loads(request.content))
        return httpx.Response(
            200,
            content = b'data: {"choices":[{"delta":{"content":" time"},"finish_reason":"length"}]}\n\n'
            b"data: [DONE]\n\n",
            headers = {"content-type": "text/event-stream"},
        )

    http = httpx.AsyncClient(transport = httpx.MockTransport(handle))
    monkeypatch.setattr(external_provider, "_client", lambda: http)
    monkeypatch.setattr(external_provider, "_http_client", http)
    for cache in ("_served_engines", "_served_windows", "_served_owners", "_progress_servers"):
        getattr(external_provider, cache).clear()
    client = ExternalProviderClient(
        "custom", "http://10.0.0.5:8000/v1", "", reasoning_config = reasoning_config
    )

    async def run():
        async for _ in client.stream_chat_completion(messages = MESSAGES, model = "m", **kwargs):
            pass

    asyncio.run(run())
    return sent, probes


TURN = dict(
    continue_final_message = True,
    top_k = 20,
    min_p = 0.05,
    repetition_penalty = 1.1,
    enable_thinking = False,
    preserve_thinking = True,
)


def test_a_custom_llama_server_gets_the_llama_cpp_fields(monkeypatch):
    sent, _ = _send(monkeypatch, {"/props": LLAMA_PROPS}, **TURN)

    assert sent["continue_final_message"] is True and sent["add_generation_prompt"] is False
    assert (sent["top_k"], sent["min_p"], sent["repeat_penalty"]) == (20, 0.05, 1.1)
    assert "repetition_penalty" not in sent
    assert sent["chat_template_kwargs"] == {"preserve_thinking": True, "enable_thinking": False}
    assert sent["stream_options"] == {"include_usage": True}


@pytest.mark.parametrize("owner", ["vllm", "sglang"])
def test_a_custom_vllm_or_sglang_server_gets_the_vllm_fields(monkeypatch, owner):
    models = {"object": "list", "data": [{"id": "m", "owned_by": owner}]}
    sent, _ = _send(monkeypatch, {"/v1/models": models}, **TURN)

    assert sent["continue_final_message"] is True and sent["add_generation_prompt"] is False
    assert (sent["top_k"], sent["min_p"], sent["repetition_penalty"]) == (20, 0.05, 1.1)
    assert sent["chat_template_kwargs"]["enable_thinking"] is False
    assert (sent["messages"][-1].get("reasoning") == "plan") is (owner == "vllm")


@pytest.mark.parametrize(
    "routes",
    [
        {},
        {"/v1/models": {"data": [{"id": "m", "owned_by": "openai"}]}},
        {"/props": {"chat_template": "{{ messages }}"}},
    ],
)
def test_an_unrecognised_custom_server_keeps_the_cautious_body(monkeypatch, routes):
    sent, _ = _send(monkeypatch, routes, **TURN)

    for field in (
        "continue_final_message",
        "add_generation_prompt",
        "top_k",
        "min_p",
        "repetition_penalty",
        "chat_template_kwargs",
        "stream_options",
    ):
        assert field not in sent, field


def test_a_configured_reasoning_dialect_still_wins(monkeypatch):
    sent, _ = _send(
        monkeypatch,
        {"/props": LLAMA_PROPS},
        reasoning_config = {"enabled": True, "style": "reasoning_effort"},
        **TURN,
    )

    assert sent["reasoning_effort"] == "none"
    assert "chat_template_kwargs" not in sent
    assert sent["continue_final_message"] is True


def test_a_continuation_alone_identifies_the_server(monkeypatch):
    sent, probes = _send(monkeypatch, {"/props": LLAMA_PROPS}, continue_final_message = True)

    assert "/props" in probes and "/v1/models" in probes
    assert sent["continue_final_message"] is True


def test_a_plain_turn_does_not_probe(monkeypatch):
    sent, probes = _send(monkeypatch, {"/props": LLAMA_PROPS})

    assert probes == []
    assert "continue_final_message" not in sent


@pytest.mark.parametrize(("props", "closers"), [(LLAMA_PROPS, ()), (None, ("</think>",))])
def test_a_flagged_custom_continuation_prefills_no_thought(monkeypatch, props, closers):
    import threading

    from core.inference.external_tool_transport import OAICompatTransport

    def handle(request):
        if request.method == "GET":
            ok = request.url.path == "/props" and props is not None
            return httpx.Response(200, json = props) if ok else httpx.Response(404)
        return httpx.Response(
            200,
            content = b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\ndata: [DONE]\n\n',
            headers = {"content-type": "text/event-stream"},
        )

    http = httpx.AsyncClient(transport = httpx.MockTransport(handle))
    monkeypatch.setattr(external_provider, "_client", lambda: http)
    monkeypatch.setattr(external_provider, "_http_client", http)
    for cache in ("_served_engines", "_served_windows", "_served_owners", "_progress_servers"):
        getattr(external_provider, cache).clear()
    client = ExternalProviderClient("custom", "http://10.0.0.5:8000/v1", "")
    transport = OAICompatTransport(
        client,
        model = "m",
        continue_final_message = True,
        thought_closers_for = lambda body: ("</think>",),
    )

    async def run():
        async for _ in transport.stream(
            messages = MESSAGES, tools = None, tool_choice = "auto", cancel_event = threading.Event()
        ):
            pass

    asyncio.run(run())
    assert transport.prefilled_thought_closers == closers
