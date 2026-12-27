# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import get_current_subject
from core.inference import token_limit
from core.inference.api_monitor import ApiMonitor
from routes import inference
from .llama_backend_double import FakeLlamaCppBackend


@pytest.fixture
def receipts(monkeypatch):
    token_limit.update_settings({"enabled": True})
    rows = []
    monkeypatch.setattr(inference, "api_monitor", ApiMonitor(terminal_callback = rows.append))
    return rows


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("finish", [True, False])
def test_tool_passes_settle_once_with_or_without_final_metadata(
    monkeypatch, receipts, stream, finish
):
    class Backend(FakeLlamaCppBackend):
        supports_tools = True
        context_length = 8192
        base_url = "http://token-limit-tool-passes"
        effective_parallel_slots = 2

        def count_chat_tokens(self, *args, **kwargs):
            return 20

        def _request_reasoning_kwargs(self, *args, **kwargs):
            return {}

        def generate_chat_completion_with_tools(self, **kwargs):
            yield {"type": "context_usage", "prompt_tokens": 900, "completion_tokens": 100}
            yield {"type": "context_usage", "prompt_tokens": 1100, "completion_tokens": 200}
            if finish:
                yield {
                    "type": "metadata",
                    "usage": {
                        "prompt_tokens": 1400,
                        "completion_tokens": 310,
                        "total_tokens": 1710,
                    },
                }

    async def select(payload, **kwargs):
        return [{"type": "function", "function": {"name": "web_search"}}]

    monkeypatch.setattr(inference, "get_llama_cpp_backend", lambda: Backend())
    monkeypatch.setattr(inference, "_effective_enable_tools", lambda payload: True)
    monkeypatch.setattr(inference, "_select_request_tools", select)
    app = FastAPI()
    app.include_router(inference.router)
    app.dependency_overrides[get_current_subject] = lambda: "owner"
    with TestClient(app) as client:
        response = client.post(
            "/chat/completions",
            json = {
                "messages": [{"role": "user", "content": "search it"}],
                "stream": stream,
                "enable_tools": True,
            },
            headers = {"X-Unsloth-Events": "1"},
        )
    assert response.status_code == 200, response.text
    [row] = receipts
    assert (row.prompt_tokens, row.completion_tokens, row.total_tokens) == (
        (1400, 310, 1710) if finish else (1100, 300, 1400)
    )


@pytest.mark.parametrize("api_key", [True, False])
@pytest.mark.parametrize(
    "usage,expected",
    [
        (None, (10000, 12000, 22000)),
        ({"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, (10000, 12000, 22000)),
        ({"prompt_tokens": 10}, (10, 12000, 12010)),
        ({"completion_tokens": 50}, (10000, 50, 10050)),
        ({"completion_tokens": 50, "total_tokens": 80}, (0, 50, 80)),
        ({"prompt_tokens": 0, "completion_tokens": 50}, (0, 50, 50)),
        ({"prompt_tokens": 10, "completion_tokens": 0}, (10, 0, 10)),
        ({"prompt_tokens": 1, "completion_tokens": 0, "total_tokens": 1}, (1, 0, 1)),
        ({"prompt_tokens": 90, "completion_tokens": 7, "total_tokens": 97}, (90, 7, 97)),
    ],
)
def test_terminal_usage_outlives_preview_trimming(monkeypatch, receipts, api_key, usage, expected):
    from core.inference import api_monitor as monitor_module

    monkeypatch.setattr(monitor_module, "_MAX_PROMPT_BYTES", 10000)
    monitor = inference.api_monitor
    entry = monitor.start(
        endpoint = "/v1/chat/completions",
        method = "POST",
        model = "m",
        prompt = "p" * 40000,
        subject = "owner",
        via_api_key = api_key,
    )
    for _ in range(4):
        monitor.append_reply(entry, "r" * 12000)
    inference._monitor_usage(entry, usage)
    monitor.finish(entry, "cancelled")
    monitor.finish(entry)
    [row] = receipts
    assert (row.prompt_tokens, row.completion_tokens, row.total_tokens) == expected


@pytest.mark.parametrize(
    "delta",
    [
        {"tool_calls": [{"index": 0, "function": {"name": "edit", "arguments": "text"}}]},
        {"reasoning_content": "thinking"},
    ],
)
def test_output_without_visible_text_still_counts(receipts, delta):
    monitor = inference.api_monitor
    entry = monitor.start(
        endpoint = "/v1/chat/completions",
        method = "POST",
        model = "m",
        prompt = "test",
        subject = "owner",
    )
    inference._monitor_openai_chunk(entry, {"choices": [{"delta": delta}]}, streaming = True)
    monitor.finish(entry, "cancelled")
    [row] = receipts
    assert row.completion_tokens > 0
    assert row.total_tokens == row.completion_tokens + 1


@pytest.mark.parametrize("mode", ["stream", "message", "blocks", "anthropic", "anthropic-stream"])
def test_reasoning_counts_without_entering_the_reply_preview(receipts, mode):
    monitor = inference.api_monitor
    entry = monitor.start(
        endpoint = "/v1/chat/completions", method = "POST", model = "m", prompt = "test", subject = "owner"
    )
    thought = "x" * 48000
    if mode == "anthropic":
        blocks = [{"type": "thinking", "thinking": thought}, {"type": "text", "text": "Done"}]
        inference._monitor_anthropic_json_response(
            SimpleNamespace(body = json.dumps({"content": blocks})), entry
        )
    elif mode == "anthropic-stream":
        for delta in [
            {"type": "thinking_delta", "thinking": thought},
            {"type": "text_delta", "text": "Done"},
        ]:
            inference._monitor_anthropic_payload(
                entry, {"type": "content_block_delta", "delta": delta}
            )
    else:
        chunks = [{"reasoning_content": thought}, {"content": "Done"}]
        if mode == "message":
            chunks = [{"reasoning": thought, "content": "Done"}]
        elif mode == "blocks":
            chunks[0] = {"content": [{"type": "thinking", "thinking": thought}]}
        for chunk in chunks:
            choice = {"message" if mode == "message" else "delta": chunk}
            inference._monitor_openai_chunk(
                entry, {"choices": [choice]}, streaming = mode != "message"
            )
    monitor.finish(entry)
    [row] = receipts
    assert monitor._entries[0].reply == "Done"
    assert row.completion_tokens == 12001


@pytest.mark.parametrize(
    "mode", ["stream", "flush", "message", "empty", "preamble", "legacy", "anthropic"]
)
def test_tool_estimate_uses_full_arguments_but_keeps_a_short_preview(receipts, mode):
    monitor = inference.api_monitor
    entry = monitor.start(
        endpoint = "/v1/chat/completions", method = "POST", model = "m", prompt = "test", subject = "owner"
    )
    args = json.dumps({"content": "x" * 48000})
    if mode == "anthropic":
        response = SimpleNamespace(
            body = json.dumps(
                {"content": [{"type": "tool_use", "name": "write", "input": json.loads(args)}]}
            ).encode()
        )
        inference._monitor_anthropic_json_response(response, entry)
    else:
        stream = mode in ("stream", "flush")
        fragments = [args[:4000], args[4000:]] if stream else [args]
        for part in fragments:
            fn = {"name": "write", "arguments": part}
            key = "delta" if stream else "message"
            choice = {key: {"tool_calls": [{"index": 0, "function": fn}]}}
            if mode in ("empty", "preamble"):
                choice[key]["content"] = "" if mode == "empty" else "Writing."
            elif mode == "legacy":
                choice[key] = {"content": "", "function_call": fn}
            inference._monitor_openai_chunk(entry, {"choices": [choice]}, streaming = stream)
        if mode == "flush":
            inference._flush_monitor_stream_tool_calls(entry)
    monitor.finish(entry)
    [row] = receipts
    assert len(monitor._entries[0].reply) < 550
    assert 12000 <= row.completion_tokens < 12015


@pytest.mark.parametrize(
    "endpoint", ["/v1/audio/transcriptions", "/v1/images/generations", "/v1/videos/generations"]
)
def test_media_previews_are_not_generated_tokens(receipts, endpoint):
    request = SimpleNamespace(
        state = SimpleNamespace(api_monitor_via_api_key = True),
        url = SimpleNamespace(path = endpoint),
        method = "POST",
    )

    async def preview():
        async with inference._monitored_media_request(
            request, model = "m", prompt = "filename", subject = "owner"
        ) as entry:
            inference.api_monitor.set_reply(entry, "transcribed text")

    asyncio.run(preview())
    [row] = receipts
    assert row.status == "completed" and not row.metered and not row.total_tokens


@pytest.mark.parametrize("silent_cancel", [False, True])
def test_subscription_stream_reports_usage(monkeypatch, receipts, silent_cancel):
    from core.inference import openai_codex_auth, openai_codex_client
    from models.inference import ChatCompletionRequest
    from .test_openai_codex_subscription import _codex_request

    class Client:
        def __init__(self, *args, **kwargs):
            pass

        async def stream(self, **kwargs):
            if silent_cancel:
                kwargs["cancel_event"].set()
                return
            yield 'data: {"choices":[{"delta":{"content":"hello"}}]}'
            yield 'data: {"choices":[],"usage":{"prompt_tokens":30,"completion_tokens":7,"total_tokens":37}}'

        async def close(self):
            pass

    async def resolve_access(*args, **kwargs):
        return "token", "acct"

    request = _codex_request(monkeypatch, ["gpt-x"])
    request.state.skip_api_monitor = False
    monkeypatch.setattr(openai_codex_client, "OpenAICodexClient", Client)
    monkeypatch.setattr(
        openai_codex_client, "subscription_catalog_matches_account", lambda *a: True
    )
    monkeypatch.setattr(openai_codex_client, "subscription_catalog_known", lambda *a: False)
    monkeypatch.setattr(openai_codex_client, "subscription_catalog_stale", lambda *a: False)
    monkeypatch.setattr(openai_codex_client, "saved_models_proven_for", lambda *a: True)
    monkeypatch.setattr(openai_codex_auth, "load_oauth_bundle", lambda *a: {"account_id": "acct"})
    monkeypatch.setattr(openai_codex_auth, "resolve_access", resolve_access)
    payload = ChatCompletionRequest(
        external_model = "gpt-x",
        provider_id = "chatgpt",
        stream = True,
        messages = [{"role": "user", "content": "hi"}],
    )

    async def run():
        response = await inference._proxy_to_external_provider(payload, request, "owner")
        async for _ in response.body_iterator:
            pass

    asyncio.run(run())
    [row] = receipts
    assert row.status == ("cancelled" if silent_cancel else "completed")
    assert row.total_tokens == (0 if silent_cancel else 37)


@pytest.mark.parametrize("reported", [False, True])
def test_a_stopped_in_process_message_settles_its_partial_output(monkeypatch, receipts, reported):
    backend = SimpleNamespace(models = {}, active_model_name = None)
    monkeypatch.setattr(inference, "get_inference_backend", lambda: backend)
    monkeypatch.setattr(inference, "_orchestrator_public_model_id", lambda _backend: None)
    monkeypatch.setattr(inference, "_monitor_context_length", lambda: None)

    async def stopped_completion(_chat_req, request, _subject):
        # The user stops the run; the in-process backend still returns what it generated.
        request.state.generation_cancel_event.set()
        message = {"role": "assistant", "content": "r" * 400}
        body = {"choices": [{"index": 0, "message": message}]}
        if reported:
            body["usage"] = {"prompt_tokens": 900, "completion_tokens": 100, "total_tokens": 1000}
        return SimpleNamespace(body = json.dumps(body))

    monkeypatch.setattr(inference, "openai_chat_completions", stopped_completion)
    payload = inference.AnthropicMessagesRequest(
        model = "m", max_tokens = 16, messages = [{"role": "user", "content": "hi"}]
    )
    request = SimpleNamespace(
        state = SimpleNamespace(), url = SimpleNamespace(path = "/v1/messages"), method = "POST"
    )
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(inference._anthropic_in_process_messages(payload, request, "owner"))
    [receipt] = receipts
    assert receipt.completion_tokens == 100


def test_tool_loop_keeps_completed_passes_on_error(monkeypatch):
    from .test_studio_tool_loop import FakeTransport, _run, _sse, _usage_line, _WEB_SEARCH_CALL
    from core.inference import studio_tool_loop

    class Interrupted(FakeTransport):
        def stream(self, **kwargs):
            if not self.turns:
                raise RuntimeError("interrupted")
            return super().stream(**kwargs)

    monkeypatch.setattr(studio_tool_loop, "execute_tool", lambda *a, **k: "result")
    monkeypatch.setattr(studio_tool_loop, "build_rag_autoinject", lambda *a, **k: None)
    monkeypatch.setattr(studio_tool_loop, "is_high_risk_tool_call", lambda *a, **k: False)
    transport = Interrupted(
        [
            [
                _WEB_SEARCH_CALL,
                _sse(finish = "tool_calls"),
                _usage_line(900, 100),
                "data: [DONE]",
            ]
        ]
    )
    reports = []
    with pytest.raises(RuntimeError, match = "interrupted"):
        _run(transport, on_pass_reported = reports.append)
    assert [usage["total_tokens"] for usage in reports] == [1000]
