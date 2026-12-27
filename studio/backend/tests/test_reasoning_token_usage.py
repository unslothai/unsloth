# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import http.server
import json
import subprocess
import sys
import threading
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import get_current_subject
import routes.inference as inference_route
from core.inference.api_monitor import ApiMonitor
from core.inference.llama_cpp import LlamaCppBackend
from models.inference import ChatCompletionRequest, ChatMessage, ResponsesUsage
from .llama_backend_double import FakeLlamaCppBackend
from .test_llama_cpp_tool_loop import (
    _backend_and_payloads,
    _done,
    _run_tool_loop,
    _sse,
    _usage_done,
)
from .test_responses_tool_passthrough import TestResponsesStreamAdapter as _ResponsesAdapter
from .test_sf_client_tools_passthrough import (
    LOOKUP_TOOL,
    _CALL_XML,
    _ScriptedBackend,
    _ToolLoopBackend,
    _call,
    _collect_sse,
    _fixed,
    _json_body,
    _request,
    _sse_objects,
)

ZERO_DETAILS = {
    "reasoning_tokens": 0,
    "audio_tokens": 0,
    "accepted_prediction_tokens": 0,
    "rejected_prediction_tokens": 0,
}


def _details(reasoning_tokens):
    return {**ZERO_DETAILS, "reasoning_tokens": reasoning_tokens}


class _ReasoningGguf(FakeLlamaCppBackend):
    def __init__(self, usage):
        self.usage = usage

    def generate_chat_completion(self, **kwargs):
        yield "answer"
        yield {"type": "metadata", "usage": self.usage, "timings": None}


GGUF_USAGE = {
    "prompt_tokens": 10,
    "completion_tokens": 50,
    "total_tokens": 60,
    "completion_tokens_details": {"reasoning_tokens": 40},
}


def _client(monkeypatch, usage):
    monkeypatch.setattr(inference_route, "get_llama_cpp_backend", lambda: _ReasoningGguf(usage))
    monkeypatch.setattr(inference_route, "_effective_enable_tools", lambda payload: False)
    app = FastAPI()
    app.include_router(inference_route.router)
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    return TestClient(app)


def _chat(client, **extra):
    return client.post(
        "/chat/completions",
        json = {"messages": [{"role": "user", "content": "hi"}], "stream": False, **extra},
    )


def test_gguf_reasoning_count_reaches_the_non_streaming_usage(monkeypatch):
    usage = _chat(_client(monkeypatch, GGUF_USAGE)).json()["usage"]
    assert usage["completion_tokens_details"] == _details(40)


def test_gguf_reasoning_counts_sum_over_n_choices(monkeypatch):
    usage = _chat(_client(monkeypatch, GGUF_USAGE), n = 2).json()["usage"]
    assert usage["completion_tokens"] == 100
    assert usage["completion_tokens_details"] == _details(80)


def test_gguf_without_reasoning_reports_zero(monkeypatch):
    usage = _chat(_client(monkeypatch, {"prompt_tokens": 1, "completion_tokens": 2})).json()[
        "usage"
    ]
    assert usage["completion_tokens_details"] == ZERO_DETAILS


def test_stream_usage_chunk_carries_the_reasoning_count():
    line = inference_route._openai_stream_usage_chunk(
        SimpleNamespace(stream_options = {"include_usage": True}),
        "chatcmpl-x",
        0,
        "m",
        GGUF_USAGE,
        None,
    )
    usage = json.loads(line.removeprefix("data: "))["usage"]
    assert usage["completion_tokens_details"] == _details(40)


def test_responses_usage_reports_output_reasoning_tokens(monkeypatch):
    body = (
        _client(monkeypatch, GGUF_USAGE)
        .post("/responses", json = {"model": "default", "input": "hi"})
        .json()
    )
    assert body["usage"]["output_tokens_details"] == {"reasoning_tokens": 40}
    assert ResponsesUsage().model_dump()["output_tokens_details"] == {"reasoning_tokens": 0}


def test_estimate_is_bounded_and_never_overrides_an_exact_count():
    estimate = inference_route._with_reasoning_estimate
    usage = {"completion_tokens": 40}
    assert estimate(usage, 30, 10)["completion_tokens_details"]["reasoning_tokens"] == 30
    assert estimate(usage, 1, 10_000)["completion_tokens_details"]["reasoning_tokens"] == 1
    assert estimate(usage, 10, 0)["completion_tokens_details"]["reasoning_tokens"] == 40
    assert estimate({"completion_tokens": 0}, 10, 0)["completion_tokens_details"] == {
        "reasoning_tokens": 0
    }
    assert estimate(usage, 0, 10) is usage
    assert estimate(GGUF_USAGE, 1, 10) is GGUF_USAGE
    assert estimate(None, 5, 5) is None


def _backend_with_tokenizer(tokens):
    backend = LlamaCppBackend.__new__(LlamaCppBackend)
    backend._llama_post_json = lambda path, body: (
        {"tokens": tokens} if path == "/tokenize" else None
    )
    return backend


def test_llama_reasoning_tokens_tokenizes_and_never_exceeds_the_completion():
    assert _backend_with_tokenizer([1] * 7).reasoning_tokens("thinking", 50) == 7
    assert _backend_with_tokenizer([1] * 70).reasoning_tokens("thinking", 50) == 50
    assert _backend_with_tokenizer(None).reasoning_tokens("a" * 20, 50) == 5
    assert _backend_with_tokenizer([1] * 7).reasoning_tokens("", 50) == 0
    assert _backend_with_tokenizer([1] * 7).reasoning_tokens("thinking", 0) == 0


def test_llama_tool_loop_metadata_counts_reasoning_from_every_pass(monkeypatch):
    stream = [
        _sse({"reasoning_content": "Let me think"}),
        _sse({"reasoning_content": " about it."}),
        _sse({"content": "42"}),
        _usage_done({"prompt_tokens": 5, "completion_tokens": 20}),
        _done(),
    ]
    backend, _ = _backend_and_payloads(monkeypatch, [stream])
    seen = []
    monkeypatch.setattr(
        backend,
        "_llama_post_json",
        lambda path, body: seen.append(body["content"]) or {"tokens": [0] * 6},
    )

    events = _run_tool_loop(backend, [{"role": "user", "content": "hi"}], [])

    usage = [e for e in events if e.get("type") == "metadata"][-1]["usage"]
    assert usage["completion_tokens_details"] == {"reasoning_tokens": 6}
    assert seen[-1] == "Let me think about it."


def test_llama_tool_loop_without_reasoning_adds_no_details(monkeypatch):
    stream = [
        _sse({"content": "42"}),
        _usage_done({"prompt_tokens": 5, "completion_tokens": 2}),
        _done(),
    ]
    backend, _ = _backend_and_payloads(monkeypatch, [stream])

    events = _run_tool_loop(backend, [{"role": "user", "content": "hi"}], [])

    usage = [e for e in events if e.get("type") == "metadata"][-1]["usage"]
    assert "completion_tokens_details" not in usage


def _llama_server(sse_body: str, token_count: int):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            self.rfile.read(int(self.headers.get("Content-Length", 0)))
            if self.path == "/tokenize":
                data, kind = json.dumps({"tokens": [0] * token_count}), "application/json"
            else:
                data, kind = sse_body, "text/event-stream"
            data = data.encode()
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target = server.serve_forever, daemon = True).start()
    return server


@pytest.fixture
def llama_server_backend():
    made = []

    def make(sse_body: str, token_count: int):
        server = _llama_server(sse_body, token_count)
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        made.append((server, child))
        backend = LlamaCppBackend()
        backend._process = child
        backend._port = server.server_address[1]
        backend._healthy = True
        backend._model_identifier = "unsloth/test-GGUF"
        return backend

    yield make
    for server, child in made:
        child.kill()
        child.wait()
        server.shutdown()
        server.server_close()


def test_llama_chat_stream_counts_reasoning_with_the_server_tokenizer(llama_server_backend):
    sse = "".join(
        _sse(delta).replace("\n", "\n\n")
        for delta in ({"reasoning_content": "Thinking hard"}, {"content": "Done."})
    )
    sse += _usage_done({"prompt_tokens": 4, "completion_tokens": 12}).replace("\n", "\n\n")
    sse += "data: [DONE]\n\n"
    backend = llama_server_backend(sse, 9)

    events = list(
        backend.generate_chat_completion([{"role": "user", "content": "hi"}], max_tokens = 16)
    )

    usage = [e for e in events if isinstance(e, dict) and e.get("type") == "metadata"][-1]["usage"]
    assert usage["completion_tokens"] == 12
    assert usage["completion_tokens_details"] == {"reasoning_tokens": 9}


def test_passthrough_usage_gets_the_reasoning_count():
    backend = _backend_with_tokenizer([1] * 3)
    usage = {"completion_tokens": 8}

    assert asyncio.run(inference_route._add_reasoning_tokens(usage, ["ab", "c"], backend))
    assert usage["completion_tokens_details"] == {"reasoning_tokens": 3}
    assert not asyncio.run(inference_route._add_reasoning_tokens({}, [], backend))
    assert not asyncio.run(inference_route._add_reasoning_tokens(None, ["x"], backend))
    assert not asyncio.run(
        inference_route._add_reasoning_tokens({"completion_tokens": 1}, ["x"], SimpleNamespace())
    )


def _passthrough_llama():
    return SimpleNamespace(
        base_url = "http://llama.test",
        context_length = 4096,
        _request_reasoning_kwargs = lambda *_args, **_kwargs: None,
        reasoning_tokens = lambda text, completion: min(len(text), completion),
    )


def _passthrough_payload(**kwargs):
    return ChatCompletionRequest(
        model = "default", messages = [ChatMessage(role = "user", content = "hi")], **kwargs
    )


def test_passthrough_stream_usage_chunk_counts_relayed_reasoning(monkeypatch):
    lines = [
        'data: {"id":"c","choices":[{"index":0,"delta":{"reasoning_content":"think"}}]}',
        'data: {"id":"c","choices":[{"index":0,"delta":{"reasoning_content":"ing"}}]}',
        'data: {"id":"c","choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}',
        'data: {"id":"c","choices":[],"usage":{"prompt_tokens":3,"completion_tokens":9,"total_tokens":12}}',
    ]

    async def fake_send(*_args, **_kwargs):
        return httpx.Response(200, content = b"")

    async def fake_items(*_args, **_kwargs):
        for line in lines:
            yield line

    class _Connected:
        async def is_disconnected(self):
            return False

    monkeypatch.setattr(inference_route, "_send_stream_with_preheader_cancel", fake_send)
    monkeypatch.setattr(inference_route, "_aiter_llama_stream_items", fake_items)
    monkeypatch.setattr(inference_route, "api_monitor", ApiMonitor(max_entries = 3))

    async def _run():
        response = await inference_route._openai_passthrough_stream(
            _Connected(),
            threading.Event(),
            _passthrough_llama(),
            _passthrough_payload(stream = True, stream_options = {"include_usage": True}),
            "gguf",
            "chatcmpl-test",
            monitor_id = None,
        )
        return [chunk async for chunk in response.body_iterator]

    usage = [o for o in _sse_objects(asyncio.run(_run())) if o.get("usage")][-1]["usage"]
    assert usage["completion_tokens"] == 9
    assert usage["completion_tokens_details"] == {"reasoning_tokens": 8}


def test_passthrough_non_streaming_body_counts_reasoning(monkeypatch):
    upstream = {
        "id": "c",
        "object": "chat.completion",
        "created": 1,
        "model": "gguf",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "ok", "reasoning_content": "thinking"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 9, "total_tokens": 12},
    }

    class _Client:
        async def post(
            self,
            _url,
            json = None,
            timeout = None,
            headers = None,
        ):
            return httpx.Response(200, json = upstream)

        async def aclose(self):
            pass

    monkeypatch.setattr(inference_route, "_cancelable_nonstreaming_client", lambda: _Client())
    response = asyncio.run(
        inference_route._openai_passthrough_non_streaming(
            _passthrough_llama(), _passthrough_payload(), "gguf", monitor_id = None
        )
    )
    usage = json.loads(response.body)["usage"]
    assert usage["completion_tokens_details"] == {"reasoning_tokens": 8}


def test_passthrough_nudge_counts_both_attempts_reasoning(monkeypatch):
    def reply(reasoning, completion):
        return {
            "id": "c",
            "object": "chat.completion",
            "created": 1,
            "model": "gguf",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "ok",
                        "reasoning_content": reasoning,
                    },
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": 3,
                "completion_tokens": completion,
                "total_tokens": 3 + completion,
            },
        }

    replies = [reply("r" * 30, 40), reply("s" * 10, 20)]

    class _Client:
        async def post(
            self,
            _url,
            json = None,
            timeout = None,
            headers = None,
        ):
            return httpx.Response(200, json = replies.pop(0))

        async def aclose(self):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args):
            return None

    monkeypatch.setattr(inference_route, "_cancelable_nonstreaming_client", lambda: _Client())
    monkeypatch.setattr(inference_route, "nudge_enabled", lambda *_a, **_k: True)
    monkeypatch.setattr(inference_route, "nudge_should_retry", lambda *_a, **_k: True)
    monkeypatch.setattr(inference_route, "response_has_promotable_calls", lambda *_a, **_k: True)
    monkeypatch.setattr(inference_route, "_nudge_retry_messages", lambda *_a, **_k: [])
    tool = {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}
    response = asyncio.run(
        inference_route._openai_passthrough_non_streaming(
            _passthrough_llama(), _passthrough_payload(tools = [tool]), "gguf", monitor_id = None
        )
    )
    usage = json.loads(response.body)["usage"]
    assert usage["completion_tokens"] == 60
    assert usage["completion_tokens_details"] == {"reasoning_tokens": 40}


SF_STATS = {"usage": {"prompt_tokens": 5, "completion_tokens": 40, "total_tokens": 45}}
SF_REPLY = "<think>" + "r" * 30 + "</think>" + "a" * 10


def test_safetensors_non_streaming_estimates_reasoning_tokens(monkeypatch):
    backend = _ScriptedBackend(_fixed(SF_REPLY), stats = SF_STATS)
    body = _json_body(
        _call(
            _request(stream = False, enable_thinking = True),
            monkeypatch,
            backend,
            supports_tools = False,
            supports_reasoning = True,
        )
    )
    assert body["choices"][0]["message"]["reasoning_content"] == "r" * 30
    assert body["usage"]["completion_tokens_details"] == _details(30)


def test_safetensors_n_choices_sum_their_reasoning_tokens(monkeypatch):
    backend = _ScriptedBackend(_fixed(SF_REPLY), stats = SF_STATS)
    body = _json_body(
        _call(
            _request(stream = False, enable_thinking = True, n = 2),
            monkeypatch,
            backend,
            supports_tools = False,
            supports_reasoning = True,
        )
    )
    assert body["usage"]["completion_tokens"] == 80
    assert body["usage"]["completion_tokens_details"] == _details(60)


def test_safetensors_stream_usage_chunk_estimates_reasoning_tokens(monkeypatch):
    backend = _ScriptedBackend(_fixed(SF_REPLY), stats = SF_STATS)
    response = _call(
        _request(stream = True, enable_thinking = True, stream_options = {"include_usage": True}),
        monkeypatch,
        backend,
        supports_tools = False,
        supports_reasoning = True,
    )
    objects = _sse_objects(_collect_sse(response))
    usage = [o for o in objects if o.get("usage")][-1]["usage"]
    assert usage["completion_tokens_details"] == _details(30)


class _TwoPassLoop(_ToolLoopBackend):
    def generate_chat_completion_with_tools(
        self,
        *,
        stats_holder = None,
        **kwargs,
    ):
        stats_holder["stats"] = SF_STATS
        yield {"type": "content", "text": "<think>" + "r" * 30 + "</think>"}
        yield {
            "type": "tool_start",
            "tool_name": "web_search",
            "tool_call_id": "t1",
            "arguments": {},
        }
        yield {"type": "tool_end", "tool_name": "web_search", "tool_call_id": "t1", "result": "x"}
        yield {"type": "content", "text": "a" * 10}


def test_safetensors_tool_loop_counts_reasoning_from_earlier_passes(monkeypatch):
    body = _json_body(
        _call(
            _request(stream = False, enable_tools = True, enable_thinking = True),
            monkeypatch,
            _TwoPassLoop(_fixed("")),
            supports_reasoning = True,
        )
    )
    assert body["choices"][0]["message"]["content"] == "a" * 10
    assert body["usage"]["completion_tokens_details"] == _details(30)


def test_safetensors_nudge_keeps_the_dropped_attempts_reasoning(monkeypatch):
    replies = iter(["<think>" + "r" * 30 + "</think>" + '<tool_call>{"name": "lookup"', _CALL_XML])
    usage = {"prompt_tokens": 5, "completion_tokens": 20, "total_tokens": 25}
    backend = _ScriptedBackend(
        lambda messages, tools: [next(replies)],
        stats = [{"usage": usage}, {"usage": usage}],
    )
    body = _json_body(
        _call(
            _request(
                tools = [LOOKUP_TOOL], stream = False, nudge_tool_calls = True, enable_thinking = True
            ),
            monkeypatch,
            backend,
            supports_reasoning = True,
        )
    )
    assert len(backend.calls) == 2
    assert not body["choices"][0]["message"].get("reasoning_content")
    assert body["usage"]["completion_tokens"] == 40
    assert body["usage"]["completion_tokens_details"]["reasoning_tokens"] > 0


def test_gguf_responses_stream_counts_reasoning(monkeypatch):
    _ResponsesAdapter._install_stream_mock(
        monkeypatch,
        [
            {"choices": [{"index": 0, "delta": {"reasoning_content": "thinking"}}]},
            {"choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]},
            {
                "choices": [],
                "usage": {"prompt_tokens": 3, "completion_tokens": 12, "total_tokens": 15},
            },
        ],
    )
    backend = inference_route.get_llama_cpp_backend()
    backend.reasoning_tokens = lambda text, completion: min(len(text), completion)
    monkeypatch.setattr(inference_route, "get_llama_cpp_backend", lambda: backend)
    adapter = _ResponsesAdapter()
    lines = adapter._stream_lines(
        inference_route.ResponsesRequest(input = "hi", stream = True),
        [ChatMessage(role = "user", content = "hi")],
    )
    [done] = adapter._payloads(lines, "response.completed")
    assert done["response"]["usage"]["output_tokens"] == 12
    assert done["response"]["usage"]["output_tokens_details"] == {"reasoning_tokens": 8}
