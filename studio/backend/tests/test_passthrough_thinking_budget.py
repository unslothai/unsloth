# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import contextlib
import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

_BACKEND_DIR = str(Path(__file__).resolve().parent.parent)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from core.inference import cut_thought
from core.inference.llama_cpp import LlamaCppBackend

_CONTEXT = 4096
_PROMPT = 2000
_ANSWER = "Forty-two."
_TOOL = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Search the web.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
}
_RESPONSES_TOOL = {"type": "function", **_TOOL["function"]}
_ANTHROPIC_TOOL = {
    "name": "web_search",
    "description": "Search the web.",
    "input_schema": _TOOL["function"]["parameters"],
}
_OVERFLOW = json.dumps(
    {
        "error": {
            "code": 400,
            "message": "request (5000 tokens) exceeds the available context size (4096 tokens), try increasing it",
            "type": "exceed_context_size_error",
            "n_prompt_tokens": 5000,
            "n_ctx": 4096,
        }
    }
).encode()


class _LiveProcess:
    pid = None
    returncode = None

    def poll(self):
        return None


def _reply(body: dict) -> tuple[dict, str]:
    if body.get("thinking_budget_tokens") is None:
        return {"reasoning_content": "Checking each line. " * 50}, "length"
    return {"reasoning_content": "Checking each line.", "content": _ANSWER}, "stop"


def _sse(body: dict) -> list[str]:
    delta, finish = _reply(body)
    chunks = [{"choices": [{"index": 0, "delta": {key: value}}]} for key, value in delta.items()]
    chunks.append({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
    return [f"data: {json.dumps(chunk)}\n" for chunk in chunks] + ["data: [DONE]\n"]


def _completion(body: dict) -> dict:
    message, finish = _reply(body)
    return {
        "id": "chatcmpl-1",
        "object": "chat.completion",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", **message},
                "finish_reason": finish,
            }
        ],
        "usage": {"prompt_tokens": _PROMPT, "completion_tokens": 8, "total_tokens": _PROMPT + 8},
    }


def _studio(
    monkeypatch,
    bodies: list,
    prompt = lambda _messages: _PROMPT,
    overflow = False,
):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    import routes.inference as inference_route
    from auth.authentication import get_current_subject
    from utils.api_errors import install_api_error_handlers

    backend = LlamaCppBackend()
    backend._process = _LiveProcess()
    backend._healthy = True
    backend._port = 48861
    backend._effective_context_length = _CONTEXT
    backend._supports_reasoning = True
    backend._reasoning_style = "enable_thinking"
    backend._supports_tools = True
    backend._model_identifier = "unsloth/gemma-4-E2B-it-GGUF"

    @contextlib.contextmanager
    def stream_with_retry(_client, _url, payload, _cancel_event, **_kwargs):
        bodies.append(copy.deepcopy(payload))
        yield SimpleNamespace(status_code = 200, chunks = _sse(payload))

    monkeypatch.setattr(backend, "_stream_with_retry", stream_with_retry)
    monkeypatch.setattr(
        backend,
        "_iter_text_cancellable",
        lambda response, _e, first_token_deadline = None: iter(response.chunks),
    )
    monkeypatch.setattr(backend, "_maybe_recover_from_mtp_crash", lambda *_a, **_k: False)
    monkeypatch.setattr(backend, "count_chat_tokens", lambda messages, *_a, **_k: prompt(messages))

    def llama_server(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if overflow and len(bodies) == 1:
            return httpx.Response(400, content = _OVERFLOW)
        if body.get("stream"):
            return httpx.Response(
                200,
                content = "\n".join(_sse(body)).encode(),
                headers = {"content-type": "text/event-stream"},
            )
        return httpx.Response(200, json = _completion(body))

    real_async_client = httpx.AsyncClient
    monkeypatch.setattr(
        inference_route.httpx,
        "AsyncClient",
        lambda *_a, **kwargs: real_async_client(
            transport = httpx.MockTransport(llama_server), timeout = kwargs.get("timeout")
        ),
    )
    monkeypatch.setattr(inference_route, "get_llama_cpp_backend", lambda: backend)
    app = FastAPI()
    app.include_router(inference_route.router, prefix = "/v1")
    install_api_error_handlers(app)
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    return TestClient(app)


def _responses_stream_text(resp) -> str:
    text = ""
    for line in resp.text.splitlines():
        if line.startswith("data: "):
            event = json.loads(line[6:])
            if event.get("type") == "response.output_text.delta":
                text += event["delta"]
    return text


@pytest.mark.parametrize("stream", [False, True])
def test_a_responses_reply_keeps_room_for_its_answer(monkeypatch, stream):
    bodies: list[dict] = []
    resp = _studio(monkeypatch, bodies).post(
        "/v1/responses",
        json = {
            "model": "unsloth/gemma-4-E2B-it-GGUF",
            "input": "Count the lines.",
            "stream": stream,
        },
    )

    assert resp.status_code == 200, resp.text
    [body] = bodies
    assert body["thinking_budget_tokens"] == cut_thought.window_budget(_CONTEXT, _PROMPT)
    text = (
        _responses_stream_text(resp) if stream else resp.json()["output"][-1]["content"][0]["text"]
    )
    assert text == _ANSWER


@pytest.mark.parametrize("kv_budget", ["0", "1"])
def test_responses_counts_the_prompt_once_when_sizing_its_thought(monkeypatch, kv_budget):
    monkeypatch.setenv("UNSLOTH_LLAMA_ADMISSION_CONTROL", "1")
    monkeypatch.setenv("UNSLOTH_LLAMA_ADMISSION_KV_BUDGET", kv_budget)
    counts = []

    def count(messages):
        counts.append(messages)
        return _PROMPT

    bodies = []
    response = _studio(monkeypatch, bodies, prompt = count).post(
        "/v1/responses",
        json = {"model": "unsloth/gemma-4-E2B-it-GGUF", "input": "Count the lines.", "stream": True},
    )

    assert response.status_code == 200, response.text
    assert len(counts) == 1
    assert bodies[0]["thinking_budget_tokens"] == cut_thought.window_budget(_CONTEXT, _PROMPT)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("path", "request_body"),
    [
        ("/v1/responses", {"input": "Count the lines.", "tools": [_RESPONSES_TOOL]}),
        (
            "/v1/responses",
            {
                "input": "Count the lines.",
                "text": {
                    "format": {
                        "type": "json_schema",
                        "name": "count",
                        "schema": {"type": "object", "properties": {"n": {"type": "integer"}}},
                    }
                },
            },
        ),
        (
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "Hi"}], "tools": [_TOOL]},
        ),
        (
            "/v1/messages",
            {
                "messages": [{"role": "user", "content": "Hi"}],
                "max_tokens": 8192,
                "tools": [_ANTHROPIC_TOOL],
            },
        ),
    ],
)
def test_every_client_tool_passthrough_sends_the_window_budget(
    monkeypatch, path, request_body, stream
):
    bodies: list[dict] = []
    resp = _studio(monkeypatch, bodies).post(
        path,
        json = {"model": "unsloth/gemma-4-E2B-it-GGUF", "stream": stream, **request_body},
    )

    assert resp.status_code == 200, resp.text
    assert bodies[0]["thinking_budget_tokens"] == cut_thought.window_budget(_CONTEXT, _PROMPT)
    assert _ANSWER in resp.text


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "grammar",
    [{"grammar": 'root ::= "yes" | "no"'}, {"json_schema": {"type": "object"}}],
)
def test_a_raw_grammar_gets_no_automatic_cap(monkeypatch, grammar, stream):
    bodies: list[dict] = []
    resp = _studio(monkeypatch, bodies).post(
        "/v1/chat/completions",
        json = {
            "model": "unsloth/gemma-4-E2B-it-GGUF",
            "stream": stream,
            "messages": [{"role": "user", "content": "Hi"}],
            **grammar,
        },
    )

    assert resp.status_code == 200, resp.text
    assert bodies[0].keys() >= grammar.keys()
    assert "thinking_budget_tokens" not in bodies[0]


@pytest.mark.parametrize("path", ["/v1/responses", "/v1/chat/completions"])
def test_thinking_off_sends_no_budget(monkeypatch, path):
    bodies: list[dict] = []
    request_body = (
        {"input": "Hi", "tools": [_RESPONSES_TOOL], "reasoning": {"effort": "none"}}
        if path == "/v1/responses"
        else {
            "messages": [{"role": "user", "content": "Hi"}],
            "tools": [_TOOL],
            "enable_thinking": False,
        }
    )
    resp = _studio(monkeypatch, bodies).post(
        path, json = {"model": "unsloth/gemma-4-E2B-it-GGUF", "stream": True, **request_body}
    )

    assert resp.status_code == 200, resp.text
    assert bodies[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "thinking_budget_tokens" not in bodies[0]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    ("path", "request_body"),
    [
        ("/v1/chat/completions", {"tools": [_TOOL]}),
        ("/v1/messages", {"max_tokens": 8192, "tools": [_ANTHROPIC_TOOL]}),
    ],
)
def test_a_retry_after_an_overflow_is_budgeted_for_the_shorter_prompt(
    monkeypatch, path, request_body, stream
):
    bodies: list[dict] = []
    history = []
    for turn in range(8):
        history.append({"role": "user", "content": f"Question {turn} " + "x" * 2000})
        history.append({"role": "assistant", "content": f"Answer {turn} " + "y" * 2000})
    history.append({"role": "user", "content": "And the last one?"})
    studio = _studio(
        monkeypatch,
        bodies,
        prompt = lambda messages: 5000 if len(messages) > 12 else 3500,
        overflow = True,
    )
    resp = studio.post(
        path,
        json = {
            "model": "unsloth/gemma-4-E2B-it-GGUF",
            "stream": stream,
            "messages": history,
            "context_overflow": "truncate_middle",
            **request_body,
        },
    )

    assert resp.status_code == 200, resp.text
    first, retry = bodies
    assert "thinking_budget_tokens" not in first
    assert len(retry["messages"]) <= 12
    assert retry["thinking_budget_tokens"] == cut_thought.window_budget(
        _CONTEXT, 3500, retry["max_tokens"]
    )
    assert _ANSWER in resp.text


def test_a_replayed_cut_is_budgeted_for_the_prompt_it_sends(monkeypatch):
    from core.inference import prefix_boundary

    prefix_boundary.clear()
    bodies: list[dict] = []
    history = []
    for turn in range(8):
        history.append({"role": "user", "content": f"Question {turn} " + "x" * 2000})
        history.append({"role": "assistant", "content": f"Answer {turn} " + "y" * 2000})
    history.append({"role": "user", "content": "And the last one?"})
    studio = _studio(
        monkeypatch,
        bodies,
        prompt = lambda messages: 5000 if len(messages) > 12 else _PROMPT,
        overflow = True,
    )
    request = {
        "model": "unsloth/gemma-4-E2B-it-GGUF",
        "messages": history,
        "tools": [_TOOL],
        "context_overflow": "truncate_oldest",
    }
    try:
        assert studio.post("/v1/chat/completions", json = request).status_code == 200
        resp = studio.post("/v1/chat/completions", json = request)
    finally:
        prefix_boundary.clear()

    assert resp.status_code == 200, resp.text
    replayed = bodies[-1]
    assert len(bodies) == 3 and len(replayed["messages"]) < len(history)
    assert replayed["thinking_budget_tokens"] == cut_thought.window_budget(_CONTEXT, _PROMPT)


@pytest.mark.parametrize("requested", [300, 5000])
def test_an_anthropic_budget_is_capped_by_the_window(monkeypatch, requested):
    bodies: list[dict] = []
    resp = _studio(monkeypatch, bodies).post(
        "/v1/messages",
        json = {
            "model": "unsloth/gemma-4-E2B-it-GGUF",
            "max_tokens": 8192,
            "messages": [{"role": "user", "content": "Hi"}],
            "tools": [_ANTHROPIC_TOOL],
            "thinking": {"type": "enabled", "budget_tokens": requested},
        },
    )

    assert resp.status_code == 200, resp.text
    assert bodies[0]["thinking_budget_tokens"] == min(
        requested, cut_thought.window_budget(_CONTEXT, _PROMPT)
    )


_ASK = {"messages": [{"role": "user", "content": "Hi"}]}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize(
    "path, request_body",
    [
        ("/v1/chat/completions", _ASK),
        ("/v1/chat/completions", {**_ASK, "tools": [_TOOL]}),
        ("/v1/messages", {**_ASK, "max_tokens": 8192}),
        ("/v1/messages", {**_ASK, "max_tokens": 8192, "tools": [_ANTHROPIC_TOOL]}),
        ("/v1/responses", {"input": "Hi"}),
        ("/v1/responses", {"input": "Hi", "tools": [{"type": "function", **_TOOL["function"]}]}),
    ],
)
@pytest.mark.parametrize("budget, sent", [(90, 90), (-1, 2**31 - 1)])
def test_every_request_carries_a_budget_changed_since_launch(
    monkeypatch, path, request_body, stream, budget, sent
):
    import routes.inference as inference_route

    bodies: list[dict] = []
    client = _studio(monkeypatch, bodies)
    backend = inference_route.get_llama_cpp_backend()
    backend._launched_reasoning_budget = (64, "old")
    backend._reasoning_budget, backend._reasoning_budget_message = budget, "Answer now."
    monkeypatch.setattr(cut_thought, "window_budget", lambda _ctx, _prompt, _max, asked: asked)
    resp = client.post(
        path, json = {"model": "unsloth/gemma-4-E2B-it-GGUF", "stream": stream, **request_body}
    )

    assert resp.status_code == 200, resp.text
    assert bodies[0]["thinking_budget_tokens"] == sent
    assert bodies[0]["reasoning_budget_message"] == "Answer now."


def test_a_clients_own_budget_outranks_a_budget_changed_since_launch(monkeypatch):
    import routes.inference as inference_route

    bodies: list[dict] = []
    client = _studio(monkeypatch, bodies)
    backend = inference_route.get_llama_cpp_backend()
    backend._launched_reasoning_budget, backend._reasoning_budget = (64, ""), 2000
    resp = client.post(
        "/v1/messages",
        json = {
            **_ASK,
            "model": "unsloth/gemma-4-E2B-it-GGUF",
            "max_tokens": 8192,
            "thinking": {"type": "enabled", "budget_tokens": 1024},
        },
    )

    assert resp.status_code == 200, resp.text
    assert bodies[0]["thinking_budget_tokens"] == 1024


def test_an_unchanged_budget_sends_nothing_new():
    from core.inference.llama_cpp import with_current_reasoning_budget

    backend = SimpleNamespace(
        _launched_reasoning_budget = (64, "x"),
        _reasoning_budget = 64,
        _reasoning_budget_message = "x",
    )
    body = {"messages": []}
    assert with_current_reasoning_budget(backend, body) is body
    assert with_current_reasoning_budget(SimpleNamespace(), body) is body
