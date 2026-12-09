# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""/v1/messages drops an empty stop sequence, as the OpenAI routes do, before any backend sees it."""

import asyncio
import contextlib
import copy
import json
import os
import sys
from types import SimpleNamespace

import pytest
from starlette.requests import Request
from starlette.responses import JSONResponse, StreamingResponse

_backend = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, _backend)

import routes.inference as inf_mod
from core.inference.llama_admission import reset_llama_admission_queues
from core.inference.llama_cpp import LlamaCppBackend
from models.inference import AnthropicMessagesRequest
from routes.inference import anthropic_messages
from state.tool_policy import reset_tool_policy

_REPLY = "one,two,END,three"
# An empty string beside a real stop sequence, a whitespace-only one and a repeat.
_MIXED = ["", "END", " ", "END"]
_KEPT = ["END", " ", "END"]


def _llama_server_chunks(body: dict) -> list[str]:
    """A llama-server from before llama.cpp #32093: an empty stop string matches at position 0."""
    hits = [stop for stop in body.get("stop") or [] if stop in _REPLY]
    word = min(hits, key = _REPLY.index) if hits else None
    content = _REPLY if word is None else _REPLY[: _REPLY.index(word)]
    finish = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
    if body.get("verbose"):
        finish["__verbose"] = {"stopping_word": word or ""}
    chunks = [
        {"choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}]},
        finish,
        {"choices": [], "usage": {"prompt_tokens": 5, "completion_tokens": 7}},
    ]
    return [f"data: {json.dumps(chunk)}\n" for chunk in chunks] + ["data: [DONE]\n"]


def _llama_backend(monkeypatch, bodies: list):
    real = LlamaCppBackend.__new__(LlamaCppBackend)
    real._process = object()
    real._healthy = True
    real._port = 48847
    real._api_key = None
    real._effective_context_length = 4096
    real._supports_reasoning = False
    real._supports_preserve_thinking = False

    @contextlib.contextmanager
    def fake_stream(_client, _url, payload, _cancel_event, **_kwargs):
        bodies.append(copy.deepcopy(payload))
        chunks = _llama_server_chunks(payload)
        yield SimpleNamespace(status_code = 200, chunks = chunks, close = lambda: None)

    monkeypatch.setattr(real, "_stream_with_retry", fake_stream)
    monkeypatch.setattr(
        real, "_iter_text_cancellable", lambda response, *_a, **_k: iter(response.chunks)
    )
    monkeypatch.setattr(inf_mod, "current_date_prompt_line", lambda **_kwargs: "")
    backend = SimpleNamespace(
        is_loaded = True,
        is_vision = False,
        supports_tools = True,
        context_length = 4096,
        count_chat_tokens = lambda *args, **kwargs: 5,
        generate_chat_completion = real.generate_chat_completion,
        generate_chat_completion_with_tools = real.generate_chat_completion_with_tools,
    )
    monkeypatch.setattr(inf_mod, "get_llama_cpp_backend", lambda: backend)


@pytest.fixture(autouse = True)
def _reset_state():
    reset_tool_policy()
    reset_llama_admission_queues()
    yield
    reset_tool_policy()
    reset_llama_admission_queues()


async def _still_connected():
    await asyncio.Event().wait()


async def _message(payload: AnthropicMessagesRequest) -> dict:
    """The reply as one Messages body, whichever way it was served."""
    scope = {"type": "http", "method": "POST", "path": "/v1/messages", "headers": []}
    request = Request(scope, _still_connected)
    response = await anthropic_messages(payload, request = request, current_subject = "t")
    if not payload.stream:
        return json.loads(response.body)
    raw = "".join([c.decode() if isinstance(c, bytes) else c async for c in response.body_iterator])
    events = [json.loads(line[6:]) for line in raw.splitlines() if line.startswith("data: ")]
    [delta] = [event["delta"] for event in events if event["type"] == "message_delta"]
    text = "".join(
        event["delta"].get("text", "") for event in events if event["type"] == "content_block_delta"
    )
    return {**delta, "content": [{"type": "text", "text": text}]}


def _serve(stop_sequences, **fields) -> dict:
    payload = AnthropicMessagesRequest(
        max_tokens = 32,
        messages = [{"role": "user", "content": "Count."}],
        stop_sequences = stop_sequences,
        **fields,
    )
    return asyncio.run(_message(payload))


_PATHS = {"plain": {}, "server-tools": {"enable_tools": True, "permission_mode": "off"}}


def _ask(monkeypatch, path: str, stream: bool, stop_sequences):
    """One GGUF turn: the reply, and every request body llama-server was sent."""
    bodies: list = []
    _llama_backend(monkeypatch, bodies)
    message = _serve(stop_sequences, stream = stream, **_PATHS[path])
    assert bodies, "the request never reached llama-server"
    return message, bodies


def _text(message) -> str:
    return "".join(block.get("text", "") for block in message["content"])


_BOTH = pytest.mark.parametrize("stream", [False, True], ids = ["json", "sse"])
_EVERY_PATH = pytest.mark.parametrize("path", list(_PATHS))


@_BOTH
@_EVERY_PATH
def test_an_empty_stop_sequence_is_not_sent_to_llama_server(monkeypatch, path, stream):
    message, bodies = _ask(monkeypatch, path, stream, _MIXED)

    assert [body.get("stop") for body in bodies] == [_KEPT] * len(bodies)
    assert _text(message) == "one,two,"
    assert message["stop_reason"] == "stop_sequence"
    assert message["stop_sequence"] == "END"


@_BOTH
@_EVERY_PATH
def test_only_empty_stop_sequences_send_no_stop_list(monkeypatch, path, stream):
    message, bodies = _ask(monkeypatch, path, stream, [""])

    assert [body.get("stop") for body in bodies] == [None] * len(bodies)
    assert _text(message) == _REPLY
    assert message["stop_reason"] == "end_turn"


def test_only_empty_stop_sequences_are_the_same_request_as_none(monkeypatch):
    # Neither asks llama-server to name the word it stopped on, so a server-side reverse prompt
    # (-r) reads as end_turn for both.
    _, only_empty = _ask(monkeypatch, "plain", False, [""])
    _, omitted = _ask(monkeypatch, "plain", False, None)

    assert only_empty == omitted
    assert not any("stop" in body or "verbose" in body for body in only_empty)


# Chat drops an empty stop sequence again itself; the list it is handed is already clean.
def test_an_in_process_model_is_handed_no_empty_stop_sequence(monkeypatch):
    handed: list = []

    async def fake_chat(chat_req, request, subject):
        handed.append(chat_req.stop)
        return JSONResponse(
            {"choices": [{"message": {"content": _REPLY}, "finish_reason": "stop"}]}
        )

    async def no_switch(*_args, **_kwargs):
        return None

    resident = SimpleNamespace(
        active_model_name = "m", models = {"m": {"is_mlx": True, "is_vision": False}}
    )
    for name, value in [
        ("openai_chat_completions", fake_chat),
        ("get_inference_backend", lambda: resident),
        ("get_llama_cpp_backend", lambda: SimpleNamespace(is_loaded = False)),
        ("_maybe_auto_switch_model", no_switch),
        ("_detect_safetensors_features", lambda *args, **kwargs: {}),
    ]:
        monkeypatch.setattr(inf_mod, name, value)

    _serve(_MIXED, model = "m")

    assert handed == [_KEPT]


# The Connection hand-off sends no stop list: the Messages relay cuts the reply itself, skipping the
# empty sequence, so it can report which sequence hit.
def test_a_connection_model_is_cut_at_the_first_non_empty_stop_sequence(monkeypatch):
    handed: list = []

    async def fake_produce(chat_payload, request, subject, *, cancel_on_disconnect):
        handed.append(chat_payload.stop)
        done = {"choices": [{"index": 0, "delta": {"content": _REPLY}, "finish_reason": "stop"}]}
        lines = [f"data: {json.dumps(done)}\n\n", "data: [DONE]\n\n"]
        return StreamingResponse(iter(lines), media_type = "text/event-stream")

    monkeypatch.setattr(inf_mod, "_connection_model_ref", lambda model: ("provider-1", "remote"))
    monkeypatch.setattr(inf_mod, "produce_openai_chat_completions", fake_produce)

    message = _serve(_MIXED, model = "remote")

    assert handed == [None]
    assert _text(message) == "one,two,"
    assert message["stop_reason"] == "stop_sequence"
    assert message["stop_sequence"] == "END"
