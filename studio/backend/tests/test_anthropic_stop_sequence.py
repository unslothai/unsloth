# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import asyncio
import contextlib
import copy
import json
import os
import sys
from types import SimpleNamespace

import httpx
import pytest

_backend = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, _backend)

import routes.inference as inf_mod
from core.inference.llama_admission import reset_llama_admission_queues
from core.inference.llama_cpp import LlamaCppBackend
from models.inference import AnthropicMessagesRequest
from routes.inference import anthropic_messages
from state.tool_policy import reset_tool_policy

_REPLY = "1, 2, 3, 4, 5, 6"


def _llama_server_reply(body: dict):
    hits = [stop for stop in body.get("stop") or [] if stop in _REPLY]
    word = min(hits, key = _REPLY.index) if hits else ""
    extra = {}
    if body.get("verbose"):
        verbose = {"stopping_word": word, "stop_type": "word" if word else "eos"}
        fields = body.get("response_fields")
        extra["__verbose"] = {k: v for k, v in verbose.items() if not fields or k in fields}
    return (_REPLY[: _REPLY.index(word)] if word else _REPLY), extra


def _sse_lines(body: dict) -> list[str]:
    content, extra = _llama_server_reply(body)
    chunks = [
        {"choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}]},
        {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], **extra},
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
    real._reasoning_always_on = False
    real._reasoning_style = "enable_thinking"
    real._supports_preserve_thinking = False

    @contextlib.contextmanager
    def fake_stream(_client, _url, payload, _cancel_event, **_kwargs):
        bodies.append(copy.deepcopy(payload))
        yield SimpleNamespace(status_code = 200, chunks = _sse_lines(payload), close = lambda: None)

    monkeypatch.setattr(real, "_stream_with_retry", fake_stream)
    monkeypatch.setattr(
        real, "_iter_text_cancellable", lambda response, *_a, **_k: iter(response.chunks)
    )
    monkeypatch.setattr(real, "_maybe_recover_from_mtp_crash", lambda *_a, **_k: False)

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if body.get("stream"):
            return httpx.Response(
                200,
                content = "\n".join(_sse_lines(body)).encode(),
                headers = {"content-type": "text/event-stream"},
            )
        content, extra = _llama_server_reply(body)
        return httpx.Response(
            200,
            json = {
                "choices": [
                    {
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 5, "completion_tokens": 7},
                **extra,
            },
        )

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        inf_mod.httpx,
        "AsyncClient",
        lambda *_a, **kwargs: real_client(
            transport = httpx.MockTransport(handler), timeout = kwargs.get("timeout", 60)
        ),
    )
    monkeypatch.setattr(inf_mod, "current_date_prompt_line", lambda **_kwargs: "")
    backend = SimpleNamespace(
        is_loaded = True,
        is_vision = False,
        supports_tools = True,
        model_identifier = "test-model",
        context_length = 4096,
        base_url = real.base_url,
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


class _Request:
    state = SimpleNamespace()
    url = SimpleNamespace(path = "/v1/messages")
    method = "POST"
    headers = {}

    async def is_disconnected(self):
        return False


_PATHS = {
    "plain": {},
    "server-tools": {"enable_tools": True, "permission_mode": "off"},
    "client-tools": {
        "tools": [
            {
                "name": "lookup",
                "description": "Look something up.",
                "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}},
            }
        ]
    },
}


def _mlx_backend(monkeypatch, stop_sequences):
    from .test_sf_client_tools_passthrough import _install, _ToolLoopBackend

    text, extra = _llama_server_reply({"stop": stop_sequences, "verbose": True})
    stats = {"finish_reason": "stop", "stop_sequence": extra["__verbose"]["stopping_word"] or None}
    backend = _ToolLoopBackend(lambda *_a: [text], stats = stats)
    backend.models["sf-model"]["is_mlx"] = True
    _install(monkeypatch, backend)
    monkeypatch.setattr(inf_mod, "_peek_inference_backend", lambda: backend)
    monkeypatch.setattr(inf_mod, "_maybe_auto_switch_model", lambda *a, **k: asyncio.sleep(0))
    return backend


def _ask(monkeypatch, path: str, stream: bool, stop_sequences, mlx: bool):
    bodies: list = []
    if mlx:
        bodies = _mlx_backend(monkeypatch, stop_sequences).calls
    else:
        _llama_backend(monkeypatch, bodies)
    payload = AnthropicMessagesRequest(
        max_tokens = 32,
        messages = [{"role": "user", "content": "Count from 1 to 6."}],
        stream = stream,
        stop_sequences = stop_sequences,
        **_PATHS[path],
    )

    async def _run():
        response = await anthropic_messages(payload, request = _Request(), current_subject = "t")
        if not stream:
            return json.loads(response.body)
        events = []
        async for chunk in response.body_iterator:
            text = chunk.decode() if isinstance(chunk, bytes) else chunk
            events += [
                json.loads(line[len("data: ") :])
                for line in text.splitlines()
                if line.startswith("data: ")
            ]
        [delta] = [event["delta"] for event in events if event["type"] == "message_delta"]
        text = "".join(
            event["delta"].get("text", "")
            for event in events
            if event["type"] == "content_block_delta"
        )
        return {**delta, "content": [{"type": "text", "text": text}]}

    message = asyncio.new_event_loop().run_until_complete(_run())
    assert bodies, "the request never reached llama-server"
    return message


def _text(message) -> str:
    return "".join(block.get("text", "") for block in message["content"])


@pytest.mark.parametrize("stream", [False, True], ids = ["json", "sse"])
@pytest.mark.parametrize("path", list(_PATHS))
def test_a_matched_stop_sequence_is_reported(monkeypatch, path, stream):
    message = _ask(monkeypatch, path, stream, ["5", "zz"], False)

    assert _text(message).strip() == "1, 2, 3, 4,"
    assert message["stop_reason"] == "stop_sequence"
    assert message["stop_sequence"] == "5"


@pytest.mark.parametrize("stream", [False, True], ids = ["json", "sse"])
@pytest.mark.parametrize("path", list(_PATHS))
@pytest.mark.parametrize("stop_sequences", [None, ["zz"]], ids = ["no-stops", "unmatched"])
def test_a_natural_finish_stays_end_turn(monkeypatch, path, stream, stop_sequences):
    message = _ask(monkeypatch, path, stream, stop_sequences, False)

    assert _text(message).strip() == _REPLY
    assert message["stop_reason"] == "end_turn"
    assert message["stop_sequence"] is None


@pytest.mark.parametrize("stream", [False, True], ids = ["json", "sse"])
@pytest.mark.parametrize("path", ["plain", "server-tools"])
def test_an_mlx_reply_reports_its_stop_sequence(monkeypatch, path, stream):
    matched = _ask(monkeypatch, path, stream, ["5", "zz"], True)
    natural = _ask(monkeypatch, path, stream, ["zz"], True)
    assert (matched["stop_reason"], matched["stop_sequence"]) == ("stop_sequence", "5")
    assert (natural["stop_reason"], natural["stop_sequence"]) == ("end_turn", None)
