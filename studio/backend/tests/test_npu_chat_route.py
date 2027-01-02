# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Replays FastFlowLM 1.0.3 stream shapes and records outgoing request bodies through a local server."""

from __future__ import annotations

import asyncio
import json
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import httpx
import pytest
from fastapi import HTTPException

from core.inference import external_provider as ep_mod
from core.inference import npu_backend as nb
from core.inference.external_provider import _apply_fastflowlm_reasoning_controls
from models.inference import ChatCompletionRequest


def _chunk(
    delta: dict,
    finish = None,
    usage = None,
) -> str:
    body = {
        "id": "chatcmpl-flm",
        "object": "chat.completion.chunk",
        "created": 1,
        "model": "qwen3:0.6b",
        "choices": [{"index": 0, "delta": {"role": "assistant", **delta}, "finish_reason": finish}],
    }
    if usage:
        body["usage"] = usage
    return "data: " + json.dumps(body) + "\n\n"


_USAGE = {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17}
_FLM_USAGE = {
    "prompt_tokens": 20,
    "completion_tokens": 39,
    "total_tokens": 59,
    "active_kv_tokens": 59,
    "max_kv_token_capacity": 8192,
    "kv_token_occupancy_rate_percentage": 0.72021484375,
    "load_duration": 5.2e-07,
    "prefill_duration_ttft": 0.46033728,
    "decoding_duration": 0.424696,
    "prefill_speed_tps": 43.44640520967583,
    "decoding_speed_tps": 91.83039162130089,
}
_FLM_TIMINGS = {
    "prompt_n": 20,
    "prompt_ms": pytest.approx(460.33728),
    "prompt_per_second": pytest.approx(43.44640520967583),
    "predicted_n": 39,
    "predicted_ms": pytest.approx(424.696),
    "predicted_per_second": pytest.approx(91.83039162130089),
}


# Strix Halo capture: reasoning filled the context and FastFlowLM still says stop.
_FULL_USAGE = {
    "prompt_tokens": 45,
    "completion_tokens": 8147,
    "total_tokens": 8192,
    "active_kv_tokens": 8192,
    "max_kv_token_capacity": 8192,
    "kv_token_occupancy_rate_percentage": 100.0,
}


def _script(prompt: str) -> str:
    if "PYCALL" in prompt and prompt.count('"role": "tool"') < (
        2 if "PYBIG" in prompt or "PYTWO" in prompt else 1
    ):
        # Repeating an identical Python call reuses the first result instead of filling the window.
        turn = prompt.count('"role": "tool"')
        code = f"print('word ' * {9000 + turn})" if "PYBIG" in prompt else "print(6*7)"
        call = {
            "index": 0,
            "id": f"call_py_{turn}" if "PYBIG" in prompt else "call_py",
            "type": "function",
            "function": {
                "name": "python",
                "arguments": json.dumps({"code": code}),
            },
        }
        return (
            _chunk({"tool_calls": [call]}) + _chunk({}, "tool_calls", _USAGE) + "data: [DONE]\n\n"
        )
    if "FULL" in prompt:
        return (
            _chunk({"reasoning_content": " Wait, no!"})
            + _chunk({"content": None}, "stop", _FULL_USAGE)
            + "data: [DONE]\n\n"
        )
    if "WSTOOL" in prompt:
        call = {
            "index": 0,
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
        }
        return (
            _chunk({"content": "\n\n\n"})
            + _chunk({"tool_calls": [call]})
            + _chunk({}, "tool_calls", _USAGE)
            + "data: [DONE]\n\n"
        )
    if "LOADFAIL" in prompt:
        error = {"code": 500, "message": "Failed to load qwen3:0.6b model!", "type": "server_error"}
        return "data: " + json.dumps({"error": error}) + "\n\n"
    if "FAULT" in prompt:
        return (
            _chunk({"content": "par"})
            + '{"error":"qds_device::wait() unexpected command state"}\n'
            + "data: [DONE]\n\n"
        )
    if "CUT" in prompt:
        return _chunk({"content": "par"}) + "data: [DONE]\n\n"
    if "TOOL" in prompt:
        call = {
            "index": 0,
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
        }
        return (
            _chunk({"tool_calls": [call]}) + _chunk({}, "tool_calls", _USAGE) + "data: [DONE]\n\n"
        )
    if "FINAL" in prompt:
        return (
            _chunk({"content": "hello E"})
            + _chunk({"content": "ND hidden"}, "stop", _USAGE)
            + "data: [DONE]\n\n"
        )
    if "TIMED" in prompt:
        return (
            _chunk({"content": "The moon."}) + _chunk({}, "stop", _FLM_USAGE) + "data: [DONE]\n\n"
        )
    if "THINK" in prompt:
        return (
            _chunk({"reasoning_content": "Let me add."})
            + _chunk({"content": "4"})
            + _chunk({}, "stop", _USAGE)
            + "data: [DONE]\n\n"
        )
    words = ["one", " two", " sev", "en", " eight"]
    return (
        ": ping\n\n"
        + "".join(_chunk({"content": w}) for w in words)
        + _chunk({}, "length", _USAGE)
        + "data: [DONE]\n\n"
    )


# What lemond prints while a LOADFAIL request fails; set by the test that needs it.
_on_load_failure = None


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args) -> None:
        return

    def do_POST(self) -> None:  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
        self.server.recorded.append(
            {"body": body, "auth": self.headers.get("Authorization"), "path": self.path}
        )
        prompt = json.dumps(body.get("messages"))
        if "SLOW" in prompt:
            time.sleep(20)
        if "LOADFAIL" in prompt and _on_load_failure is not None:
            _on_load_failure()
        script = _script(prompt)
        if self.server.usage_chunk:
            # Real FastFlowLM: usage comes in its own empty-choices chunk, and only on include_usage.
            wanted = (body.get("stream_options") or {}).get("include_usage")
            events = [e for e in script.split("\n\n") if e]
            script = ""
            for event in events:
                if event.startswith("data: {") and '"usage"' in event:
                    chunk = json.loads(event[6:])
                    usage = chunk.pop("usage")
                    event = "data: " + json.dumps(chunk)
                    if wanted:
                        event += "\n\ndata: " + json.dumps({**chunk, "choices": [], "usage": usage})
                script += event + "\n\n"
        data = script.encode()
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class _FakeNpu:
    def __init__(self, upstream) -> None:
        self._upstream = upstream
        self.is_loaded = True
        self.marks = 0

    def upstream(self):
        return self._upstream

    def output_mark(self, upstream) -> int:
        self.marks += 1
        return 0

    def explain_failure(self, mark: int, message: str) -> str:
        return message


@pytest.fixture
def flm(monkeypatch):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    httpd.daemon_threads = True
    httpd.recorded = []
    thread = threading.Thread(target = httpd.serve_forever, daemon = True)
    thread.start()

    def install(**caps):
        httpd.usage_chunk = caps.get("usage_chunk", False)
        upstream = nb.ManagedUpstream(
            provider_type = "lemonade",
            base_url = f"http://127.0.0.1:{httpd.server_address[1]}/v1",
            api_key = "secret-key",
            model = "qwen3-0.6b-FLM",
            public_model = "lemonade:qwen3-0.6b-FLM",
            supports_vision = caps.get("vision", False),
            supports_tools = caps.get("tools", False),
            supports_reasoning = caps.get("reasoning", False),
            context_length = 8192,
            text_content_only = caps.get("text_content_only", False),
        )
        fake = _FakeNpu(upstream)
        monkeypatch.setattr(nb, "get_npu_backend", lambda: fake)
        return httpd.recorded

    yield install
    httpd.shutdown()
    httpd.server_close()
    thread.join(timeout = 10)


def _request():
    from starlette.requests import Request
    async def receive() -> dict:
        await asyncio.sleep(3600)
        return {"type": "http.disconnect"}

    return Request(
        {
            "type": "http",
            "http_version": "1.1",
            "method": "POST",
            "path": "/v1/chat/completions",
            "raw_path": b"/v1/chat/completions",
            "root_path": "",
            "scheme": "http",
            "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 8000),
        },
        receive,
    )


def _call(*, skip_api_monitor = False, **fields):
    """Run the route; return (status, parsed body or SSE lines)."""
    import routes.inference as ri

    payload = ChatCompletionRequest(
        messages = fields.pop("messages", [{"role": "user", "content": "count"}]), **fields
    )
    out: dict = {}
    loop = asyncio.new_event_loop()
    previous = ep_mod._http_client, ep_mod._loopback_http_client
    client = httpx.AsyncClient()
    loopback = httpx.AsyncClient(trust_env = False)

    async def go() -> None:
        try:
            request = _request()
            request.state.skip_api_monitor = skip_api_monitor
            response = await ri._npu_chat_completions(payload, request, "tester")
            if hasattr(response, "body_iterator"):
                lines = []
                async for piece in response.body_iterator:
                    text = piece.decode() if isinstance(piece, bytes) else piece
                    lines.extend(line for line in text.split("\n") if line.strip())
                out["status"], out["body"] = response.status_code, lines
            else:
                out["status"], out["body"] = response.status_code, json.loads(response.body)
        finally:
            await client.aclose()
            await loopback.aclose()

    ep_mod._http_client, ep_mod._loopback_http_client = client, loopback
    try:
        loop.run_until_complete(go())
    finally:
        ep_mod._http_client, ep_mod._loopback_http_client = previous
        loop.close()
    return out["status"], out["body"]


_TOOL = {"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}


def _data(lines):
    return [
        json.loads(line[5:]) for line in lines if line.startswith("data:") and "[DONE]" not in line
    ]


def test_an_environment_proxy_never_sees_npu_chat(flm, monkeypatch):
    seen = []
    proxy = socket.socket()
    proxy.bind(("127.0.0.1", 0))
    proxy.listen(4)
    proxy.settimeout(0.2)

    def serve() -> None:
        while not stop.is_set():
            try:
                conn, _ = proxy.accept()
            except OSError:
                continue
            seen.append(conn.recv(4096))
            conn.close()

    stop = threading.Event()
    thread = threading.Thread(target = serve, daemon = True)
    thread.start()
    monkeypatch.delenv("NO_PROXY", raising = False)
    monkeypatch.delenv("no_proxy", raising = False)
    monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{proxy.getsockname()[1]}")
    try:
        recorded = flm()
        status, body = _call(stream = False)
    finally:
        stop.set()
        thread.join(timeout = 5)
        proxy.close()
    assert seen == []
    assert status == 200 and recorded[-1]["auth"] == "Bearer secret-key"


@pytest.mark.parametrize("stream", [True, False])
def test_a_top_level_image_reaches_a_vision_model(flm, stream):
    import base64
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(buffer, format = "PNG")
    recorded = flm(vision = True)
    status, _ = _call(stream = stream, image_base64 = base64.b64encode(buffer.getvalue()).decode())
    assert status == 200
    last = recorded[-1]["body"]["messages"][-1]
    assert isinstance(last["content"], list)
    assert any(part.get("type") == "image_url" for part in last["content"])


@pytest.mark.parametrize("text_only, expected", [(True, "first\nsecond"), (False, None)])
def test_text_parts_reach_onnx_as_one_string(flm, text_only, expected):
    recorded = flm(text_content_only = text_only)
    parts = [{"type": "text", "text": "first"}, {"type": "text", "text": "second"}]
    status, _ = _call(stream = False, messages = [{"role": "user", "content": parts}])
    assert status == 200
    content = recorded[-1]["body"]["messages"][-1]["content"]
    if expected is None:
        assert isinstance(content, list) and len(content) == 2
    else:
        assert content == expected


def test_onnx_text_parts_join_around_a_provider_only_part(flm):
    recorded = flm(text_content_only = True)
    parts = [
        {"type": "text", "text": "first"},
        {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "why"}]},
        {"type": "text", "text": "second"},
    ]
    status, _ = _call(stream = False, messages = [{"role": "user", "content": parts}])
    assert status == 200
    assert recorded[-1]["body"]["messages"][-1]["content"] == "first\nsecond"


def test_the_body_fastflowlm_receives(flm):
    recorded = flm(reasoning = True)
    _call(stream = False, temperature = 0.3, min_p = 0.05)
    sent = recorded[-1]
    body = sent["body"]
    assert sent["auth"] == "Bearer secret-key"
    assert body["model"] == "qwen3-0.6b-FLM"
    assert body["stream"] is True
    assert body["think"] is True
    assert "chat_template_kwargs" not in body
    assert "min_p" not in body
    assert {"top_p", "top_k", "repetition_penalty", "temperature"} <= set(body)


@pytest.mark.parametrize("stream", [True, False])
def test_custom_responses_selection_cannot_redirect_managed_npu(flm, stream):
    recorded = flm(reasoning = True)
    status, response = _call(
        stream = stream,
        provider_type = "custom",
        provider_api_type = "responses",
        provider_base_url = "http://127.0.0.1:1/v1",
        external_model = "wrong-model",
    )
    assert status == 200
    sent = recorded[-1]
    assert sent["path"] == "/v1/chat/completions"
    assert sent["auth"] == "Bearer secret-key"
    assert sent["body"]["model"] == "qwen3-0.6b-FLM"
    assert sent["body"]["stream"] is True
    assert sent["body"]["think"] is True
    assert "input" not in sent["body"]
    if stream:
        assert response[-1] == "data: [DONE]"
    else:
        assert response["choices"][0]["message"]["content"] == "one two seven eight"


def test_thinking_off_and_non_reasoning_models(flm):
    recorded = flm(reasoning = True)
    _call(stream = False, enable_thinking = False)
    assert recorded[-1]["body"]["think"] is False
    recorded = flm(reasoning = False)
    _call(stream = False)
    assert recorded[-1]["body"]["think"] is False


@pytest.mark.parametrize(
    "fields, expected",
    [
        ({}, (0.6, 0.95)),
        ({"enable_thinking": False}, (0.7, 0.8)),
        ({"reasoning_effort": "none"}, (0.7, 0.8)),
        ({"enable_thinking": False, "temperature": 0.3}, (0.3, 0.8)),
    ],
)
def test_qwen_sampling_follows_the_thinking_mode(flm, fields, expected):
    recorded = flm(reasoning = True)
    _call(stream = False, **fields)
    body = recorded[-1]["body"]
    assert (body["temperature"], body["top_p"]) == expected


def test_non_streaming_reply_is_collected_from_the_stream(flm):
    flm()
    status, body = _call(stream = False)
    assert status == 200
    assert body["object"] == "chat.completion"
    assert body["model"] == "lemonade:qwen3-0.6b-FLM"
    choice = body["choices"][0]
    assert choice["message"]["content"] == "one two seven eight"
    assert choice["finish_reason"] == "length"
    assert body["usage"] == _USAGE


def test_non_streaming_reply_keeps_a_separate_usage_chunk(flm):
    flm(usage_chunk = True)
    status, body = _call(stream = False)
    assert status == 200
    assert body["choices"][0]["message"]["content"] == "one two seven eight"
    assert body["usage"] == _USAGE


def test_streaming_rewrites_the_model_name(flm):
    flm()
    status, lines = _call(stream = True)
    chunks = _data(lines)
    assert status == 200
    assert {chunk["model"] for chunk in chunks} == {"lemonade:qwen3-0.6b-FLM"}
    assert lines[-1] == "data: [DONE]"
    assert (
        "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks)
        == "one two seven eight"
    )


def test_a_streamed_reply_carries_fastflowlm_speeds_as_timings(flm):
    flm()
    status, lines = _call(stream = True, messages = [{"role": "user", "content": "TIMED"}])
    assert status == 200
    closing = [chunk for chunk in _data(lines) if chunk.get("usage")]
    assert len(closing) == 1
    assert closing[0]["usage"] == _FLM_USAGE
    assert closing[0]["timings"] == _FLM_TIMINGS
    assert closing[0]["choices"][0]["finish_reason"] == "stop"


def test_the_monitor_rates_an_npu_reply_from_fastflowlm_speeds(flm):
    from core.inference.api_monitor import api_monitor

    if not api_monitor.enabled:
        pytest.skip("API monitor disabled")
    flm()
    _call(stream = True, messages = [{"role": "user", "content": "TIMED"}])
    entry = api_monitor._entries[0]
    assert entry.tok_per_sec == pytest.approx(91.83039162130089)
    assert entry.prompt_tok_per_sec == pytest.approx(43.44640520967583)
    assert entry.prompt_ms == pytest.approx(460.33728)
    assert entry.decode_ms == pytest.approx(424.696)


def test_a_reply_without_fastflowlm_speeds_gets_no_timings(flm):
    flm()
    _, lines = _call(stream = True)
    assert not any("timings" in chunk for chunk in _data(lines))


def test_fastflowlm_timings_leave_a_cached_prefix_out_of_the_prompt():
    usage = dict(_FLM_USAGE, prompt_tokens = 120, prompt_tokens_details = {"cached_tokens": 100})
    timings = ep_mod._fastflowlm_timings(usage)
    assert timings["prompt_n"] == 20
    assert timings["cache_n"] == 100
    assert ep_mod._fastflowlm_timings(_USAGE) is None
    assert ep_mod._fastflowlm_timings({"decoding_duration": True}) is None
    assert ep_mod._fastflowlm_timings({"decoding_duration": float("nan")}) is None
    assert ep_mod._fastflowlm_timings({"decoding_duration": 10**400}) is None


@pytest.mark.parametrize("stream", [True, False])
def test_stop_is_enforced_across_chunks(flm, stream):
    flm()
    status, out = _call(stream = stream, stop = ["seven"])
    if stream:
        chunks = _data(out)
        text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks)
        assert text == "one two "
        assert chunks[-1]["choices"][0]["finish_reason"] == "stop"
        assert out[-1] == "data: [DONE]"
    else:
        assert out["choices"][0]["message"]["content"] == "one two "
        assert out["choices"][0]["finish_reason"] == "stop"


def test_a_partial_stop_match_is_released(flm):
    flm()
    _, body = _call(stream = False, stop = ["seventy"])
    assert body["choices"][0]["message"]["content"] == "one two seven eight"


@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize(
    "stop, expected",
    [
        (["END"], "hello "),
        (["END hiddenness"], "hello END hidden"),
    ],
)
def test_stop_on_the_finishing_chunk(flm, stream, stop, expected):
    flm()
    messages = [{"role": "user", "content": "FINAL"}]
    _, out = _call(stream = stream, stop = stop, messages = messages)
    if stream:
        chunks = _data(out)
        text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks)
        finish = [
            c["choices"][0]["finish_reason"] for c in chunks if c["choices"][0]["finish_reason"]
        ]
        assert out[-1] == "data: [DONE]"
    else:
        text = out["choices"][0]["message"]["content"]
        finish = [out["choices"][0]["finish_reason"]]
    assert text == expected
    assert finish == ["stop"]


def test_reasoning_is_kept_apart(flm):
    flm(reasoning = True)
    _, body = _call(stream = False, messages = [{"role": "user", "content": "THINK"}])
    message = body["choices"][0]["message"]
    assert message["reasoning_content"] == "Let me add."
    assert message["content"] == "4"


def test_tool_calls_are_assembled(flm):
    flm(tools = True)
    tools = [
        {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}
    ]
    _, body = _call(stream = False, tools = tools, messages = [{"role": "user", "content": "TOOL"}])
    choice = body["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["tool_calls"] == [
        {
            "id": "call_1",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city":"Paris"}'},
        }
    ]


def test_tool_choice_none_withholds_the_tools(flm):
    recorded = flm(tools = True)
    tools = [
        {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}
    ]
    _call(stream = False, tools = tools, tool_choice = "none")
    assert "tools" not in recorded[-1]["body"]
    # A forwarded "none" becomes a FastFlowLM constraint, which turns speculative decoding off.
    assert "tool_choice" not in recorded[-1]["body"]


def test_a_bare_error_line_becomes_an_error(flm):
    flm()
    status, body = _call(stream = False, messages = [{"role": "user", "content": "FAULT"}])
    assert status == 502
    assert "qds_device" in body["error"]["message"]
    status, lines = _call(stream = True, messages = [{"role": "user", "content": "FAULT"}])
    errors = [chunk for chunk in _data(lines) if "error" in chunk]
    assert errors and "qds_device" in errors[0]["error"]["message"]


@pytest.mark.parametrize("stream", [False, True])
def test_a_failed_npu_chat_names_the_reason_lemonade_printed(flm, monkeypatch, tmp_path, stream):
    from core.inference.lemonade_server import LemonadeServer

    flm()
    upstream = nb.get_npu_backend().upstream()
    server = LemonadeServer(
        tmp_path / "lemond",
        cache_dir = tmp_path / "cache",
        config_dir = tmp_path / "config",
        flm_model_dir = tmp_path / "flm",
    )
    server._drain(
        SimpleNamespace(stdout = ["2026-11-11 04:19:00.000 [Info] (Server) started on port 1\n"])
    )
    backend = nb.LemonadeNpuBackend(root = tmp_path / "lemonade")
    server.api_key = upstream.api_key
    backend._server = server
    monkeypatch.setattr(backend, "upstream", lambda: upstream)
    monkeypatch.setattr(nb, "get_npu_backend", lambda: backend)
    reason = "FLM NPU validation failed: insufficient NPU memory for ctx_size=32768"
    lines = [
        "2026-11-11 04:20:01.100 [Info] (FastFlowLM) Loading model: qwen3-0.6b-FLM",
        f"2026-11-11 04:20:01.123 [Error] (Router) Backend load failed: {reason}",
    ]
    monkeypatch.setattr(
        sys.modules[__name__],
        "_on_load_failure",
        lambda: server._drain(SimpleNamespace(stdout = [line + "\n" for line in lines])),
    )
    warnings: list[str] = []
    monkeypatch.setattr(
        nb,
        "_events",
        SimpleNamespace(
            warning = lambda message, **fields: warnings.append(
                "\n".join([message, *fields["lemonade_output"]])
            )
        ),
    )

    status, body = _call(stream = stream, messages = [{"role": "user", "content": "LOADFAIL"}])

    if stream:
        message = next(chunk for chunk in _data(body) if "error" in chunk)["error"]["message"]
    else:
        assert status == 500
        message = body["error"]["message"]
    assert message.startswith("Failed to load qwen3:0.6b model!")
    assert reason in message
    logged = "\n".join(warnings)
    assert f"Backend load failed: {reason}" in logged
    assert "started on port" not in logged
    assert "LOADFAIL" not in logged


@pytest.mark.parametrize(
    "fields, message",
    [
        ({"response_format": {"type": "json_object"}}, "response_format"),
        ({"seed": 7}, "seed"),
        ({"frequency_penalty": 0.5}, "frequency_penalty"),
        ({"tools": [_TOOL], "tool_choice": "required"}, "tool_choice"),
        ({"tools": [_TOOL], "parallel_tool_calls": False}, "parallel_tool_calls"),
        (
            {"tools": [_TOOL], "tool_choice": {"type": "function", "function": {"name": "f"}}},
            "tool_choice",
        ),
        ({"logit_bias": {"42": -100}}, "logit_bias"),
        ({"logprobs": True}, "logprobs"),
        ({"top_logprobs": 3}, "logprobs"),
        ({"n": 2}, "n"),
        (
            {
                "tools": [
                    {
                        "type": "function",
                        "function": {"name": "f", "parameters": {"type": "object"}},
                    }
                ]
            },
            "tool calling",
        ),
        (
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "what is this"},
                            {
                                "type": "image_url",
                                "image_url": {"url": "data:image/png;base64,iVBORw0KGgo="},
                            },
                        ],
                    }
                ]
            },
            "does not read images",
        ),
    ],
)
def test_what_fastflowlm_would_drop_is_refused(flm, fields, message):
    recorded = flm()
    with pytest.raises(HTTPException) as caught:
        _call(stream = False, **fields)
    assert caught.value.status_code == 400
    assert message in json.dumps(caught.value.detail)
    assert recorded == []
    # A refused request opens no output window, which would mark a running load's as shared.
    assert nb.get_npu_backend().marks == 0


def test_a_request_the_proxy_refuses_opens_no_output_window(flm, monkeypatch):
    # The proxy's own preflight (an MCP image, a video, the confirm gate) can still refuse.
    import routes.inference as ri

    flm()

    async def refuse(*args, **kwargs):
        raise HTTPException(status_code = 400, detail = "refused in preflight")

    monkeypatch.setattr(ri, "_proxy_to_external_provider", refuse)
    with pytest.raises(HTTPException, match = "refused in preflight"):
        _call(stream = False)
    assert nb.get_npu_backend().marks == 0


def test_a_reply_opens_one_output_window(flm):
    flm()
    _call(stream = False)
    assert nb.get_npu_backend().marks == 1


def test_a_saved_connection_cannot_name_the_managed_type():
    from core.inference.providers import get_connectable_provider_info, list_available_providers

    assert get_connectable_provider_info("lemonade") is None
    assert get_connectable_provider_info("vllm") is not None
    assert "lemonade" not in {
        p["provider_type"] for p in list_available_providers(include_hidden = True)
    }


def test_a_request_cannot_route_to_the_managed_type():
    import routes.inference as ri

    payload = ChatCompletionRequest(
        provider_type = "lemonade",
        provider_base_url = "http://127.0.0.1:1/v1",
        messages = [{"role": "user", "content": "hi"}],
        stream = True,
    )
    loop = asyncio.new_event_loop()
    try:
        with pytest.raises(HTTPException) as caught:
            loop.run_until_complete(ri._proxy_to_external_provider(payload, _request(), "t"))
    finally:
        loop.close()
    assert caught.value.status_code == 400
    assert "Unknown provider type" in str(caught.value.detail)


@pytest.mark.parametrize(
    "enable, effort, expected",
    [
        (None, None, {}),
        (True, None, {"think": True}),
        (False, None, {"think": False}),
        (None, "none", {"think": False}),
        (True, "high", {"think": True, "reasoning_effort": "high"}),
        (False, "high", {"think": False}),
    ],
)
def test_fastflowlm_reasoning_controls(enable, effort, expected):
    body: dict = {}
    _apply_fastflowlm_reasoning_controls(body, enable, effort)
    assert body == expected


def test_stop_loading_an_npu_model_does_not_wait_for_the_load(monkeypatch):
    """/load holds the lifecycle gate for the whole /v1/load, so Stop loading must not queue on it."""
    from core.inference.llama_keepwarm import inference_lifecycle_gate
    from models.inference import UnloadRequest
    from routes import inference as routes

    cancelled: list[str] = []

    class _Loading:
        is_loaded = False

        def cancel_load(self, model_id):
            cancelled.append(model_id)
            return True

    monkeypatch.setattr(nb, "peek_npu_backend", lambda: _Loading())

    async def _run():
        async with inference_lifecycle_gate():
            return await asyncio.wait_for(
                routes._unload_model_impl(
                    UnloadRequest(model_path = "lemonade:qwen3-0.6b-FLM"), "owner"
                ),
                timeout = 10,
            )

    response = asyncio.run(_run())
    assert response.status == "unloaded"
    assert cancelled == ["qwen3-0.6b-FLM"]


def test_an_owner_npu_model_is_hidden_from_managed_accounts(monkeypatch):
    """An NPU load publishes the owner as the loader, as a GPU load does."""
    from auth import policy
    from hub.services.models import account_access
    from models.inference import LoadRequest, UnloadRequest
    from routes import inference as routes
    from utils.account_context import AccountContext, run_as

    bob = AccountContext("b" * 32, "bob")
    model = nb.NpuModel(
        id = "qwen3-0.6b-FLM",
        checkpoint = "qwen3:0.6b",
        size_gb = 0.66,
        downloaded = True,
        labels = ("reasoning", "chat"),
        max_context_length = 40960,
    )

    class _Npu:
        is_loaded = False
        loaded_model = None
        loaded_context_length = None
        unloads = 0

        def loadable_model(self, model_id):
            return model

        def resident(self):
            if not self.is_loaded:
                return None
            return nb.NpuResident(
                model = model,
                context_length = 8192,
                requested_context_length = None,
                base_url = "http://127.0.0.1:1",
                api_key = "key",
            )

        def load(self, model_id, ctx):
            self.is_loaded, self.loaded_model, self.loaded_context_length = True, model, 8192

        def unload(self):
            self.unloads += 1

        def cancel_load(self, model_id):
            return False

    npu = _Npu()
    monkeypatch.setattr(nb, "get_npu_backend", lambda: npu)
    monkeypatch.setattr(nb, "peek_npu_backend", lambda: npu)
    monkeypatch.setattr(policy, "installation_has_managed_accounts", lambda: True)
    monkeypatch.setattr(account_access, "_resident_accounts", {})
    monkeypatch.setattr(account_access, "_resident_sharers", {})
    monkeypatch.setattr(routes, "_peek_inference_backend", lambda: None)
    monkeypatch.setattr(routes, "release_chat_gpu_claim", lambda: True)

    async def _nothing_loaded(_backend):
        return None

    monkeypatch.setattr(routes, "_unload_llama_before_standard_load", _nothing_loaded)

    response = asyncio.run(
        routes._load_npu_model(
            LoadRequest(model_path = model.model_path),
            current_request_counted = False,
            on_reload_confirmed = None,
            load_cancel_event = None,
        )
    )
    assert response.status == "loaded"
    assert routes._loaded_slot_ident() == model.model_path
    assert not account_access.resident_hidden("chat", routes._loaded_slot_ident())

    def _as_bob():
        return account_access.resident_hidden("chat", routes._loaded_slot_ident())

    assert run_as(bob, _as_bob) is True
    with pytest.raises(HTTPException) as info:
        run_as(
            bob,
            asyncio.run,
            routes._unload_model_impl(UnloadRequest(model_path = model.model_path), "bob"),
        )
    assert info.value.status_code == 404
    assert npu.unloads == 0


def test_npu_status_hides_the_owner_runtime_from_managed_accounts(tmp_path, monkeypatch):
    from routes import npu as npu_routes
    from utils.account_context import AccountContext, arun_as

    backend = nb.LemonadeNpuBackend(root = tmp_path)
    monkeypatch.setattr(
        nb, "detect_amd_npu", lambda: {"present": True, "supported": True, "family": "XDNA2"}
    )
    real = backend.status()
    real["loaded_model"] = "lemonade:qwen3-0.6b-FLM"
    monkeypatch.setattr(backend, "status", lambda: real)
    monkeypatch.setattr(npu_routes, "get_npu_backend", lambda: backend)

    assert asyncio.run(npu_routes.npu_status("owner")) == real
    hidden = asyncio.run(arun_as(AccountContext("b" * 32, "bob"), npu_routes.npu_status("bob")))
    assert hidden["supported"] is False and hidden["loaded_model"] is None
    assert hidden.keys() == real.keys()


def test_an_unload_naming_another_npu_model_keeps_the_resident(monkeypatch):
    from models.inference import UnloadRequest
    from routes import inference as routes

    class _Npu:
        is_loaded = True
        loaded_model = nb.NpuModel(
            id = "gemma3-4b-FLM",
            checkpoint = "gemma3:4b",
            size_gb = 4.5,
            downloaded = True,
            labels = ("vision", "chat"),
            max_context_length = 131072,
        )
        unloads = 0

        def cancel_load(self, model_id):
            return False

        def unload(self):
            self.unloads += 1

    npu = _Npu()
    monkeypatch.setattr(nb, "peek_npu_backend", lambda: npu)

    def _unload(model_path):
        return asyncio.run(routes._unload_model_impl(UnloadRequest(model_path = model_path), "owner"))

    _unload("lemonade:qwen3-0.6b-FLM")
    assert npu.unloads == 0
    _unload("lemonade:gemma3-4b-FLM")
    assert npu.unloads == 1


def test_an_npu_load_it_would_refuse_keeps_the_gpu_resident(monkeypatch):
    from models.inference import LoadRequest
    from routes import inference as routes

    class _Npu:
        loaded_model = None
        loaded_context_length = None

        def resident(self):
            return None

        def loadable_model(self, model_id):
            raise nb.NpuError(f"{model_id} is not downloaded yet.")

        def load(self, model_id, ctx):
            raise AssertionError("load() must not run")

    teardowns: list[str] = []

    async def _unload_gpu(_backend):
        teardowns.append("llama")

    monkeypatch.setattr(nb, "get_npu_backend", lambda: _Npu())
    monkeypatch.setattr(routes, "_unload_llama_before_standard_load", _unload_gpu)
    with pytest.raises(HTTPException) as info:
        asyncio.run(
            routes._load_npu_model(
                LoadRequest(model_path = "lemonade:gemma3-4b-FLM"),
                current_request_counted = False,
                on_reload_confirmed = lambda *, cancel: teardowns.append("chats"),
                load_cancel_event = None,
            )
        )
    assert info.value.status_code == 400 and "not downloaded" in info.value.detail
    assert teardowns == []


def test_an_npu_load_drains_active_inference_before_unloading(monkeypatch):
    # An auto-switch passes no on_reload_confirmed, so without the drain it cut a reply short.
    import routes.inference as routes
    from core.inference import npu_backend as nb
    from models.inference import LoadRequest

    order: list[str] = []
    model = SimpleNamespace(id = "qwen3-0.6b-FLM", model_path = "lemonade:qwen3-0.6b-FLM")

    class _Npu:
        def resident(self):
            return None

        def loadable_model(self, model_id):
            return model

        def load(self, model_id, ctx):
            order.append("load")

    async def _drain(**kwargs):
        order.append("drain")

    async def _unload_gpu(_backend):
        order.append("unload")

    monkeypatch.setattr(nb, "get_npu_backend", lambda: _Npu())
    monkeypatch.setattr(routes, "get_llama_cpp_backend", lambda: SimpleNamespace(is_active = True))
    monkeypatch.setattr(routes, "_peek_inference_backend", lambda: None)
    monkeypatch.setattr(routes, "_wait_for_model_switch_idle", _drain)
    monkeypatch.setattr(routes, "_unload_llama_before_standard_load", _unload_gpu)
    monkeypatch.setattr(routes, "release_chat_gpu_claim", lambda: True)
    with pytest.raises(HTTPException):
        # The stub never becomes resident, so the load ends in a 409 after the steps above.
        asyncio.run(
            routes._load_npu_model(
                LoadRequest(model_path = model.model_path),
                current_request_counted = True,
                on_reload_confirmed = None,
                load_cancel_event = None,
            )
        )
    assert order == ["drain", "unload", "load"]


@pytest.mark.parametrize("blocker", ["sidecar_swap", "shutdown"])
def test_an_npu_load_refuses_before_unloading_during_a_swap_or_shutdown(monkeypatch, blocker):
    # Without rechecks, a swap or shutdown loses the model.
    import routes.inference as routes
    from core.inference import npu_backend as nb
    from models.inference import LoadRequest
    from utils import transformers_version

    order: list[str] = []
    model = SimpleNamespace(id = "qwen3-0.6b-FLM", model_path = "lemonade:qwen3-0.6b-FLM")

    class _Npu:
        def resident(self):
            return None

        def loadable_model(self, model_id):
            return model

        def load(self, model_id, ctx):
            order.append("load")

    async def _drain(**kwargs):
        order.append("drain")

    async def _unload_gpu(_backend):
        order.append("unload")

    monkeypatch.setattr(nb, "get_npu_backend", lambda: _Npu())
    monkeypatch.setattr(routes, "get_llama_cpp_backend", lambda: SimpleNamespace(is_active = True))
    monkeypatch.setattr(routes, "_peek_inference_backend", lambda: None)
    monkeypatch.setattr(routes, "_wait_for_model_switch_idle", _drain)
    monkeypatch.setattr(routes, "_unload_llama_before_standard_load", _unload_gpu)
    monkeypatch.setattr(routes, "release_chat_gpu_claim", lambda: True)
    if blocker == "sidecar_swap":
        monkeypatch.setattr(transformers_version, "sidecar_swap_in_progress", lambda: True)
    else:
        monkeypatch.setattr(routes, "_loads_shutting_down", True)
    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(
            routes._load_npu_model(
                LoadRequest(model_path = model.model_path),
                current_request_counted = True,
                on_reload_confirmed = None,
                load_cancel_event = None,
            )
        )
    assert excinfo.value.status_code == 409
    assert "unload" not in order and "load" not in order


def test_a_stop_during_an_npu_load_cancels_it(monkeypatch):
    # The cancel event was read only before and after the blocking load, so a Stop waited it out.
    import routes.inference as routes
    from core.inference import npu_backend as nb
    from models.inference import LoadRequest

    model = SimpleNamespace(id = "qwen3-0.6b-FLM", model_path = "lemonade:qwen3-0.6b-FLM")
    loading = threading.Event()
    stopped = threading.Event()
    stop = threading.Event()

    class _Npu:
        def resident(self):
            return None

        def loadable_model(self, model_id):
            return model

        def load(self, model_id, ctx):
            loading.set()
            if not stopped.wait(10):
                raise AssertionError("the load was never cancelled")
            raise nb.NpuLoadCancelled("cancelled")

        def cancel_load(self, model_id):
            # The first ask lands before the load is registered, as when Stop beats npu.load.
            asks.append(model_id)
            if len(asks) == 1:
                return False
            stopped.set()
            return True

    asks: list[str] = []

    def _stop_once_loading():
        loading.wait(10)
        stop.set()

    async def _nothing(*_args, **_kwargs):
        return None

    monkeypatch.setattr(nb, "get_npu_backend", lambda: _Npu())
    monkeypatch.setattr(routes, "get_llama_cpp_backend", lambda: SimpleNamespace(is_active = False))
    monkeypatch.setattr(routes, "_peek_inference_backend", lambda: None)
    monkeypatch.setattr(routes, "_unload_llama_before_standard_load", _nothing)
    monkeypatch.setattr(routes, "release_chat_gpu_claim", lambda: True)
    threading.Thread(target = _stop_once_loading, daemon = True).start()
    with pytest.raises(HTTPException) as excinfo:
        asyncio.run(
            routes._load_npu_model(
                LoadRequest(model_path = model.model_path),
                current_request_counted = True,
                on_reload_confirmed = None,
                load_cancel_event = stop,
            )
        )
    assert excinfo.value.status_code == 409
    assert stopped.is_set() and len(asks) == 2


def test_a_reply_cut_short_is_not_reported_complete(flm):
    flm()
    status, body = _call(stream = False, messages = [{"role": "user", "content": "CUT"}])
    assert status == 502
    assert "before finishing" in body["error"]["message"]


def test_a_streamed_reply_cut_short_ends_with_an_error(flm):
    flm()
    status, lines = _call(stream = True, messages = [{"role": "user", "content": "CUT"}])
    assert status == 200
    assert lines[-1] == "data: [DONE]"
    assert "before finishing" in lines[-2]


@pytest.mark.parametrize("tools", [False, True], ids = ["cut-short", "owed-stop"])
def test_a_provider_error_is_terminal_without_api_monitoring(flm, monkeypatch, tools):
    recorded = flm(tools = tools)
    error = {"code": 502, "message": "Engine connection lost."}
    call = {
        "index": 0,
        "id": "call_py",
        "type": "function",
        "function": {"name": "python", "arguments": '{"code":"print(1)"}'},
    }
    delta = {"tool_calls": [call]} if tools else {"content": "partial"}
    error_frame = {"error": error, "choices": [], "usage": {"prompt_tokens": 2}}
    script = _chunk(delta) + "data: " + json.dumps(error_frame) + "\n\ndata: [DONE]\n\n"
    monkeypatch.setattr(sys.modules[__name__], "_script", lambda _prompt: script)

    settings = {"enable_tools": True, "enabled_tools": ["python"], "permission_mode": "off"}
    status, lines = _call(stream = True, skip_api_monitor = True, **(settings if tools else {}))
    chunks = _data(lines)

    assert status == 200
    assert [chunk["error"] for chunk in chunks if "error" in chunk] == [error]
    assert not any(
        choice.get("finish_reason") for chunk in chunks for choice in chunk.get("choices", [])
    )
    assert lines[-1] == "data: [DONE]"
    assert len(recorded) == 1
    assert bool(recorded[0]["body"].get("tools")) is tools


@pytest.mark.parametrize(
    "resident_ctx, requested, expected",
    [
        (16384, 0, "loaded"),
        (None, 16384, "loaded"),
        (16384, 16384, "already_loaded"),
        (None, 0, "already_loaded"),
    ],
)
def test_a_same_model_load_reloads_when_the_context_request_changes(
    monkeypatch, resident_ctx, requested, expected
):
    from models.inference import LoadRequest
    from routes import inference as routes

    model = nb.NpuModel(
        id = "qwen3-0.6b-FLM",
        checkpoint = "qwen3:0.6b",
        size_gb = 0.66,
        downloaded = True,
        labels = ("chat",),
        max_context_length = 40960,
    )

    class _Npu:
        requested = resident_ctx

        def resident(self):
            return nb.NpuResident(
                model = model,
                context_length = self.requested or 8192,
                requested_context_length = self.requested,
                base_url = "http://127.0.0.1:1",
                api_key = "key",
            )

        def loadable_model(self, model_id):
            return model

        def load(self, model_id, ctx):
            self.requested = ctx

    async def _nothing_loaded(_backend):
        return None

    monkeypatch.setattr(nb, "get_npu_backend", lambda: _Npu())
    monkeypatch.setattr(routes, "_peek_inference_backend", lambda: None)
    monkeypatch.setattr(routes, "release_chat_gpu_claim", lambda: True)
    monkeypatch.setattr(routes, "_unload_llama_before_standard_load", _nothing_loaded)
    response = asyncio.run(
        routes._load_npu_model(
            LoadRequest(model_path = model.model_path, max_seq_length = requested),
            current_request_counted = False,
            on_reload_confirmed = None,
            load_cancel_event = None,
        )
    )
    assert response.status == expected


@pytest.mark.parametrize("stream", [True, False])
def test_a_stop_sequence_leaves_the_monitor_row_completed(flm, stream):
    from core.inference.api_monitor import api_monitor

    if not api_monitor.enabled:
        pytest.skip("API monitor disabled")
    flm()
    before = api_monitor.active_count()
    _call(stream = stream, stop = ["seven"])
    assert api_monitor.active_count() == before
    assert api_monitor._entries[0].status == "completed"


def test_a_swap_stops_an_npu_reply_still_in_prefill(flm):
    import routes.inference as ri

    flm()
    payload = ChatCompletionRequest(messages = [{"role": "user", "content": "SLOW"}], stream = True)

    async def go():
        previous = ep_mod._http_client
        client = httpx.AsyncClient()
        ep_mod._http_client = client
        try:
            response = await ri._npu_chat_completions(payload, _request(), "tester")

            async def swap_soon() -> None:
                await asyncio.sleep(1.0)
                ri._raise_or_cancel_active_generations(force = True, action = "Loading a model")

            swap = asyncio.create_task(swap_soon())
            lines = []
            async for piece in response.body_iterator:
                text = piece.decode() if isinstance(piece, bytes) else piece
                lines.extend(line for line in text.split("\n") if line.strip())
            await swap
            return lines
        finally:
            ep_mod._http_client = previous
            await client.aclose()

    lines = asyncio.run(asyncio.wait_for(go(), 15))
    assert lines[-1] == "data: [DONE]"
    assert not any('"error"' in line for line in lines)
    assert _data(lines)[-1]["choices"][0]["finish_reason"] == "stop"


def test_a_dropped_progress_stream_does_not_stop_the_download(monkeypatch):
    from routes import npu as npu_routes

    finished = threading.Event()
    release = threading.Event()

    class _Npu:
        def download(self, model_id, **_):
            yield {"event": "progress", "percent": 40}
            assert release.wait(10)
            yield {"event": "complete", "model": model_id, "percent": 100}
            finished.set()

    monkeypatch.setattr(npu_routes, "get_npu_backend", lambda: _Npu())

    async def go():
        response = await npu_routes.download_npu_model("qwen3-0.6b-FLM")
        body = response.body_iterator
        first = await body.__anext__()
        await body.aclose()
        return first

    first = asyncio.run(go())
    assert '"percent": 40' in (first.decode() if isinstance(first, bytes) else first)
    release.set()
    assert finished.wait(10)


def test_a_second_download_request_follows_the_running_pull(monkeypatch):
    from routes import npu as npu_routes

    started: list[str] = []
    release = threading.Event()

    class _Npu:
        def download(self, model_id, **_):
            started.append(model_id)
            assert release.wait(10)
            yield {"event": "complete", "model": model_id, "percent": 100}

    monkeypatch.setattr(npu_routes, "get_npu_backend", lambda: _Npu())
    first = npu_routes._start_download(_Npu(), "gemma3-4b-FLM")
    second = npu_routes._start_download(_Npu(), "gemma3-4b-FLM")
    assert first is second
    release.set()
    assert [event["event"] for event in second.follow()] == ["complete"]
    assert started == ["gemma3-4b-FLM"]


def test_cancel_stops_the_running_pull_and_tells_its_followers(monkeypatch):
    from routes import npu as npu_routes

    class _Npu:
        def download(self, model_id, cancel):
            yield {"event": "progress", "percent": 20}
            assert cancel.wait(10)
            raise npu_routes.NpuDownloadCancelled(f"Downloading {model_id} was cancelled.")

    with pytest.raises(HTTPException) as missing:
        asyncio.run(npu_routes.cancel_npu_download("qwen3-4b-FLM"))
    assert missing.value.status_code == 404

    job = npu_routes._start_download(_Npu(), "qwen3-4b-FLM")
    _wait_for(lambda: len(job.events) == 1)
    answer = asyncio.run(npu_routes.cancel_npu_download("qwen3-4b-FLM"))
    assert answer == {"status": "cancelling", "model": "qwen3-4b-FLM"}
    assert [event["event"] for event in job.follow()] == ["progress", "cancelled"]
    _wait_for(lambda: "qwen3-4b-FLM" not in npu_routes._downloads)


def _wait_for(condition) -> None:
    deadline = time.monotonic() + 10
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.01)


def test_running_downloads_are_listed_until_they_end(monkeypatch):
    from routes import npu as npu_routes

    release = threading.Event()

    class _Npu:
        def download(self, model_id, **_):
            yield {"event": "progress", "percent": 12}
            yield {"event": "progress", "bytes_downloaded": 5}
            assert release.wait(10)
            yield {"event": "complete", "model": model_id, "percent": 100}

    job = npu_routes._start_download(_Npu(), "lfm2-1.2b-FLM")
    _wait_for(lambda: len(job.events) == 2)
    listed = asyncio.run(npu_routes.list_npu_downloads())["downloads"]
    assert {"model": "lfm2-1.2b-FLM", "percent": 12} in listed
    release.set()
    _wait_for(lambda: job.finished)
    listed = asyncio.run(npu_routes.list_npu_downloads())["downloads"]
    assert all(row["model"] != "lfm2-1.2b-FLM" for row in listed)


def test_following_a_download_never_starts_one(monkeypatch):
    from routes import npu as npu_routes

    started: list[str] = []
    release = threading.Event()

    class _Npu:
        def download(self, model_id, **_):
            started.append(model_id)
            yield {"event": "progress", "percent": 30}
            assert release.wait(10)
            yield {"event": "complete", "model": model_id, "percent": 100}

    monkeypatch.setattr(npu_routes, "get_npu_backend", lambda: _Npu())
    with pytest.raises(HTTPException) as missing:
        asyncio.run(npu_routes.follow_npu_download("qwen3-1.7b-FLM"))
    assert missing.value.status_code == 404 and started == []

    job = npu_routes._start_download(_Npu(), "qwen3-1.7b-FLM")
    _wait_for(lambda: len(job.events) == 1)

    async def follow():
        response = await npu_routes.follow_npu_download("qwen3-1.7b-FLM")
        release.set()
        return [chunk async for chunk in response.body_iterator]

    chunks = asyncio.run(follow())
    assert '"percent": 30' in chunks[0] and '"complete"' in chunks[-1]
    assert started == ["qwen3-1.7b-FLM"]
    _wait_for(lambda: "qwen3-1.7b-FLM" not in npu_routes._downloads)
    with pytest.raises(HTTPException):
        asyncio.run(npu_routes.follow_npu_download("qwen3-1.7b-FLM"))


def test_a_failed_download_is_logged(monkeypatch):
    from routes import npu as npu_routes

    warnings: list[str] = []
    monkeypatch.setattr(
        npu_routes,
        "logger",
        SimpleNamespace(info = lambda message: None, warning = warnings.append),
    )

    class _Npu:
        def download(self, model_id, **_):
            yield {"event": "progress", "percent": 37}
            raise nb.NpuError(f"Downloading {model_id} failed: connection reset")

    job = npu_routes._start_download(_Npu(), "llama3.2-1b-FLM")
    assert [event["event"] for event in job.follow()] == ["progress", "error"]
    assert warnings == [
        "NPU model download of llama3.2-1b-FLM failed at 37%: "
        "Downloading llama3.2-1b-FLM failed: connection reset"
    ]


def test_npu_model_config_does_not_reach_hugging_face(monkeypatch):
    from routes import models as models_route

    def _hub(*args, **kwargs):
        raise AssertionError("an NPU model id reached Hugging Face handling")

    monkeypatch.setattr(models_route, "_get_model_size_bytes", _hub)
    monkeypatch.setattr(models_route, "_require_model_access_or_caller_token", _hub)
    result = asyncio.run(
        models_route.get_model_config(
            model_name = "lemonade:qwen3.5-9b-FLM", hf_token = None, current_subject = "tester"
        )
    )
    assert result.id == "lemonade:qwen3.5-9b-FLM"
    assert result.max_position_embeddings is None and not result.is_vision


@pytest.mark.parametrize("stream", [True, False])
def test_a_reply_cut_short_is_recorded_failed(flm, stream):
    from core.inference.api_monitor import api_monitor

    if not api_monitor.enabled:
        pytest.skip("API monitor disabled")
    flm()
    _call(stream = stream, messages = [{"role": "user", "content": "CUT"}])
    assert api_monitor._entries[0].status == "error"
    assert "before finishing" in api_monitor._entries[0].error


def test_operator_sampling_pins_reach_fastflowlm(flm, monkeypatch):
    monkeypatch.setenv("UNSLOTH_SAMPLING_TOP_K", "7")
    recorded = flm()
    _call(stream = False)
    assert recorded[-1]["body"]["top_k"] == 7


def _npu_resident(monkeypatch):
    model = nb.NpuModel(
        id = "qwen3-0.6b-FLM",
        checkpoint = "qwen3:0.6b",
        size_gb = 0.66,
        downloaded = True,
        labels = ("chat",),
        max_context_length = 40960,
    )

    class _Npu:
        loaded_model = model

    monkeypatch.setattr(nb, "peek_npu_backend", lambda: _Npu())
    return model


def test_the_npu_resident_answers_to_its_own_names_only(monkeypatch):
    from routes import inference as routes

    model = _npu_resident(monkeypatch)
    for name in (model.model_path, model.id):
        assert routes._loaded_satisfies(name)
        assert routes._loaded_identity_satisfies(name)
    for name in ("lemonade:gemma3-4b-FLM", "unsloth/Qwen3-0.6B-GGUF"):
        assert not routes._loaded_satisfies(name)
        assert not routes._loaded_identity_satisfies(name)


def test_a_request_naming_another_npu_model_is_refused(monkeypatch):
    from routes import inference as routes

    model = _npu_resident(monkeypatch)
    asyncio.run(routes._reject_unservable_model(model.model_path, None))
    with pytest.raises(HTTPException) as caught:
        asyncio.run(routes._reject_unservable_model("lemonade:gemma3-4b-FLM", None))
    assert caught.value.status_code == 404


def test_a_collected_reply_stops_when_the_caller_leaves(flm):
    import routes.inference as ri
    from starlette.requests import Request

    flm()
    left_at = time.monotonic() + 1.0

    async def receive() -> dict:
        # Starlette polls with a zero timeout, so answer by the clock, not after a sleep.
        if time.monotonic() >= left_at:
            return {"type": "http.disconnect"}
        await asyncio.sleep(3600)
        return {"type": "http.disconnect"}

    request = Request(dict(_request().scope), receive)
    payload = ChatCompletionRequest(messages = [{"role": "user", "content": "SLOW"}], stream = False)

    async def go():
        previous = ep_mod._http_client
        client = httpx.AsyncClient()
        ep_mod._http_client = client
        try:
            return await ri._npu_chat_completions(payload, request, "tester")
        finally:
            ep_mod._http_client = previous
            await client.aclose()

    response = asyncio.run(asyncio.wait_for(go(), 15))
    assert response.status_code == 499


def test_an_early_scoped_npu_cancel_cancels_the_load_it_names():
    import routes.inference as ri
    from models.inference import LoadRequest, UnloadRequest

    asyncio.run(
        ri._unload_model_impl(
            UnloadRequest(model_path = "lemonade:qwen3-0.6b-FLM", cancel_load_request_id = "npu-r1"),
            "owner",
        )
    )
    attempt = ri._begin_load_attempt(
        LoadRequest(model_path = "lemonade:qwen3-0.6b-FLM", load_request_id = "npu-r1"), "owner"
    )
    try:
        assert attempt.cancel_event.is_set()
    finally:
        ri._finish_load_attempt(attempt)


def test_a_cancel_racing_the_npu_load_unloads_what_landed(monkeypatch):
    import routes.inference as ri
    from models.inference import LoadRequest

    cancel = threading.Event()
    calls = []
    model = nb.NpuModel("m", "", 0.5, True, ("chat",), 4096)

    class RacingNpu:
        def resident(self):
            return None

        def loadable_model(self, model_id):
            return model

        def load(self, model_id, ctx):
            cancel.set()
            calls.append("load")

        def unload(self):
            calls.append("unload")

    monkeypatch.setattr(nb, "get_npu_backend", lambda: RacingNpu())

    async def noop(*_a, **_k):
        return None

    monkeypatch.setattr(ri, "_unload_llama_before_standard_load", noop)
    monkeypatch.setattr(ri, "_peek_inference_backend", lambda: None)
    monkeypatch.setattr(ri, "release_chat_gpu_claim", lambda: True)
    with pytest.raises(HTTPException) as err:
        asyncio.run(
            ri._load_npu_model(
                LoadRequest(model_path = "lemonade:m"),
                current_request_counted = False,
                on_reload_confirmed = None,
                load_cancel_event = cancel,
            )
        )
    assert err.value.status_code == 409
    assert calls == ["load", "unload"]


def _finish_after(turns: list[list[str]], owed: str | None = None) -> bool:
    from routes.inference import _TurnFinish

    finish = _TurnFinish()
    for lines in turns:
        for line in lines:
            finish.see(line.strip())
        finish.end_turn()
    if owed is not None:
        finish.see(owed)
    return finish.finished


def test_a_tool_loop_turn_dropped_after_a_tool_call_is_cut_short():
    called = [_chunk({}, "tool_calls")]
    dropped = [_chunk({"content": "par"})]
    answered = [_chunk({"content": "sunny"}), _chunk({}, "stop")]
    assert _finish_after([called, dropped]) is False
    assert _finish_after([called, answered]) is True
    assert _finish_after([called]) is True
    assert _finish_after([dropped], owed = _chunk({}, "stop").strip()) is True
    from routes.inference import _TurnFinish

    plain = _TurnFinish()
    plain.see(_chunk({}, "stop").strip())
    assert plain.finished is True


def test_a_reply_that_fills_the_context_says_so(flm):
    flm(reasoning = True)
    full = [{"role": "user", "content": "FULL"}]
    status, lines = _call(stream = True, messages = full)
    assert status == 200
    chunks = _data(lines)
    assert [c["_toolEvent"] for c in chunks if "_toolEvent" in c] == [
        {"type": "context_window_exceeded"}
    ]
    finishes = [
        c["choices"][0]["finish_reason"] for c in chunks if c["choices"][0]["finish_reason"]
    ]
    assert finishes == ["length"]
    _, body = _call(stream = False, messages = full)
    assert body["choices"][0]["finish_reason"] == "length"


@pytest.mark.parametrize(
    ("usage", "full"),
    [
        (_FULL_USAGE, True),
        # Thinking off: FastFlowLM decodes an empty think block, four tokens counted as one.
        ({**_FULL_USAGE, "completion_tokens": 8144, "total_tokens": 8189}, True),
        ({"total_tokens": 8192, "max_kv_token_capacity": 8192}, True),
        (_FLM_USAGE, False),
        ({"total_tokens": 8192}, False),
        (None, False),
    ],
)
def test_a_full_kv_cache_reads_the_kv_position(usage, full):
    import routes.inference as ri
    assert ri._npu_kv_cache_full(usage) is full


def test_a_reply_with_room_left_keeps_its_stop(flm):
    flm()
    status, lines = _call(stream = True, messages = [{"role": "user", "content": "TIMED"}])
    assert status == 200
    chunks = _data(lines)
    assert not any("_toolEvent" in c for c in chunks)
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"


def test_whitespace_beside_a_tool_call_is_no_content(flm):
    flm(tools = True)
    tools = [
        {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}
    ]
    _, body = _call(stream = False, tools = tools, messages = [{"role": "user", "content": "WSTOOL"}])
    message = body["choices"][0]["message"]
    assert message["content"] is None
    assert message["tool_calls"][0]["function"]["name"] == "get_weather"


def _long_chat(turns = 20):
    messages = [{"role": "system", "content": "Answer briefly."}]
    for index in range(turns):
        messages.append({"role": "user", "content": f"question {index} " + "word " * 400})
        messages.append({"role": "assistant", "content": f"answer {index} " + "word " * 400})
    return messages + [{"role": "user", "content": "latest question"}]


def _truncations(lines):
    return [chunk["context_truncated"] for chunk in _data(lines) if "context_truncated" in chunk]


def _seed_thread(studio_db, thread, messages):
    studio_db.upsert_chat_thread(
        {"id": thread, "title": "t", "modelType": "base", "modelId": "m", "createdAt": 1}
    )
    for index, message in enumerate(m for m in messages if m["role"] != "system"):
        studio_db.upsert_chat_message(
            {
                "id": f"{thread}-{index}",
                "threadId": thread,
                "role": message["role"],
                "content": [{"type": "text", "text": message["content"]}],
                "createdAt": index + 2,
            }
        )


@pytest.mark.parametrize("stream", [True, False])
def test_an_npu_chat_over_the_window_is_compacted_before_fastflowlm(flm, stream):
    recorded = flm()
    status, body = _call(stream = stream, messages = _long_chat(), context_overflow = "truncate_oldest")
    assert status == 200
    sent = recorded[-1]["body"]["messages"]
    assert len(sent) < len(_long_chat())
    assert "Answer briefly.\n\n<carried_forward>" in sent[0]["content"]
    assert sent[-1]["content"] == "latest question"
    if stream:
        [truncation] = _truncations(body)
        assert truncation["fits"] is True
        assert truncation["dropped_messages"] == len(_long_chat()) - len(sent)


@pytest.mark.parametrize("overflow", ["error", None])
def test_an_npu_chat_with_auto_compact_off_is_forwarded_whole(flm, overflow):
    recorded = flm()
    status, body = _call(stream = True, messages = _long_chat(), context_overflow = overflow)
    assert status == 200
    assert len(recorded[-1]["body"]["messages"]) == len(_long_chat())
    assert _truncations(body) == []


def test_an_npu_chat_that_fits_is_forwarded_whole(flm):
    recorded = flm()
    short = _long_chat(turns = 2)
    _call(stream = True, messages = short, context_overflow = "truncate_oldest")
    assert len(recorded[-1]["body"]["messages"]) == len(short)


def test_compact_now_resets_an_npu_chat_that_fits(
    flm, monkeypatch, rag_home, rag_conn, stub_embeddings
):
    from starlette.requests import Request

    from storage import studio_db

    thread = "npu-compact-thread"
    short = _long_chat(turns = 4)
    _seed_thread(studio_db, thread, short)

    async def connected(self) -> bool:
        return False

    # The tool loop polls for a disconnect and would stop before reaching FastFlowLM.
    monkeypatch.setattr(Request, "is_disconnected", connected)
    recorded = flm(tools = True)
    status, body = _call(
        stream = True,
        messages = short,
        thread_id = thread,
        enable_tools = True,
        enabled_tools = ["python"],
        permission_mode = "off",
        context_overflow = "truncate_oldest",
        compact_context = True,
    )
    assert status == 200
    sent = recorded[0]["body"]["messages"]
    assert len(sent) < len(short)
    assert "latest question" in json.dumps(sent[-1])
    [truncation] = _truncations(body)
    assert truncation["checkpoint_started"] is True
    assert truncation["manual"] is True


def test_compact_now_resets_an_npu_chat_with_tools_switched_off(
    flm, rag_home, rag_conn, stub_embeddings
):
    from storage import studio_db

    thread = "npu-compact-no-tools"
    short = _long_chat(turns = 4)
    _seed_thread(studio_db, thread, short)
    recorded = flm(tools = True)
    status, body = _call(
        stream = True,
        messages = short,
        thread_id = thread,
        enable_tools = False,
        context_overflow = "truncate_oldest",
        compact_context = True,
    )
    assert status == 200
    assert len(recorded[-1]["body"]["messages"]) < len(short)
    [truncation] = _truncations(body)
    assert truncation["checkpoint_started"] is True
    assert truncation["manual"] is True


@pytest.mark.parametrize("can_reset", [True, False])
def test_the_checkpoint_fit_is_told_search_conversation_is_offered(monkeypatch, can_reset):
    import core.inference.llama_cpp as lc
    import routes.inference as ri

    seen = {}

    def fit(messages, **kwargs):
        seen.update(kwargs)
        return messages, None

    monkeypatch.setattr(lc, "_can_reset_epoch", lambda *a, **k: True)
    monkeypatch.setattr(lc, "_fit_with_instruction_pins", fit)
    payload = ChatCompletionRequest(
        messages = _long_chat(),
        thread_id = "t",
        context_overflow = "truncate_oldest",
        context_window = 8192,
        compaction_threshold = 6144,
    )
    catalog = [{"type": "function", "function": {"name": "search_conversation", "parameters": {}}}]
    ri._fit_external_context(
        _long_chat(), payload, tools = catalog, tool_loop = True, can_reset = can_reset
    )
    assert seen["recall_offered"] is can_reset


def test_compact_now_resets_once_across_a_tool_call(
    flm, monkeypatch, rag_home, rag_conn, stub_embeddings
):
    from starlette.requests import Request

    from storage import studio_db

    thread = "npu-compact-tool-call"
    chat = _long_chat(turns = 4)
    chat[-1] = {"role": "user", "content": "latest question PYCALL"}
    _seed_thread(studio_db, thread, chat)

    async def connected(self) -> bool:
        return False

    monkeypatch.setattr(Request, "is_disconnected", connected)
    recorded = flm(tools = True)
    status, body = _call(
        stream = True,
        messages = chat,
        thread_id = thread,
        enable_tools = True,
        enabled_tools = ["python"],
        permission_mode = "off",
        context_overflow = "truncate_oldest",
        compact_context = True,
    )
    assert status == 200
    first, second = (r["body"]["messages"] for r in recorded[:2])
    assert second[: len(first)] == first
    assert [m["role"] for m in second[len(first) :]] == ["assistant", "tool"]
    [truncation] = _truncations(body)
    assert truncation["manual"] is True


def test_a_collected_npu_reply_keeps_its_compaction(flm):
    flm()
    status, body = _call(stream = False, messages = _long_chat(), context_overflow = "truncate_oldest")
    assert status == 200
    assert body["context_truncated"]["fits"] is True
    assert body["context_truncated"]["dropped_messages"] > 0


@pytest.mark.parametrize("offered, recalled", [(True, False), (False, True)])
def test_a_replay_recalls_inline_only_without_search_conversation(monkeypatch, offered, recalled):
    import core.inference.llama_cpp as lc
    import routes.inference as ri

    seen = {}
    replay = {"fits": True, "dropped_messages": 4, "checkpoint": True, "checkpoint_started": False}

    def recall(fitted, messages, **kwargs):
        seen.update(kwargs)
        return {"conversation": fitted, "counts": {}}

    monkeypatch.setattr(lc, "_can_reset_epoch", lambda *a, **k: True)
    monkeypatch.setattr(lc, "_fit_with_instruction_pins", lambda m, **k: (m, dict(replay)))
    monkeypatch.setattr(lc, "_archive_and_recall", recall)
    payload = ChatCompletionRequest(
        messages = _long_chat(),
        thread_id = "t",
        context_overflow = "truncate_oldest",
        context_window = 8192,
        compaction_threshold = 6144,
    )
    name = "search_conversation" if offered else "python"
    catalog = [{"type": "function", "function": {"name": name, "parameters": {}}}]
    ri._fit_external_context(_long_chat(), payload, tools = catalog, tool_loop = True, can_reset = True)
    assert seen["force_recall"] is recalled


def test_a_later_pass_that_overflows_counts_the_full_branch(
    flm, monkeypatch, rag_home, rag_conn, stub_embeddings
):
    from starlette.requests import Request

    from storage import studio_db

    thread = "npu-compact-big-tool"
    chat = _long_chat(turns = 4)
    chat[-1] = {"role": "user", "content": "latest question PYCALL PYBIG"}
    _seed_thread(studio_db, thread, chat)

    async def connected(self) -> bool:
        return False

    monkeypatch.setattr(Request, "is_disconnected", connected)
    recorded = flm(tools = True)
    status, body = _call(
        stream = True,
        messages = chat,
        thread_id = thread,
        enable_tools = True,
        enabled_tools = ["python"],
        permission_mode = "off",
        context_overflow = "truncate_oldest",
        compact_context = True,
    )
    assert status == 200
    first, *later = _truncations(body)
    assert later
    # Counted against the client's branch with the tool result, not against the shortened list.
    assert later[-1]["prompt_tokens_before"] > first["prompt_tokens_before"]
    assert later[-1]["dropped_messages"] >= first["dropped_messages"]
    # The refit is what the next pass extends, so the fresh tool result is never evicted.
    assert "tool" in [m["role"] for m in recorded[-1]["body"]["messages"]]


def test_a_compact_epoch_replays_when_tool_calls_are_off(
    flm, monkeypatch, rag_home, rag_conn, stub_embeddings
):
    from starlette.requests import Request

    from storage import studio_db

    thread = "npu-compact-replay"
    chat = _long_chat(turns = 4)
    _seed_thread(studio_db, thread, chat)

    async def connected(self) -> bool:
        return False

    monkeypatch.setattr(Request, "is_disconnected", connected)
    recorded = flm(tools = True)
    fields = dict(
        stream = True,
        thread_id = thread,
        enable_tools = True,
        enabled_tools = ["python"],
        permission_mode = "off",
        context_overflow = "truncate_oldest",
    )
    _, body = _call(messages = chat, compact_context = True, **fields)
    [truncation] = _truncations(body)
    count = len(chat) - 1
    studio_db.upsert_chat_message(
        {
            "id": f"{thread}-{count}",
            "threadId": thread,
            "role": "assistant",
            "content": [{"type": "text", "text": "answer"}],
            "metadata": {"custom": {"contextTruncation": truncation}},
            "createdAt": count + 2,
        }
    )
    studio_db.upsert_chat_message(
        {
            "id": f"{thread}-{count + 1}",
            "threadId": thread,
            "role": "user",
            "content": [{"type": "text", "text": "follow up"}],
            "createdAt": count + 3,
        }
    )
    follow = chat + [
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": "follow up"},
    ]
    status, _ = _call(messages = follow, tool_choice = "none", **fields)
    assert status == 200
    assert len(recorded[-1]["body"]["messages"]) < len(follow)


def test_a_reset_after_a_controller_reprompt_keeps_the_users_turn(
    monkeypatch, rag_home, rag_conn, stub_embeddings
):
    import core.inference.llama_cpp as lc
    import routes.inference as ri
    from storage import studio_db

    monkeypatch.setattr(lc, "_can_reset_epoch", lambda *a, **k: True)
    chat = _long_chat(turns = 4)
    chat[-1] = {"role": "user", "content": "the real task"}
    _seed_thread(studio_db, "nudge", chat)
    call = {"id": "c1", "type": "function", "function": {"name": "python", "arguments": "{}"}}
    loop = chat + [
        {"role": "assistant", "content": "", "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c1", "content": "RESULT"},
        {"role": "user", "content": "You are out of tool calls. Answer now."},
    ]
    payload = ChatCompletionRequest(
        messages = chat,
        thread_id = "nudge",
        context_overflow = "truncate_oldest",
        context_window = 8192,
        compaction_threshold = 6144,
        compact_context = True,
    )
    fitted, _, _ = ri._fit_external_context(
        loop, payload, tools = [], branch = chat, tool_loop = True, can_reset = True
    )
    assert {"role": "user", "content": "the real task"} in fitted
    assert any(m.get("content") == "RESULT" for m in fitted)


def test_only_the_active_copy_of_a_repeated_prompt_is_pinned(monkeypatch):
    import core.inference.llama_cpp as lc
    import routes.inference as ri

    seen = {}

    def fit(messages, **kwargs):
        seen.update(kwargs)
        return messages, None

    monkeypatch.setattr(lc, "_can_reset_epoch", lambda *a, **k: True)
    monkeypatch.setattr(lc, "_fit_with_instruction_pins", fit)
    chat = _long_chat(turns = 2)
    for index in (1, 3, len(chat) - 1):
        chat[index] = {"role": "user", "content": "continue"}
    payload = ChatCompletionRequest(
        messages = chat,
        thread_id = "t",
        context_overflow = "truncate_oldest",
        context_window = 8192,
        compaction_threshold = 6144,
        compact_context = True,
    )
    ri._fit_external_context(chat, payload, tools = [], branch = chat, tool_loop = True, can_reset = True)
    assert seen["anchor_ids"] == {id(chat[-1])}


def test_compact_on_a_chat_with_nothing_to_evict_spares_the_tool_results(
    flm, monkeypatch, rag_home, rag_conn, stub_embeddings
):
    from starlette.requests import Request

    from storage import studio_db

    thread = "npu-compact-nothing"
    chat = [{"role": "user", "content": "work it out PYCALL PYTWO"}]
    _seed_thread(studio_db, thread, chat)

    async def connected(self) -> bool:
        return False

    monkeypatch.setattr(Request, "is_disconnected", connected)
    recorded = flm(tools = True)
    status, _ = _call(
        stream = True,
        messages = chat,
        thread_id = thread,
        enable_tools = True,
        enabled_tools = ["python"],
        permission_mode = "off",
        context_overflow = "truncate_oldest",
        compact_context = True,
    )
    assert status == 200
    roles = [m["role"] for m in recorded[-1]["body"]["messages"]]
    assert "tool" in roles


def test_a_replaced_trailing_turn_keeps_the_checkpoint():
    import routes.inference as ri

    old = {"role": "user", "content": "do it"}
    seen = [{"role": "system", "content": "s"}, {"role": "user", "content": "old"}, old]
    fitted = [{"role": "system", "content": "s"}, {"role": "user", "content": "<recalled>\ndo it"}]
    state = {"input": seen, "fitted": fitted}
    merged = seen[:-1] + [{"role": "user", "content": "do it\n\nUse a tool now."}]
    assert ri._extend_checkpoint_fit(state, merged) == [
        fitted[0],
        {"role": "user", "content": "<recalled>\ndo it\n\nUse a tool now."},
    ]
    call = {"role": "assistant", "content": "x"}
    assert ri._extend_checkpoint_fit(state, seen + [call]) == fitted + [call]
    assert ri._extend_checkpoint_fit(state, [{"role": "user", "content": "other"}]) is None
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}
    parts = [{"type": "text", "text": "look"}, image]
    seen = [{"role": "user", "content": parts}]
    state = {"input": seen, "fitted": [{"role": "user", "content": "<recalled>\nlook"}]}
    nudge = {"type": "text", "text": "\n\nUse a tool now."}
    assert ri._extend_checkpoint_fit(state, [{"role": "user", "content": parts + [nudge]}]) == [
        {"role": "user", "content": [{"type": "text", "text": "<recalled>\nlook"}, nudge]}
    ]


def test_a_merged_reprompt_still_marks_the_users_turn(monkeypatch):
    import routes.inference as ri

    chat = _long_chat(turns = 2)
    merged = {"role": "user", "content": chat[-1]["content"] + "\n\nAct now."}
    call = {"role": "assistant", "content": "", "tool_calls": []}
    result = {"role": "tool", "tool_call_id": "c1", "content": "RESULT"}
    notice = {"role": "user", "content": "You are out of tool calls. Answer now."}
    loop = chat[:-1] + [merged, call, result, notice]
    assert ri._active_turn_anchors(loop, chat) == {id(merged), id(call), id(result), id(notice)}


def _shown_npu(
    monkeypatch,
    *,
    loaded: bool,
    running: bool = True,
    auto_switch: bool = False,
    runs_npu = True,
):
    """A backend whose catalog holds qwen3-0.6b-FLM, published as FastFlowLM/Qwen3-0.6B-NPU2."""
    import utils.openai_auto_switch_settings as switch_settings

    model = nb.NpuModel(
        id = "qwen3-0.6b-FLM",
        checkpoint = "qwen3:0.6b",
        size_gb = 0.66,
        downloaded = True,
        labels = ("chat",),
        max_context_length = 40960,
        hf_repo = "FastFlowLM/Qwen3-0.6B-NPU2",
    )

    class _Server:
        port, api_key = 1, "key"

        def is_alive(self):
            return running

    class _Npu(nb.LemonadeNpuBackend):
        catalog_reads = 0

        def catalog(self):
            self.catalog_reads += 1
            return [model]

        def can_run(self):
            return runs_npu

        def hardware(self):
            return {"present": runs_npu, "family": "XDNA2", "supported": runs_npu}

    npu = _Npu()
    npu._server = _Server() if running else None
    if loaded:
        npu._loaded = nb._Loaded(model = model, context_length = 8192, requested_context_length = None)
    monkeypatch.setattr(nb, "get_npu_backend", lambda: npu)
    monkeypatch.setattr(nb, "peek_npu_backend", lambda: npu)
    monkeypatch.setattr(switch_settings, "get_openai_auto_switch_enabled", lambda: auto_switch)
    return npu, model


@pytest.mark.parametrize(
    "name", ["Qwen3-0.6B-NPU2", "qwen3-0.6b-npu2", "FastFlowLM/Qwen3-0.6B-NPU2"]
)
def test_the_npu_resident_answers_to_the_name_the_app_shows(monkeypatch, name):
    from routes import inference as routes

    npu, model = _shown_npu(monkeypatch, loaded = True)
    assert routes._loaded_satisfies(name)
    assert routes._loaded_identity_satisfies(name)
    assert asyncio.run(routes._npu_path_for_display_name(name, _request())) == model.model_path
    assert npu.catalog_reads == 0
    asyncio.run(routes._reject_unservable_model(model.model_path, None))


def test_other_names_pass_the_npu_display_name_step_unchanged(monkeypatch):
    from routes import inference as routes
    npu, _ = _shown_npu(monkeypatch, loaded = True, auto_switch = True)
    for name in ("unsloth/Qwen3-0.6B-GGUF", "lemonade:gemma3-4b-FLM", "Qwen3-0.6B", None):
        assert asyncio.run(routes._npu_path_for_display_name(name, _request())) == name


def test_an_unloaded_display_name_gets_the_not_loaded_error_of_its_id(monkeypatch):
    from routes import inference as routes

    npu, model = _shown_npu(monkeypatch, loaded = False)
    path = asyncio.run(routes._npu_path_for_display_name("Qwen3-0.6B-NPU2", _request()))
    assert path == model.model_path
    with pytest.raises(HTTPException) as caught:
        asyncio.run(routes._reject_unservable_model(path, _request()))
    assert caught.value.status_code == 404
    assert "lemonade:qwen3-0.6b-FLM' is not loaded" in json.dumps(caught.value.detail)


def test_a_display_name_never_starts_the_runtime_with_switching_off(monkeypatch):
    from routes import inference as routes

    npu, _ = _shown_npu(monkeypatch, loaded = False, running = False)
    with pytest.raises(HTTPException) as caught:
        asyncio.run(routes._npu_path_for_display_name("Qwen3-0.6B-NPU2", _request()))
    assert caught.value.status_code == 404
    assert "'Qwen3-0.6B-NPU2' is not loaded" in json.dumps(caught.value.detail)
    assert npu.catalog_reads == 0


def test_an_unknown_npu_name_is_refused_not_served_by_another_model(monkeypatch):
    from routes import inference as routes

    _shown_npu(monkeypatch, loaded = False, auto_switch = True)
    with pytest.raises(HTTPException) as caught:
        asyncio.run(routes._npu_path_for_display_name("Qwen3-9B-Nope-NPU2", _request()))
    assert caught.value.status_code == 404
    assert "No NPU model is named 'Qwen3-9B-Nope-NPU2'" in json.dumps(caught.value.detail)


def test_a_host_without_the_npu_passes_the_name_on(monkeypatch):
    from routes import inference as routes

    npu, _ = _shown_npu(monkeypatch, loaded = False, running = False, runs_npu = False)

    async def _never(*_args, **_kwargs):
        raise AssertionError("a host without the NPU must not reach the load policy")

    monkeypatch.setattr(routes, "_keyless_caller_held_back", _never)
    for name in ("Qwen3-0.6B-NPU2", "FastFlowLM/Qwen3-0.6B-NPU2"):
        assert asyncio.run(routes._npu_path_for_display_name(name, _request())) == name
    assert npu.catalog_reads == 0


def test_a_display_name_auto_switches_to_its_lemonade_id(monkeypatch):
    from routes import inference as routes

    npu, model = _shown_npu(monkeypatch, loaded = False, running = False, auto_switch = True)
    switched = []

    async def _switch(named_model, *_args, **_kwargs):
        switched.append(named_model)

    async def _servable(*_args, **_kwargs):
        return None

    monkeypatch.setattr(routes, "_auto_switch_npu_model", _switch)
    monkeypatch.setattr(routes, "_refuse_unservable_npu_switch", _servable)
    monkeypatch.setattr(routes, "_refuse_unless_any_load", lambda *_args: None)
    asyncio.run(
        routes._maybe_auto_switch_model(
            "Qwen3-0.6B-NPU2", _request(), "tester", claim_resident = False, serves_npu = True
        )
    )
    assert switched == [model.model_path]
    assert npu.catalog_reads == 1


def test_models_list_shows_the_npu_display_name(monkeypatch):
    from routes import inference as routes

    _shown_npu(monkeypatch, loaded = True)
    monkeypatch.setattr(routes.account_access, "managed_account", lambda: False)
    entry = next(e for e in routes._slot_model_objects() if e.get("device") == "npu")
    assert entry["id"] == "lemonade:qwen3-0.6b-FLM"
    assert entry["display_name"] == "Qwen3-0.6B-NPU2"


@pytest.mark.parametrize(
    "name", ["Qwen3-0.6B-NPU2", "FastFlowLM/Qwen3-0.6B-NPU2", "fastflowlm/qwen3-0.6b-npu2"]
)
def test_model_retrieval_takes_the_display_name_and_its_repo(monkeypatch, name):
    from routes import inference as routes

    _shown_npu(monkeypatch, loaded = True)
    monkeypatch.setattr(routes.account_access, "managed_account", lambda: False)

    monkeypatch.setattr("utils.model_aliases.resolve_model_alias", lambda _m: None)
    entry = asyncio.run(routes.openai_retrieve_model(name, current_subject = "tester"))
    assert entry["id"] == "lemonade:qwen3-0.6b-FLM"


@pytest.mark.parametrize("restriction", ["never", "loaded_only"])
def test_a_credential_that_cannot_load_never_starts_the_runtime(monkeypatch, restriction):
    from core.inference import load_policy
    from routes import inference as routes

    npu, _ = _shown_npu(monkeypatch, loaded = False, running = False, auto_switch = True)
    request = _request()
    if restriction == "never":
        monkeypatch.setattr(
            load_policy, "current_load_policy", lambda: load_policy.LoadPolicy.NEVER
        )
    else:
        request.scope[routes.LOADED_MODELS_ONLY_SCOPE_KEY] = True
    with pytest.raises(HTTPException) as caught:
        asyncio.run(routes._npu_path_for_display_name("Qwen3-0.6B-NPU2", request))
    assert caught.value.status_code == 404
    assert npu.catalog_reads == 0


def test_an_endpoint_that_cannot_serve_the_npu_never_starts_the_runtime(monkeypatch):
    from routes import inference as routes

    npu, _ = _shown_npu(monkeypatch, loaded = False, running = False, auto_switch = True)
    with pytest.raises(HTTPException):
        asyncio.run(
            routes._npu_path_for_display_name("Qwen3-0.6B-NPU2", _request(), serves_npu = False)
        )
    assert npu.catalog_reads == 0


def _png_url() -> str:
    import base64
    import io

    from PIL import Image

    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), "green").save(buffer, format = "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


_SHOT_CALL = {
    "role": "assistant",
    "content": "",
    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
}


def _shot_result() -> dict:
    return {
        "role": "tool",
        "tool_call_id": "c1",
        "content": [
            {"type": "text", "text": "screenshot taken"},
            {"type": "image_url", "image_url": {"url": _png_url()}},
        ],
    }


def _kinds(message) -> list:
    content = message["content"]
    return [p["type"] for p in content] if isinstance(content, list) else ["text"]


@pytest.mark.parametrize("stream", [True, False])
def test_a_tool_result_image_follows_as_a_user_turn(flm, stream):
    recorded = flm(vision = True, tools = True)
    messages = [{"role": "user", "content": "look"}, _SHOT_CALL, _shot_result()]
    status, _ = _call(stream = stream, tools = [_TOOL], messages = messages)
    assert status == 200
    sent = recorded[-1]["body"]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "tool", "user"]
    assert sent[2]["content"] == "screenshot taken"
    assert _kinds(sent[3]) == ["text", "image_url"]


def test_a_tool_result_image_merges_into_the_next_user_turn(flm):
    recorded = flm(vision = True, tools = True)
    messages = [
        {"role": "user", "content": "look"},
        _SHOT_CALL,
        _shot_result(),
        {"role": "user", "content": "what colour is it?"},
    ]
    status, _ = _call(stream = False, tools = [_TOOL], messages = messages)
    assert status == 200
    sent = recorded[-1]["body"]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "tool", "user"]
    assert _kinds(sent[3]) == ["text", "image_url", "text"]
    assert sent[3]["content"][-1]["text"] == "what colour is it?"


def test_images_from_parallel_tool_calls_keep_their_call(flm):
    recorded = flm(vision = True, tools = True)
    calls = {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "front", "arguments": "{}"}},
            {"id": "c2", "type": "function", "function": {"name": "back", "arguments": "{}"}},
        ],
    }
    second = {**_shot_result(), "tool_call_id": "c2"}
    messages = [{"role": "user", "content": "look"}, calls, _shot_result(), second]
    status, _ = _call(stream = False, tools = [_TOOL], messages = messages)
    assert status == 200
    sent = recorded[-1]["body"]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "tool", "tool", "user"]
    turn = sent[4]["content"]
    assert _kinds(sent[4]) == ["text", "image_url", "text", "image_url"]
    assert turn[0]["text"] == "Images returned by tool call c1 (front):"
    assert turn[2]["text"] == "Images returned by tool call c2 (back):"
