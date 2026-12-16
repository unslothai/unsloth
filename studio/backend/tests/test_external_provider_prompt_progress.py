# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest
from starlette.requests import Request

import routes.inference as ri
from core.inference import external_provider as ep_mod
from models.inference import ChatCompletionRequest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_external_provider_sampling_over_the_wire import _Handler, _run, _Server  # noqa: E402


def _progress(processed: int, time_ms: float) -> dict:
    # llama-server's shape (tools/server/server-task.cpp): a role delta carrying prompt_progress.
    return {
        "choices": [
            {"finish_reason": None, "index": 0, "delta": {"role": "assistant", "content": None}}
        ],
        "object": "chat.completion.chunk",
        "prompt_progress": {"total": 4096, "cache": 0, "processed": processed, "time_ms": time_ms},
    }


class _LlamaHandler(_Handler):
    owned_by = "llamacpp"

    def _send(self, status: int, body: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:  # noqa: N802
        if self.path.split("?")[0] in ("/v1/models", "/models"):
            entry = {"id": "a-model", "owned_by": self.owned_by, "meta": {"n_ctx": 8192}}
            self._send(200, json.dumps({"data": [entry]}).encode(), "application/json")
        else:
            self._send(404, b"{}", "application/json")

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length) or b"{}")
        self.server.recorded.append(body)  # type: ignore[attr-defined]
        events = []
        if body.get("return_progress"):
            events += [_progress(2048, 1000.0), _progress(4096, 2000.0)]
        events += [
            {"choices": [{"index": 0, "delta": {"content": "ok"}}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
        ]
        sse = "".join(f"data: {json.dumps(e)}\n\n" for e in events) + "data: [DONE]\n\n"
        self._send(200, sse.encode(), "text/event-stream")


class _StrataHandler(_LlamaHandler):
    owned_by = "strata"


class _GatewayHandler(_LlamaHandler):
    owned_by = "openai"


def _proxy(
    provider_type = "custom",
    handler = _LlamaHandler,
    ui = False,
    **payload_fields,
):
    async def receive() -> dict:
        return {"type": "http.disconnect"}

    events: list = []
    ep_mod._served_windows.clear()
    getattr(ep_mod, "_progress_servers", {}).clear()
    with _Server(handler = handler) as server:
        payload = ChatCompletionRequest(
            provider_type = provider_type,
            provider_base_url = server.base_url,
            messages = [{"role": "user", "content": "hi"}],
            model = "a-model",
            **{"stream": True, **payload_fields},
        )
        headers = [(b"content-type", b"application/json")]
        if ui:
            headers.append((b"x-unsloth-events", b"1"))
        request = Request(
            {
                "type": "http",
                "method": "POST",
                "path": "/v1/chat/completions",
                "headers": headers,
                "query_string": b"",
            },
            receive,
        )

        async def go() -> None:
            response = await ri._proxy_to_external_provider(payload, request)
            async for part in response.body_iterator:
                text = part.decode() if isinstance(part, bytes) else part
                for line in text.splitlines():
                    if line.startswith(":"):
                        events.append(line)
                    body = line[len("data:") :].strip() if line.startswith("data:") else ""
                    if body and body != "[DONE]":
                        events.append(json.loads(body))

        _run(go)
        assert server.bodies, "the route never reached the provider"
        return events, server.bodies[-1]


def _frames(events):
    return [e for e in events if isinstance(e, dict) and e.get("type") == "generation_progress"]


def _raw_progress(events):
    return [e for e in events if isinstance(e, dict) and "prompt_progress" in e]


def _text(events):
    return "".join(
        (c.get("delta") or {}).get("content") or ""
        for e in events
        if isinstance(e, dict)
        for c in e.get("choices") or ()
    )


@pytest.mark.parametrize("handler", [_LlamaHandler, _StrataHandler])
@pytest.mark.parametrize("fields", [{}, {"context_window": 8192, "max_tokens": 16}])
def test_a_llama_compatible_custom_server_shows_prefill_progress_in_the_ui(handler, fields):
    # A known window and reply cap skip the route's own listing read.
    events, body = _proxy(handler = handler, ui = True, **fields)
    assert body["return_progress"] is True
    frames = _frames(events)
    assert [(f["phase"], f["processed"], f["total"]) for f in frames] == [
        ("prefill", 2048, 4096),
        ("prefill", 4096, 4096),
    ]
    assert frames[0]["tok_per_s"] == 2048.0
    assert _raw_progress(events) == []
    assert _text(events) == "ok"


@pytest.mark.parametrize("fields", [{}, {"stop": ["\nUser:"]}])
def test_a_llama_cpp_connection_asks_for_progress(fields):
    events, body = _proxy("llama_cpp", ui = True, **fields)
    assert body["return_progress"] is True
    assert len(_frames(events)) == 2


def test_a_plain_api_caller_gets_neither_frames_nor_progress_chunks():
    events, body = _proxy()
    assert body["return_progress"] is True
    assert _frames(events) == [] and _raw_progress(events) == []
    assert _text(events) == "ok"


def test_an_api_caller_that_asked_for_progress_gets_the_raw_chunks():
    events, _ = _proxy(return_progress = True)
    assert [e["prompt_progress"]["processed"] for e in _raw_progress(events)] == [2048, 4096]
    assert _frames(events) == []


@pytest.mark.parametrize(
    ("provider_type", "handler"), [("custom", _GatewayHandler), ("vllm", _LlamaHandler)]
)
def test_servers_not_known_to_read_the_flag_are_not_sent_it(provider_type, handler):
    _, body = _proxy(provider_type, handler = handler, ui = True)
    assert "return_progress" not in body


@pytest.mark.parametrize(("stream", "asked"), [(False, True), (True, False)])
def test_the_flag_needs_a_stream_and_the_callers_request(monkeypatch, stream, asked):
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json = {"choices": []})

    monkeypatch.setattr(
        ep_mod, "_http_client", httpx.AsyncClient(transport = httpx.MockTransport(handler))
    )

    async def go():
        client = ep_mod.ExternalProviderClient("llama_cpp", "http://provider.example/v1", "k")
        async for _ in client.stream_chat_completion(
            messages = [{"role": "user", "content": "hi"}],
            model = "m",
            stream = stream,
            prompt_progress = asked,
        ):
            pass
        await client.close()

    asyncio.new_event_loop().run_until_complete(go())
    assert bodies and "return_progress" not in bodies[0]


def test_progress_frames_pass_through_the_studio_tool_loop(monkeypatch):
    async def connected(self):
        return False

    monkeypatch.setattr(Request, "is_disconnected", connected)
    events, body = _proxy(
        ui = True, enable_tools = True, enabled_tools = ["python"], permission_mode = "off"
    )
    assert body["tools"] and body["return_progress"] is True
    assert [f["processed"] for f in _frames(events)] == [2048, 4096]
    assert _raw_progress(events) == []
    assert _text(events) == "ok"


def test_an_expired_capability_entry_is_read_again():
    # A request with a known window and reply cap skips the route's own listing read.
    result = []
    ep_mod._served_windows.clear()
    with _Server(handler = _LlamaHandler) as server:
        client = ep_mod.ExternalProviderClient("custom", server.base_url, "")
        key = ("custom", client.base_url, client._credential_digest(), "a-model")
        ep_mod._progress_servers[key] = (0.0, True)

        async def go() -> None:
            result.append(await client._streams_prompt_progress("a-model"))

        _run(go)
    assert result == [True]
    assert ep_mod._progress_servers[key][0] > 0.0
