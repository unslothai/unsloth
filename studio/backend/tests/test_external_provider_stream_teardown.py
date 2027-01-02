# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Regression tests for #29587."""

import asyncio
import json
import socket
import struct
import sys
import threading
import time

import httpx
import pytest

from core.inference import external_provider as ep_mod
from core.inference.external_provider import ExternalProviderClient

_DONE = b"data: [DONE]\n\n"
# Linger on for zero seconds: closing sends a reset. Windows packs two shorts.
_LINGER_RESET = struct.pack("hh" if sys.platform == "win32" else "ii", 1, 0)


def _frame(payload, event = None):
    head = f"event: {event}\n" if event else ""
    return f"{head}data: {json.dumps(payload)}\n\n".encode()


def _chat(delta, finish = None):
    return _frame({"choices": [{"index": 0, "delta": delta, "finish_reason": finish}]})


_CHAT = [_chat({"content": "hello"}), _chat({}, "stop"), _DONE]
_KIMI_CALL = [
    _chat(
        {
            "tool_calls": [
                {"index": 0, "id": "c1", "function": {"name": "$web_search", "arguments": "{}"}}
            ]
        },
        "tool_calls",
    ),
    _DONE,
]
_ANTHROPIC = [
    _frame({"type": "message_start", "message": {"usage": {"input_tokens": 1}}}),
    _frame({"type": "content_block_start", "index": 0, "content_block": {"type": "text"}}),
    _frame(
        {
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "text_delta", "text": "hello"},
        }
    ),
    _frame({"type": "message_delta", "delta": {"stop_reason": "end_turn"}}),
    _frame({"type": "message_stop"}),
]
_GEMINI = [
    _frame({"candidates": [{"content": {"parts": [{"text": "hello"}]}}]}),
    _frame({"candidates": [{"content": {"parts": []}, "finishReason": "STOP"}]}),
]
_RESPONSES = [
    _frame({"type": "response.output_text.delta", "delta": "hello"}),
    _frame({"type": "response.completed", "response": {"status": "completed"}}),
]

# provider, model, web search, the replies before the one under test, the reply under test
_CASES = {
    "vllm": ("vllm", "m", False, [], _CHAT),
    "custom": ("custom", "m", False, [], _CHAT),
    "kimi": ("kimi", "kimi-k2.6", False, [], _CHAT),
    "kimi-search-first": ("kimi", "kimi-k2.6", True, [], _KIMI_CALL),
    "kimi-search-fallback": ("kimi", "kimi-k2.6", True, [_CHAT], _CHAT),
    "kimi-search-second": ("kimi", "kimi-k2.6", True, [_KIMI_CALL], _CHAT),
    "anthropic": ("anthropic", "claude-sonnet-4-5", False, [], _ANTHROPIC),
    "gemini": ("gemini", "gemini-2.5-flash", False, [], _GEMINI),
    "openai": ("openai", "gpt-5", False, [], _RESPONSES),
}


class _Body(httpx.AsyncByteStream):
    def __init__(
        self,
        chunks,
        read_error = None,
        close_error = None,
        hang = False,
    ):
        self.chunks, self.read_error, self.close_error = chunks, read_error, close_error
        self.hang, self.closed = hang, 0
        self.hanging = asyncio.Event()

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
        if self.hang:
            self.hanging.set()
            await asyncio.sleep(60)
        if self.read_error:
            raise self.read_error

    async def aclose(self):
        self.closed += 1
        if self.close_error:
            raise self.close_error


def _open(monkeypatch, case, body):
    provider, model, search, before, _ = _CASES[case]
    replies = [_Body(chunks) for chunks in before] + [body]

    def handler(request):
        if request.method != "POST":
            return httpx.Response(404)
        stream = replies.pop(0) if replies else _Body(_CHAT)
        return httpx.Response(200, stream = stream, headers = {"content-type": "text/event-stream"})

    client = httpx.AsyncClient(transport = httpx.MockTransport(handler))
    monkeypatch.setattr(ep_mod, "_http_client", client)
    url = "https://provider.test/v1"
    if provider == "gemini":
        url = "https://generativelanguage.googleapis.com/v1beta"
    return ExternalProviderClient(provider, url, "k").stream_chat_completion(
        messages = [{"role": "user", "content": "hi"}],
        model = model,
        **({"enabled_tools": ["web_search"]} if search else {}),
    )


def _run(monkeypatch, case, body):
    async def collect():
        return [line async for line in _open(monkeypatch, case, body)]

    return asyncio.run(collect())


def _errors(lines):
    return [line for line in lines if '"error"' in line]


@pytest.mark.parametrize("case", _CASES)
def test_a_close_error_after_the_answer_is_not_reported(monkeypatch, case):
    body = _Body(_CASES[case][-1], close_error = httpx.ReadError(""))
    lines = _run(monkeypatch, case, body)
    assert body.closed == 1
    assert "hello" in "".join(lines)
    assert not _errors(lines)


@pytest.mark.parametrize("error", [httpx.ReadError, httpx.RemoteProtocolError, httpx.ReadTimeout])
@pytest.mark.parametrize("case", [case for case in _CASES if case != "gemini"])
def test_a_drop_after_the_answer_is_not_reported(monkeypatch, case, error):
    lines = _run(monkeypatch, case, _Body(_CASES[case][-1], read_error = error("")))
    assert "hello" in "".join(lines)
    assert not _errors(lines)


@pytest.mark.parametrize("close_error", [None, httpx.ReadError("")])
@pytest.mark.parametrize("case", _CASES)
def test_a_drop_during_the_answer_is_reported(monkeypatch, case, close_error):
    chunks = _CASES[case][-1]
    # Gemini sends no [DONE], so a drop after its whole reply is still a drop.
    chunks = chunks if case == "gemini" else chunks[:-1]
    body = _Body(chunks, read_error = httpx.ReadError("reset"), close_error = close_error)
    errors = _errors(_run(monkeypatch, case, body))
    assert len(errors) == 1 and "502" in errors[0] and "reset" in errors[0]
    assert body.closed == 1


@pytest.mark.parametrize("close_error", [None, httpx.ReadError("")])
@pytest.mark.parametrize("case", _CASES)
def test_a_cancelled_request_closes_the_connection(monkeypatch, case, close_error):
    body = _Body(_CASES[case][-1][:1], hang = True, close_error = close_error)

    async def run():
        async def read():
            async for _ in _open(monkeypatch, case, body):
                pass

        task = asyncio.create_task(read())
        await asyncio.wait_for(body.hanging.wait(), 30)
        assert not body.closed
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert body.closed == 1

    asyncio.run(run())


@pytest.mark.parametrize("case", [case for case in _CASES if case != "kimi-search-first"])
def test_an_abandoned_stream_closes_the_connection(monkeypatch, case):
    body = _Body(_CASES[case][-1], close_error = httpx.ReadError(""))

    async def run():
        stream = _open(monkeypatch, case, body)
        async for line in stream:
            if "hello" in line:
                break
        await stream.aclose()
        # The wrapper's inner generator is finalized by the event loop.
        for _ in range(20):
            await asyncio.sleep(0)
        assert body.closed == 1

    asyncio.run(run())


@pytest.mark.parametrize("finished", [True, False])
def test_an_http_1_0_server_that_resets_every_connection(monkeypatch, finished):
    connections = 0

    # Blocking sockets: asyncio on Windows shuts a socket down cleanly before closing it.
    def serve(listener):
        nonlocal connections
        while True:
            try:
                conn, _ = listener.accept()
            except OSError:
                return
            connections += 1
            with conn.makefile("rb") as request:
                size = 0
                while (line := request.readline()) not in (b"\r\n", b""):
                    if line.lower().startswith(b"content-length:"):
                        size = int(line.split(b":")[1])
                request.read(size)
            conn.sendall(b"HTTP/1.0 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
            conn.sendall(b"".join(_CHAT if finished else _CHAT[:1]))
            time.sleep(0.2)
            conn.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, _LINGER_RESET)
            conn.close()

    async def run(url):
        async with httpx.AsyncClient(trust_env = False) as http:
            monkeypatch.setattr(ep_mod, "_http_client", http)
            for turn in range(1, 4):
                client = ExternalProviderClient("vllm", url, "")
                lines = [
                    line
                    async for line in client.stream_chat_completion(
                        messages = [{"role": "user", "content": "hi"}], model = "m"
                    )
                ]
                assert "hello" in "".join(lines)
                assert bool(_errors(lines)) is not finished
                assert connections == turn
                assert not http._transport._pool.connections

    with socket.create_server(("127.0.0.1", 0)) as listener:
        threading.Thread(target = serve, args = (listener,), daemon = True).start()
        asyncio.run(run(f"http://127.0.0.1:{listener.getsockname()[1]}/v1"))
