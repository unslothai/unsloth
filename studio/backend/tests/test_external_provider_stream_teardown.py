# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Regression tests for post-completion SSE stream teardown ReadError handling (#29587)."""

import asyncio

import httpx
import pytest

from core.inference import external_provider as ep_mod
from core.inference.external_provider import ExternalProviderClient


def _drive(coro):
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.run_until_complete(loop.shutdown_asyncgens())
        loop.close()


async def _collect(agen):
    out = []
    async for line in agen:
        out.append(line)
    return out


class _AcloseRaisesReadErrorStream(httpx.AsyncByteStream):
    """Yields a complete SSE stream and raises an empty ReadError during aclose()."""

    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks
        self.aclose_calls = 0

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk

    async def aclose(self) -> None:
        self.aclose_calls += 1
        raise httpx.ReadError("")


class _PostDoneReadResetStream(httpx.AsyncByteStream):
    """Simulates WinError 10054 TCP reset on the read following data: [DONE] (or mid-stream)."""

    def __init__(
        self,
        chunks: list[bytes],
        *,
        message: str = "",
    ) -> None:
        self._chunks = chunks
        self._message = message

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk
        raise httpx.ReadError(self._message)

    async def aclose(self) -> None:
        raise httpx.ReadError(self._message)


def _mock_http_client(monkeypatch, handler):
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(ep_mod, "_http_client", httpx.AsyncClient(transport = transport))


def test_vllm_aclose_read_error_after_completed_stream_does_not_emit_502(monkeypatch):
    stream = _AcloseRaisesReadErrorStream(
        [
            b'data: {"id":"cmpl-1","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"hello"}}]}\n\n',
            b"data: [DONE]\n\n",
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream = stream,
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http_client(monkeypatch, handler)

    async def run():
        client = ExternalProviderClient(
            provider_type = "vllm",
            base_url = "http://127.0.0.1:8000/v1",
            api_key = "",
        )
        lines = await _collect(
            client.stream_chat_completion(
                messages = [{"role": "user", "content": "hi"}],
                model = "Qwen/Qwen3-8B",
            )
        )
        await client.close()
        return lines

    lines = _drive(run())
    assert stream.aclose_calls >= 1
    assert any("hello" in line for line in lines), lines
    assert lines[-1] == "data: [DONE]", lines
    assert not any('"provider_error"' in line or "502" in line for line in lines), lines


def test_vllm_post_done_read_reset_does_not_emit_502(monkeypatch):
    stream = _PostDoneReadResetStream(
        [
            b'data: {"id":"cmpl-2","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"world"}}]}\n\n',
            b"data: [DONE]\n\n",
        ]
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream = stream,
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http_client(monkeypatch, handler)

    async def run():
        client = ExternalProviderClient(
            provider_type = "vllm",
            base_url = "http://127.0.0.1:8000/v1",
            api_key = "",
        )
        lines = await _collect(
            client.stream_chat_completion(
                messages = [{"role": "user", "content": "hi"}],
                model = "Qwen/Qwen3-8B",
            )
        )
        await client.close()
        return lines

    lines = _drive(run())
    assert any("world" in line for line in lines), lines
    assert lines[-1] == "data: [DONE]", lines
    assert not any('"provider_error"' in line or "502" in line for line in lines), lines


def test_vllm_midstream_read_error_before_done_still_emits_502(monkeypatch):
    """Control: a real transport drop before [DONE] must still surface as a 502 error frame."""
    stream = _PostDoneReadResetStream(
        [
            b'data: {"id":"cmpl-3","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"partial"}}]}\n\n',
        ],
        message = "connection reset mid-stream",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream = stream,
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http_client(monkeypatch, handler)

    async def run():
        client = ExternalProviderClient(
            provider_type = "vllm",
            base_url = "http://127.0.0.1:8000/v1",
            api_key = "",
        )
        lines = await _collect(
            client.stream_chat_completion(
                messages = [{"role": "user", "content": "hi"}],
                model = "Qwen/Qwen3-8B",
            )
        )
        await client.close()
        return lines

    lines = _drive(run())
    assert any("partial" in line for line in lines), lines
    assert any(
        '"status_code": 502' in line or '"status": 502' in line or "502" in line for line in lines
    ), lines


@pytest.mark.parametrize("mode", ["aclose", "post_completed"])
def test_openai_responses_aclose_and_post_completed_read_error_do_not_emit_502(monkeypatch, mode):
    payload = [
        b'event: response.output_text.delta\ndata: {"type":"response.output_text.delta","delta":"ok"}\n\n',
        b'event: response.completed\ndata: {"type":"response.completed","response":{"status":"completed","usage":{"input_tokens":5,"output_tokens":2}}}\n\n',
    ]
    stream = (
        _AcloseRaisesReadErrorStream(payload + [b"data: [DONE]\n\n"])
        if mode == "aclose"
        else _PostDoneReadResetStream(payload)
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            stream = stream,
            headers = {"content-type": "text/event-stream"},
        )

    _mock_http_client(monkeypatch, handler)

    async def run():
        client = ExternalProviderClient(
            provider_type = "openai",
            base_url = "https://api.openai.com/v1",
            api_key = "sk-openai-test",
        )
        lines = await _collect(
            client.stream_chat_completion(
                messages = [{"role": "user", "content": "hi"}],
                model = "gpt-5",
            )
        )
        await client.close()
        return lines

    lines = _drive(run())
    assert any("ok" in line for line in lines), lines
    assert not any('"provider_error"' in line or "502" in line for line in lines), lines
