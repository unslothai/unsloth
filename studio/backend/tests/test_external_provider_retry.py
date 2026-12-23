# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import email.utils
import json
import ssl
import threading
import time
from typing import Any, Callable, Optional

import httpx
import pytest

from core.inference import external_provider as ep_mod
from core.inference import provider_retry as retry_mod
from core.inference import studio_tool_loop as loop_mod
from core.inference.external_provider import ExternalProviderClient
from core.inference.external_tool_transport import OAICompatTransport
from utils.first_token_timeout import track_first_token_wait

_active_mock_clients: list[httpx.AsyncClient] = []


def _drive(coro):
    # Close clients and asyncgens in this loop to avoid py3.13 'aclose never awaited'.
    loop = asyncio.new_event_loop()
    try:
        result = loop.run_until_complete(coro)
        while _active_mock_clients:
            mock_client = _active_mock_clients.pop()
            loop.run_until_complete(mock_client.aclose())
        return result
    finally:
        try:
            loop.run_until_complete(loop.shutdown_asyncgens())
        finally:
            loop.close()


def _mock_http(monkeypatch, handler):
    mock_client = httpx.AsyncClient(transport = httpx.MockTransport(handler))
    monkeypatch.setattr(ep_mod, "_http_client", mock_client)
    _active_mock_clients.append(mock_client)


def _sse(content: str = "ok") -> bytes:
    chunk = {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": None}],
    }
    return (f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n").encode("utf-8")


def _capacity_error() -> dict[str, Any]:
    return {
        "error": {
            "code": 429,
            "message": "provider capacity is exhausted",
            "metadata": {"error_type": "provider_overloaded"},
        }
    }


def _stream(
    monkeypatch,
    handler: Callable[[httpx.Request, int], httpx.Response],
    *,
    provider_type: str = "custom",
    base_url: str = "https://gateway.example/v1",
    api_type: str = "chat_completions",
    model: str = "test-model",
    first_token_timeout_minutes: Optional[int] = None,
):
    requests: list[httpx.Request] = []
    sleeps: list[float] = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    def wrapped(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request, len(requests))

    monkeypatch.setattr(ep_mod.asyncio, "sleep", fake_sleep)
    _mock_http(monkeypatch, wrapped)

    async def run():
        client = ExternalProviderClient(
            provider_type = provider_type,
            base_url = base_url,
            api_key = "k",
            api_type = api_type,
            first_token_timeout_minutes = first_token_timeout_minutes,
        )
        lines = [
            line
            async for line in client.stream_chat_completion(
                messages = [{"role": "user", "content": "hi"}], model = model
            )
        ]
        await client.close()
        return "\n".join(lines)

    return requests, sleeps, _drive(run())


def test_capacity_429_is_retried_until_the_stream_starts(monkeypatch):
    def handler(request, attempt):
        if attempt < 3:
            return httpx.Response(429, json = _capacity_error())
        return httpx.Response(200, content = _sse(), headers = {"content-type": "text/event-stream"})

    requests, sleeps, out = _stream(monkeypatch, handler)

    assert len(requests) == 3
    assert len(sleeps) == 2
    assert 0.8 <= sleeps[0] <= 1.2
    assert 1.6 <= sleeps[1] <= 2.4
    assert '"content": "ok"' in out
    assert "capacity is exhausted" not in out


def test_capacity_429_surfaces_the_last_error_after_the_retry_budget(monkeypatch):
    def handler(request, attempt):
        return httpx.Response(429, json = _capacity_error())

    requests, sleeps, out = _stream(monkeypatch, handler)

    assert len(requests) == retry_mod.MAX_RETRIES + 1
    assert len(sleeps) == retry_mod.MAX_RETRIES
    assert "provider capacity is exhausted" in out
    assert '"code": "429"' in out


def test_retry_after_seconds_is_honoured(monkeypatch):
    def handler(request, attempt):
        if attempt == 1:
            return httpx.Response(429, json = _capacity_error(), headers = {"Retry-After": "3"})
        return httpx.Response(200, content = _sse(), headers = {"content-type": "text/event-stream"})

    requests, sleeps, out = _stream(monkeypatch, handler)

    assert len(requests) == 2
    assert sleeps == [3.0]
    assert '"content": "ok"' in out


def test_a_short_retry_after_is_trusted_once_then_backed_off(monkeypatch):
    def handler(request, attempt):
        if attempt < 3:
            return httpx.Response(429, json = _capacity_error(), headers = {"retry-after-ms": "200"})
        return httpx.Response(200, content = _sse(), headers = {"content-type": "text/event-stream"})

    _, sleeps, out = _stream(monkeypatch, handler)

    assert sleeps[0] == 0.2 and 1.6 <= sleeps[1] <= 2.4
    assert '"content": "ok"' in out


def test_retry_after_http_date_is_honoured(monkeypatch):
    when = email.utils.formatdate(time.time() + 60, usegmt = True)

    def handler(request, attempt):
        if attempt == 1:
            return httpx.Response(429, json = _capacity_error(), headers = {"Retry-After": when})
        return httpx.Response(200, content = _sse(), headers = {"content-type": "text/event-stream"})

    requests, sleeps, out = _stream(monkeypatch, handler)

    assert len(requests) == 2
    assert len(sleeps) == 1 and 30.0 <= sleeps[0] <= 65.0
    assert '"content": "ok"' in out


def test_long_retry_after_surfaces_instead_of_waiting(monkeypatch):
    def handler(request, attempt):
        return httpx.Response(429, json = _capacity_error(), headers = {"Retry-After": "3600"})

    requests, sleeps, out = _stream(monkeypatch, handler)

    assert len(requests) == 1 and sleeps == []
    assert '"retry_after": "3600"' in out


@pytest.mark.parametrize(
    "error",
    [
        {"code": "insufficient_quota", "message": "Add credits."},
        {"code": "billing_hard_limit_reached", "message": "Billing hard limit has been reached"},
        {"code": "credit_balance_exhausted", "message": "Your credits are used up."},
        {"message": "You exceeded your current quota, please check your plan."},
        {"code": 429, "message": "Rate limit exceeded: free-models-per-day. Add 10 credits."},
        {"message": "Rate limit reached on tokens per day (TPD): Limit 100000, Used 99990"},
        {"message": "You exceeded your current quota. GenerateRequestsPerDayPerProject-FreeTier"},
    ],
)
def test_account_cap_429_is_not_retried(monkeypatch, error):
    def handler(request, attempt):
        return httpx.Response(429, json = {"error": error})

    requests, sleeps, out = _stream(monkeypatch, handler)

    assert len(requests) == 1 and sleeps == []
    assert error["message"] in out


@pytest.mark.parametrize(
    "message",
    [
        "Rate limit exceeded: 20 requests per minute",
        "Request rate limit exhausted, slow down",
        "Rate limit exceeded: free-models-per-min. Add 10 credits to raise it.",
        "Quota exceeded for quota metric 'Requests per minute'",
        "You exceeded your current quota. quotaId: GenerateRequestsPerMinutePerProject-FreeTier",
    ],
)
def test_throttling_429_is_not_mistaken_for_an_account_cap(message):
    assert not retry_mod.is_quota_exhausted(message)


def test_context_overflow_500_reaches_compaction_at_once(monkeypatch):
    def handler(request, attempt):
        message = "This model's maximum context length is 8192 tokens."
        return httpx.Response(500, json = {"error": {"message": message}})

    requests, sleeps, _ = _stream(monkeypatch, handler)

    assert len(requests) == 1 and sleeps == []


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_deterministic_status_is_not_retried(monkeypatch, status):
    def handler(request, attempt):
        return httpx.Response(status, json = {"error": {"message": "rejected"}})

    requests, sleeps, out = _stream(monkeypatch, handler)

    assert len(requests) == 1 and sleeps == []
    assert f'"code": "{status}"' in out


def test_connect_error_is_retried_before_the_stream_starts(monkeypatch):
    def handler(request, attempt):
        if attempt < 3:
            raise httpx.ConnectError("connection refused", request = request)
        return httpx.Response(200, content = _sse(), headers = {"content-type": "text/event-stream"})

    requests, sleeps, out = _stream(monkeypatch, handler)

    assert len(requests) == 3
    assert len(sleeps) == 2
    assert '"content": "ok"' in out


@pytest.mark.parametrize("error", [httpx.ConnectError, httpx.ConnectTimeout])
def test_unreachable_provider_surfaces_after_a_few_retries(monkeypatch, error):
    def handler(request, attempt):
        raise error("no answer", request = request)

    requests, sleeps, out = _stream(monkeypatch, handler)

    assert len(requests) == retry_mod.MAX_TRANSPORT_RETRIES + 1
    assert len(sleeps) == retry_mod.MAX_TRANSPORT_RETRIES
    assert '"code": "502"' in out and "no answer" in out


@pytest.mark.parametrize(
    "base_url",
    [
        "http://127.0.0.1:1234/v1",
        "http://localhost:1234/v1",
        "http://[::1]:1234/v1",
        "http://192.168.1.20:8000/v1",
        "http://host.docker.internal:1234/v1",
    ],
)
def test_custom_provider_on_a_local_server_reports_being_down_at_once(monkeypatch, base_url):
    def handler(request, attempt):
        raise httpx.ConnectError("connection refused", request = request)

    requests, sleeps, out = _stream(monkeypatch, handler, base_url = base_url)

    assert len(requests) == 1 and sleeps == []
    assert "connection refused" in out


def test_slow_failures_stop_at_the_retry_window(monkeypatch):
    clock = [0.0]
    monkeypatch.setattr(retry_mod.time, "monotonic", lambda: clock[0])
    budget = retry_mod.RetryBudget("https://gateway.example/v1")
    clock[0] = 60.0
    assert budget.after_response(504, {}, b"") is not None
    clock[0] = 122.0
    assert budget.after_response(504, {}, b"") is None


def test_first_token_timeout_is_not_retried(monkeypatch):
    def handler(request, attempt):
        raise httpx.ReadTimeout("no response headers", request = request)

    requests, sleeps, out = _stream(monkeypatch, handler, first_token_timeout_minutes = 1)

    assert len(requests) == 1 and sleeps == []
    assert '"code": "504"' in out
    assert "Timeout waiting for custom to start responding" in out
    assert "how long to wait" in out


def test_retry_warning_does_not_log_the_provider_body(monkeypatch):
    warnings = []

    def capture_warning(message, *args, **kwargs):
        warnings.append(message % args)

    monkeypatch.setattr(ep_mod.logger, "warning", capture_warning)

    def handler(request, attempt):
        if attempt == 1:
            return httpx.Response(
                429,
                json = {"error": {"message": "private prompt content echoed by provider"}},
            )
        return httpx.Response(200, content = _sse(), headers = {"content-type": "text/event-stream"})

    requests, sleeps, out = _stream(monkeypatch, handler)

    assert len(requests) == 2
    assert len(warnings) == 1
    assert all("private prompt content" not in warning for warning in warnings)


@pytest.mark.parametrize(
    "tls_error",
    [
        ssl.SSLCertVerificationError("certificate verify failed"),
        ssl.SSLError("[SSL: WRONG_VERSION_NUMBER] wrong version number"),
    ],
)
def test_tls_refusal_is_not_retried(monkeypatch, tls_error):
    def handler(request, attempt):
        raise httpx.ConnectError("handshake failed", request = request) from tls_error

    requests, sleeps, out = _stream(monkeypatch, handler)

    assert len(requests) == 1 and sleeps == []
    assert '"code": "502"' in out


def test_local_engine_is_not_retried(monkeypatch):
    def handler(request, attempt):
        return httpx.Response(503, json = {"error": {"message": "server busy"}})

    requests, sleeps, out = _stream(
        monkeypatch,
        handler,
        provider_type = "llama_cpp",
        base_url = "http://provider.example/v1",
    )

    assert len(requests) == 1 and sleeps == []
    assert '"code": "503"' in out


def test_anthropic_transient_status_is_retried(monkeypatch):
    def handler(request, attempt):
        if request.url.path.endswith("/models/test-model"):
            return httpx.Response(404, json = {"error": {"message": "not found"}})
        assert request.url.path.endswith("/messages")
        if request.method == "POST" and request.content and b'"messages"' in request.content:
            if not getattr(handler, "seen_messages", False):
                handler.seen_messages = True
                return httpx.Response(503, json = {"error": {"message": "overloaded"}})
        return httpx.Response(400, json = {"error": {"message": "bad request"}})

    requests, sleeps, out = _stream(
        monkeypatch,
        handler,
        provider_type = "anthropic",
        base_url = "https://api.anthropic.com/v1",
    )

    messages = [request for request in requests if request.url.path.endswith("/messages")]
    assert len(messages) == 2 and len(sleeps) == 1
    assert '"code": "400"' in out


def test_openai_responses_transient_status_is_retried(monkeypatch):
    def handler(request, attempt):
        assert request.url.path.endswith("/responses")
        if attempt == 1:
            return httpx.Response(503, json = {"error": {"message": "overloaded"}})
        return httpx.Response(400, json = {"error": {"message": "bad request"}})

    requests, sleeps, out = _stream(
        monkeypatch,
        handler,
        provider_type = "custom",
        base_url = "https://gateway.example/v1",
        api_type = "responses",
    )

    assert len(requests) == 2 and len(sleeps) == 1
    assert '"code": "400"' in out


class _BrokenAfterFirstChunk(httpx.AsyncByteStream):
    async def __aiter__(self):
        chunk = {
            "id": "chatcmpl-test",
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"content": "partial"}, "finish_reason": None}],
        }
        yield f"data: {json.dumps(chunk)}\n\n".encode("utf-8")
        raise httpx.ReadError("connection reset")


def test_error_after_output_started_is_not_retried(monkeypatch):
    def handler(request, attempt):
        return httpx.Response(
            200,
            headers = {"content-type": "text/event-stream"},
            stream = _BrokenAfterFirstChunk(),
        )

    requests, sleeps, out = _stream(monkeypatch, handler)

    assert len(requests) == 1 and sleeps == []
    assert "partial" in out
    assert '"code": "502"' in out


@pytest.mark.parametrize(
    "status, expected, shown",
    # "mixed" answers ten 429s, then a 503: the resend after it has no retries left.
    [(503, 4, 3), (None, 4, 3), (429, 11, 0), ("mixed", 12, 1)],
)
def test_the_tool_loop_and_the_client_never_multiply_retries(monkeypatch, status, expected, shown):
    requests = []

    def handler(request):
        requests.append(request)
        if status is None:
            raise httpx.ConnectError("no answer", request = request)
        if status == "mixed":
            return httpx.Response(429 if len(requests) % 11 else 503, json = _capacity_error())
        return httpx.Response(status, json = _capacity_error())

    real_sleep = asyncio.sleep

    async def no_sleep(delay):
        await real_sleep(0)

    monkeypatch.setattr(loop_mod, "_PROVIDER_RETRY_BASE_S", 0.0)
    monkeypatch.setattr(ep_mod.asyncio, "sleep", no_sleep)
    _mock_http(monkeypatch, handler)

    async def run():
        client = ExternalProviderClient(
            provider_type = "custom", base_url = "https://gateway.example/v1", api_key = "k"
        )
        stream = loop_mod.stream_with_studio_tools(
            OAICompatTransport(client, model = "test-model"),
            run = loop_mod.ToolLoopRun(
                messages = [{"role": "user", "content": "hi"}],
                session_id = "s1",
                thread_id = "t1",
                tool_choice = None,
            ),
            policy = loop_mod.ToolLoopPolicy(
                tools = [],
                max_calls = 1,
                timeout = 5,
                permission_mode = "off",
                confirm_calls = False,
                bypass_permissions = False,
                rag_scope = None,
            ),
            cancel_event = threading.Event(),
        )
        return "\n".join([line async for line in stream])

    out = _drive(run())

    assert len(requests) == expected
    assert out.count("Waiting for the provider to recover") == shown
    assert '"error"' in out


def test_retries_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_PROVIDER_RETRIES", "0")

    requests, sleeps, _ = _stream(monkeypatch, lambda request, attempt: httpx.Response(503))

    assert len(requests) == 1 and sleeps == []


def test_a_retry_wait_keeps_the_durable_run_lease_alive(monkeypatch):
    active = []

    async def run():
        with track_first_token_wait() as wait:

            async def fake_sleep(delay):
                active.append(wait.active())

            monkeypatch.setattr(ep_mod.asyncio, "sleep", fake_sleep)
            client = ExternalProviderClient(
                provider_type = "custom", base_url = "https://gateway.example/v1", api_key = "k"
            )
            async for _ in client.stream_chat_completion(
                messages = [{"role": "user", "content": "hi"}], model = "m"
            ):
                pass

    replies = iter([httpx.Response(429, json = _capacity_error()), httpx.Response(401)])
    _mock_http(monkeypatch, lambda request: next(replies))
    _drive(run())

    assert active == [True]
