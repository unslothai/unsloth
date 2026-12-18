# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

import asyncio
import contextlib
import math
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from core.inference import external_provider as ep_mod
from core.inference.external_provider import ExternalProviderClient
from core.inference.http_stream import closing_response_lines
from core.inference.remote_unsloth import REMOTE_UNSLOTH_PROVIDER_TYPE
from core.inference.llama_cpp import LlamaCppBackend
from routes import inference, settings
from storage import studio_db
from utils import first_token_timeout as limit
from utils.account_context import OWNER, AccountContext, bind_account, reset_account

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_external_provider_sampling_over_the_wire import _run, _Server  # noqa: E402


@pytest.fixture(autouse = True)
def isolated(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    monkeypatch.delenv(inference._OPENAI_COMPAT_FIRST_TOKEN_TIMEOUT_ENV, raising = False)


def client(account = OWNER):
    app = FastAPI()
    app.include_router(settings.router)

    async def subject():
        token = bind_account(account)
        try:
            yield account.username
        finally:
            reset_account(token)

    app.dependency_overrides[settings.get_current_subject] = subject
    return TestClient(app)


def test_settings_persist_and_both_inference_paths_use_them():
    with client() as api:
        assert api.get("/first-token-timeout").json()["minutes"] == 20
        for minutes, seconds in [(75, 4500.0), (0, math.inf), (20, 1200.0)]:
            assert api.put("/first-token-timeout", json = {"minutes": minutes}).status_code == 200
            assert limit.timeout_seconds() == seconds
            assert inference._first_token_timeout_s() == seconds
            assert inference._llama_streaming_generation_timeout().read == limit.socket_timeout(
                seconds
            )
        assert api.get("/first-token-timeout").json()["minutes"] == 20


@pytest.mark.parametrize("value", [-1, 10081, True, "60", 1.5, None])
def test_invalid_settings_are_rejected(value):
    with client() as api:
        assert api.put("/first-token-timeout", json = {"minutes": value}).status_code == 422
    assert limit.get_minutes() == 20


def test_managed_account_reads_owner_setting_but_cannot_change_it():
    limit.set_minutes(90)
    with client(AccountContext("a" * 32, "alice")) as api:
        assert api.get("/first-token-timeout").json()["minutes"] == 90
        assert api.put("/first-token-timeout", json = {"minutes": 0}).status_code == 403
    assert limit.get_minutes() == 90


@pytest.mark.parametrize("stored", [-1, 10081, True, "60", 1.5, None, {"minutes": 60}])
def test_unusable_stored_value_falls_back_to_default(stored):
    studio_db.upsert_app_settings({limit.SETTING_KEY: stored})
    assert limit.get_minutes() == limit.DEFAULT_MINUTES


def test_explicit_api_env_override_is_preserved(monkeypatch):
    limit.set_minutes(0)
    monkeypatch.setenv(inference._OPENAI_COMPAT_FIRST_TOKEN_TIMEOUT_ENV, "42")
    assert inference._first_token_timeout_s() == 42
    assert limit.timeout_seconds() == math.inf
    assert "UNSLOTH_OPENAI_COMPAT" in inference._friendly_error(httpx.ReadTimeout("x"))


@pytest.mark.parametrize("minutes,read", [(1, 1200.0), (90, 5400.0), (0, None)])
def test_shortened_limit_does_not_cut_non_streamed_replies(minutes, read):
    from core.inference.engine_transport import engine_request_timeout

    limit.set_minutes(minutes)
    assert inference._llama_non_streaming_generation_timeout().read == read
    assert engine_request_timeout().read == 1200.0  # Managed engines ignore the GGUF limit.
    assert inference._llama_streaming_generation_timeout().read == (minutes * 60 or None)


def test_sync_custom_wait_survives_original_limit_and_then_expires(monkeypatch):
    limit.set_minutes(60)
    clock = [0.0]
    monkeypatch.setattr(limit.time, "monotonic", lambda: clock[0])

    class Response:
        request = SimpleNamespace(extensions = {"timeout": {"read": 1200}})

        def iter_text(self):
            for moment in (1300, 3601):
                clock[0] = moment
                yield 'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'

    iterator = LlamaCppBackend._iter_text_cancellable(Response())
    with limit.track_first_token_wait() as wait:
        next(iterator)
        assert wait.active()  # Past the original 20-minute limit.
        next(iterator)
        with pytest.raises(httpx.ReadTimeout):
            next(iterator)
        assert not wait.active()


def test_sync_unlimited_prefill_still_switches_to_decode_stall(monkeypatch):
    limit.set_minutes(0)
    clock = [0.0]
    monkeypatch.setattr(limit.time, "monotonic", lambda: clock[0])

    class Response:
        request = SimpleNamespace(extensions = {"timeout": {"read": 1200}})

        def iter_text(self):
            clock[0] = 86400.0  # A day of simulated prefill.
            yield 'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
            clock[0] += 121
            raise httpx.ReadTimeout("silent decode")

    response = Response()
    with limit.track_first_token_wait() as wait:
        iterator = LlamaCppBackend._iter_text_cancellable(response)
        assert "hello" in next(iterator)
        assert not wait.active()
        assert response.request.extensions["timeout"]["read"] == 120
        with pytest.raises(httpx.ReadTimeout, match = "stopped producing tokens"):
            next(iterator)


def test_windows_bounds_the_header_wait_while_unlimited_body_reads_stay_unbounded(monkeypatch):
    import httpcore
    from contextlib import contextmanager

    limit.set_minutes(0)
    attempts = iter([httpcore.ReadTimeout("slice"), httpcore.ReadTimeout("slice"), b"x"])

    def read(_max_bytes, timeout = None):
        time.sleep(0.002)
        if isinstance(item := next(attempts), Exception):
            raise item
        return item

    network = SimpleNamespace(read = read)
    pool = SimpleNamespace(
        _connections = [SimpleNamespace(_connection = SimpleNamespace(_network_stream = network))]
    )
    response = SimpleNamespace(request = SimpleNamespace(extensions = {"timeout": {"read": None}}))
    seen = {}

    @contextmanager
    def stream(*_args, timeout, **_kwargs):
        seen["read"] = timeout.read
        yield response

    client = SimpleNamespace(stream = stream, _transport = SimpleNamespace(_pool = pool))
    monkeypatch.setattr("core.inference.llama_cpp.sys.platform", "win32")
    with LlamaCppBackend._stream_with_retry(
        client, "url", {}
    ):  # No cancel event, as the CLI calls it.
        assert seen["read"] == 1200.0
        assert network.read(1, timeout = 0.001) == b"x"


@pytest.mark.asyncio
async def test_async_pump_arms_saved_limit_until_output_and_stays_cancellable():
    limit.set_minutes(60)
    cancelled = threading.Event()

    async def upstream():
        yield b'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
        yield b'data: {"prompt_progress":{"processed":8}}\n\n'
        yield b'data: {"choices":[{"delta":{"content":"hello"}}]}\n\n'
        await asyncio.Future()

    with limit.track_first_token_wait() as wait:
        pump = inference._aiter_llama_stream_items(
            upstream(),
            cancel_event = cancelled,
            track_prefill_progress = True,
            keepalive_interval_s = 0.01,
        )
        await anext(pump)
        assert 3500 < wait.deadline - time.monotonic() <= 3600
        limit.set_minutes(90)  # Advancing prefill re-arms with the limit then saved.
        await anext(pump)
        assert 5300 < wait.deadline - time.monotonic() <= 5400
        assert b"hello" in await anext(pump)
        assert not wait.active()
        assert await anext(pump) is inference._LLAMA_STREAM_KEEPALIVE
        cancelled.set()
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(anext(pump), 1)


def _lines(*items, closed = None):
    async def gen():
        try:
            for item in items:
                yield item
            await asyncio.Future()
        finally:
            closed is not None and closed.append(True)

    return gen()


@contextlib.asynccontextmanager
async def _ok(status = 200):
    yield SimpleNamespace(
        status_code = status, request = SimpleNamespace(extensions = {"timeout": {"read": None}})
    )


async def _next(reader):
    return await asyncio.wait_for(anext(reader), 5)  # A broken bound fails, not hangs.


_PROGRESS = 'data: {"choices": [{"index": 0, "delta": {"role": "assistant", "content": null}}], "prompt_progress": {"processed": %d}}'


@pytest.mark.parametrize(
    "event, output",
    [
        ({"choices": [{"index": 0, "delta": {"role": "assistant", "content": None}}]}, False),
        ({"choices": [{"index": 0, "delta": {"content": "hi"}}]}, True),
        ({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}, True),
        ({"type": ["chunk"], "choices": [{"index": 0, "delta": {"content": "hi"}}]}, True),
        ({"type": "response.created"}, False),
        ({"type": "response.output_item.added", "item": {"type": "message"}}, False),
        ({"type": "response.output_item.added", "item": {"type": "image_generation_call"}}, True),
        ({"type": "response.output_text.delta", "delta": "hi"}, True),
        ({"type": "generation_progress", "phase": "prefill", "processed": 8}, False),
        ({"type": "generation_progress", "phase": "decode", "tokens": 2}, True),
        ({"type": "generation_progress", "phase": "compacting"}, False),
        (
            {
                "type": "generation_progress",
                "phase": "prefill",
                "choices": [{"index": 0, "delta": {"content": "hi"}}],
            },
            True,
        ),
    ],
)
def test_first_output_is_told_apart_from_envelopes(event, output):
    assert ep_mod._starts_output(event) is output


def test_connections_use_saved_limit_with_stall_floor():
    client = ExternalProviderClient("openai", "https://api.openai.com/v1", "k")
    for minutes, wait_s, read in [(60, 3600.0, 3600.0), (1, 300.0, 300.0), (0, math.inf, None)]:
        limit.set_minutes(minutes)
        bounds = client._stream_bounds()
        assert (bounds.wait_s, bounds.stall_s, bounds.timeout.read) == (wait_s, 300.0, read)
    for minutes, wait_s in [(60, 3600.0), (1, 300.0), (0, math.inf)]:  # A connection's own limit.
        own = ExternalProviderClient(
            "openai", "https://api.openai.com/v1", "k", first_token_timeout_minutes = minutes
        )
        assert own._stream_bounds().wait_s == wait_s
    limit.set_minutes(60)
    assert (
        ExternalProviderClient(
            "openai", "https://api.openai.com/v1", "k", first_token_timeout_minutes = 0
        )
        ._stream_bounds()
        .wait_s
        == math.inf
    )
    bounds = client._stream_bounds(900.0)  # Compaction keeps its own timers.
    assert (bounds.wait_s, bounds.stall_s, bounds.timeout.read) == (None, 900.0, 900.0)


def test_remote_unsloth_ignores_a_saved_connection_limit():
    saved = {"first_token_timeout_minutes": 5}
    assert inference._first_token_override(saved, "custom") == saved
    assert inference._first_token_override(saved, REMOTE_UNSLOTH_PROVIDER_TYPE) == {}


class _Upstream(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    log_message = lambda *args: None  # noqa: E731

    def do_POST(self):  # noqa: N802
        self.rfile.read(int(self.headers["Content-Length"]))
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        # Each 0.6s gap outlasts the stall bound and the wait left by the frame before last.
        peer = 'data: {"type": "generation_progress", "phase": "prefill", "processed": %d}'
        for frame in ('event: message_start\ndata: {"type": null}', _PROGRESS % 8, peer % 16):
            self.wfile.write(f"{frame}\n\n".encode())
            self.wfile.flush()
            time.sleep(0.6)
        self.wfile.write(b'data: {"choices": [{"index": 0, "delta": {"content": "late"}}]}\n\n')
        self.wfile.flush()
        time.sleep(0.4)  # Mid-reply, inside the renewed wait: only the stall bound ends it.
        self.wfile.write(b"data: [DONE]\n\n")


def test_a_connection_waits_for_its_first_token_but_not_mid_reply(monkeypatch):
    monkeypatch.setattr(ep_mod, "_STREAM_STALL_TIMEOUT_S", 0.2)
    monkeypatch.setattr(ep_mod, "first_token_timeout_s", lambda: 1.0)
    out = []
    with _Server(_Upstream) as server:
        client = ExternalProviderClient("llama_cpp", server.base_url, "")

        async def go():
            with limit.track_first_token_wait() as wait:
                async for line in client.stream_chat_completion(
                    messages = [{"role": "user", "content": "hi"}], model = "m"
                ):
                    out.append((line, wait.active()))

        _run(go)
    assert any("late" in line and not waiting for line, waiting in out), out
    assert any("Timeout waiting for llama_cpp response" in line for line, _ in out), out


@pytest.mark.asyncio
@pytest.mark.parametrize("wait_s", [math.inf, None], ids = ["unlimited", "compaction"])
async def test_stall_timeout_measures_idle_reads_inside_a_single_sse_line(wait_s):
    class Body(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self):
            yield b'data: {"choices":[{"delta":{"content":"first"}}]}\n\n'
            yield b'data: {"image":"'
            for _ in range(8):
                await asyncio.sleep(0.05)
                yield b"x"
            yield b'"}\n\n'
            await asyncio.Future()  # Now the upstream really has stalled.

        async def aclose(self):
            self.closed = True

    body = Body()
    bounds = ep_mod._StreamBounds(httpx.Timeout(10.0), wait_s, 0.25)
    async with bounds.opened(contextlib.aclosing(httpx.Response(200, stream = body))) as response:
        reader = bounds.lines(closing_response_lines(response))
        assert "first" in await _next(reader)
        assert await _next(reader) == ""
        assert await _next(reader) == 'data: {"image":"xxxxxxxx"}'
        assert await _next(reader) == ""
        with pytest.raises(httpx.ReadTimeout, match = "mid-response"):
            await _next(reader)
        assert body.closed


def test_silence_refusal_and_stop_each_release_the_wait():
    closed, stopped = [], []
    bounds = ep_mod._StreamBounds(httpx.Timeout(10.0), 0.05, 10.0)

    async def go():
        with limit.track_first_token_wait() as wait:
            with pytest.raises(ep_mod._FirstTokenTimeout) as raised:
                async with bounds.opened(_ok()):
                    reader = bounds.lines(_lines(_PROGRESS % 0, closed = closed))
                    await _next(reader)
                    await _next(reader)
            assert not wait.active() and closed
            async with bounds.opened(_ok(429)) as refused:  # Its error body gets the stall bound.
                assert not wait.active() and refused.request.extensions["timeout"]["read"] == 10.0
            async with (
                unlimited := ep_mod._StreamBounds(httpx.Timeout(10.0), math.inf, 10.0)
            ).opened(_ok()):
                pending = asyncio.ensure_future(_next(unlimited.lines(_lines(closed = stopped))))
                await asyncio.sleep(0.1)
                pending.cancel()
                await asyncio.gather(pending, return_exceptions = True)
                assert not wait.active() and stopped
        assert "First-token waiting limit" in ep_mod._read_timeout_message("x", raised.value)
        assert "connection's Advanced" in ep_mod._read_timeout_message("x", raised.value, 0)

    asyncio.run(go())
