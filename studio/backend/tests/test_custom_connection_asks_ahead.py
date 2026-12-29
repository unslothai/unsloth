# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A custom connection's server is asked its questions at once, and only the ones the turn needs."""

from __future__ import annotations

import asyncio
import contextlib
import json
import threading
import time
from collections import Counter
from http.server import BaseHTTPRequestHandler, HTTPServer

import httpx
import pytest

from core.inference import external_provider as ep_mod
from models.inference import ChatCompletionRequest

_SSE = (
    'data: {"choices":[{"index":0,"delta":{"content":"ok"}}]}\n\n'
    'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
    "data: [DONE]\n\n"
)
_UI = {"temperature": 0.6, "context_overflow": "truncate_oldest"}
_EFFORT = {
    "provider_reasoning_config": {"enabled": True, "style": "reasoning_effort"},
    "reasoning_effort": "high",
}
_LLAMA_SERVER = {
    "/v1/models": {"data": [{"id": "m", "owned_by": "llamacpp", "meta": {"n_ctx": 16384}}]},
    "/props": {"default_generation_settings": {"n_ctx": 16384}, "chat_template": "{{ messages }}"},
}
_CACHES = (
    "_served_ollama",
    "_served_windows",
    "_served_engines",
    "_served_owners",
    "_progress_servers",
    "_listed_windows",
)
_ALL = ["/api/version", "/health", "/props", "/v1/models"]
_LM_STUDIO = {
    "/v1/models": {"data": [{"id": "m", "owned_by": "organization_owner"}]},
    "/api/v1/models": {
        "models": [{"loaded_instances": [{"id": "m", "config": {"context_length": 16384}}]}]
    },
}


class _Server:
    """Answers a GET only once ``at_once`` of them are open, or after a grace period."""

    def __init__(
        self,
        answers = None,
        at_once = 1,
        refuses = False,
    ):
        self.answers, self.at_once, self.refuses = answers or {}, at_once, refuses
        self.asked, self.bodies, self.open, self.most_open, self.cancelled = [], [], 0, 0, 0
        self.together = asyncio.Event()

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            self.bodies.append(json.loads(request.content))
            return httpx.Response(200, text = _SSE, headers = {"content-type": "text/event-stream"})
        self.asked.append(request.url.path)
        if self.refuses:
            raise httpx.ConnectError("refused", request = request)
        self.open += 1
        self.most_open = max(self.most_open, self.open)
        try:
            if self.most_open >= self.at_once:
                self.together.set()
            with contextlib.suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self.together.wait(), 0.5)
        except asyncio.CancelledError:
            self.cancelled += 1
            raise
        finally:
            self.open -= 1
        body = self.answers.get(request.url.path)
        return httpx.Response(404, text = "no") if body is None else httpx.Response(200, json = body)


@pytest.fixture(autouse = True)
def _fresh(monkeypatch):
    import routes.inference as ri
    monkeypatch.setattr(
        ri, "current_date_prompt_line", lambda **_kwargs: "The current date is 2026-08-15."
    )
    for name in _CACHES:
        monkeypatch.setattr(ep_mod, name, {})


async def _turn(server: _Server, **fields) -> str:
    import routes.inference as ri
    from starlette.requests import Request

    async def receive() -> dict:
        await asyncio.sleep(3600)
        return {"type": "http.disconnect"}

    payload = ChatCompletionRequest(
        **{
            "provider_type": "custom",
            "provider_base_url": "http://127.0.0.1:9/v1",
            "messages": [{"role": "user", "content": "hi"}],
            "model": "m",
            "stream": True,
            **fields,
        }
    )
    request = Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/chat/completions",
            "headers": [(b"x-unsloth-events", b"1")],
            "query_string": b"",
        },
        receive,
    )
    previous = ep_mod._http_client
    async with httpx.AsyncClient(transport = httpx.MockTransport(server)) as client:
        ep_mod._http_client = client
        try:
            response = await ri._proxy_to_external_provider(payload, request)
            return "".join(
                [p.decode() if isinstance(p, bytes) else p async for p in response.body_iterator]
            )
        finally:
            ep_mod._http_client = previous


@pytest.mark.parametrize("answers", [{}, _LLAMA_SERVER], ids = ["knows nothing", "llama-server"])
def test_the_questions_of_a_turn_are_open_together(answers):
    server = _Server(answers, at_once = 4)
    asyncio.run(_turn(server, **_UI, **_EFFORT))
    assert sorted(server.asked) == _ALL
    assert server.most_open == 4


def test_a_plain_turn_asks_two_questions_together_and_no_more():
    server = _Server(_LLAMA_SERVER, at_once = 2)
    asyncio.run(_turn(server, **_UI))
    assert sorted(server.asked) == ["/api/version", "/v1/models"]
    assert server.most_open == 2


def test_a_turn_that_needs_no_window_does_not_ask_for_one():
    server = _Server()
    asyncio.run(_turn(server, stream = False, max_tokens = 5))
    assert server.asked == ["/api/version"]


def test_the_next_turn_asks_nothing():
    server = _Server(_LLAMA_SERVER)

    async def two() -> None:
        await _turn(server, **_UI, **_EFFORT)
        server.asked.clear()
        await _turn(server, **_UI, **_EFFORT)

    asyncio.run(two())
    assert server.asked == []


def _one_by_one(monkeypatch) -> None:
    """The order before: every step asks its own question when the turn reaches it."""

    async def skip(*_args, **_kwargs) -> None:
        return None

    monkeypatch.setattr(ep_mod.ExternalProviderClient, "ask_ahead", skip, raising = False)
    for name in _CACHES:
        getattr(ep_mod, name).clear()


@pytest.mark.parametrize("answers", [{}, _LLAMA_SERVER], ids = ["knows nothing", "llama-server"])
@pytest.mark.parametrize(
    "fields",
    [
        {},
        _EFFORT,
        {"top_k": 20},
        {"max_tokens": 9},
        {"max_tokens": 9, "context_window": 8192},
        {"max_tokens": 9, "context_overflow": "error"},
    ],
)
def test_the_chat_request_is_the_one_sent_when_asking_one_by_one(monkeypatch, answers, fields):
    ahead, serial = _Server(answers), _Server(answers)
    asyncio.run(_turn(ahead, **{**_UI, **fields}))
    _one_by_one(monkeypatch)
    asyncio.run(_turn(serial, **{**_UI, **fields}))
    assert ahead.bodies == serial.bodies
    assert sorted(ahead.asked) == sorted(serial.asked)


@pytest.mark.parametrize("fields", [{}, _EFFORT, {"max_tokens": 9}])
def test_an_unreachable_server_is_not_dialled_more_often(monkeypatch, fields):
    ahead, serial = _Server(refuses = True), _Server(refuses = True)
    asyncio.run(_turn(ahead, **{**_UI, **fields}))
    _one_by_one(monkeypatch)
    asyncio.run(_turn(serial, **{**_UI, **fields}))
    assert ahead.bodies == serial.bodies
    assert not Counter(ahead.asked) - Counter(serial.asked)


def test_cancelling_the_turn_cancels_every_open_question():
    server = _Server(at_once = 99)

    async def go() -> None:
        turn = asyncio.create_task(_turn(server, **_UI, **_EFFORT))
        for _ in range(2000):
            if server.open == 4:
                break
            await asyncio.sleep(0.005)
        assert server.open == 4
        turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn
        assert server.open == 0

    asyncio.run(go())
    assert server.cancelled == 4
    assert server.bodies == []


class _SlowServer(_Server):
    """Answers one request at a time, ``each`` seconds apiece, and nothing before ``wakes``."""

    def __init__(
        self,
        answers,
        each = 0.0,
        wakes = 0.0,
        fails = None,
    ):
        super().__init__(answers)
        self.each, self.wakes, self.fails = each, wakes, fails or {}
        self.turn, self.started = asyncio.Lock(), None

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return await super().__call__(request)
        self.started = self.started or time.monotonic()
        if request.url.path in self.fails:
            self.asked.append(request.url.path)
            raise self.fails[request.url.path]("failed", request = request)
        await asyncio.sleep(self.wakes - (time.monotonic() - self.started))
        async with self.turn:
            await asyncio.sleep(self.each)
        return await super().__call__(request)


def _known_window():
    return [window for _, window in ep_mod._served_windows.values()]


@pytest.mark.parametrize("fields", [{}, _EFFORT], ids = ["plain", "engine"])
@pytest.mark.parametrize("slow", [{"each": 0.35}, {"wakes": 1.5}], ids = ["one at a time", "wakes"])
@pytest.mark.parametrize("answers", [_LLAMA_SERVER, _LM_STUDIO], ids = ["llama-server", "LM Studio"])
def test_a_slow_server_keeps_its_context_window(monkeypatch, answers, slow, fields):
    monkeypatch.setattr(ep_mod, "_SERVED_WINDOW_TIMEOUT_S", 1.0)

    async def go() -> _Server:
        server = _SlowServer(answers, **slow)
        await _turn(server, **_UI, **fields)
        return server

    ahead = asyncio.run(go())
    assert _known_window() == [16384]
    _one_by_one(monkeypatch)
    assert ahead.bodies == asyncio.run(go()).bodies


@pytest.mark.parametrize("error", [httpx.ReadError, httpx.ConnectError, httpx.ReadTimeout])
@pytest.mark.parametrize("path", _ALL)
def test_one_failed_question_leaves_the_others_alone(monkeypatch, path, error):
    async def go() -> _Server:
        server = _SlowServer(_LLAMA_SERVER, each = 0.02, fails = {path: error})
        await _turn(server, **_UI, **_EFFORT)
        return server

    ahead = asyncio.run(go())
    assert ahead.cancelled == 0
    assert set(ahead.asked) == set(_ALL)
    assert (
        _known_window() == ([] if error is httpx.ConnectError else [None])
        if (path == "/v1/models")
        else [16384]
    )
    _one_by_one(monkeypatch)
    assert ahead.bodies == asyncio.run(go()).bodies


class _KeptFirst(httpx.AsyncHTTPTransport):
    """The connection that stays open reaches the server before every other one."""

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.path != "/props":
            await asyncio.sleep(0.1)
        return await super().handle_async_request(request)


@pytest.mark.parametrize("transport", [httpx.AsyncHTTPTransport, _KeptFirst])
@pytest.mark.parametrize("meta", [{"n_ctx": 16384}, {}], ids = ["llama-server", "before b9500"])
def test_a_server_with_one_thread_is_not_blocked_by_an_idle_connection(meta, transport):
    models = {"data": [{"id": "m", "owned_by": "llamacpp", "meta": meta}]}
    answers = {**_LLAMA_SERVER, "/v1/models": models}

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"  # keeps a connection, and with it the only thread

        def do_GET(self):
            time.sleep(0.03)
            body = json.dumps(answers.get(self.path.split("?")[0], {})).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    async def go() -> None:
        async with httpx.AsyncClient(transport = transport()) as http:
            ep_mod._http_client, previous = http, ep_mod._http_client
            try:
                # A name is looked up in threads, so the questions arrive in any order.
                url = f"http://localhost:{server.server_port}/v1"
                client = ep_mod.ExternalProviderClient("custom", url, "")
                await client.ask_ahead("m", ollama = True, window = True, engine = True)
            finally:
                ep_mod._http_client = previous

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        threading.Thread(target = server.serve_forever, daemon = True).start()
        started = time.monotonic()
        asyncio.run(go())
        assert time.monotonic() - started < 4
        server.shutdown()
    assert _known_window() == [16384]
    assert [engine[3] for engine in ep_mod._served_engines.values()] == ["llama_cpp"]
