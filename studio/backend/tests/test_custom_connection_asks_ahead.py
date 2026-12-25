# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A custom connection's server is asked its questions at once, and only the ones the turn needs."""

from __future__ import annotations

import asyncio
import json
from collections import Counter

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
            for _ in range(50):
                if self.most_open >= self.at_once:
                    break
                await asyncio.sleep(0.01)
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
    import routes.inference as ri

    async def skip(*_args, **_kwargs) -> None:
        return None

    monkeypatch.setattr(ri, "ask_ahead", skip, raising = False)
    for name in _CACHES:
        getattr(ep_mod, name).clear()


@pytest.mark.parametrize("answers", [{}, _LLAMA_SERVER], ids = ["knows nothing", "llama-server"])
@pytest.mark.parametrize("fields", [{}, _EFFORT, {"top_k": 20}, {"max_tokens": 9}])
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
