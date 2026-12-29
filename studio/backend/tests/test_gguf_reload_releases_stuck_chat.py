# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import asyncio
import itertools
import threading
import time

import httpx
import pytest
from fastapi import FastAPI

from auth.authentication import get_current_subject
from core.inference import llama_admission
from core.inference.llama_cpp import LlamaCppBackend, _automatic_recovery_load
import routes.inference as inference_route
from state import active_generations
from .llama_backend_double import FakeLlamaCppBackend

_OLD_SERVER = "http://127.0.0.1:50001"
_every_route = pytest.mark.parametrize(
    "route",
    list(itertools.product(("/chat/completions", "/messages"), (True, False), (True, False))),
    ids = lambda r: f"{r[0][1:]}-{'tools' if r[1] else 'plain'}-{'stream' if r[2] else 'json'}",
)


class _BlockedWorkerBackend(FakeLlamaCppBackend):
    supports_tools = True

    def __init__(self):
        self.base_url = _OLD_SERVER
        self.entered = threading.Event()
        self.unblock = threading.Event()
        self.closed = threading.Event()

    def _blocked(self):
        try:
            self.entered.set()
            self.unblock.wait(30)
            yield {"type": "status", "text": ""}
        finally:
            self.closed.set()

    def count_chat_tokens(self, *args, **kwargs):
        return 1

    def generate_chat_completion(self, **kwargs):
        return self._blocked()

    def generate_chat_completion_with_tools(self, **kwargs):
        return self._blocked()


@pytest.fixture(autouse = True)
def _fresh_state(monkeypatch):
    monkeypatch.setattr(inference_route, "_ABANDONED_POLL_S", 0.02, raising = False)
    llama_admission.reset_llama_admission_queues()
    active_generations.reset_for_tests()
    yield
    llama_admission.reset_llama_admission_queues()
    active_generations.reset_for_tests()


def _slots_held() -> int:
    snapshot = llama_admission.peek_llama_admission_snapshot(_OLD_SERVER)
    return snapshot.active if snapshot is not None else 0


async def _until(condition, timeout: float = 10.0) -> bool:
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(0.01)
    return True


def _run(monkeypatch, route, scenario):
    path, tools, stream = route
    backend = _BlockedWorkerBackend()
    monkeypatch.setattr(inference_route, "get_llama_cpp_backend", lambda: backend)
    monkeypatch.setattr(inference_route, "_effective_enable_tools", lambda payload: tools)
    app = FastAPI()
    app.include_router(inference_route.router)
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    body = {"messages": [{"role": "user", "content": "hi"}], "stream": stream, "max_tokens": 64}
    if tools:
        body |= {"enable_tools": True, "enabled_tools": ["python"], "permission_mode": "off"}

    async def _drive():
        transport = httpx.ASGITransport(app = app)
        async with httpx.AsyncClient(transport = transport, base_url = "http://studio") as client:
            chat = asyncio.create_task(client.post(path, json = body, timeout = 60))
            try:
                assert await _until(lambda: backend.entered.is_set() or chat.done())
                assert not chat.done(), chat.result().text
                assert (_slots_held(), active_generations.count()) == (1, 1)
                await scenario(backend, chat)
            finally:
                backend.unblock.set()
                await asyncio.wait({chat}, timeout = 10)

    asyncio.run(_drive())


@_every_route
@pytest.mark.parametrize("new_url", ["http://127.0.0.1:50002", "http://127.0.0.1:None"])
def test_a_stopped_chat_ends_once_its_server_is_gone(monkeypatch, route, new_url):
    async def _scenario(backend, chat):
        active_generations.cancel_all()
        backend.base_url = new_url
        assert await _until(chat.done), "the stopped chat still waits on its blocked worker"
        response = chat.result()
        assert response.status_code == (200 if route[2] else 499), response.text
        if route[2] and route[0] == "/chat/completions":
            assert response.text.rstrip().endswith("data: [DONE]")
        assert (_slots_held(), active_generations.count()) == (0, 0)
        assert not backend.closed.is_set()
        backend.unblock.set()
        assert await _until(backend.closed.is_set)

    _run(monkeypatch, route, _scenario)


@_every_route
def test_a_stopped_chat_keeps_its_slot_while_its_server_runs(monkeypatch, route):
    async def _scenario(backend, chat):
        active_generations.cancel_all()
        await asyncio.sleep(0.3)
        assert not chat.done()
        assert (_slots_held(), active_generations.count()) == (1, 1)
        backend.unblock.set()
        assert await _until(chat.done)
        assert (_slots_held(), active_generations.count()) == (0, 0)

    _run(monkeypatch, route, _scenario)


@_every_route
def test_a_running_chat_survives_a_new_server_address(monkeypatch, route):
    async def _scenario(backend, chat):
        backend.base_url = "http://127.0.0.1:50002"
        await asyncio.sleep(0.3)
        assert not chat.done()
        active_generations.cancel_all()
        await asyncio.sleep(0.3)
        assert not chat.done()
        assert active_generations.count() == 1
        backend.base_url = "http://127.0.0.1:50003"
        assert await _until(chat.done)

    _run(monkeypatch, route, _scenario)


@_every_route
def test_a_chat_stopped_right_after_a_crash_recovery_keeps_its_slot(monkeypatch, route):
    async def _scenario(backend, chat):
        # No poll sees the new address before the stop.
        backend.base_url = backend._crash_recovery_url = "http://127.0.0.1:50002"
        active_generations.cancel_all()
        await asyncio.sleep(0.3)
        assert not chat.done()
        assert (_slots_held(), active_generations.count()) == (1, 1)
        backend.base_url = "http://127.0.0.1:None"
        assert await _until(chat.done)
        assert (_slots_held(), active_generations.count()) == (0, 0)

    _run(monkeypatch, route, _scenario)


def test_only_a_crash_recovery_marks_its_new_address():
    backend = object.__new__(LlamaCppBackend)
    with _automatic_recovery_load():
        backend._take_new_port()
    assert backend._crash_recovery_url == backend.base_url
    backend._take_new_port()
    assert backend._crash_recovery_url is None


@_every_route
def test_a_client_that_left_does_not_hold_a_dead_servers_slot(monkeypatch, route):
    async def _scenario(backend, chat):
        chat.cancel()
        await asyncio.sleep(0.2)
        assert _slots_held() == 1
        backend.base_url = "http://127.0.0.1:50002"
        assert await _until(lambda: _slots_held() == 0 and active_generations.count() == 0)

    _run(monkeypatch, route, _scenario)
