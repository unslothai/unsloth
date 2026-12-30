# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A chat with an open tool question gives its context to another request, at once and without losing its answer."""

import asyncio
import threading

import httpx
import pytest
from fastapi import FastAPI

from auth.authentication import get_current_subject
from core.inference.llama_admission import reset_llama_admission_queues
import routes.inference as inference_route
from .llama_backend_double import FakeLlamaCppBackend


class _Backend(FakeLlamaCppBackend):
    supports_tools = True
    context_length = 8192
    base_url = "http://approval-beside-others"
    effective_parallel_slots = 2

    def __init__(self, saves_idle_chats, erase_answers):
        super().__init__()
        self.idle_slot_clearing_active = saves_idle_chats
        self.erase_answers = list(erase_answers)
        self.erased = 0
        self.asked = threading.Event()
        self.answered = threading.Event()

    def count_chat_tokens(self, *args, **kwargs):
        return 5000

    def _request_reasoning_kwargs(self, *args, **kwargs):
        return {}

    def release_idle_chat_slot(self, base_url, slot):
        self.erased += 1
        return self.erase_answers.pop(0)

    def generate_chat_completion_with_tools(
        self,
        on_decode_slot = None,
        **kwargs,
    ):
        on_decode_slot(self.base_url, 0)
        yield {
            "type": "tool_start",
            "tool_name": "web_search",
            "tool_call_id": "call_1",
            "arguments": {"query": "x"},
            "awaiting_confirmation": True,
        }
        self.asked.set()
        self.answered.wait(20)
        yield {"type": "status", "text": "Searching"}
        yield {"type": "content", "text": "answer after the question"}
        yield {"type": "metadata", "finish_reason": "stop"}

    def generate_chat_completion(self, **kwargs):
        yield "the other answer"
        yield {"type": "metadata", "finish_reason": "stop"}


@pytest.mark.parametrize(
    "saves_idle_chats,erase_answers,erases",
    [(True, [], 0), (False, [True], 1), (False, [False, True], 2)],
    ids = ["the server saves it", "erased", "erased at the second try"],
)
def test_another_request_runs_while_the_question_is_open(
    monkeypatch, saves_idle_chats, erase_answers, erases
):
    reset_llama_admission_queues()
    backend = _Backend(saves_idle_chats, erase_answers)
    monkeypatch.setattr(inference_route, "get_llama_cpp_backend", lambda: backend)
    monkeypatch.setattr(
        inference_route, "_effective_enable_tools", lambda payload: bool(payload.enable_tools)
    )

    async def _select(payload, **_kwargs):
        return [{"type": "function", "function": {"name": "web_search"}}]

    monkeypatch.setattr(inference_route, "_select_request_tools", _select)
    app = FastAPI()
    app.include_router(inference_route.router)
    app.dependency_overrides[get_current_subject] = lambda: "test-user"

    async def scenario():
        transport = httpx.ASGITransport(app = app)
        async with httpx.AsyncClient(transport = transport, base_url = "http://test") as client:

            def post(text, **more):
                message = {"role": "user", "content": text}
                body = {"messages": [message], "max_tokens": 1000, **more}
                headers = {"X-Unsloth-Events": "1"}
                return client.post("/chat/completions", json = body, headers = headers, timeout = 30)

            waiting = asyncio.create_task(post("search it", stream = True, enable_tools = True))
            try:
                asked = await asyncio.to_thread(backend.asked.wait, 10)
                assert asked, waiting.result().text if waiting.done() else "no question"
                other = await asyncio.wait_for(post("say hi", stream = False), 8)
                assert other.status_code == 200, other.text
                assert "the other answer" in other.text
                assert not waiting.done(), "the question is still open"
            finally:
                backend.answered.set()
            reply = await asyncio.wait_for(waiting, 10)
            assert "answer after the question" in reply.text

    asyncio.run(scenario())
    assert backend.erased == erases
    reset_llama_admission_queues()
