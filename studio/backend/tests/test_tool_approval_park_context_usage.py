# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A GGUF run waiting on a tool approval keeps its llama-server slot parked.

The tool loop sends a ``context_usage`` meter frame between the gated ``tool_start`` and the wait
for the user's decision. That frame is not the answer: the slot must stay parked until a real
answer (``status`` / ``tool_end``) arrives, or every open approval prompt holds a slot.
"""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import get_current_subject
from core.inference import llama_admission
from core.inference.llama_admission import LlamaAdmissionLease
import routes.inference as inference_route
from .llama_backend_double import FakeLlamaCppBackend


@pytest.fixture
def lease_log(monkeypatch):
    log = []
    real_park = LlamaAdmissionLease.park
    real_unpark_async = LlamaAdmissionLease.unpark_async
    real_unpark = LlamaAdmissionLease.unpark

    def park(self):
        ok = real_park(self)
        log.append("park" if ok else "park-refused")
        return ok

    async def unpark_async(self, *args, **kwargs):
        log.append("unpark")
        return await real_unpark_async(self, *args, **kwargs)

    def unpark(self):
        log.append("unpark")
        return real_unpark(self)

    # Park budget is sized from the host's executor; pin it so the test does not depend on CPU count.
    monkeypatch.setattr(llama_admission, "_max_parked", lambda capacity: 4)
    monkeypatch.setattr(LlamaAdmissionLease, "park", park)
    monkeypatch.setattr(LlamaAdmissionLease, "unpark_async", unpark_async)
    monkeypatch.setattr(LlamaAdmissionLease, "unpark", unpark)
    return log


def _client(monkeypatch, log):
    class _Backend(FakeLlamaCppBackend):
        supports_tools = True
        context_length = 8192
        base_url = "http://approval-park-context-usage"
        effective_parallel_slots = 2

        def count_chat_tokens(self, *args, **kwargs):
            return 20

        def _request_reasoning_kwargs(self, *args, **kwargs):
            return {}

        def generate_chat_completion_with_tools(self, **kwargs):
            yield {
                "type": "tool_start",
                "tool_name": "web_search",
                "tool_call_id": "call_1",
                "arguments": {"query": "x"},
                "awaiting_confirmation": True,
            }
            yield {
                "type": "context_usage",
                "prompt_tokens": 12,
                "completion_tokens": 3,
                "context_length": 8192,
            }
            log.append("waiting-for-decision")
            yield {"type": "status", "text": "Searching"}
            yield {
                "type": "tool_end",
                "tool_name": "web_search",
                "tool_call_id": "call_1",
                "result": "r",
            }
            yield {"type": "content", "text": "done"}
            yield {"type": "metadata", "finish_reason": "stop"}

    monkeypatch.setattr(inference_route, "get_llama_cpp_backend", lambda: _Backend())
    monkeypatch.setattr(inference_route, "_effective_enable_tools", lambda payload: True)

    async def _select(payload, **_kwargs):
        return [{"type": "function", "function": {"name": "web_search"}}]

    monkeypatch.setattr(inference_route, "_select_request_tools", _select)
    app = FastAPI()
    app.include_router(inference_route.router)
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    return TestClient(app)


def test_context_meter_before_the_wait_does_not_take_the_slot_back(monkeypatch, lease_log):
    response = _client(monkeypatch, lease_log).post(
        "/chat/completions",
        json = {
            "messages": [{"role": "user", "content": "search it"}],
            "stream": True,
            "enable_tools": True,
        },
        headers = {"X-Unsloth-Events": "1"},
    )
    assert response.status_code == 200, response.text
    assert "context_usage" in response.text, "the meter frame must still reach the UI"
    assert "park" in lease_log, lease_log
    wait = lease_log.index("waiting-for-decision")
    park = lease_log.index("park")
    assert park < wait, lease_log
    assert "unpark" not in lease_log[park:wait], (
        "the slot was taken back before the user answered: " + repr(lease_log)
    )
    # The answer (status / tool_end) takes the slot back.
    assert "unpark" in lease_log[wait:], lease_log


def test_a_running_tool_gives_the_slot_back_until_its_round_ends(monkeypatch, lease_log):
    """No approval asked: the model idles while the tool runs, so another chat may use the slot.
    The slot comes back only when the round's last tool ends, before the model writes again."""

    class _Backend(FakeLlamaCppBackend):
        supports_tools = True
        context_length = 8192
        base_url = "http://tool-run-park"
        effective_parallel_slots = 2

        def count_chat_tokens(self, *args, **kwargs):
            return 20

        def _request_reasoning_kwargs(self, *args, **kwargs):
            return {}

        def generate_chat_completion_with_tools(self, **kwargs):
            # Without an approval gate the slot is still tracked, or a parked turn's context
            # could never be reclaimed for whoever waits on it.
            lease_log.append("tracks-slot" if kwargs.get("on_decode_slot") else "no-slot-tracking")
            # Argument previews while the model still writes, then the real starts, which keep
            # the provisional provenance of a previewed call.
            for call in ("call_1", "call_2"):
                yield {
                    "type": "tool_start",
                    "tool_name": "terminal",
                    "tool_call_id": call,
                    "arguments": {},
                    "provenance": {"provisional": True},
                    "argument_preview": True,
                }
            lease_log.append("writing-arguments")
            for call in ("call_1", "call_2"):
                yield {
                    "type": "tool_start",
                    "tool_name": "terminal",
                    "tool_call_id": call,
                    "arguments": {"command": "sleep 60"},
                    "provenance": {"provisional": True},
                }
            lease_log.append("tools-running")
            yield {"type": "heartbeat"}
            yield {"type": "tool_output", "tool_call_id": "call_1", "text": "partial"}
            yield {"type": "status", "text": "Running terminal"}
            yield {
                "type": "tool_end",
                "tool_name": "terminal",
                "tool_call_id": "call_1",
                "result": "a",
            }
            lease_log.append("one-tool-left")
            yield {
                "type": "tool_end",
                "tool_name": "terminal",
                "tool_call_id": "call_2",
                "result": "b",
            }
            lease_log.append("model-writes")
            yield {"type": "content", "text": "done"}
            yield {"type": "metadata", "finish_reason": "stop"}

    monkeypatch.setattr(inference_route, "get_llama_cpp_backend", lambda: _Backend())
    monkeypatch.setattr(inference_route, "_effective_enable_tools", lambda payload: True)

    async def _select(payload, **_kwargs):
        return [{"type": "function", "function": {"name": "terminal"}}]

    monkeypatch.setattr(inference_route, "_select_request_tools", _select)
    app = FastAPI()
    app.include_router(inference_route.router)
    app.dependency_overrides[get_current_subject] = lambda: "test-user"
    response = TestClient(app).post(
        "/chat/completions",
        json = {
            "messages": [{"role": "user", "content": "run it"}],
            "stream": True,
            "enable_tools": True,
            # No approvals, as the claw runs its tools.
            "confirm_tool_calls": False,
        },
        headers = {"X-Unsloth-Events": "1"},
    )
    assert response.status_code == 200, response.text
    writing, running, left, writes = (
        lease_log.index(mark)
        for mark in ("writing-arguments", "tools-running", "one-tool-left", "model-writes")
    )
    assert lease_log[: writing + 1] == ["tracks-slot", "writing-arguments"], lease_log
    assert lease_log[writing + 1 : running] == ["park"], lease_log
    assert "unpark" not in lease_log[running:left], "taken back while a tool ran: " + repr(
        lease_log
    )
    # Retaken once the last tool ends, before the model writes again.
    assert lease_log[left:writes] == ["one-tool-left", "unpark"], lease_log
