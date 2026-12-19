# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""A cache read must only recognize this account's last completed decode."""

import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from auth.authentication import get_current_subject
from core.inference import llama_cpp
from routes import inference


@pytest.fixture
def resident(monkeypatch):
    backend = llama_cpp.LlamaCppBackend(manages_processes = False)
    backend._process = SimpleNamespace(pid = 123, args = ["llama-server", "--cache-ram", "0"])
    backend._port = 8100
    backend._healthy = True
    backend._reasoning_prefix_groups = {"low": 0, "high": 1}
    slot = dict(id = 0, id_task = 4, is_processing = False, n_prompt_tokens = 35611)
    calls = []

    def read(url, **kwargs):
        assert url == "http://127.0.0.1:8100/slots"
        calls.append(url)
        return SimpleNamespace(raise_for_status = lambda: None, json = lambda: [slot.copy()])

    monkeypatch.setattr(llama_cpp.httpx, "get", read)
    return backend, slot, calls


def _ref(
    backend,
    slot = 0,
    count = 35611,
):
    return backend._reasoning_cache_reference(
        "alice", backend._process, {"id_slot": slot, "tokens_cached": count}
    )


def test_cache_reference_is_scoped_to_subject_server_slot_task_and_length(resident):
    backend, slot, _ = resident
    ref = _ref(backend)
    assert backend.reasoning_cache_tokens("alice", ref) == 35611
    assert backend.reasoning_cache_tokens("bob", ref) is None
    assert backend.reasoning_cache_tokens("alice", "b" * 64) is None
    for key in ("id", "id_task", "n_prompt_tokens"):
        slot[key] += 1
        assert backend.reasoning_cache_tokens("alice", ref) is None
        slot[key] -= 1
    backend._process = SimpleNamespace(**vars(backend._process))
    assert backend.reasoning_cache_tokens("alice", ref) is None


def test_skip_short_chats_sleeping_servers_and_mismatched_metadata(resident):
    backend, _, calls = resident
    assert _ref(backend, count = 7998) is None
    assert backend._reasoning_cache_reference("alice", backend._process, {}) is None
    assert not calls
    assert _ref(backend, count = 35600) is None
    assert _ref(backend, slot = 1) is None
    backend._process.args.extend(["--sleep-idle-seconds", "60"])
    assert _ref(backend) is None
    assert len(calls) == 2


def test_definite_miss_requires_no_ram_copy(resident):
    backend, slot, _ = resident
    ref = _ref(backend)
    slot["id_task"] += 1
    # Repeating the same prompt assigns a different task ID but reuses its prefix.
    assert backend.reasoning_cache_tokens("alice", ref) is None
    slot["n_prompt_tokens"] = 0
    assert backend.reasoning_cache_tokens("alice", ref) == 0
    backend._process.args = ["llama-server"]
    assert backend.reasoning_cache_tokens("alice", ref) is None
    backend._process.args.append("--cache-ram=512")
    assert backend.reasoning_cache_tokens("alice", ref) is None


def test_disabled_cache_never_warns_or_polls(resident):
    backend, _, calls = resident
    ref = _ref(backend)
    calls.clear()
    backend._extra_args = ["--no-cache-prompt"]
    assert backend.reasoning_prefix_groups is None
    assert backend.reasoning_cache_tokens("alice", ref) == 0
    assert not calls
    assert (
        inference._sf_reasoning_prefix_groups(
            {"reasoning_prefix_groups": {"on": 0, "off": 1}}, {"is_mlx": True, "cache_ram": 0}
        )
        is None
    )


def test_busy_or_unavailable_is_unknown(resident, monkeypatch):
    backend, slot, _ = resident
    ref = _ref(backend)
    slot["is_processing"] = True
    assert backend.reasoning_cache_tokens("alice", ref) is None
    assert _ref(backend) is None

    def unavailable(*args, **kwargs):
        raise TimeoutError()

    monkeypatch.setattr(llama_cpp.httpx, "get", unavailable)
    assert backend.reasoning_cache_tokens("alice", ref) is None
    assert _ref(backend) is None


def test_stream_usage_reference_round_trips_without_exposing_slot_metadata(resident, monkeypatch):
    backend, _, calls = resident
    ref = _ref(backend)
    payload = SimpleNamespace(stream_options = {"include_usage": True})
    line = inference._openai_stream_usage_chunk(
        payload, "chatcmpl-1", 1, "test", {"total_tokens": 35612, "reasoning_cache_ref": ref}, None
    )
    usage = json.loads(line.removeprefix("data: "))["usage"]
    assert usage["reasoning_cache_ref"] == ref
    ordinary = inference._openai_stream_usage_chunk(
        payload, "chatcmpl-2", 1, "test", {"total_tokens": 100}, None
    )
    assert "reasoning_cache_ref" not in ordinary

    async def route(model, touch):
        assert model == "test" and touch is False

    monkeypatch.setattr(inference, "_route_to_extra_slot", route)
    monkeypatch.setattr(inference, "get_llama_cpp_backend", lambda: backend)
    monkeypatch.setattr(inference.model_slots, "routed_generation_count", lambda: 0)
    app = FastAPI()
    app.include_router(inference.router)
    app.dependency_overrides[get_current_subject] = lambda: "alice"
    client = TestClient(app)
    path = "/chat/reasoning_cache"
    body = {"model": "test", "reference": usage["reasoning_cache_ref"]}
    assert client.post(path, json = body).json() == {"resident_tokens": 35611}
    assert client.post(path, json = dict(body, reference = "0")).status_code == 422
    monkeypatch.setattr(inference.model_slots, "routed_generation_count", lambda: 1)
    assert client.post(path, json = body).json() == {"resident_tokens": None}
    assert len(calls) == 2
