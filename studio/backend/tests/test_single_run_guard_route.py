# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Permanent G1 guard for the image routes: a lone request dispatches first and runs as with batching off."""

from __future__ import annotations

import asyncio
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest

import routes.inference as inference_routes
from core.inference import diffusion_batch_trace as trace
from core.inference import diffusion_cuda_graph as cuda_graph
from core.inference import image_request_batching as batching

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_image_concurrency import studio  # noqa: E402,F401  (fixture)


@pytest.fixture(autouse = True)
def _fresh_trace():
    trace.reset()
    yield
    trace.reset()


def _boom(name):
    def fail(*_a, **_k):
        raise AssertionError(f"a single idle request touched {name}")

    return fail


def _arm_spies(monkeypatch, backend, seen):
    for name in (
        "coalesce_plan",
        "coalesce_batch_sizes",
        "coalesce_seeded_ok",
        "coalesce_seeded_sizes",
        "reserve_slot_turn",
        "add_slot_listener",
        "request_batching",
    ):
        setattr(backend, name, _boom(name))
    monkeypatch.setattr(batching, "generate", _boom("image_request_batching.generate"))
    monkeypatch.setattr(batching, "_generate_once", _boom("image_request_batching._generate_once"))
    real_generate = backend.generate

    def generate(**kwargs):
        seen.append(
            {
                "thread": threading.current_thread().name,
                "batch_rows": cuda_graph.current_batch_rows(),
            }
        )
        return real_generate(**kwargs)

    backend.generate = generate


def _post(
    app,
    path,
    body,
    account = "alice",
):
    async def run():
        transport = httpx.ASGITransport(app = app)
        async with httpx.AsyncClient(transport = transport, base_url = "http://studio") as client:
            return await client.post(path, json = body, headers = {"x-test-account": account})

    return asyncio.run(run())


def _create(**extra):
    return {"prompt": "a fox", "width": 256, "height": 256, "steps": 4, "guidance": 0.0, **extra}


_CREATE_SHAPES = {
    "one image": _create(),
    "explicit seed": _create(seed = 1234),
    "batch_size 2": _create(batch_size = 2),
    "batch_size 2 seeded": _create(batch_size = 2, seed = 1234),
    "seeds list": _create(seeds = [1234, 1235]),
    "prompts list": _create(prompts = ["a fox", "a cat"], seed = 7),
}

_OPENAI_SHAPES = {
    "openai n=1": {"prompt": "a fox", "size": "256x256", "response_format": "b64_json"},
    "openai n=2 seeded": {
        "prompt": "a fox",
        "size": "256x256",
        "response_format": "b64_json",
        "n": 2,
        "seed": 1234,
    },
}

_ROUTES = [("/api/inference/images/generate", name, body) for name, body in _CREATE_SHAPES.items()]
_ROUTES += [("/v1/images/generations", name, body) for name, body in _OPENAI_SHAPES.items()]


def _calls(backend):
    return [{k: v for k, v in call.items() if k != "account"} for call in backend.calls]


def _images(response):
    body = response.json()
    items = body.get("images") or body.get("data") or []
    return [
        {k: item.get(k) for k in ("prompt", "seed", "b64_json", "width", "height") if k in item}
        for item in items
    ]


@pytest.mark.parametrize("path,shape,body", _ROUTES, ids = [r[1] for r in _ROUTES])
def test_a_lone_request_dispatches_before_any_coalescing_work(
    studio, monkeypatch, path, shape, body
):
    app, backend, _saved = studio
    seen: list = []
    _arm_spies(monkeypatch, backend, seen)
    response = _post(app, path, body)
    assert response.status_code == 200, response.text
    assert len(backend.calls) == 1
    assert batching._OPEN == {}
    counts = trace.snapshot()["counts"]
    # Shapes that can never batch (lists) skip the coalescer before it counts anything; the rest go idle-direct.
    assert counts.get("led", 0) == 0 and counts.get("joined", 0) == 0
    assert counts.get("admitted", 0) == counts.get("idle_direct", 0)
    assert counts.get("idle_direct", 0) == (0 if "list" in shape else 1), counts


@pytest.mark.parametrize("path,shape,body", _ROUTES, ids = [r[1] for r in _ROUTES])
def test_a_lone_request_runs_on_the_plain_pool_outside_batch_rows(
    studio, monkeypatch, path, shape, body
):
    app, backend, _saved = studio
    seen: list = []
    _arm_spies(monkeypatch, backend, seen)
    assert _post(app, path, body).status_code == 200
    [call] = seen
    assert call["batch_rows"] is None
    assert not call["thread"].startswith("image-batch")


@pytest.mark.parametrize("path,shape,body", _ROUTES, ids = [r[1] for r in _ROUTES])
def test_a_lone_request_calls_generate_exactly_as_with_batching_off(
    studio, monkeypatch, path, shape, body
):
    app, backend, _saved = studio

    def run():
        backend.calls.clear()
        response = _post(app, path, body)
        assert response.status_code == 200, response.text
        return _calls(backend), _images(response)

    default = run()
    monkeypatch.setenv("UNSLOTH_STUDIO_IMAGE_BATCH_MAX", "1")
    capped = run()
    monkeypatch.delenv("UNSLOTH_STUDIO_IMAGE_BATCH_MAX")

    async def no_coalescing(*_a, **_k):
        return None

    monkeypatch.setattr(inference_routes, "_coalesced_image_generate", no_coalescing)
    bypassed = run()
    assert default == capped == bypassed
    assert default[0] and default[1]


def test_the_coalescer_returns_at_once_for_a_lone_leader():
    calls: list = []

    async def run():
        return await batching.generate(
            ("k",),
            "a fox",
            1,
            None,
            busy = lambda: False,
            run_batch = _boom("run_batch"),
            on_lead = lambda: calls.append("on_lead"),
            wait = _boom("wait"),
        )

    assert asyncio.run(run()) is None
    assert calls == [] and batching._OPEN == {}


@pytest.mark.parametrize("n,cap", [(1, "1"), (8, "8"), (3, "2")])
def test_a_request_the_cap_cannot_batch_never_waits_even_on_a_busy_slot(monkeypatch, n, cap):
    monkeypatch.setenv("UNSLOTH_STUDIO_IMAGE_BATCH_MAX", cap)

    async def run():
        return await batching.generate(
            ("k",),
            "a fox",
            n,
            None,
            busy = lambda: True,
            run_batch = _boom("run_batch"),
            on_lead = _boom("on_lead"),
            wait = _boom("wait"),
        )

    assert asyncio.run(run()) is None
    assert batching._OPEN == {}


def test_an_explicit_seed_never_waits_on_a_busy_slot_without_a_seeded_verdict():
    async def run():
        return await batching.generate(
            ("k",),
            "a fox",
            1,
            1234,
            busy = lambda: True,
            run_batch = _boom("run_batch"),
            on_lead = _boom("on_lead"),
            wait = _boom("wait"),
        )

    assert asyncio.run(run()) is None
    assert batching._OPEN == {}


def test_the_real_engine_reports_idle_and_a_finished_render_holds_no_persist_wait():
    from core.inference.diffusion import DiffusionBackend

    engine = DiffusionBackend()
    assert engine.generation_holder() is None
    cancel = threading.Event()
    waits, real_wait = [], threading.Condition.wait
    owner = threading.get_ident()

    # Condition.wait is patched for the whole process, so count only this thread's waits.
    def counted(self, *a, **k):
        if threading.get_ident() == owner:
            waits.append(1)
        return real_wait(self, *a, **k)

    # A lone render never waits for its turn; counting waits holds where a 0.1 s clock bound flakes under -n 4.
    threading.Condition.wait = counted
    try:
        started = time.monotonic()
        with engine._generation_slot(cancel):
            entered = time.monotonic() - started
            assert engine.generation_holder() is not None
    finally:
        threading.Condition.wait = real_wait
    assert waits == [], f"a lone render waited {len(waits)} time(s) for a free slot"
    assert entered < 0.5, f"a lone render took {entered:.3f}s to enter a free slot"
    assert engine.generation_holder() is None
    started = time.monotonic()
    inference_routes._yield_to_next_render(engine)
    assert time.monotonic() - started < 0.2
    assert engine.wait_render_host(1.0) < 0.2
