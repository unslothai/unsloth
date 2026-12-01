# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Permanent G1 guard for the image request routes: one request alone is never changed by cross-request batching.

A single request (batch_size 1, batch_size > 1, a prompts or seeds list, an explicit seed) on an idle engine must
dispatch before any coalescing key, policy lookup, slot reservation or timer, call ``generate`` exactly as it would
with batching off (UNSLOTH_STUDIO_IMAGE_BATCH_MAX=1, or the route's coalescing bypassed), run on the plain image
pool (not the reserved-turn batch pool) and outside ``batch_rows`` (so no batch-size graph is recorded or replayed).
Any PR touching routes/inference.py image generation, image_request_batching.py, diffusion_batch_*.py or
diffusion_cuda_graph.py batch rows must keep this file green.
"""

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
    """Everything the coalescing path reads or waits on fails the test if a lone request reaches it."""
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
    """G1 zero wait: no key, policy, slot reservation, listener or timer on the idle path, every request shape."""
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
    # Not vacuous: every shape the coalescer may take reached its idle check; list shapes never enter it.
    assert counts.get("idle_direct", 0) == (0 if "list" in shape else 1), counts


@pytest.mark.parametrize("path,shape,body", _ROUTES, ids = [r[1] for r in _ROUTES])
def test_a_lone_request_runs_on_the_plain_pool_outside_batch_rows(
    studio, monkeypatch, path, shape, body
):
    """G1 graphs: no batch_rows context (so no batch-size CUDA graph records or replays) and not the batch pool."""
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
    """G1 identity: the same generate kwargs and the same images with batching on, with the env kill switch and with
    the route's coalescer bypassed."""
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
    """G1 zero wait in image_request_batching itself: a free slot renders alone with no wait, timer or reservation."""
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
    """G1: with the kill switch (cap 1) or a request that alone fills the cap, nothing waits behind the running render."""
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
    """G1 identity for seeded replay: an explicitly seeded request is never pulled into a batch by default."""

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
    """G1 on the real DiffusionBackend: an idle engine has no holder (so the route dispatches directly), a lone render
    takes the slot without waiting, and its persist step (_yield_to_next_render, UNSLOTH_IMAGE_PERSIST_YIELD_S) does
    not wait when no next render is pending."""
    from core.inference.diffusion import DiffusionBackend

    engine = DiffusionBackend()
    assert engine.generation_holder() is None
    cancel = threading.Event()
    started = time.monotonic()
    with engine._generation_slot(cancel):
        entered = time.monotonic() - started
        assert engine.generation_holder() is not None
    assert entered < 0.09, f"a lone render waited {entered:.3f}s for a free slot"
    assert engine.generation_holder() is None
    started = time.monotonic()
    inference_routes._yield_to_next_render(engine)
    assert time.monotonic() - started < 0.2
    assert engine.wait_render_host(1.0) < 0.2
