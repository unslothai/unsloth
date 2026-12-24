# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""GET /api/train/status sends the JSON FastAPI's own encoder would, without running that encoder on the event loop."""

from __future__ import annotations

import asyncio
import json
import threading

import fastapi.routing
import httpx
import pytest
from fastapi import FastAPI
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse

from auth.authentication import authenticated_via_api_key, get_current_subject

from .test_training_status_terminal import _running, rt

MODEL = "/srv/private/my-model"


def _backend(monkeypatch):
    b = _running(monkeypatch)
    monkeypatch.setattr(rt, "_run_active", lambda backend: True)
    b._progress.status_message = f'Loading {MODEL}... \u00e9 \U0001f600 "quoted"\\\n'
    b._progress.warnings = [f"missing {MODEL}/tokenizer.json"]
    b._progress.loss = 1e-05
    b._output_dir = f"{MODEL}/out"
    b.step_history[:] = [1, 2, 3]
    b.loss_history[:] = [2.5, 0.1 + 0.2, 1e16]
    b.lr_history[:] = [2e-4, 5e-324, 0.0]
    b.grad_norm_history[:] = [1.7976931348623157e308, -0.0]
    b.grad_norm_step_history[:] = [1, 2]
    b.eval_loss_history[:] = [3]
    b.eval_step_history[:] = [3]
    b.rl_metric_history[:] = [
        {"step": 1, "reward": 0.5, "kl": 1e-07, "rewards": {"format": 1.0, "a/b": 0.25}},
        {"step": 2, "reward": -1.5, "eval_reward": 2.0, "eval_rewards": {"format": 0.0}},
    ]
    return b


def _app(via_api_key):
    app = FastAPI()
    app.include_router(rt.router, prefix = "/api/train")
    app.dependency_overrides[get_current_subject] = lambda: "t"
    app.dependency_overrides[authenticated_via_api_key] = lambda: via_api_key
    return app


def _get(via_api_key = False):
    async def call():
        transport = httpx.ASGITransport(app = _app(via_api_key))
        async with httpx.AsyncClient(transport = transport, base_url = "http://test") as client:
            return await client.get("/api/train/status")

    return asyncio.run(call())


def _ordered(body):
    # Pairs keep the key order; repr tells 1 from 1.0 and -0.0 from 0.0.
    return repr(json.loads(body, object_pairs_hook = lambda pairs: ("object", pairs)))


def _fastapi_body(via_api_key):
    status = asyncio.run(rt.get_training_status(current_subject = "t", via_api_key = via_api_key))
    return JSONResponse(jsonable_encoder(status)).body


@pytest.mark.parametrize("via_api_key", [False, True])
@pytest.mark.parametrize(
    "change",
    [
        lambda b: None,
        lambda b: b.step_history.clear(),
        lambda b: setattr(b, "parallel_plan", {"mode": "ddp", "gpu_ids": [0, 1], "spec": None}),
        lambda b: setattr(b._progress, "memory_peaks", {"0": {"allocated_gb": 1.25}}),
        lambda b: setattr(b._progress, "error", f"could not read {MODEL}/config.json"),
    ],
    ids = ["history", "no_history", "parallel", "memory_peaks", "error"],
)
def test_body_matches_fastapi_encoder(monkeypatch, via_api_key, change):
    change(_backend(monkeypatch))
    response = _get(via_api_key)
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/json"
    assert _ordered(response.content) == _ordered(_fastapi_body(via_api_key))
    assert (MODEL in response.text) is not via_api_key


@pytest.mark.parametrize("via_api_key", [False, True])
def test_non_finite_numbers_stay_valid_json(monkeypatch, via_api_key):
    b = _backend(monkeypatch)
    b._progress.loss = float("nan")
    b.loss_history[0] = float("inf")
    response = _get(via_api_key)
    assert response.status_code == 200

    def refuse(name):
        raise AssertionError(name)

    status = json.loads(response.content, parse_constant = refuse)
    assert status["details"]["loss"] is None
    assert status["metric_history"]["loss"][0] is None


@pytest.mark.parametrize("via_api_key", [False, True])
def test_history_is_not_walked_on_the_event_loop(monkeypatch, via_api_key):
    _backend(monkeypatch)
    redact, threads = rt.redact_host_paths, []

    def spy(*args, **kwargs):
        threads.append(threading.current_thread())
        return redact(*args, **kwargs)

    monkeypatch.setattr(rt, "redact_host_paths", spy)

    def on_the_loop(*args, **kwargs):
        raise AssertionError("FastAPI encoded the status on the event loop")

    monkeypatch.setattr(fastapi.routing, "jsonable_encoder", on_the_loop)
    response = _get(via_api_key)
    assert response.status_code == 200
    assert len(response.json()["metric_history"]["rl"]) == 2
    assert len(threads) == 1 and threads[0] is not threading.current_thread()
