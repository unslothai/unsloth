# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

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


def _get(via_api_key = False, path = "/api/train/status"):
    async def call():
        transport = httpx.ASGITransport(app = _app(via_api_key))
        async with httpx.AsyncClient(transport = transport, base_url = "http://test") as client:
            return await client.get(path)

    return asyncio.run(call())


def _ordered(body):
    # Ordered pairs; repr tells 1 from 1.0, -0.0 from 0.0.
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


HISTORY = "/api/train/status?history_job_id={}&history_from={}"


def test_a_poll_gets_only_the_steps_it_does_not_have(monkeypatch):
    b = _backend(monkeypatch)
    whole = _get().json()["metric_history"]
    part = _get(path = HISTORY.format(b.current_job_id, 2)).json()["metric_history"]
    assert part["steps"] == [2, 3]
    assert part["loss"] == whole["loss"][1:] and part["lr"] == whole["lr"][1:]
    assert part["grad_norm_steps"] == [2] and part["grad_norm"] == whole["grad_norm"][1:]
    # An evaluation adds to the last trained step after that step was sent.
    assert part["eval_steps"] == [3] and part["eval_loss"] == [3]
    assert part["rl"] == whole["rl"][1:]


@pytest.mark.parametrize("job, first", [("another-job", 2), ("", 2), (None, 4)])
def test_steps_of_another_history_get_the_whole_one(monkeypatch, job, first):
    b = _backend(monkeypatch)
    path = HISTORY.format(b.current_job_id if job is None else job, first)
    assert _get(path = path).json() == _get().json()


def test_metrics_leave_out_the_steps_the_page_has(monkeypatch):
    b = _backend(monkeypatch)
    path = f"/api/train/metrics?expected_job_id={b.current_job_id}"
    whole, part = _get(path = path).json(), _get(path = path + "&history_from=3").json()
    assert whole["step_history"] == [1, 2, 3] and part["step_history"] == [3]
    assert part["loss_history"] == whole["loss_history"][2:]
    assert part["grad_norm_step_history"] == [] and part["grad_norm_history"] == []
    for key in ("job_id", "current_loss", "current_lr", "current_step"):
        assert part[key] == whole[key]
    # Without a job to compare with, the steps of an earlier job could hide some of this one.
    assert _get(path = "/api/train/metrics?history_from=3").json() == whole
