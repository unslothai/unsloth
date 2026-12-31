# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The /images/queue routes end to end against the fake diffusion backend: enqueue, list, reorder, cancel, clear."""

from __future__ import annotations

import sys
import threading
import time
from collections import deque
from pathlib import Path

import pytest

import core.inference.diffusion as diffusion_module
import routes.inference as inference_routes

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from test_diffusion_routes import client  # noqa: E402,F401  (fixture)

QUEUE = "/api/inference/images/queue"


@pytest.fixture
def gated(client, monkeypatch):
    """A loaded fake model whose generate blocks on a per-prompt gate, inside a live TestClient portal."""
    monkeypatch.setattr(inference_routes, "_image_queue", None)
    backend = diffusion_module.get_diffusion_backend()
    gates: dict[str, threading.Event] = {}
    order: list[str] = []
    real_generate = backend.generate

    def generate(*, prompt = None, **kwargs):
        order.append(prompt)
        stop = threading.Event()
        bind_generation_cancel(stop)
        gate = gates.setdefault(prompt, threading.Event())
        deadline = time.monotonic() + 10
        while not gate.wait(0.02) and time.monotonic() < deadline:
            if stop.is_set():
                raise RuntimeError(cancelled_msg)
        if backend.cancel_next:
            backend.cancel_next = False
            raise RuntimeError(cancelled_msg)
        return real_generate(prompt = prompt, **kwargs)

    from core.inference.diffusion_families import DIFFUSION_CANCELLED_MSG as cancelled_msg
    from core.inference.generation_ticket import bind_generation_cancel

    backend.cancel_next = False

    def cancel_generate(**kwargs):
        backend.cancel_next = True
        gates[order[-1]].set()
        return True

    monkeypatch.setattr(backend, "generate", generate)
    monkeypatch.setattr(backend, "cancel_generate", cancel_generate)
    with client:
        assert (
            client.post(
                "/api/inference/images/load",
                json = {
                    "model_path": "unsloth/Z-Image-Turbo-GGUF",
                    "gguf_filename": "z-image-turbo-Q4_K_S.gguf",
                    "base_repo": "unsloth/Z-Image-base",
                },
            ).status_code
            == 200
        )
        yield client, gates, order, backend


def _gate(gates, prompt):
    return gates.setdefault(prompt, threading.Event())


def _jobs(client):
    return client.get(QUEUE).json()["jobs"]


def _wait(
    client,
    predicate,
    timeout = 5.0,
):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        jobs = _jobs(client)
        if predicate(jobs):
            return jobs
        time.sleep(0.02)
    raise AssertionError(f"queue never settled: {_jobs(client)}")


def _by_prompt(jobs):
    return {job["prompt"]: job for job in jobs}


def test_queued_jobs_run_in_order_after_a_reorder_and_a_cancel(gated):
    client, gates, order, _ = gated
    ids = {}
    for prompt in ("one", "two", "three", "four"):
        sent = {"prompt": "two. The marks are notes.", "saved_prompt": "two"}
        sent = sent if prompt == "two" else {"prompt": prompt}
        response = client.post(QUEUE, json = {**sent, "seed": 5, "width": 512, "height": 768})
        assert response.status_code == 200
        ids[prompt] = response.json()["id"]
    _wait(client, lambda jobs: _by_prompt(jobs)["one"]["status"] == "running")

    listed = _jobs(client)
    assert [job["prompt"] for job in listed] == ["one", "two", "three", "four"]
    assert [job["position"] for job in listed] == [None, 0, 1, 2]
    assert listed[1]["width"] == 512 and listed[1]["height"] == 768 and listed[1]["seed"] == 5
    # Omitted steps follow the model, so the job does not claim the schema default.
    assert listed[1]["steps"] is None

    moved = client.post(f"{QUEUE}/{ids['four']}/move", json = {"index": 0}).json()["jobs"]
    assert [job["prompt"] for job in moved] == ["one", "four", "two", "three"]
    assert client.post(f"{QUEUE}/{ids['two']}/cancel").json()["status"] == "cancelled"

    for prompt in ("one", "four", "three"):
        _gate(gates, prompt).set()
    jobs = _wait(client, lambda jobs: all(job["status"] in ("done", "cancelled") for job in jobs))
    assert order == ["one", "four", "three"]
    states = _by_prompt(jobs)
    assert states["two"]["status"] == "cancelled"
    assert all(len(states[p]["image_ids"]) == 1 for p in ("one", "four", "three"))
    # Finished images are in the gallery like a direct generate's.
    gallery = {
        image["id"] for image in client.get("/api/inference/images/gallery").json()["images"]
    }
    assert {states[p]["image_ids"][0] for p in ("one", "four", "three")} <= gallery


def test_cancelling_the_running_job_stops_it_and_the_next_one_runs(gated):
    client, gates, order, _ = gated
    first = client.post(QUEUE, json = {"prompt": "first"}).json()["id"]
    client.post(QUEUE, json = {"prompt": "second"})
    _wait(client, lambda jobs: _by_prompt(jobs)["first"]["status"] == "running")
    assert client.post(f"{QUEUE}/{first}/cancel").status_code == 200
    _gate(gates, "second").set()
    jobs = _wait(client, lambda jobs: _by_prompt(jobs)["second"]["status"] == "done")
    assert _by_prompt(jobs)["first"]["status"] == "cancelled"
    assert _by_prompt(jobs)["first"]["image_ids"] == []


def test_clear_drops_queued_jobs_but_not_the_running_one(gated):
    client, gates, order, _ = gated
    client.post(QUEUE, json = {"prompt": "running"})
    client.post(QUEUE, json = {"prompt": "waiting"})
    _wait(client, lambda jobs: _by_prompt(jobs)["running"]["status"] == "running")
    jobs = client.delete(QUEUE).json()["jobs"]
    assert [job["prompt"] for job in jobs] == ["running"]
    _gate(gates, "running").set()
    _wait(client, lambda jobs: jobs and jobs[0]["status"] == "done")
    assert order == ["running"]


def test_the_queue_shows_the_users_words_not_a_tools_instruction(gated):
    client, gates, order, _ = gated
    client.post(QUEUE, json = {"prompt": "Replace the background", "saved_prompt": "Remove BG"})
    jobs = _wait(client, lambda jobs: jobs[0]["status"] == "running")
    assert jobs[0]["prompt"] == "Remove BG"
    _gate(gates, "Replace the background").set()
    _wait(client, lambda jobs: jobs[0]["status"] == "done")
    assert order == ["Replace the background"]


def test_a_model_swapped_in_after_queueing_fails_the_job(gated):
    client, gates, order, backend = gated
    real_status = backend.status
    client.post(QUEUE, json = {"prompt": "blocker"})
    client.post(QUEUE, json = {"prompt": "stale"})
    _wait(client, lambda jobs: _by_prompt(jobs)["blocker"]["status"] == "running")
    backend.status = lambda: {**real_status(), "repo_id": "unsloth/another-model"}
    _gate(gates, "blocker").set()
    jobs = _wait(client, lambda jobs: _by_prompt(jobs)["stale"]["status"] == "failed")
    assert "model changed" in _by_prompt(jobs)["stale"]["error"]
    assert order == ["blocker"]


def test_enqueue_refuses_with_nothing_loaded_or_a_connection(client, monkeypatch):
    monkeypatch.setattr(inference_routes, "_image_queue", None)
    refused = client.post(QUEUE, json = {"prompt": "x"})
    assert refused.status_code == 409 and "No diffusion model is loaded" in refused.json()["detail"]
    connection = client.post(QUEUE, json = {"prompt": "x", "provider_id": "p1", "model": "m"})
    assert connection.status_code == 400
    assert client.get(QUEUE).json() == {"jobs": []}


def test_unknown_job_is_a_404_and_a_running_job_cannot_move(gated):
    client, gates, order, _ = gated
    running = client.post(QUEUE, json = {"prompt": "a"}).json()["id"]
    _wait(client, lambda jobs: jobs[0]["status"] == "running")
    assert client.post(f"{QUEUE}/nope/cancel").status_code == 404
    assert client.post(f"{QUEUE}/{running}/move", json = {"index": 0}).status_code == 409
    assert client.post(f"{QUEUE}/{running}/move", json = {"index": -1}).status_code == 422
    _gate(gates, "a").set()
    _wait(client, lambda jobs: jobs[0]["status"] == "done")


def test_cancelling_a_queued_job_waiting_for_the_engine_leaves_the_render_ahead_alone(
    client, monkeypatch
):
    """A chat image holds the engine; Stop on the queued job behind it must not stop the chat image."""
    from core.inference.diffusion_families import DIFFUSION_CANCELLED_MSG
    from core.inference.generation_ticket import bind_generation_cancel
    from models.inference import DiffusionGenerateRequest

    monkeypatch.setattr(inference_routes, "_image_queue", None)
    backend = diffusion_module.get_diffusion_backend()
    real_generate = backend.generate
    slot = threading.Lock()
    active: list[threading.Event] = []
    chat_gate = threading.Event()
    ran: list[str] = []

    def generate(*, prompt = None, **kwargs):
        cancel = threading.Event()
        bind_generation_cancel(cancel)
        while True:
            if cancel.is_set():
                raise RuntimeError(DIFFUSION_CANCELLED_MSG)
            if slot.acquire(timeout = 0.02):
                break
        try:
            # Admission rechecks under the slot, as the engine does.
            if cancel.is_set():
                raise RuntimeError(DIFFUSION_CANCELLED_MSG)
            active.append(cancel)
            ran.append(prompt)
            while prompt == "chat" and not chat_gate.is_set():
                if cancel.is_set():
                    raise RuntimeError(DIFFUSION_CANCELLED_MSG)
                time.sleep(0.02)
            return real_generate(prompt = prompt, **kwargs)
        finally:
            active.pop()
            slot.release()

    def cancel_generate(**kwargs):
        # Like the engine: Stop reaches the generation holding the slot, not a waiter.
        if not active:
            return False
        active[-1].set()
        return True

    monkeypatch.setattr(backend, "generate", generate)
    monkeypatch.setattr(backend, "cancel_generate", cancel_generate)
    with client:
        assert (
            client.post(
                "/api/inference/images/load",
                json = {
                    "model_path": "unsloth/Z-Image-Turbo-GGUF",
                    "gguf_filename": "z-image-turbo-Q4_K_S.gguf",
                    "base_repo": "unsloth/Z-Image-base",
                },
            ).status_code
            == 200
        )
        chat = client.portal.start_task_soon(
            inference_routes._generate_diffusion_image_core,
            DiffusionGenerateRequest(prompt = "chat"),
        )
        deadline = time.monotonic() + 5
        while ran != ["chat"] and time.monotonic() < deadline:
            time.sleep(0.02)
        queued = client.post(QUEUE, json = {"prompt": "queued"}).json()["id"]
        _wait(client, lambda jobs: jobs[0]["status"] == "running")
        assert client.post(f"{QUEUE}/{queued}/cancel").status_code == 200
        chat_gate.set()
        assert len(chat.result(timeout = 10).images) == 1
        jobs = _wait(client, lambda jobs: jobs[0]["status"] in ("done", "failed", "cancelled"))
        assert ran == ["chat"]
        assert jobs[0]["status"] == "cancelled"


def test_a_queued_job_is_pinned_to_its_model_and_never_retries_on_a_replacement(
    client, monkeypatch
):
    """A swap between the queue's model check and the render must fail the job, not run it on the new model."""
    from core.inference.diffusion_families import DiffusionModelReplacedError, load_identity
    from fastapi import HTTPException
    from models.inference import DiffusionGenerateRequest

    backend = diffusion_module.get_diffusion_backend()
    real_generate = backend.generate
    seen: list = []
    queued_for = load_identity("unsloth/queued-model", None, None)

    def generate(*, expected_load = None, **kwargs):
        seen.append(expected_load)
        loaded = load_identity("unsloth/swapped-in", None, None)
        if expected_load is not None and expected_load != loaded:
            raise DiffusionModelReplacedError(expected_load, loaded)
        return real_generate(**kwargs)

    monkeypatch.setattr(backend, "generate", generate)
    with client:
        assert (
            client.post(
                "/api/inference/images/load",
                json = {
                    "model_path": "unsloth/Z-Image-Turbo-GGUF",
                    "gguf_filename": "z-image-turbo-Q4_K_S.gguf",
                    "base_repo": "unsloth/Z-Image-base",
                },
            ).status_code
            == 200
        )
        with pytest.raises(HTTPException) as refused:
            client.portal.call(
                inference_routes._generate_diffusion_image_core,
                DiffusionGenerateRequest(prompt = "p", steps = 4, guidance = 1.0),
                queued_for,
            )
        assert refused.value.status_code == 409
        assert isinstance(refused.value.__cause__, DiffusionModelReplacedError)
        assert seen == [queued_for]


def test_a_queued_job_waits_out_the_gap_between_two_direct_runs(client, monkeypatch):
    """Generate x2 sends two requests back to back; a job queued meanwhile runs after both."""
    monkeypatch.setattr(inference_routes, "_image_queue", None)
    backend = diffusion_module.get_diffusion_backend()
    real_generate = backend.generate
    order: list[str] = []

    def generate(*, prompt = None, **kwargs):
        order.append(prompt)
        if prompt == "direct-1":
            time.sleep(0.3)
        return real_generate(prompt = prompt, **kwargs)

    monkeypatch.setattr(backend, "generate", generate)
    with client:
        assert (
            client.post(
                "/api/inference/images/load",
                json = {
                    "model_path": "unsloth/Z-Image-Turbo-GGUF",
                    "gguf_filename": "z-image-turbo-Q4_K_S.gguf",
                    "base_repo": "unsloth/Z-Image-base",
                },
            ).status_code
            == 200
        )
        first = client.portal.start_task_soon(
            lambda: inference_routes.generate_diffusion_image(
                inference_routes.DiffusionGenerateRequest(prompt = "direct-1"), None
            )
        )
        deadline = time.monotonic() + 5
        while "direct-1" not in order and time.monotonic() < deadline:
            time.sleep(0.01)
        assert client.post(QUEUE, json = {"prompt": "queued"}).status_code == 200
        first.result(timeout = 10)
        time.sleep(0.3)
        assert (
            client.post("/api/inference/images/generate", json = {"prompt": "direct-2"}).status_code
            == 200
        )
        _wait(client, lambda jobs: jobs[0]["status"] == "done")
        assert order == ["direct-1", "direct-2", "queued"]


def test_another_quant_of_the_same_repo_fails_the_waiting_job(gated):
    client, gates, order, backend = gated
    real_status = backend.status
    client.post(QUEUE, json = {"prompt": "blocker"})
    client.post(QUEUE, json = {"prompt": "stale"})
    _wait(client, lambda jobs: _by_prompt(jobs)["blocker"]["status"] == "running")
    backend.status = lambda: {**real_status(), "gguf_filename": "z-image-turbo-Q8_0.gguf"}
    _gate(gates, "blocker").set()
    jobs = _wait(client, lambda jobs: _by_prompt(jobs)["stale"]["status"] == "failed")
    assert "model changed" in _by_prompt(jobs)["stale"]["error"]
    assert order == ["blocker"]


@pytest.mark.parametrize("at_queueing", [[], [{"id": "style", "weight": 1.0}]])
def test_a_waiting_job_keeps_the_loras_of_the_load_it_was_queued_on(
    gated, monkeypatch, at_queueing
):
    client, gates, order, backend = gated
    real_status, real_generate = backend.status, backend.generate
    specs, used = list(at_queueing), {}
    backend.status = lambda: {**real_status(), "supports_lora": True, "load_lora_specs": specs}

    def generate(
        *,
        prompt = None,
        loras = None,
        **kwargs,
    ):
        used[prompt] = [(str(i), float(w)) for i, w in loras or ()]
        return real_generate(prompt = prompt, **kwargs)

    monkeypatch.setattr(backend, "generate", generate)
    client.post(QUEUE, json = {"prompt": "blocker"})
    client.post(QUEUE, json = {"prompt": "waits"})
    _wait(client, lambda jobs: _by_prompt(jobs)["blocker"]["status"] == "running")
    specs[:] = [{"id": "style", "weight": 0.5}]
    for prompt in ("blocker", "waits"):
        _gate(gates, prompt).set()
    _wait(client, lambda jobs: _by_prompt(jobs)["waits"]["status"] in ("done", "failed"))
    assert used["waits"] == [(spec["id"], spec["weight"]) for spec in at_queueing]


def test_a_multi_run_generate_holds_the_queue_across_a_long_gap(client, monkeypatch):
    """Run 1 says another follows: a job queued meanwhile waits past the settle window for run 2."""
    monkeypatch.setattr(inference_routes, "_image_queue", None)
    monkeypatch.setattr(inference_routes, "_DIRECT_RUN_SETTLE_S", 0.2)
    backend = diffusion_module.get_diffusion_backend()
    real_generate = backend.generate
    order: list[str] = []

    def generate(*, prompt = None, **kwargs):
        order.append(prompt)
        if prompt == "direct-1":
            time.sleep(0.3)
        return real_generate(prompt = prompt, **kwargs)

    monkeypatch.setattr(backend, "generate", generate)
    with client:
        assert (
            client.post(
                "/api/inference/images/load",
                json = {
                    "model_path": "unsloth/Z-Image-Turbo-GGUF",
                    "gguf_filename": "z-image-turbo-Q4_K_S.gguf",
                    "base_repo": "unsloth/Z-Image-base",
                },
            ).status_code
            == 200
        )
        first = threading.Thread(
            target = client.post,
            args = ("/api/inference/images/generate",),
            kwargs = {"json": {"prompt": "direct-1"}, "headers": {"X-Unsloth-More-Runs": "1"}},
        )
        first.start()
        deadline = time.monotonic() + 5
        while "direct-1" not in order and time.monotonic() < deadline:
            time.sleep(0.01)
        assert client.post(QUEUE, json = {"prompt": "queued"}).status_code == 200
        first.join(10)
        # Far past the settle window, as behind a slow proxy.
        time.sleep(1.0)
        assert order == ["direct-1"]
        assert (
            client.post("/api/inference/images/generate", json = {"prompt": "direct-2"}).status_code
            == 200
        )
        _wait(client, lambda jobs: jobs[0]["status"] == "done")
        assert order == ["direct-1", "direct-2", "queued"]


@pytest.mark.parametrize(
    "closed", ["while it renders", "after it", "another page", "another account"]
)
def test_a_closed_page_only_gives_up_its_own_next_run(gated, monkeypatch, closed):
    """The queued job starts right after the run in flight, which still finishes, instead of after the full hold."""
    client, gates, order, _ = gated
    monkeypatch.setattr(inference_routes, "_direct_sequences", {})
    monkeypatch.setattr(inference_routes, "_ended_sequences", deque(maxlen = 256))
    monkeypatch.setattr(inference_routes, "_DIRECT_RUN_SETTLE_S", 0.2)

    def leave():
        page = "other" if closed == "another page" else "mine"
        with monkeypatch.context() as patch:
            if closed == "another account":
                patch.setattr(inference_routes, "current_account_id", lambda: "someone")
            reply = client.post(
                "/api/inference/images/generate/end-sequence",
                headers = {"X-Unsloth-Run-Sequence": page},
            )
        assert reply.status_code == 204

    replies = []
    run = threading.Thread(
        target = lambda: replies.append(
            client.post(
                "/api/inference/images/generate",
                json = {"prompt": "direct"},
                headers = {"X-Unsloth-Run-Sequence": "mine", "X-Unsloth-More-Runs": "1"},
            )
        )
    )
    run.start()
    deadline = time.monotonic() + 5
    while "direct" not in order and time.monotonic() < deadline:
        time.sleep(0.01)
    assert client.post(QUEUE, json = {"prompt": "queued"}).status_code == 200
    _gate(gates, "queued").set()
    if closed != "after it":
        leave()
    assert order == ["direct"]
    _gate(gates, "direct").set()
    run.join(10)
    assert replies[0].status_code == 200 and len(replies[0].json()["images"]) == 1
    if closed == "after it":
        assert inference_routes._sequence_held()
        leave()
    if closed.startswith("another"):
        time.sleep(1.0)
        assert order == ["direct"]
        return
    _wait(client, lambda jobs: jobs[0]["status"] == "done")
    assert order == ["direct", "queued"]


def test_a_failed_run_marked_more_runs_does_not_hold_the_queue(client, monkeypatch):
    monkeypatch.setattr(inference_routes, "_image_queue", None)
    monkeypatch.setattr(inference_routes, "_DIRECT_RUN_SETTLE_S", 0.2)
    backend = diffusion_module.get_diffusion_backend()
    real_generate = backend.generate
    order: list[str] = []
    started = threading.Event()

    def generate(*, prompt = None, **kwargs):
        order.append(prompt)
        if prompt == "direct-1":
            started.set()
            time.sleep(0.3)
            raise RuntimeError("boom")
        return real_generate(prompt = prompt, **kwargs)

    monkeypatch.setattr(backend, "generate", generate)
    with client:
        assert (
            client.post(
                "/api/inference/images/load",
                json = {
                    "model_path": "unsloth/Z-Image-Turbo-GGUF",
                    "gguf_filename": "z-image-turbo-Q4_K_S.gguf",
                    "base_repo": "unsloth/Z-Image-base",
                },
            ).status_code
            == 200
        )
        first = threading.Thread(
            target = client.post,
            args = ("/api/inference/images/generate",),
            kwargs = {"json": {"prompt": "direct-1"}, "headers": {"X-Unsloth-More-Runs": "1"}},
        )
        first.start()
        started.wait(5)
        assert client.post(QUEUE, json = {"prompt": "queued"}).status_code == 200
        first.join(10)
        _wait(client, lambda jobs: jobs[0]["status"] == "done", timeout = 5)
        assert order == ["direct-1", "queued"]


def test_a_checkpoint_pin_refuses_another_quant_at_engine_admission():
    from core.inference.diffusion_families import (
        DiffusionModelReplacedError,
        load_identity,
        pin_checkpoint,
        require_pinned_checkpoint,
    )

    loaded = load_identity("unsloth/Z-Image-Turbo-GGUF", "unsloth/Z-Image-base", "z-image")
    require_pinned_checkpoint(loaded, "z-image-turbo-Q8_0.gguf")  # no pin: any checkpoint
    with pin_checkpoint("z-image-turbo-Q4_K_S.gguf"):
        require_pinned_checkpoint(loaded, "z-image-turbo-Q4_K_S.gguf")
        with pytest.raises(DiffusionModelReplacedError):
            require_pinned_checkpoint(loaded, "z-image-turbo-Q8_0.gguf")
    # Every engine checks the pin beside its expected_load admission.
    for module in ("diffusion", "sd_cpp_backend", "mlx_diffusion_backend"):
        source = (
            Path(__file__).resolve().parents[1] / "core" / "inference" / f"{module}.py"
        ).read_text(encoding = "utf-8")
        assert "require_pinned_checkpoint(loaded_id, " in source, module


def test_stop_during_a_run_that_still_returns_does_not_hold_the_queue(client, monkeypatch):
    """A Detailer keeps its render on Stop, so the run returns; the page sends no next run."""
    monkeypatch.setattr(inference_routes, "_image_queue", None)
    monkeypatch.setattr(inference_routes, "_DIRECT_RUN_SETTLE_S", 0.2)
    backend = diffusion_module.get_diffusion_backend()
    real_generate = backend.generate
    order: list[str] = []
    started = threading.Event()
    release = threading.Event()

    def generate(*, prompt = None, **kwargs):
        order.append(prompt)
        if prompt == "direct-1":
            started.set()
            release.wait(5)
        return real_generate(prompt = prompt, **kwargs)

    monkeypatch.setattr(backend, "generate", generate)
    # The render keeps going and returns, as a Detailer pass does after Stop.
    monkeypatch.setattr(backend, "cancel_generate", lambda **kwargs: True)
    with client:
        assert (
            client.post(
                "/api/inference/images/load",
                json = {
                    "model_path": "unsloth/Z-Image-Turbo-GGUF",
                    "gguf_filename": "z-image-turbo-Q4_K_S.gguf",
                    "base_repo": "unsloth/Z-Image-base",
                },
            ).status_code
            == 200
        )
        first = threading.Thread(
            target = client.post,
            args = ("/api/inference/images/generate",),
            kwargs = {"json": {"prompt": "direct-1"}, "headers": {"X-Unsloth-More-Runs": "1"}},
        )
        first.start()
        started.wait(5)
        assert client.post(QUEUE, json = {"prompt": "queued"}).status_code == 200
        client.post("/api/inference/images/generate/cancel")
        release.set()
        first.join(10)
        _wait(client, lambda jobs: jobs[0]["status"] == "done", timeout = 5)
        assert order == ["direct-1", "queued"]


def test_a_refused_stop_leaves_another_accounts_sequence_hold(client, monkeypatch):
    monkeypatch.setattr(inference_routes, "_direct_sequences", {"a": time.monotonic() + 60})
    monkeypatch.setattr(inference_routes, "_direct_stops", 7)
    monkeypatch.setattr(
        inference_routes.account_access, "generation_is_foreign", lambda modality: True
    )
    with client:
        assert client.post("/api/inference/images/generate/cancel").json() == {"cancelled": False}
    assert inference_routes._direct_stops == 7
    assert inference_routes._sequence_held()


def test_a_running_queued_job_counts_as_inference_for_the_training_guards(gated):
    from core.inference import llama_keepwarm

    client, gates, order, _ = gated
    before = llama_keepwarm._inflight
    client.post(QUEUE, json = {"prompt": "busy"})
    _wait(client, lambda jobs: jobs[0]["status"] == "running")
    deadline = time.monotonic() + 5
    while order != ["busy"] and time.monotonic() < deadline:
        time.sleep(0.02)
    assert llama_keepwarm._inflight == before + 1
    _gate(gates, "busy").set()
    jobs = _wait(client, lambda jobs: jobs[0]["status"] == "done")
    assert llama_keepwarm._inflight == before
    assert isinstance(jobs[0]["seed_used"], int)


def test_a_job_waits_for_a_render_it_did_not_start(gated, monkeypatch):
    """A chat image holds the engine: the queued job stays queued, so its Stop never targets that render."""
    client, gates, order, backend = gated
    rendering = {"active": True}
    monkeypatch.setattr(inference_routes, "_engine_rendering", lambda: rendering["active"])
    client.post(QUEUE, json = {"prompt": "after-chat"})
    time.sleep(0.8)
    assert _jobs(client)[0]["status"] == "queued" and order == []
    rendering["active"] = False
    _gate(gates, "after-chat").set()
    _wait(client, lambda jobs: jobs[0]["status"] == "done")


def test_another_clients_run_does_not_release_a_sequence_hold(client, monkeypatch):
    """A1 says more follow; an unrelated B1 ends after it; the queued job still waits for A2."""
    monkeypatch.setattr(inference_routes, "_image_queue", None)
    monkeypatch.setattr(inference_routes, "_DIRECT_RUN_SETTLE_S", 0.2)
    monkeypatch.setattr(inference_routes, "_direct_sequences", {})
    backend = diffusion_module.get_diffusion_backend()
    real_generate = backend.generate
    order: list[str] = []
    started = threading.Event()

    def generate(*, prompt = None, **kwargs):
        order.append(prompt)
        if prompt == "a1":
            started.set()
            time.sleep(0.3)
        return real_generate(prompt = prompt, **kwargs)

    monkeypatch.setattr(backend, "generate", generate)
    generate_url = "/api/inference/images/generate"
    with client:
        assert (
            client.post(
                "/api/inference/images/load",
                json = {
                    "model_path": "unsloth/Z-Image-Turbo-GGUF",
                    "gguf_filename": "z-image-turbo-Q4_K_S.gguf",
                    "base_repo": "unsloth/Z-Image-base",
                },
            ).status_code
            == 200
        )
        first = threading.Thread(
            target = client.post,
            args = (generate_url,),
            kwargs = {
                "json": {"prompt": "a1"},
                "headers": {"X-Unsloth-Run-Sequence": "a", "X-Unsloth-More-Runs": "1"},
            },
        )
        first.start()
        started.wait(5)
        assert client.post(QUEUE, json = {"prompt": "queued"}).status_code == 200
        first.join(10)
        assert client.post(generate_url, json = {"prompt": "b1"}).status_code == 200
        time.sleep(0.8)
        assert order == ["a1", "b1"]
        assert (
            client.post(
                generate_url, json = {"prompt": "a2"}, headers = {"X-Unsloth-Run-Sequence": "a"}
            ).status_code
            == 200
        )
        _wait(client, lambda jobs: jobs[0]["status"] == "done")
        assert order == ["a1", "b1", "a2", "queued"]


def test_a_second_account_waits_for_one_picture_not_for_the_whole_queue(gated, monkeypatch):
    from models.inference import DiffusionGenerateRequest
    from utils.account_context import AccountContext, arun_as

    client, gates, order, _ = gated
    monkeypatch.setattr(inference_routes.account_access, "managed_account", lambda: False)
    monkeypatch.setattr(inference_routes.account_access, "require_live_account", lambda: None)
    mine = [f"mine-{i}" for i in range(10)]
    for prompt in mine:
        assert client.post(QUEUE, json = {"prompt": prompt}).status_code == 200
    deadline = time.monotonic() + 5
    while order != ["mine-0"] and time.monotonic() < deadline:
        time.sleep(0.02)
    other = AccountContext(account_id = "second", username = "second")

    async def enqueue():
        request = DiffusionGenerateRequest(prompt = "theirs")
        return await arun_as(other, inference_routes.enqueue_diffusion_image(request, "second"))

    job = client.portal.call(enqueue)
    assert job.status == "queued" and job.position == 0 and job.place == 1
    assert [j["place"] for j in _jobs(client) if j["status"] == "queued"] == [0, *range(2, 10)]
    for prompt in (*mine, "theirs"):
        _gate(gates, prompt).set()
    _wait(client, lambda jobs: all(j["status"] == "done" for j in jobs), timeout = 20)
    deadline = time.monotonic() + 5
    while "theirs" not in order and time.monotonic() < deadline:
        time.sleep(0.02)
    assert order.index("theirs") <= 2, order
    assert [p for p in order if p != "theirs"] == mine


GENERATE = "/api/inference/images/generate"


class _TwoAccounts:
    def __init__(self, client, monkeypatch):
        from utils.account_context import AccountContext

        for name, value in (
            ("_direct_sequences", {}),
            ("_ended_sequences", deque(maxlen = 256)),
            ("_xy_grid_stops", []),
            ("_DIRECT_RUN_SETTLE_S", 0.2),
        ):
            monkeypatch.setattr(inference_routes, name, value)
        access = inference_routes.account_access
        monkeypatch.setattr(access, "managed_account", lambda: False)
        monkeypatch.setattr(access, "require_live_account", lambda: None)
        self.client = client
        self.second = AccountContext(account_id = "second", username = "second")
        self.replies: dict[str, int] = {}

    def queue(self, prompt):
        from models.inference import DiffusionGenerateRequest
        from utils.account_context import arun_as

        async def enqueue():
            request = DiffusionGenerateRequest(prompt = prompt)
            return await arun_as(
                self.second, inference_routes.enqueue_diffusion_image(request, "second")
            )

        return self.client.portal.call(enqueue)

    def status(self, job):
        return inference_routes._image_queue.get("second", job.id).status

    def runs(self, prompts):
        def send():
            for index, prompt in enumerate(prompts):
                headers = {"X-Unsloth-Run-Sequence": "mine"}
                if index < len(prompts) - 1:
                    headers["X-Unsloth-More-Runs"] = "1"
                reply = self.client.post(GENERATE, json = {"prompt": prompt}, headers = headers)
                self.replies[prompt] = reply.status_code
                if reply.status_code != 200:
                    return

        thread = threading.Thread(target = send)
        thread.start()
        return thread


def _until(predicate, timeout = 8.0):
    deadline = time.monotonic() + timeout
    while not predicate() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert predicate()


def test_many_runs_of_one_account_let_another_accounts_queued_picture_in(gated, monkeypatch):
    client, gates, order, _ = gated
    two = _TwoAccounts(client, monkeypatch)
    runs = [f"run-{i}" for i in range(6)]
    for prompt in (*runs[1:], "theirs-0", "theirs-1"):
        _gate(gates, prompt).set()
    sending = two.runs(runs)
    _until(lambda: order == ["run-0"])
    jobs = [two.queue("theirs-0"), two.queue("theirs-1")]
    _gate(gates, "run-0").set()
    sending.join(20)
    _until(lambda: all(two.status(job) == "done" for job in jobs))
    assert order.index("theirs-0") <= 2 and order.index("theirs-1") <= 4, order
    assert [p for p in order if p.startswith("run")] == runs
    assert two.replies == dict.fromkeys(runs, 200)
    assert order.index("theirs-1") - order.index("theirs-0") == 2


def test_an_accounts_own_queue_still_waits_for_all_of_its_runs(gated, monkeypatch):
    client, gates, order, _ = gated
    two = _TwoAccounts(client, monkeypatch)
    runs = ["run-0", "run-1", "run-2"]
    for prompt in (*runs[1:], "own", "theirs"):
        _gate(gates, prompt).set()
    sending = two.runs(runs)
    _until(lambda: order == ["run-0"])
    assert client.post(QUEUE, json = {"prompt": "own"}).status_code == 200
    two.queue("theirs")
    _gate(gates, "run-0").set()
    sending.join(20)
    _until(lambda: len(order) == 5)
    assert order.index("own") > order.index("run-2") and order.index("theirs") <= 2, order


def test_stop_ends_a_run_that_waits_for_its_turn_and_leaves_the_other_picture(gated, monkeypatch):
    client, gates, order, _ = gated
    two = _TwoAccounts(client, monkeypatch)
    for prompt in ("run-0", "run-1"):
        _gate(gates, prompt).set()
    hold = threading.Event()
    real = inference_routes._run_queued_image_job

    async def slow_start(job):
        while not hold.is_set():
            await inference_routes.asyncio.sleep(0.02)
        return await real(job)

    monkeypatch.setattr(inference_routes, "_run_queued_image_job", slow_start)
    _gate(gates, "run-0").clear()
    sending = two.runs(["run-0", "run-1", "run-2"])
    _until(lambda: order == ["run-0"])
    job = two.queue("theirs")
    _gate(gates, "run-0").set()
    _until(lambda: two.status(job) == "running" and inference_routes._xy_grid_stops)
    assert client.post(f"{GENERATE}/cancel").json() == {"cancelled": True}
    sending.join(10)
    assert two.replies["run-2"] == 409 and "run-2" not in order
    assert not inference_routes._direct_sequences and not inference_routes._xy_grid_stops
    _gate(gates, "theirs").set()
    hold.set()
    _until(lambda: two.status(job) in ("done", "failed", "cancelled"))
    assert order == ["run-0", "run-1", "theirs"]


def test_a_removed_job_or_a_deleted_account_releases_the_run_that_waits_for_it(gated, monkeypatch):
    client, gates, order, _ = gated
    two = _TwoAccounts(client, monkeypatch)
    busy = {"on": True}
    job = None
    monkeypatch.setattr(inference_routes, "_engine_rendering", lambda: busy["on"])
    for way in ("remove", "delete"):
        runs = [f"{way}-0", f"{way}-1"]
        for prompt in runs:
            _gate(gates, prompt).set()
        queue = inference_routes._get_image_queue()
        job = two.queue(f"theirs-{way}")
        account = inference_routes.current_account_id()
        client.portal.call(lambda: queue.direct_started(account))
        sending = two.runs(runs)
        _until(lambda: inference_routes._xy_grid_stops)
        time.sleep(0.3)
        assert runs[0] not in order
        if way == "remove":
            client.portal.call(lambda: queue.cancel("second", job.id))
        else:
            inference_routes.retire_account_image_jobs("second")
        sending.join(10)
        assert two.replies[runs[0]] == two.replies[runs[1]] == 200


def test_the_switch_also_restores_the_hold_of_many_runs(gated, monkeypatch):
    monkeypatch.setenv("UNSLOTH_IMAGE_QUEUE_TURNS", "0")
    client, gates, order, _ = gated
    two = _TwoAccounts(client, monkeypatch)
    runs = ["run-0", "run-1", "run-2"]
    for prompt in (*runs[1:], "theirs"):
        _gate(gates, prompt).set()
    sending = two.runs(runs)
    _until(lambda: order == ["run-0"])
    two.queue("theirs")
    _gate(gates, "run-0").set()
    sending.join(20)
    _until(lambda: len(order) == 4)
    assert order == [*runs, "theirs"]


def test_a_run_that_waited_starts_only_when_the_other_picture_is_finished(gated, monkeypatch):
    """Beside another account's picture its prompt would not be enhanced (FLUX.3, MiniMax-H3-Image)."""
    client, gates, order, _ = gated
    two = _TwoAccounts(client, monkeypatch)
    access = inference_routes.account_access
    real = inference_routes._enhance_generate_prompts
    beside: dict[str, int] = {}

    async def enhance(
        backend,
        request,
        probe = None,
    ):
        beside[request.prompt] = access.foreign_media_generations(access.current_account_id())
        return await real(backend, request, probe)

    monkeypatch.setattr(inference_routes, "_enhance_generate_prompts", enhance)
    monkeypatch.setattr(
        inference_routes,
        "_engine_rendering",
        lambda: "theirs" in order and not _gate(gates, "theirs").is_set(),
    )
    runs = ["run-0", "run-1", "run-2"]
    for prompt in runs[1:]:
        _gate(gates, prompt).set()
    sending = two.runs(runs)
    _until(lambda: order == ["run-0"])
    job = two.queue("theirs")
    _gate(gates, "run-0").set()
    _until(lambda: "theirs" in order)
    time.sleep(0.8)
    _gate(gates, "theirs").set()
    sending.join(10)
    _until(lambda: two.status(job) == "done")
    assert two.replies == dict.fromkeys(runs, 200)
    assert beside == dict.fromkeys([*runs, "theirs"], 0)


def test_a_run_refused_after_its_wait_does_not_hold_its_accounts_queue(gated, monkeypatch):
    client, gates, order, _ = gated
    two = _TwoAccounts(client, monkeypatch)
    busy = {"on": True}
    monkeypatch.setattr(inference_routes, "_engine_rendering", lambda: busy["on"])
    queue = inference_routes._get_image_queue()
    job = two.queue("theirs")
    account = inference_routes.current_account_id()
    client.portal.call(lambda: queue.direct_started(account))
    sending = two.runs(["run"])
    _until(lambda: inference_routes._direct_sequences)
    monkeypatch.setattr(inference_routes, "_image_load_in_flight", lambda: True)
    client.portal.call(lambda: queue.cancel("second", job.id))
    sending.join(10)
    assert two.replies["run"] == 409 and not order
    assert not inference_routes._direct_sequences
    busy["on"] = False


def test_a_run_that_comes_after_the_other_picture_started_waits_for_its_end(gated, monkeypatch):
    client, gates, order, _ = gated
    two = _TwoAccounts(client, monkeypatch)
    job = two.queue("theirs")
    _until(lambda: order == ["theirs"])
    sending = two.runs(["run"])
    _gate(gates, "run").set()
    _until(lambda: inference_routes._xy_grid_stops)
    time.sleep(0.4)
    assert inference_routes._direct_image_runs == 0
    _gate(gates, "theirs").set()
    sending.join(10)
    assert two.replies == {"run": 200} and two.status(job) == "done"


def test_an_accounts_own_running_job_does_not_make_its_run_wait(gated, monkeypatch):
    client, gates, order, _ = gated
    two = _TwoAccounts(client, monkeypatch)
    assert client.post(QUEUE, json = {"prompt": "own"}).status_code == 200
    _until(lambda: order == ["own"])
    sending = two.runs(["run"])
    _until(lambda: inference_routes._direct_image_runs == 1)
    assert not inference_routes._xy_grid_stops
    _gate(gates, "run").set()
    _gate(gates, "own").set()
    sending.join(10)
    assert two.replies == {"run": 200}


def test_no_picture_starts_while_an_admitted_run_still_checks_the_load(gated, monkeypatch):
    client, gates, order, _ = gated
    two = _TwoAccounts(client, monkeypatch)
    checking, go = threading.Event(), threading.Event()

    def load_in_flight():
        checking.set()
        go.wait(10)
        return False

    monkeypatch.setattr(inference_routes, "_image_load_in_flight", load_in_flight)
    inference_routes._get_image_queue()
    for prompt in ("run", "theirs"):
        _gate(gates, prompt).set()
    sending = two.runs(["run"])
    assert checking.wait(5)
    job = two.queue("theirs")
    time.sleep(0.8)
    early = list(order)
    go.set()
    sending.join(10)
    _until(lambda: two.status(job) == "done")
    assert not early and two.replies == {"run": 200}
    assert order == ["run", "theirs"] and not inference_routes._direct_sequences


@pytest.mark.parametrize("status", ["queued", "running"])
def test_a_job_that_no_worker_will_finish_does_not_hold_a_run(gated, monkeypatch, status):
    from core.inference.image_queue import ImageJob

    client, gates, order, _ = gated
    two = _TwoAccounts(client, monkeypatch)
    _gate(gates, "run").set()
    queue = inference_routes._get_image_queue()
    client.portal.call(lambda: queue.direct_started(inference_routes.current_account_id()))
    queue._turns._turn["second"] = -1
    left = ImageJob(id = "left", account_id = "second", account = None, request = None, status = status)
    queue._jobs.append(left)
    sending = two.runs(["run"])
    sending.join(5)
    stuck = sending.is_alive()
    queue._jobs.clear()
    sending.join(5)
    assert not stuck and two.replies == {"run": 200}


def _names(backend, **model):
    real = type(backend).status
    named = {
        "repo_id": "unsloth/Z-Image-Turbo-GGUF",
        "gguf_filename": "z-image-turbo-Q4_K_S.gguf",
        **model,
    }
    backend.status = lambda: {**real(backend), **named}


def test_a_page_that_shows_another_model_gets_no_picture_of_it(gated):
    client, gates, order, backend = gated
    _names(backend)
    shown = client.get("/api/inference/images/status").json()["model_ref"]
    assert shown == "unsloth/Z-Image-Turbo-GGUF:z-image-turbo-Q4_K_S.gguf"
    for prompt in ("direct", "queued", "after", "without"):
        _gate(gates, prompt).set()
    _names(backend, gguf_filename = "z-image-turbo-Q8_0.gguf")
    ask = {"params": {"expect_model": shown}}
    for path, prompt in ((GENERATE, "direct"), (QUEUE, "queued")):
        refused = client.post(path, json = {"prompt": prompt}, **ask)
        assert refused.status_code == 409 and "The image model changed" in refused.json()["detail"]
    assert order == [] and _jobs(client) == []
    # Without the parameter nothing changes, and the page may ask again once it shows the new model.
    assert client.post(GENERATE, json = {"prompt": "without"}).status_code == 200
    now = client.get("/api/inference/images/status").json()["model_ref"]
    assert now != shown
    _names(backend)
    assert client.post(GENERATE, json = {"prompt": "after"}, **ask).status_code == 200
    assert client.post(QUEUE, json = {"prompt": "queued"}, **ask).status_code == 200
    _wait(client, lambda jobs: jobs and jobs[0]["status"] == "done")
    assert order == ["without", "after", "queued"]


def test_a_model_swapped_in_while_the_prompt_is_enhanced_is_refused(gated, monkeypatch):
    client, gates, order, backend = gated
    _names(backend)
    shown = client.get("/api/inference/images/status").json()["model_ref"]
    enhance = inference_routes._enhance_generate_prompts

    async def swapped(*args, **kwargs):
        _names(backend, repo_id = "unsloth/another-model")
        return await enhance(*args, **kwargs)

    seen = {}
    monkeypatch.setattr(inference_routes, "_enhance_generate_prompts", swapped)

    def generate(**kwargs):
        seen.update(kwargs)
        raise ValueError("seen")

    monkeypatch.setattr(backend, "generate", generate)
    client.post(GENERATE, json = {"prompt": "x"}, params = {"expect_model": shown})
    # The engine compares this with what it holds under its own lock.
    assert seen["expected_load"].repo_id == "unsloth/Z-Image-Turbo-GGUF"


def test_every_cell_of_a_grid_is_held_to_the_model_that_was_checked(gated, monkeypatch):
    client, gates, order, backend = gated
    _names(backend)
    shown = client.get("/api/inference/images/status").json()["model_ref"]
    seen = []

    def generate(**kwargs):
        from core.inference.diffusion_families import _pinned_checkpoint
        seen.append((kwargs["expected_load"].repo_id, _pinned_checkpoint.get()))
        raise ValueError("seen")

    monkeypatch.setattr(backend, "generate", generate)
    run = inference_routes._generate_diffusion_image_run

    async def swapped(*args, **kwargs):
        _names(backend, repo_id = "unsloth/another-model")
        return await run(*args, **kwargs)

    monkeypatch.setattr(inference_routes, "_generate_diffusion_image_run", swapped)
    grid = {"x": {"field": "seed", "values": [1, 2]}}
    client.post(GENERATE, json = {"prompt": "x", "xy": grid}, params = {"expect_model": shown})
    assert seen == [("unsloth/Z-Image-Turbo-GGUF", ("z-image-turbo-Q4_K_S.gguf",))]


def test_with_nothing_loaded_the_page_reads_that_and_not_a_changed_model(client, monkeypatch):
    monkeypatch.setattr(inference_routes, "_image_queue", None)
    assert client.get("/api/inference/images/status").json()["model_ref"] is None
    for path in (GENERATE, QUEUE):
        refused = client.post(path, json = {"prompt": "x"}, params = {"expect_model": "a:b"})
        assert refused.status_code == 409 and "changed" not in refused.json()["detail"]
