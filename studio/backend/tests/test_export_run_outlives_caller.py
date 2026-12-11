# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

# POST /api/export/run sequences load, export and cleanup on the server, so the page that asked
# for the export can reload or close without the export stopping after the load.

from __future__ import annotations

import asyncio
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

import models
from auth.authentication import allow_ambient_hf_token, get_current_subject
from core.export import orchestrator as orchestrator_module
from routes import export as export_routes

CHECKPOINT = "/outputs/run-a/checkpoint-30"


class Worker:
    pid = 4242

    def __init__(self, orch):
        self.orch = orch
        self.asked = []
        self.sent = []
        self.alive = False
        self.failures = {}
        self.held = None
        self.holding = threading.Event()
        self.release = threading.Event()
        self.after_op = None

    def spawn(self, config):
        self.alive = True
        self.orch._proc = self
        self.asked.append(("load", config["checkpoint_path"]))

    def send(self, cmd):
        self.asked.append((cmd["type"], cmd.get("export_type")))
        self.sent.append(cmd)

    def wait(
        self,
        expected,
        timeout = None,
        max_wait = None,
    ):
        if expected == self.held:
            self.holding.set()
            while not self.release.wait(0.01):
                if not self.alive:
                    break
        if not self.alive:
            raise RuntimeError("Export subprocess crashed during wait")
        if expected in self.failures:
            return {"success": False, "message": self.failures[expected]}
        if expected == "loaded":
            return {"success": True, "checkpoint": CHECKPOINT, "message": "Loaded"}
        if expected == "cleanup_done":
            return {"success": True}
        return {"success": True, "message": "Exported", "output_path": f"exports/{expected}"}

    def shutdown(self, timeout = None):
        self.alive = False
        self.orch._proc = None
        return True

    def is_alive(self):
        return self.alive

    def terminate(self):
        self.alive = False

    def join(self, timeout = None):
        pass

    def exports(self):
        return [kind for step, kind in self.asked if step == "export"]

    def freed(self):
        return ("cleanup", None) in self.asked


@pytest.fixture
def studio(monkeypatch):
    orch = orchestrator_module.ExportOrchestrator()
    worker = Worker(orch)
    monkeypatch.setattr(orch, "_spawn_subprocess", worker.spawn)
    monkeypatch.setattr(orch, "_send_cmd", worker.send)
    monkeypatch.setattr(orch, "_wait_response", worker.wait)
    monkeypatch.setattr(orch, "_shutdown_subprocess", worker.shutdown)
    monkeypatch.setattr(orchestrator_module, "_sweep_reap_staging_of", lambda pid: None)
    end_op = orch._end_op

    def end_op_then():
        end_op()
        if worker.after_op is not None:
            hook, worker.after_op = worker.after_op, None
            hook()

    monkeypatch.setattr(orch, "_end_op", end_op_then)
    monkeypatch.setattr("utils.hardware.gpu_ids_with_torch_kernels", lambda: None)
    monkeypatch.setattr(
        "utils.hardware.get_device", lambda: type("Device", (), {"value": "cuda"})()
    )

    async def supported(*_args, **_kwargs):
        pass

    monkeypatch.setattr(export_routes, "_ensure_export_supported", supported)
    monkeypatch.setattr(export_routes, "get_export_backend", lambda: orch)
    monkeypatch.setattr(export_routes, "_export_run_lock", asyncio.Lock())
    monkeypatch.setattr(
        export_routes, "_export_details", lambda path, **_kwargs: {"output_path": path}
    )
    app = FastAPI()
    app.include_router(export_routes.router, prefix = "/api/export")
    app.dependency_overrides[get_current_subject] = lambda: "alice"
    app.dependency_overrides[allow_ambient_hf_token] = lambda: True
    with TestClient(app) as client:
        yield client, worker, orch
    worker.release.set()
    orch._proc = None


EXPORTS = {
    "merged": {
        "merged": [
            {"save_directory": "out", "format_type": "16-bit (FP16)"},
            {"save_directory": "out", "compressed_method": "fp8"},
        ]
    },
    "gguf": {"gguf": {"save_directory": "out", "quantization_method": ["q4_k_m", "q8_0"]}},
    "lora": {"lora": {"save_directory": "out"}},
}


def run_body(
    kind = "merged",
    run_id = "run-1",
    **extra,
):
    return {"op_id": run_id, "load": {"checkpoint_path": CHECKPOINT}, **EXPORTS[kind], **extra}


def status(client):
    response = client.get("/api/export/status")
    assert response.status_code == 200, response.text
    return response.json()


def start_in_background(client, body):
    pool = ThreadPoolExecutor(max_workers = 1)
    future = pool.submit(client.post, "/api/export/run", json = body)
    pool.shutdown(wait = False)
    return future


@pytest.mark.parametrize("kind", ["merged", "gguf", "lora"])
def test_one_call_loads_exports_and_frees_the_worker(studio, kind):
    client, worker, orch = studio
    assert status(client)["run"] is None

    response = client.post("/api/export/run", json = run_body(kind, summary = {"method": kind}))

    assert response.status_code == 200, response.text
    expected = ["merged", "merged"] if kind == "merged" else [kind]
    assert worker.asked == [
        ("load", CHECKPOINT),
        *[("export", name) for name in expected],
        ("cleanup", None),
    ]
    run = response.json()
    assert run["phase"] == "success" and run["steps_done"] == run["steps_total"] == len(expected)
    assert run["outputs"] == [{"output_path": f"exports/export_{name}_done"} for name in expected]
    assert run["summary"] == {"method": kind}
    after = status(client)
    assert after["run"] == run
    assert after["is_export_active"] is False and after["current_checkpoint"] is None
    assert orch.is_worker_alive() is False


def test_the_run_finishes_after_its_request_is_dropped_during_the_load(studio):
    _client, worker, orch = studio
    worker.held = "loaded"
    request = models.ExportRunRequest(**run_body("merged"))

    async def page_goes_away_mid_load():
        call = asyncio.create_task(export_routes.run_export(request, "alice", True))
        while not worker.holding.is_set():
            await asyncio.sleep(0.01)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        assert orch.get_run()["phase"] == "loading"
        worker.release.set()
        while orch.get_run()["phase"] in ("loading", "exporting"):
            await asyncio.sleep(0.01)

    asyncio.run(page_goes_away_mid_load())

    assert worker.exports() == ["merged", "merged"]
    assert worker.freed()
    assert orch.get_run()["phase"] == "success"
    assert orch.is_worker_alive() is False and orch.current_checkpoint is None


@pytest.mark.parametrize(
    "held, phase, done", [("loaded", "loading", 0), ("export_gguf_done", "exporting", 0)]
)
def test_status_reports_the_run_while_it_goes(studio, held, phase, done):
    client, worker, _orch = studio
    worker.held = held
    call = start_in_background(client, run_body("gguf", summary = {"baseModelName": "base"}))
    assert worker.holding.wait(10)

    during = status(client)
    assert during["is_export_active"] is True
    assert during["run"] == {
        "id": "run-1",
        "phase": phase,
        "steps_done": done,
        "steps_total": 1,
        "outputs": [],
        "error": None,
        "summary": {"baseModelName": "base"},
    }

    worker.release.set()
    assert call.result(10).status_code == 200
    assert status(client)["run"]["phase"] == "success"


@pytest.mark.parametrize(
    "failing, message, exported",
    [
        ("loaded", "Checkpoint not found", []),
        ("export_merged_done", "[Errno 13] Permission denied: '/proc/out'", ["merged"]),
    ],
)
def test_a_failed_step_reports_its_error_and_still_frees_the_worker(
    studio, failing, message, exported
):
    client, worker, orch = studio
    worker.failures[failing] = message

    response = client.post("/api/export/run", json = run_body("merged"))

    assert response.status_code == 400
    assert response.json()["detail"] == message
    assert worker.exports() == exported
    run = status(client)["run"]
    assert run["phase"] == "error" and run["error"] == message
    assert worker.freed()
    assert orch.is_worker_alive() is False and orch.current_checkpoint is None


def test_cancelling_with_the_run_id_stops_it_mid_load(studio):
    client, worker, orch = studio
    worker.held = "loaded"
    call = start_in_background(client, run_body("merged"))
    assert worker.holding.wait(10)

    cancel = client.post("/api/export/cancel", json = {"expected_op_id": "run-1"})

    assert cancel.json()["message"] == "Export cancelled"
    assert call.result(10).status_code == 400
    assert worker.exports() == []
    assert status(client)["run"]["phase"] == "cancelled"
    assert orch.is_worker_alive() is False


def test_a_cancel_between_two_exports_stops_the_run_before_the_second(studio):
    client, worker, orch = studio
    worker.held = "export_merged_done"
    call = start_in_background(client, run_body("merged"))
    assert worker.holding.wait(10)
    worker.after_op = lambda: orch.cancel_export(expected_op_id = "run-1")
    worker.release.set()

    assert call.result(10).json()["detail"] == orchestrator_module.OP_CANCELLED
    assert worker.exports() == ["merged"]
    run = status(client)["run"]
    assert run["phase"] == "cancelled" and run["steps_done"] == 1
    assert worker.freed()


def test_a_run_cancelled_before_it_starts_loads_nothing(studio):
    client, worker, _orch = studio
    client.post("/api/export/cancel", json = {"expected_op_id": "run-1"})

    response = client.post("/api/export/run", json = run_body("lora"))

    assert response.status_code == 400
    assert worker.asked == []
    assert status(client)["run"]["phase"] == "cancelled"


def test_a_second_run_waits_for_the_first_and_then_runs(studio):
    client, worker, _orch = studio
    worker.held = "export_lora_done"
    first = start_in_background(client, run_body("lora"))
    assert worker.holding.wait(10)

    second = start_in_background(client, run_body("gguf", run_id = "run-2"))
    time.sleep(0.3)
    assert not second.done()
    assert status(client)["run"]["id"] == "run-1"
    assert worker.exports() == ["lora"]

    worker.held = None
    worker.release.set()
    assert first.result(10).json()["id"] == "run-1"
    assert second.result(10).json()["phase"] == "success"
    assert worker.asked == [
        ("load", CHECKPOINT),
        ("export", "lora"),
        ("cleanup", None),
        ("load", CHECKPOINT),
        ("export", "gguf"),
        ("cleanup", None),
    ]
    assert status(client)["run"]["id"] == "run-2"


def test_a_finished_run_is_found_by_id_after_a_queued_run_starts(studio):
    client, worker, _orch = studio
    worker.held = "export_lora_done"
    first = start_in_background(client, run_body("lora"))
    assert worker.holding.wait(10)
    second = start_in_background(client, run_body("gguf", run_id = "run-2"))
    time.sleep(0.3)
    worker.held = None
    worker.release.set()
    assert first.result(10).status_code == 200
    assert second.result(10).status_code == 200

    assert status(client)["run"]["id"] == "run-2"
    found = client.get("/api/export/status", params = {"run_id": "run-1"}).json()["run"]
    assert found["id"] == "run-1" and found["phase"] == "success"
    assert found["outputs"] == [{"output_path": "exports/export_lora_done"}]
    unknown = client.get("/api/export/status", params = {"run_id": "gone"}).json()["run"]
    assert unknown["id"] == "run-2"


def test_a_run_whose_checkpoint_was_replaced_leaves_the_new_one_loaded(studio):
    client, worker, orch = studio
    worker.held = "loaded"
    call = start_in_background(client, run_body("gguf"))
    assert worker.holding.wait(10)
    worker.after_op = lambda: setattr(orch, "current_checkpoint", "/outputs/run-b")
    worker.release.set()

    assert call.result(10).json()["detail"] == orchestrator_module.CHECKPOINT_CHANGED
    assert worker.exports() == []
    assert not worker.freed() and orch.is_worker_alive()
    assert status(client)["run"]["phase"] == "error"
    assert status(client)["current_checkpoint"] == "/outputs/run-b"


def test_a_hub_push_run_carries_its_repo_and_token_to_the_export(studio):
    client, worker, _orch = studio
    hub = {
        "save_directory": "out",
        "push_to_hub": True,
        "repo_id": "org/model",
        "private": True,
        "hf_token": "hf_write",
    }
    body = {
        "op_id": "run-1",
        "load": {"checkpoint_path": CHECKPOINT, "hf_token": "hf_load"},
        "lora": hub,
    }

    assert client.post("/api/export/run", json = body).status_code == 200
    export = next(cmd for cmd in worker.sent if cmd["type"] == "export")
    assert export["export_type"] == "lora"
    assert {key: export[key] for key in hub} == hub

    worker.failures["export_gguf_done"] = "401 Unauthorized: invalid token"
    failed = client.post("/api/export/run", json = run_body("gguf", run_id = "run-2"))
    assert failed.status_code == 400 and "401 Unauthorized" in failed.json()["detail"]
    assert status(client)["run"]["error"] == "401 Unauthorized: invalid token"


def test_another_accounts_run_is_neither_shown_nor_queued_behind(studio, monkeypatch):
    from core.training import account_jobs
    from utils.account_context import AccountContext, arun_as, run_as

    _client, worker, orch = studio
    monkeypatch.setattr(account_jobs, "_has_managed_accounts", lambda: True)
    alice = AccountContext("alice-run-account", "alice")
    bob = AccountContext("bob-run-account", "bob")
    request = models.ExportRunRequest(**run_body("lora", run_id = "run-2"))

    async def bob_asks_while_alice_exports():
        async with export_routes._export_run_lock:
            run = run_as(alice, orch.start_run, "run-1", 1, {"baseModelName": "alice/model"})
            assert run_as(alice, orch.get_run) is run
            assert run_as(bob, orch.get_run) is None
            with pytest.raises(HTTPException) as busy:
                await arun_as(bob, export_routes.run_export(request, "bob", True))
            assert busy.value.status_code == 409
            run["phase"] = "success"

    asyncio.run(bob_asks_while_alice_exports())
    assert worker.asked == []
    assert run_as(bob, orch.get_run) is None
    assert run_as(bob, orch.start_run, "run-2", 1, None)["id"] == "run-2"
    assert run_as(alice, orch.get_run) is None


def test_a_run_with_nothing_to_export_is_refused_before_loading(studio):
    client, worker, _orch = studio
    response = client.post(
        "/api/export/run", json = {"op_id": "run-1", "load": {"checkpoint_path": CHECKPOINT}}
    )
    assert response.status_code == 400
    assert worker.asked == [] and status(client)["run"] is None


def test_the_step_by_step_calls_still_work_beside_a_finished_run(studio):
    client, worker, _orch = studio
    assert client.post("/api/export/run", json = run_body("lora")).status_code == 200
    worker.asked.clear()

    load = client.post("/api/export/load-checkpoint", json = {"checkpoint_path": CHECKPOINT})
    export = client.post(
        "/api/export/export/lora", json = {"save_directory": "out", "expected_checkpoint": CHECKPOINT}
    )
    assert load.status_code == 200 and export.status_code == 200
    loaded = status(client)
    assert loaded["current_checkpoint"] == CHECKPOINT and loaded["last_op_kind"] == "export_lora"
    assert loaded["run"]["id"] == "run-1" and loaded["run"]["phase"] == "success"
    assert client.post("/api/export/cleanup").status_code == 200
    assert worker.asked == [("load", CHECKPOINT), ("export", "lora"), ("cleanup", None)]
