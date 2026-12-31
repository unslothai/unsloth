# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""The Train page needs only a run's config: the metric histories of a long run stay on the server."""

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from routes import training_history as history
from storage import studio_db

STEPS = 300


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setenv("UNSLOTH_STUDIO_PROJECTS_HOME", str(tmp_path / "Projects"))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    studio_db.create_run(
        id = "run-1",
        model_name = "org/m",
        dataset_name = "d",
        config_json = json.dumps({"model_name": "org/m", "learning_rate": 2e-4}),
        started_at = "2026-01-01T00:00:00+00:00",
        total_steps = STEPS,
    )
    studio_db.insert_metrics_batch(
        "run-1",
        [
            {
                "step": step,
                "loss": 1 / step,
                "learning_rate": 2e-4,
                "grad_norm": 0.5,
                "eval_loss": None,
                "epoch": step / STEPS,
                "num_tokens": step * 100,
                "elapsed_seconds": float(step),
            }
            for step in range(1, STEPS + 1)
        ],
    )
    app = FastAPI()
    app.include_router(history.router)
    app.dependency_overrides[history.get_current_subject] = lambda: "tester"
    app.dependency_overrides[history.authenticated_without_credential] = lambda: False
    app.dependency_overrides[history.authenticated_via_api_key] = lambda: False
    yield TestClient(app)
    studio_db.close_wal_keeper()


def test_a_caller_that_does_not_ask_still_gets_every_step(client):
    body = client.get("/runs/run-1").json()
    assert body["metrics"]["step_history"] == list(range(1, STEPS + 1))
    assert len(body["metrics"]["loss_history"]) == STEPS
    assert body["metrics"]["final_num_tokens"] == STEPS * 100
    assert client.get("/runs/run-1", params = {"include_metrics": "true"}).json() == body


def test_without_metrics_the_run_and_config_are_the_same_and_no_step_is_read(client, monkeypatch):
    body = client.get("/runs/run-1").json()

    def read(run_id):
        raise AssertionError("the metric histories were read")

    monkeypatch.setattr(history, "get_run_metrics", read)
    short = client.get("/runs/run-1", params = {"include_metrics": "false"}).json()
    assert short["run"] == body["run"]
    assert short["config"] == body["config"]
    assert short["metrics"].keys() == body["metrics"].keys()
    assert not any(short["metrics"].values())


def test_the_run_list_takes_at_most_200_at_once(client):
    """history-api.ts reads a longer list in pages of this size."""
    assert client.get("/runs", params = {"limit": 200}).status_code == 200
    assert client.get("/runs", params = {"limit": 201}).status_code == 422
