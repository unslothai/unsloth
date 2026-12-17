# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""GRPO / RL metrics persist in the run database, so a finished run's history view keeps its RL charts."""

from __future__ import annotations

import asyncio
import json
import math
import os
import sqlite3
import sys

import pytest

_BACKEND = os.path.join(os.path.dirname(__file__), "..")
if _BACKEND not in sys.path:
    sys.path.insert(0, _BACKEND)

import core.training.training as tr
from core.training.training import TrainingBackend
from models.training import TrainingRunMetrics
from storage import studio_db


@pytest.fixture
def db(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    studio_db.create_run(
        id = "run-rl",
        model_name = "unsloth/test-model",
        dataset_name = "openai/gsm8k",
        config_json = "{}",
        started_at = "2026-01-01T00:00:00Z",
        total_steps = 4,
    )
    return studio_db


def _rl(reward, kl = 0.0):
    return {
        "reward": reward,
        "reward_std": 0.1,
        "kl": kl,
        "completion_length": 64.0,
        "rewards": {"exact_match": reward, "xml_format": 0.5},
    }


def test_rl_metrics_round_trip_as_rl_history(db):
    db.insert_metrics_batch(
        "run-rl",
        [
            {"step": 1, "loss": 0.1, "learning_rate": 5e-6, "rl_metrics": _rl(0.25, 0.01)},
            {"step": 2, "loss": 0.2, "learning_rate": 5e-6, "rl_metrics": _rl(0.5, 0.02)},
        ],
    )
    metrics = db.get_run_metrics("run-rl")
    assert metrics["rl_history"] == [
        {"step": 1, **_rl(0.25, 0.01)},
        {"step": 2, **_rl(0.5, 0.02)},
    ]
    # The API model accepts it as is.
    assert TrainingRunMetrics(**metrics).rl_history[1]["reward"] == 0.5


def test_sft_rows_have_no_rl_history(db):
    db.insert_metrics_batch("run-rl", [{"step": 1, "loss": 1.0}, {"step": 2, "loss": 0.9}])
    metrics = db.get_run_metrics("run-rl")
    assert metrics["rl_history"] == []
    assert metrics["loss_history"] == [1.0, 0.9]


def test_non_finite_and_non_numeric_values_are_dropped(db):
    db.insert_metrics_batch(
        "run-rl",
        [
            {
                "step": 1,
                "loss": 0.1,
                "rl_metrics": {
                    "reward": math.nan,
                    "kl": math.inf,
                    "completion_length": 12,
                    "flag": True,
                    "label": "x",
                    "rewards": {"a": math.nan, "b": 1.0},
                },
            },
            {"step": 2, "loss": 0.1, "rl_metrics": {"reward": math.nan}},
        ],
    )
    assert db.get_run_metrics("run-rl")["rl_history"] == [
        {"step": 1, "completion_length": 12.0, "rewards": {"b": 1.0}}
    ]


def test_a_later_write_without_rl_keeps_the_stored_rl(db):
    db.insert_metrics_batch("run-rl", [{"step": 1, "loss": 0.1, "rl_metrics": _rl(1.0)}])
    db.insert_metrics_batch("run-rl", [{"step": 1, "loss": 0.2, "epoch": 0.5}])
    assert db.get_run_metrics("run-rl")["rl_history"] == [{"step": 1, **_rl(1.0)}]


def test_an_existing_database_gains_the_column(monkeypatch, tmp_path):
    monkeypatch.setenv("UNSLOTH_STUDIO_HOME", str(tmp_path))
    monkeypatch.setattr(studio_db, "_schema_ready", set())
    path = studio_db.studio_db_path()
    path.parent.mkdir(parents = True, exist_ok = True)
    # A training_metrics table from before this column, with a row in it.
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE training_metrics (id INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL, "
        "step INTEGER NOT NULL, loss REAL, learning_rate REAL, grad_norm REAL, eval_loss REAL, "
        "epoch REAL, num_tokens INTEGER, elapsed_seconds REAL, UNIQUE(run_id, step))"
    )
    conn.execute("INSERT INTO training_metrics (run_id, step, loss) VALUES ('old', 1, 0.5)")
    conn.commit()
    conn.close()
    studio_db.get_connection().close()
    conn = sqlite3.connect(path)
    columns = {row[1] for row in conn.execute("PRAGMA table_info(training_metrics)")}
    conn.close()
    assert "rl_json" in columns
    metrics = studio_db.get_run_metrics("old")
    assert metrics["loss_history"] == [0.5] and metrics["rl_history"] == []


def test_progress_events_buffer_rl_metrics_for_the_db(monkeypatch):
    monkeypatch.setattr(tr, "account_is_retired", lambda: False)
    batches = []
    monkeypatch.setattr(
        studio_db, "insert_metrics_with_progress", lambda run_id, batch, **kw: batches.append(batch)
    )
    monkeypatch.setattr(studio_db, "insert_metrics_batch", lambda *a, **k: None)
    b = TrainingBackend()
    monkeypatch.setattr(b, "_start_stop_watchdog", lambda *a, **k: None)
    b.current_job_id = "job-rl"
    b._db_run_created = True
    b._db_total_steps_set = True
    b._db_config = {"model_name": "m", "hf_dataset": "d"}
    base = {"type": "progress", "epoch": 0.1, "loss": 0.0, "learning_rate": 5e-6, "total_steps": 4}
    b._handle_event({**base, "step": 1, "rl_metrics": _rl(0.25)})
    b._handle_event({**base, "step": 2})
    b._flush_metrics_to_db()
    rows = [row for batch in batches for row in batch]
    assert [row["step"] for row in rows] == [1, 2]
    assert rows[0]["rl_metrics"] == _rl(0.25)
    assert rows[1]["rl_metrics"] is None


def test_history_detail_route_returns_rl_history(db, monkeypatch):
    from routes import training_history

    db.insert_metrics_batch("run-rl", [{"step": 1, "loss": 0.1, "rl_metrics": _rl(0.75)}])
    monkeypatch.setattr(training_history, "get_preview_sharing_enabled", lambda: False)
    detail = asyncio.run(
        training_history.get_training_run_detail(
            "run-rl", current_subject = "test-user", no_credential = False, via_api_key = False
        )
    )
    payload = json.loads(detail.model_dump_json())
    assert payload["metrics"]["rl_history"] == [{"step": 1, **_rl(0.75)}]


def test_an_eval_record_at_a_trained_step_merges_into_its_rl(db):
    # One batch and across batches: the eval_* numbers join the step's training numbers.
    db.insert_metrics_batch(
        "run-rl",
        [
            {"step": 2, "loss": 0.1, "rl_metrics": {"reward": 0.25, "rewards": {"a": 0.25}}},
            {"step": 2, "eval_loss": 0.01, "rl_metrics": {"eval_reward": 0.5}},
        ],
    )
    db.insert_metrics_batch(
        "run-rl",
        [{"step": 2, "rl_metrics": {"eval_rewards": {"a": 0.5}}}, {"step": 3, "loss": 0.2}],
    )
    metrics = db.get_run_metrics("run-rl")
    assert metrics["rl_history"] == [
        {
            "step": 2,
            "reward": 0.25,
            "rewards": {"a": 0.25},
            "eval_reward": 0.5,
            "eval_rewards": {"a": 0.5},
        }
    ]
    assert metrics["eval_loss_history"] == [0.01]
