# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Regression tests for MLX stop-and-save checkpoint handling."""

from __future__ import annotations

import importlib.util
import json
import queue
import sys
import threading
import types
from pathlib import Path

import numpy as np
import pytest
from safetensors.numpy import save_file


_BACKEND = Path(__file__).resolve().parents[1]


def _load_worker_module():
    spec = importlib.util.spec_from_file_location(
        "training_worker_under_test",
        _BACKEND / "core" / "training" / "worker.py",
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


worker = _load_worker_module()


def test_worker_stop_poller_keeps_listening_until_cancel():
    stop_queue = queue.Queue()
    save_seen = threading.Event()
    received = []

    def on_stop(save):
        received.append(save)
        if save:
            save_seen.set()

    stop_thread = worker._start_worker_stop_poller(stop_queue, on_stop, timeout = 0.01)
    stop_queue.put({"type": "stop", "save": True})

    assert save_seen.wait(timeout = 2)
    assert stop_thread.is_alive() is True

    stop_queue.put({"type": "stop", "save": False})
    stop_thread.join(timeout = 2)

    assert stop_thread.is_alive() is False
    assert received == [True, False]
    assert stop_queue.empty()


def test_later_cancel_overrides_inflight_mlx_save_stop():
    stop_queue = queue.Queue()
    stop_queue.put({"type": "stop", "save": True})
    stop_queue.put({"type": "stop", "save": False})

    stop_save, stop_requested, _, is_stop_requested, stop_thread = worker._start_mlx_stop_poller(
        stop_queue
    )
    stop_thread.join(timeout = 2)

    assert stop_thread.is_alive() is False
    assert stop_requested[0] is True
    assert is_stop_requested() is True
    assert stop_save[0] is False
    assert stop_queue.empty()


class _FakeTrainer:
    def __init__(
        self,
        step: int,
        save_total_limit: int = 2,
        best_step: int | None = None,
    ):
        self._global_step = step
        self._train_loss_history = []
        self.args = types.SimpleNamespace(save_total_limit = save_total_limit)
        self.state = types.SimpleNamespace(best_global_step = best_step)
        self.model = object()


def _write_checkpoint(out: Path, step: int) -> Path:
    checkpoint = out / f"checkpoint-{step}"
    checkpoint.mkdir(parents = True, exist_ok = True)
    (checkpoint / "trainer_state.json").write_text(
        json.dumps({"global_step": step}), encoding = "utf-8"
    )
    save_file({"weight": np.ones(1, dtype = np.float32)}, checkpoint / "adapters.safetensors")
    save_file(
        {"state": np.ones(1, dtype = np.float32)},
        checkpoint / "optimizer_state.safetensors",
    )
    return checkpoint


def test_mlx_has_checkpoint_at_step_requires_complete_state(tmp_path):
    out = tmp_path / "outputs" / "run_x"
    _write_checkpoint(out, 5)

    assert worker._mlx_has_checkpoint_at_step(out, 5) is True


def test_write_mlx_stop_checkpoint_returns_true_when_current_step_checkpoint_exists(tmp_path):
    out = tmp_path / "outputs" / "run_x"
    _write_checkpoint(out, 5)

    assert worker._write_mlx_stop_checkpoint(_FakeTrainer(step = 5), object(), out) is True


@pytest.fixture
def saved_steps(monkeypatch):
    saved_steps: list[int] = []

    def _save_state(_value, path, name):
        save_file({"state": np.ones(1, dtype = np.float32)}, Path(path, name))

    def _save_trainer_state(state, ckpt_dir, **_kwargs):
        Path(ckpt_dir, "trainer_state.json").write_text(json.dumps(state), encoding = "utf-8")
        saved_steps.append(int(state["global_step"]))

    fake_utils = types.SimpleNamespace(
        save_trainable_adapters = lambda model, path: _save_state(
            model, path, "adapters.safetensors"
        ),
        save_optimizer_state = lambda optimizer, path: _save_state(
            optimizer, path, "optimizer_state.safetensors"
        ),
        save_trainer_state = _save_trainer_state,
    )
    monkeypatch.setitem(sys.modules, "unsloth_zoo.mlx.utils", fake_utils)
    return saved_steps


@pytest.mark.parametrize(
    "limit,best_step,existing_steps,expected_steps",
    [
        (2, None, (2, 5), (5, 10)),
        (0, None, (2, 5), (2, 5, 10)),
        (1, 2, (2, 5), (2, 10)),
        (1, None, (2, 5, 20), (10,)),
    ],
)
def test_write_mlx_stop_checkpoint_respects_retention(
    tmp_path, saved_steps, limit, best_step, existing_steps, expected_steps
):
    out = tmp_path / "outputs" / "run_x"
    for step in existing_steps:
        _write_checkpoint(out, step)

    trainer = _FakeTrainer(step = 10, save_total_limit = limit, best_step = best_step)
    assert worker._write_mlx_stop_checkpoint(trainer, object(), out) is True
    assert saved_steps == [10]
    assert worker._mlx_has_checkpoint_at_step(out, 10)
    assert {path.name for path in out.iterdir()} == {
        f"checkpoint-{step}" for step in expected_steps
    }


@pytest.mark.parametrize("stopped_at", [10, 9, None])
def test_the_stop_checkpoint_holds_the_state_of_a_scheduled_one(tmp_path, saved_steps, stopped_at):
    out = tmp_path / "outputs" / "run_x"
    trainer = _FakeTrainer(step = 10)
    trainer._train_loss_history = [2.0, 1.0]
    state = {"global_step": stopped_at, "best_step": 8, "mlx_rng_keys": [[7, 2**32 - 1]]}
    if stopped_at is not None:
        trainer.stopped_state = state
    assert worker._write_mlx_stop_checkpoint(trainer, object(), out) is True
    written = json.loads((out / "checkpoint-10" / "trainer_state.json").read_text())
    minimal = {"global_step": 10, "train_loss_history": [2.0, 1.0]}
    assert written == (state if stopped_at == 10 else minimal)


class _NotJson:
    pass


@pytest.mark.parametrize(
    "extra,written_extra",
    [
        ({"callback_best_metric": np.float32(0.5)}, {"callback_best_metric": 0.5}),
        (
            {"stateful_callbacks": {"C": {"n": np.array(3)}}},
            {"stateful_callbacks": {"C": {"n": 3}}},
        ),
        ({"stateful_callbacks": {"C": {"n": _NotJson()}}}, None),
        ({"stateful_callbacks": {np.int64(1): 1}}, None),
    ],
)
def test_a_state_json_cannot_hold_still_leaves_a_checkpoint(
    tmp_path, saved_steps, extra, written_extra
):
    out = tmp_path / "outputs" / "run_x"
    trainer = _FakeTrainer(step = 10)
    trainer._train_loss_history = [2.0]
    trainer.stopped_state = {"global_step": 10, "best_step": 8, **extra}
    assert worker._write_mlx_stop_checkpoint(trainer, object(), out) is True
    written = json.loads((out / "checkpoint-10" / "trainer_state.json").read_text())
    if written_extra is None:
        assert written == {"global_step": 10, "train_loss_history": [2.0]}
    else:
        assert written == {"global_step": 10, "best_step": 8, **written_extra}


def test_a_nan_metric_still_leaves_a_checkpoint(tmp_path, saved_steps):
    out = tmp_path / "outputs" / "run_x"
    trainer = _FakeTrainer(step = 10)
    trainer.stopped_state = {"global_step": 10, "best_step": 8, "best_metric": float("nan")}
    assert worker._write_mlx_stop_checkpoint(trainer, object(), out) is True
    written = json.loads((out / "checkpoint-10" / "trainer_state.json").read_text())
    assert written["best_step"] == 8 and np.isnan(written["best_metric"])


def test_write_mlx_stop_checkpoint_returns_false_without_optimizer(tmp_path):
    out = tmp_path / "outputs" / "run_x"
    out.mkdir(parents = True)

    assert worker._write_mlx_stop_checkpoint(_FakeTrainer(step = 5), None, out) is False


def test_write_mlx_stop_checkpoint_rejects_incomplete_current_checkpoint(tmp_path):
    out = tmp_path / "outputs" / "run_x"
    ckpt = out / "checkpoint-5"
    ckpt.mkdir(parents = True)
    (ckpt / "trainer_state.json").write_text('{"global_step": 5}', encoding = "utf-8")

    assert worker._write_mlx_stop_checkpoint(_FakeTrainer(step = 5), None, out) is False


def test_write_mlx_stop_checkpoint_ignores_stale_checkpoint_without_optimizer(tmp_path):
    # An older checkpoint does not cover the current step, so this still fails.
    out = tmp_path / "outputs" / "run_x"
    _write_checkpoint(out, 5)

    assert worker._write_mlx_stop_checkpoint(_FakeTrainer(step = 10), None, out) is False


def test_write_mlx_stop_checkpoint_returns_false_when_save_fails(tmp_path, monkeypatch):
    out = tmp_path / "outputs" / "run_x"
    _write_checkpoint(out, 2)
    _write_checkpoint(out, 4)

    def _boom(*_args, **_kwargs):
        raise RuntimeError("save failed")

    fake_utils = types.SimpleNamespace(
        save_trainable_adapters = _boom,
        save_optimizer_state = lambda *_a, **_k: None,
        save_trainer_state = lambda *_a, **_k: None,
    )
    monkeypatch.setitem(sys.modules, "unsloth_zoo.mlx.utils", fake_utils)

    trainer = _FakeTrainer(step = 5, save_total_limit = 1)
    assert worker._write_mlx_stop_checkpoint(trainer, object(), out) is False
    assert worker._mlx_has_checkpoint_at_step(out, 2)
    assert worker._mlx_has_checkpoint_at_step(out, 4)
