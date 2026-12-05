# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Optimizer state offload and background checkpoint writes in Unsloth Studio training: the request
fields, the worker config, the UNSLOTH_OFFLOAD_OPTIMIZER_STATE / UNSLOTH_ASYNC_CHECKPOINT values the
training worker sets, and the layouts and hosts that refuse them."""

from __future__ import annotations

import os

import pytest
from fastapi import HTTPException

from core.training.training import _build_training_worker_config
from core.training.worker import _apply_training_env_toggles
from models.training import TrainingStartRequest

FIELDS = {
    "offload_optimizer_state": "UNSLOTH_OFFLOAD_OPTIMIZER_STATE",
    "async_checkpoint": "UNSLOTH_ASYNC_CHECKPOINT",
}


def _request(**kwargs) -> TrainingStartRequest:
    return TrainingStartRequest(
        model_name = "unsloth/Qwen3-0.6B",
        training_type = "LoRA/QLoRA",
        format_type = "alpaca",
        **kwargs,
    )


@pytest.mark.parametrize("field", FIELDS)
def test_defaults_off(field):
    assert getattr(_request(), field) is False


@pytest.mark.parametrize("field", FIELDS)
@pytest.mark.parametrize("value", [True, False])
def test_reaches_the_worker_config(field, value):
    config = _build_training_worker_config(_request(**{field: value}).model_dump())
    assert config[field] is value


@pytest.mark.parametrize("field", FIELDS)
def test_worker_config_default_for_older_payloads(field):
    values = _request().model_dump()
    values.pop(field)
    assert _build_training_worker_config(values)[field] is False


@pytest.mark.parametrize("field, env", FIELDS.items())
def test_on_sets_the_env(monkeypatch, field, env):
    monkeypatch.delenv(env, raising = False)
    _apply_training_env_toggles({field: True})
    assert os.environ[env] == "1"


@pytest.mark.parametrize("env", FIELDS.values())
@pytest.mark.parametrize(
    "config", [{}, {"offload_optimizer_state": False, "async_checkpoint": False}]
)
def test_off_keeps_the_users_environment(monkeypatch, env, config):
    monkeypatch.delenv(env, raising = False)
    _apply_training_env_toggles(config)
    assert env not in os.environ
    monkeypatch.setenv(env, "1")
    _apply_training_env_toggles(config)
    assert os.environ[env] == "1"


def test_worker_sets_them_before_imports_and_rank_launch():
    # Rank processes copy the worker's environment at launch, and the env must precede the unsloth import.
    import inspect
    import re

    from core.training import worker

    source = inspect.getsource(worker.run_training_process)
    applied = source.index("_apply_training_env_toggles(config)")
    first_import = re.search(r"^\s*(from [\w.]+ import|import [\w.]+)", source, re.M)
    assert first_import is not None and applied < first_import.start()
    assert applied < source.index("launch_ranks(config, event_queue)")


def test_start_route_forwards_them():
    import ast
    import inspect

    from routes import training as training_routes

    tree = ast.parse(inspect.getsource(training_routes._admit_training_request))
    found = {
        key.value: ast.unparse(value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Dict)
        for key, value in zip(node.keys, node.values)
        if isinstance(key, ast.Constant) and key.value in FIELDS
    }
    assert found == {field: f"request.{field}" for field in FIELDS}


@pytest.mark.parametrize(
    "plan, sync",
    [
        (None, False),
        ({"mode": "single", "world_size": 1, "spec": None}, False),
        ({"mode": "layer_split", "world_size": 1, "spec": None}, False),
        ({"mode": "ddp", "world_size": 2, "spec": "dp=2"}, False),
        ({"mode": "cp", "world_size": 2, "spec": "cp=2"}, False),
        ({"mode": "fsdp2", "world_size": 2, "spec": "dp=2,fsdp=1"}, True),
        ({"mode": "tp", "world_size": 2, "spec": "tp=2"}, True),
        ({"mode": "pp", "world_size": 2, "spec": "pp=2"}, True),
        ({"mode": "ep", "world_size": 2, "spec": "ep=2"}, True),
        ({"mode": "custom", "world_size": 4, "spec": "dp=2,tp=2"}, True),
        ({"mode": "custom", "world_size": 4, "spec": "dp=2,fsdp"}, True),
        ({"mode": "custom", "world_size": 2, "spec": "dp=2,tp=1"}, False),
    ],
)
def test_sharded_layouts_save_synchronously(plan, sync):
    from routes.training import _plan_saves_synchronously
    assert _plan_saves_synchronously(plan) is sync


@pytest.mark.parametrize(
    "mlx, device, refused",
    [(False, "cuda", False), (True, "mlx", True), (False, "cpu", True), (False, "xpu", False)],
)
@pytest.mark.parametrize("field", FIELDS)
def test_refused_where_the_trainer_hooks_never_run(monkeypatch, mlx, device, refused, field):
    from core.training import training as core_training
    from routes.training import _refuse_unsupported_training_env_toggles
    from utils.hardware import hardware

    monkeypatch.setattr(core_training, "should_use_mlx_training_backend", lambda: mlx)
    monkeypatch.setattr(hardware, "DEVICE", hardware.DeviceType(device))
    _refuse_unsupported_training_env_toggles(_request())  # off: never refused
    if refused:
        with pytest.raises(HTTPException) as exc:
            _refuse_unsupported_training_env_toggles(_request(**{field: True}))
        assert exc.value.status_code == 400 and field in exc.value.detail
    else:
        _refuse_unsupported_training_env_toggles(_request(**{field: True}))


@pytest.mark.parametrize("field", FIELDS)
def test_batched_multi_lora_leaves_them_to_a_solo_run(monkeypatch, field):
    from core.training import training as core_training
    from routes.openai_fine_tuning import _batchable

    monkeypatch.setattr(core_training, "should_use_mlx_training_backend", lambda: False)
    base = _request(local_datasets = ["/tmp/train.jsonl"], lora_dropout = 0, optim = "adamw_8bit")
    assert _batchable(base)
    assert _batchable(base.model_copy(update = {field: True})) is False


@pytest.mark.parametrize(
    "kwargs, refused",
    [
        ({}, False),
        ({"parallel": {"mode": "ddp", "world_size": 2, "spec": "dp=2"}}, False),
        ({"parallel": {"mode": "fsdp2", "world_size": 2, "spec": "dp=2,fsdp=1"}}, True),
        ({"gguf_file": "/models/qwen3-0.6b-q4_k_m.gguf"}, True),
        ({"gguf_file": None}, False),
    ],
)
def test_refused_where_core_saves_synchronously(kwargs, refused):
    from routes.training import _async_checkpoint_refusal

    detail = _async_checkpoint_refusal(kwargs)
    assert (detail is not None) is refused
    if refused:
        assert detail["code"] == "async_checkpoint_unsupported" and detail["alternative"]


@pytest.mark.parametrize("gguf_file, reads", [(None, False), ("/models/base.gguf", True)])
def test_progress_callback_overrides_on_save_only_for_gguf(gguf_file, reads):
    # Core (unsloth/models/_async_checkpoint.py _reads_checkpoint) saves synchronously while any callback
    # overrides on_save, so Studio's own progress callback must not, except where it edits the checkpoint.
    # trainer.py imports unsloth, which needs unsloth_zoo (absent from most backend CI shards).
    pytest.importorskip("unsloth_zoo")
    from transformers import TrainerCallback

    from core.training.trainer import UnslothTrainer

    stub = type("Stub", (), {"gguf_file": gguf_file})()
    callback = UnslothTrainer._create_progress_callback(stub)
    assert (type(callback).on_save is not TrainerCallback.on_save) is reads
