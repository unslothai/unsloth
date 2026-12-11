# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""offload_expert_lora_lower_rank: the /api/train/start field reaches the worker config, and the worker sets
UNSLOTH_OFFLOAD_EXPERT_LORA_LOWER_RANK for an "auto" offload run only when Core applies the planned rank."""

from __future__ import annotations

import ast
import inspect
import os
import queue
import sys
import types

import pytest

from core.training import worker
from core.training.training import _build_training_worker_config
from models.training import TrainingStartRequest

FIELD = "offload_expert_lora_lower_rank"
ENV = "UNSLOTH_OFFLOAD_EXPERT_LORA_LOWER_RANK"


def _request(**kwargs) -> TrainingStartRequest:
    return TrainingStartRequest(
        model_name = "unsloth/Qwen3-30B-A3B",
        training_type = "LoRA/QLoRA",
        format_type = "alpaca",
        **kwargs,
    )


@pytest.fixture
def core(monkeypatch):
    """A Core whose loader carries the planner's expert rank (True) or predates it (False)."""
    monkeypatch.delenv(ENV, raising = False)

    def install(supports: bool):
        loader_utils = types.ModuleType("unsloth.models.loader_utils")
        if supports:
            loader_utils.auto_plan_expert_lora_rank = lambda: None
        models = types.ModuleType("unsloth.models")
        models.loader_utils = loader_utils
        unsloth = types.ModuleType("unsloth")
        unsloth.models = models
        monkeypatch.setitem(sys.modules, "unsloth", unsloth)
        monkeypatch.setitem(sys.modules, "unsloth.models", models)
        monkeypatch.setitem(sys.modules, "unsloth.models.loader_utils", loader_utils)

    return install


def test_defaults_off():
    assert getattr(_request(), FIELD) is False
    assert _build_training_worker_config(_request().model_dump())[FIELD] is False


@pytest.mark.parametrize("value", [True, False])
def test_reaches_the_worker_config(value):
    config = _build_training_worker_config(
        _request(offload_layers = "auto", **{FIELD: value}).model_dump()
    )
    assert config[FIELD] is value


def test_worker_config_default_for_older_payloads():
    values = _request().model_dump()
    values.pop(FIELD)
    assert _build_training_worker_config(values)[FIELD] is False


def test_start_route_forwards_it():
    from routes import training as training_routes

    tree = ast.parse(inspect.getsource(training_routes._admit_training_request))
    found = [
        ast.unparse(value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Dict)
        for key, value in zip(node.keys, node.values)
        if isinstance(key, ast.Constant) and key.value == FIELD
    ]
    assert found == [f"request.{FIELD}"]


def test_on_with_auto_offload_sets_the_env(core):
    core(True)
    events = queue.Queue()
    assert (
        worker._apply_expert_lora_lower_rank({FIELD: True, "offload_layers": "auto"}, events)
        is True
    )
    assert os.environ[ENV] == "1"
    assert events.empty()


@pytest.mark.parametrize(
    "config",
    [
        {},
        {FIELD: False, "offload_layers": "auto"},
        {FIELD: True, "offload_layers": 0},
        {FIELD: True, "offload_layers": 12},
        {FIELD: True},
    ],
)
def test_off_or_no_auto_offload_leaves_the_env(core, monkeypatch, config):
    core(True)
    assert worker._apply_expert_lora_lower_rank(config) is False
    assert ENV not in os.environ
    # A value the user exported for the server is kept.
    monkeypatch.setenv(ENV, "1")
    worker._apply_expert_lora_lower_rank(config)
    assert os.environ[ENV] == "1"


def test_older_core_is_not_switched_on_and_says_why(core):
    # Without the rank applied in get_peft_model, the plan would reserve for rank 8 while rank 16 is built.
    core(False)
    events = queue.Queue()
    assert (
        worker._apply_expert_lora_lower_rank({FIELD: True, "offload_layers": "auto"}, events)
        is False
    )
    assert ENV not in os.environ
    event = events.get_nowait()
    assert event["type"] == "warning" and "newer Unsloth" in event["message"]


def test_worker_applies_it_after_offload_is_resolved_and_before_the_load():
    source = inspect.getsource(worker.run_training_process)
    applied = source.index("_apply_expert_lora_lower_rank(config, event_queue)")
    assert source.index('config["offload_layers"] = 0') < applied
    assert applied < source.index("trainer.load_model(")


def test_the_env_engages_the_zoo_planner(core):
    # The name Core's planner reads: the switch is a no-op if it ever drifts.
    planner = pytest.importorskip("unsloth_zoo.device_map_planner")
    if not hasattr(planner, "EXPERT_LORA_LOWER_RANK_ENV"):
        pytest.skip("unsloth_zoo predates the expert LoRA lower-rank opt-in")
    assert planner.EXPERT_LORA_LOWER_RANK_ENV == worker.EXPERT_LORA_LOWER_RANK_ENV == ENV
    assert planner._expert_lora_lower_rank_enabled() is False
    core(True)
    worker._apply_expert_lora_lower_rank({FIELD: True, "offload_layers": "auto"})
    assert planner._expert_lora_lower_rank_enabled() is True
