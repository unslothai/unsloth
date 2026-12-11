# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""nvtx_ranges reaches the training worker as UNSLOTH_NVTX=1, which Core reads when unsloth is imported."""

from __future__ import annotations

import ast
import inspect
import os

import pytest

from core.training.training import _build_training_worker_config
from core.training.worker import _apply_training_env_toggles
from models.training import TrainingStartRequest


def _request(**kwargs) -> TrainingStartRequest:
    return TrainingStartRequest(
        model_name = "unsloth/Qwen3-0.6B",
        training_type = "LoRA/QLoRA",
        format_type = "alpaca",
        **kwargs,
    )


def test_default_off_and_older_payloads_stay_off():
    assert _request().nvtx_ranges is False
    values = _request().model_dump()
    values.pop("nvtx_ranges")
    assert _build_training_worker_config(values)["nvtx_ranges"] is False


@pytest.mark.parametrize("value", [True, False])
def test_reaches_the_worker_config(value):
    config = _build_training_worker_config(_request(nvtx_ranges = value).model_dump())
    assert config["nvtx_ranges"] is value


def test_on_sets_unsloth_nvtx(monkeypatch):
    monkeypatch.delenv("UNSLOTH_NVTX", raising = False)
    _apply_training_env_toggles({"nvtx_ranges": True})
    assert os.environ["UNSLOTH_NVTX"] == "1"


def test_off_keeps_the_users_environment(monkeypatch):
    monkeypatch.delenv("UNSLOTH_NVTX", raising = False)
    _apply_training_env_toggles({"nvtx_ranges": False})
    assert "UNSLOTH_NVTX" not in os.environ
    monkeypatch.setenv("UNSLOTH_NVTX", "1")
    _apply_training_env_toggles({})
    assert os.environ["UNSLOTH_NVTX"] == "1"


def test_core_reads_the_same_variable():
    # Studio sets the name Core's nvtx_ranges module reads; a rename on either side fails here.
    from pathlib import Path

    core = Path(__file__).resolve().parents[3] / "unsloth" / "utils" / "nvtx_ranges.py"
    if not core.exists():
        pytest.skip(
            reason = "an installed Studio ships without the Core source tree, so there is no file to read"
        )
    assert 'os.environ.get("UNSLOTH_NVTX"' in core.read_text(encoding = "utf-8")


def test_start_route_forwards_it():
    from routes import training as training_routes

    tree = ast.parse(inspect.getsource(training_routes._admit_training_request))
    found = [
        ast.unparse(value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Dict)
        for key, value in zip(node.keys, node.values)
        if isinstance(key, ast.Constant) and key.value == "nvtx_ranges"
    ]
    assert found == ["request.nvtx_ranges"]


def test_batched_multi_lora_leaves_it_to_a_solo_run(monkeypatch):
    from core.training import training as core_training
    from routes.openai_fine_tuning import _batchable

    monkeypatch.setattr(core_training, "should_use_mlx_training_backend", lambda: False)
    base = _request(local_datasets = ["/tmp/train.jsonl"], lora_dropout = 0, optim = "adamw_8bit")
    assert _batchable(base)
    assert _batchable(base.model_copy(update = {"nvtx_ranges": True})) is False
