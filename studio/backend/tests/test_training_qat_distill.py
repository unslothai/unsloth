# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

from __future__ import annotations

import ast
import inspect
from pathlib import Path

import pytest
from pydantic import ValidationError

from core.training.training import _build_training_worker_config
from models.training import TrainingStartRequest

from ._stub_unsloth import stubbed_unsloth


def _request(**kwargs) -> TrainingStartRequest:
    kwargs.setdefault("training_type", "LoRA/QLoRA")
    return TrainingStartRequest(
        model_name = "unsloth/Qwen3-0.6B",
        format_type = "alpaca",
        **kwargs,
    )


def _trainer(qat = None, distill = None):
    with stubbed_unsloth():
        from core.training.trainer import UnslothTrainer

    t = UnslothTrainer.__new__(UnslothTrainer)
    t.lora_base_precision = "default"
    t.qat_scheme = qat
    t.qat_distill = distill
    return t


def test_default_off_and_older_payloads_stay_off():
    assert _request().qat_distill is None
    values = _request(qat_scheme = "int4").model_dump()
    values.pop("qat_distill")
    assert _build_training_worker_config(values)["qat_distill"] is None


@pytest.mark.parametrize("coef", [0.5, 1.0])
def test_reaches_the_worker_config(coef):
    config = _build_training_worker_config(
        _request(qat_scheme = "int4", qat_distill = coef).model_dump()
    )
    assert config["qat_scheme"] == "int4" and config["qat_distill"] == coef


def test_zero_is_an_explicit_off():
    config = _build_training_worker_config(
        _request(qat_scheme = "int4", qat_distill = 0.0).model_dump()
    )
    assert config["qat_distill"] == 0.0
    # False, not omitted: an omitted qat_distill lets Core fall back to UNSLOTH_QAT_DISTILL.
    assert _trainer("int4", 0.0)._qat_peft_kwargs() == {"qat_scheme": "int4", "qat_distill": False}
    assert _trainer("int4", None)._qat_peft_kwargs() == {"qat_scheme": "int4"}


@pytest.mark.parametrize("coef", [-0.1, 1.5, float("nan"), float("inf")])
def test_refuses_out_of_range(coef):
    with pytest.raises(ValidationError):
        _request(qat_scheme = "int4", qat_distill = coef)


def test_needs_qat_scheme():
    with pytest.raises(ValidationError, match = "set qat_scheme too"):
        _request(qat_distill = 0.5)


def test_refuses_full_finetuning():
    with pytest.raises(ValidationError, match = "Full Finetuning"):
        _request(qat_scheme = "int4", qat_distill = 1.0, training_type = "Full Finetuning")


def test_get_peft_model_receives_it():
    assert _trainer("int8-int4", 0.25)._qat_peft_kwargs() == {
        "qat_scheme": "int8-int4",
        "qat_distill": 0.25,
    }
    assert _trainer(None, None)._qat_peft_kwargs() == {}


def test_start_route_and_resume_forward_it():
    from routes import training as training_routes

    tree = ast.parse(inspect.getsource(training_routes._admit_training_request))
    found = [
        ast.unparse(value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Dict)
        for key, value in zip(node.keys, node.values)
        if isinstance(key, ast.Constant) and key.value == "qat_distill"
    ]
    assert found == ["request.qat_distill"]
    assert 'request.qat_distill = stored.get("qat_distill")' in inspect.getsource(training_routes)


def test_worker_hands_it_to_the_trainer():
    from core.training import worker
    assert 'trainer.qat_distill = config.get("qat_distill")' in inspect.getsource(worker)


def test_core_accepts_the_same_keyword():
    core = Path(__file__).resolve().parents[3] / "unsloth" / "models" / "llama.py"
    if not core.exists():
        pytest.skip(
            reason = "an installed Studio ships without the Core source tree, so there is no file to read"
        )
    assert 'kwargs.pop("qat_distill", None)' in core.read_text(encoding = "utf-8")
