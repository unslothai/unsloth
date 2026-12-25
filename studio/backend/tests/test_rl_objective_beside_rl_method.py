# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""`objective` and `rl_method` are two RL paths in one Studio: a run uses one of them."""

import types

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from models.training import TrainingStartRequest

BASE = {"model_name": "unsloth/Qwen3-4B-Base", "training_type": "LoRA/QLoRA", "format_type": "auto"}


@pytest.mark.parametrize(
    "rl",
    [
        {"rl_method": "dpo"},
        {"training_type": "KTO"},
        {"training_type": "GRPO", "grpo": {"rewards": [{"type": "exact_match"}]}},
    ],
)
def test_a_request_cannot_set_both(rl):
    TrainingStartRequest(**{**BASE, **rl})
    with pytest.raises(ValidationError, match = "set only one of them"):
        TrainingStartRequest(**{**BASE, **rl, "objective": "dpo"})


def test_dpo_objective_refuses_adapters_that_rewrite_its_reference():
    import routes.training as rt

    for variant in ("use_pissa", "use_loftq"):
        request = TrainingStartRequest(**{**BASE, "objective": "dpo", variant: True})
        with pytest.raises(HTTPException) as exc:
            rt._validate_lora_init_and_loraplus(request, {"load_in_4bit": False})
        assert exc.value.status_code == 400 and "reference" in exc.value.detail
    request = TrainingStartRequest(**{**BASE, "objective": "orpo", "use_pissa": True})
    rt._validate_lora_init_and_loraplus(request, {"load_in_4bit": False})


def test_regularizers_are_refused_for_an_rl_objective(monkeypatch):
    import core.training.training as training
    import routes.training as rt

    monkeypatch.setattr(training, "should_use_mlx_training_backend", lambda: False)
    request = TrainingStartRequest(**{**BASE, "objective": "orpo", "neftune_noise_alpha": 5})
    with pytest.raises(HTTPException, match = "ORPO training does not use it"):
        rt._validate_regularizers(request)


@pytest.mark.parametrize(
    "objective, expected",
    [
        ("grpo", {"reward": 0.5, "rewards/exact_answer/mean": 1.0}),
        ("sft", {"reward": 0.5, "rewards": {"exact_answer": 1.0}}),
    ],
)
def test_logged_metrics_keep_the_keys_of_the_path_that_trains(monkeypatch, objective, expected):
    pytest.importorskip("transformers")
    from core.training import trainer as trainer_module

    owner = trainer_module.UnslothTrainer()
    owner.training_objective = objective
    seen = []
    monkeypatch.setattr(owner, "_update_progress", lambda **kw: seen.append(kw))
    callback = owner._create_progress_callback()
    state = types.SimpleNamespace(global_step = 1, epoch = 0.1, num_input_tokens_seen = 0)
    logs = {"loss": 0.1, "reward": 0.5, "rewards/exact_answer/mean": 1.0}
    callback.on_log(types.SimpleNamespace(), state, None, logs = logs)
    assert [kw["rl_metrics"] for kw in seen if "rl_metrics" in kw] == [expected]


def test_a_step_is_recorded_once_and_reaches_the_database():
    from core.training.training import TrainingBackend

    backend = TrainingBackend()
    metrics = {"reward": 0.5, "rewards/exact_answer/mean": 1.0}
    backend._handle_event({"type": "progress", "step": 1, "loss": 0.1, "rl_metrics": metrics})
    assert backend.rl_metric_history == [{"step": 1, **metrics}]
    assert [row["rl_metrics"] for row in backend._metric_buffer] == [metrics]
