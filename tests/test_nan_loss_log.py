# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""One micro batch with a NaN loss (fp16 overflow) must not turn every later logged loss into NaN."""

import math

import pytest
import torch

import unsloth  # noqa: F401
import trl
from transformers import PretrainedConfig, PreTrainedModel, Trainer, TrainingArguments

from unsloth.models import rl


class _Config(PretrainedConfig):
    model_type = "unsloth_nan_loss_test"


class _Model(PreTrainedModel):
    config_class = _Config

    def __init__(self, config):
        super().__init__(config)
        self.weight = torch.nn.Parameter(torch.ones(2))
        self.post_init()

    def _init_weights(self, module):
        pass

    def forward(
        self,
        x,
        labels = None,
    ):
        return {"loss": (self.weight * x).pow(2).mean()}


class _NoStep(torch.optim.SGD):
    """A GradScaler skips the step of a NaN gradient: the weights stay finite here too."""

    @torch.no_grad()
    def step(self, closure = None):
        return None


def _train(
    tmp_path,
    wrap,
    bad,
    accumulation = 1,
    logging_steps = 1,
):
    class _Trainer(Trainer):
        if wrap:  # as every trainer Unsloth generates logs
            _maybe_log_save_evaluate = trl.SFTTrainer._maybe_log_save_evaluate

    rows = [
        {"x": torch.full((2,), float("nan") if i == bad else 1.0)} for i in range(6 * accumulation)
    ]
    args = TrainingArguments(
        output_dir = str(tmp_path),
        per_device_train_batch_size = 1,
        gradient_accumulation_steps = accumulation,
        max_steps = 6,
        learning_rate = 0.0,
        max_grad_norm = 0.0,
        logging_steps = logging_steps,
        logging_nan_inf_filter = False,
        save_strategy = "no",
        report_to = "none",
        use_cpu = True,
        remove_unused_columns = False,
    )
    model = _Model(_Config())
    trainer = _Trainer(
        model = model,
        args = args,
        train_dataset = rows,
        optimizers = (_NoStep(model.parameters(), lr = 0.0), None),
    )
    trainer._get_train_sampler = lambda *a, **k: torch.utils.data.SequentialSampler(rows)
    out = trainer.train()
    return [h["loss"] for h in trainer.state.log_history if "loss" in h], out.training_loss


@pytest.mark.parametrize("accumulation, logging_steps", [(1, 1), (2, 1), (1, 2)])
def test_later_log_lines_are_finite_again(tmp_path, accumulation, logging_steps):
    losses, train_loss = _train(tmp_path, True, 2 * accumulation, accumulation, logging_steps)
    bad = 2 // logging_steps
    assert math.isnan(losses[bad])  # the line of the bad step still says so
    assert all(math.isfinite(x) for i, x in enumerate(losses) if i != bad)
    assert math.isfinite(train_loss)


def test_finite_runs_log_the_same(tmp_path):
    assert _train(tmp_path / "a", True, -1) == _train(tmp_path / "b", False, -1)


def test_generated_trainers_are_wrapped():
    for name in ("SFTTrainer", "DPOTrainer"):
        method = getattr(getattr(trl, name), "_maybe_log_save_evaluate")
        assert getattr(method, "_unsloth_nonfinite_loss_log", False), name


def test_kill_switch(monkeypatch):
    class _Trainer(Trainer):
        pass

    monkeypatch.setenv("UNSLOTH_CLEAR_NAN_LOSS", "0")
    rl._wrap_nonfinite_loss_log(_Trainer)
    assert _Trainer._maybe_log_save_evaluate is Trainer._maybe_log_save_evaluate
