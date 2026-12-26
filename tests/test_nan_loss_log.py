# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import math

import pytest
import torch

import unsloth  # noqa: F401
import trl
from transformers import (
    PretrainedConfig,
    PreTrainedModel,
    Trainer,
    TrainerState,
    TrainingArguments,
)

from unsloth.models import rl

NAN = float("nan")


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
    @torch.no_grad()
    def step(self, closure = None):
        return None


def _train(
    tmp_path,
    wrap,
    step_losses,
    accumulation = 1,
    logging_steps = 1,
):
    class _Trainer(Trainer):
        if wrap:
            _maybe_log_save_evaluate = trl.SFTTrainer._maybe_log_save_evaluate

    rows = [{"x": torch.full((2,), x**0.5)} for x in step_losses for _ in range(accumulation)]
    args = TrainingArguments(
        output_dir = str(tmp_path),
        per_device_train_batch_size = 1,
        gradient_accumulation_steps = accumulation,
        max_steps = len(step_losses),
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
@pytest.mark.parametrize("step", [0, 2])
def test_later_log_lines_are_finite_again(tmp_path, step, accumulation, logging_steps):
    step_losses = [NAN if i == step else 1.0 for i in range(6)]
    losses, train_loss = _train(tmp_path, True, step_losses, accumulation, logging_steps)
    line = step // logging_steps
    assert math.isnan(losses[line])
    assert [x for i, x in enumerate(losses) if i != line] == [1.0] * (len(losses) - 1)
    assert train_loss == pytest.approx(1.0)


@pytest.mark.parametrize("step_losses", [[NAN] * 6, [1.0, 1.0, NAN, NAN, NAN, NAN]])
def test_a_run_that_stays_nan_reports_a_nan_train_loss(tmp_path, step_losses):
    losses, train_loss = _train(tmp_path, True, step_losses)
    assert [math.isnan(x) for x in losses] == [math.isnan(x) for x in step_losses]
    assert math.isnan(train_loss)


@pytest.mark.parametrize(
    "step_losses, expected",
    [
        ([NAN, 1.0, 4.0, 4.0, 9.0], (4 + 4 + 9) / 3),
        ([1.0, 1.0, 4.0, NAN, 9.0], (1 + 1 + 9) / 3),
        ([NAN, 1.0, 9.0], 9.0),
        ([1.0, NAN, 4.0, 4.0, NAN], NAN),
    ],
)
def test_steps_after_the_last_log_line_count_the_same(tmp_path, step_losses, expected):
    _, train_loss = _train(tmp_path, True, step_losses, logging_steps = 2)
    assert train_loss == pytest.approx(expected, nan_ok = True)


def test_finite_runs_log_the_same(tmp_path):
    step_losses = [1.0, 4.0, 2.0, 3.0, 5.0]
    runs = [
        _train(tmp_path / str(wrap), wrap, step_losses, logging_steps = 2) for wrap in (True, False)
    ]
    assert runs[0] == runs[1]


def test_trainer_that_keeps_its_own_running_loss():
    class _Iterative:
        def __init__(self):
            self.state, self.tr_loss, self.lines = TrainerState(), torch.tensor(0.0), []
            self._globalstep_last_logged = 0

        def _maybe_log_save_evaluate(self):
            self.lines.append(self.tr_loss.item())
            self.tr_loss -= self.tr_loss
            self._globalstep_last_logged = self.state.global_step

    rl._wrap_nonfinite_loss_log(_Iterative)
    trainer = _Iterative()
    for loss in (1.0, NAN, 2.0):
        trainer.state.global_step += 1
        trainer.tr_loss += loss
        trainer._maybe_log_save_evaluate()
    assert trainer.lines[::2] == [1.0, 2.0] and math.isnan(trainer.lines[1])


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
