# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present the Unsloth AI Inc. team. All rights reserved.
"""A run started on a T4 trains in float16 and saves scaler.pt. Continued on a card with bfloat16 (or on a CPU) it has no
loss scaler, and transformers stopped with "'NoneType' object has no attribute 'load_state_dict'"."""

import logging
import os

import pytest
import torch
from torch.utils.data import Dataset

pytest.importorskip("unsloth")

from transformers import Trainer, TrainingArguments


class Net(torch.nn.Module):
    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.lin = torch.nn.Linear(8, 1)

    def forward(
        self,
        x,
        labels = None,
        **kwargs,
    ):
        return {"loss": torch.nn.functional.mse_loss(self.lin(x)[:, 0], labels)}


class Rows(Dataset):
    def __init__(self):
        g = torch.Generator().manual_seed(1)
        self.x, self.y = torch.randn(16, 8, generator = g), torch.randn(16, generator = g)

    def __len__(self):
        return 16

    def __getitem__(self, i):
        return {"x": self.x[i], "labels": self.y[i]}


def train(
    folder,
    resume = None,
    scaler = None,
):
    trainer = Trainer(
        model = Net(),
        train_dataset = Rows(),
        args = TrainingArguments(
            output_dir = str(folder),
            max_steps = 6,
            save_steps = 3,
            per_device_train_batch_size = 4,
            learning_rate = 0.05,
            report_to = "none",
            use_cpu = True,
            logging_steps = 1,
            seed = 3,
        ),
    )
    trainer.accelerator.scaler = scaler
    trainer.train(resume_from_checkpoint = resume)
    return trainer


def cpu_scaler(scale):
    # A disabled autocast run never asks it to step: only the save and load of its state are under test.
    return torch.amp.GradScaler("cpu", init_scale = scale)


@pytest.fixture
def started_in_float16(tmp_path):
    whole = train(tmp_path)
    checkpoint = tmp_path / "checkpoint-3"
    saved = cpu_scaler(4096.0)
    saved._lazy_init_scale_growth_tracker(torch.device("cpu"))
    torch.save(saved.state_dict(), checkpoint / "scaler.pt")
    return whole, str(checkpoint)


def test_a_float16_checkpoint_continues_without_a_scaler(started_in_float16, tmp_path, caplog):
    whole, checkpoint = started_in_float16
    logging.getLogger("unsloth").propagate = True
    with caplog.at_level(logging.WARNING):
        resumed = train(tmp_path / "again", resume = checkpoint)
    assert resumed.state.global_step == 6
    losses = lambda t: [x["loss"] for x in t.state.log_history if "loss" in x]
    assert losses(resumed) == losses(whole)
    assert torch.equal(resumed.model.lin.weight, whole.model.lin.weight)
    assert any(
        "float16" in r.getMessage() and "scaler.pt" in r.getMessage() for r in caplog.records
    )


def test_a_run_with_a_scaler_still_gets_the_saved_scale(started_in_float16):
    _, checkpoint = started_in_float16
    trainer = Trainer(
        model = Net(), args = TrainingArguments(output_dir = checkpoint, report_to = "none", use_cpu = True)
    )
    trainer.accelerator.scaler = cpu_scaler(65536.0)
    trainer._load_scaler(checkpoint)
    assert trainer.accelerator.scaler.get_scale() == 4096.0


def test_a_bfloat16_checkpoint_says_nothing(tmp_path, caplog):
    train(tmp_path)
    assert not os.path.exists(tmp_path / "checkpoint-3" / "scaler.pt")
    with caplog.at_level(logging.WARNING):
        train(tmp_path / "again", resume = str(tmp_path / "checkpoint-3"))
    assert not any("scaler.pt" in r.getMessage() for r in caplog.records)
