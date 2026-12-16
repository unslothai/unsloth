# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The shared scheduler belongs to rank zero. PP stages need their own parameter-group layout."""

from types import SimpleNamespace

import pytest
import torch

from unsloth.models import tp_native


def _trainer(rates, writer):
    model = torch.nn.Sequential(*(torch.nn.Linear(4, 4) for _ in rates))
    optimizer = torch.optim.AdamW(
        [{"params": layer.parameters(), "lr": lr} for layer, lr in zip(model, rates)]
    )
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1 / (step + 1))
    return SimpleNamespace(
        model = model,
        optimizer = optimizer,
        lr_scheduler = schedule,
        args = SimpleNamespace(should_save = writer),
    )


@pytest.mark.parametrize("rates", [[0.003], [0.003, 0.004], [0.003, 0.004, 0.005]])
def test_pp_resume_restores_stage_lrs(tmp_path, monkeypatch, rates):
    # Simulate a non-writing stage with fewer, equally many or more groups than the writer.
    from transformers.trainer import SCHEDULER_NAME

    monkeypatch.setattr(tp_native, "_pp_size", lambda model: 2)
    owner = _trainer([0.001, 0.002], True)
    local = _trainer(rates, False)
    for trainer in (owner, local):
        trainer.optimizer.step()
        trainer.lr_scheduler.step()
    torch.save(owner.lr_scheduler.state_dict(), tmp_path / SCHEDULER_NAME)
    tp_native._tp_save_optimizer_and_scheduler(local, str(tmp_path))
    resumed = _trainer(rates, False)
    tp_native._tp_load_optimizer_and_scheduler(resumed, str(tmp_path))
    assert resumed.lr_scheduler.base_lrs == rates
    for trainer in (local, resumed):
        trainer.optimizer.step()
        trainer.lr_scheduler.step()
    assert resumed.lr_scheduler.get_last_lr() == local.lr_scheduler.get_last_lr()


def test_non_pipeline_scheduler_stays_shared(tmp_path, monkeypatch):
    monkeypatch.setattr(tp_native, "_pp_size", lambda model: 1)
    trainer = _trainer([0.003], True)
    trainer.optimizer.step()
    trainer.lr_scheduler.step()
    tp_native._tp_save_optimizer_and_scheduler(trainer, str(tmp_path))
    resumed = _trainer([0.003], True)
    payload = tp_native._tp_resume_payload(resumed, str(tmp_path))
    assert "pp_scheduler" not in payload
    tp_native._tp_load_optimizer_and_scheduler(resumed, str(tmp_path))
    assert resumed.lr_scheduler.get_last_lr() == trainer.lr_scheduler.get_last_lr()
