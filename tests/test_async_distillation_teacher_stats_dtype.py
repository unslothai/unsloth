# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""TRL >= 1.19 AsyncDistillation: float32 per-teacher stats on an empty rank; warn on beta = 1 without tail."""

import importlib.util
import logging
import types

import pytest
import torch

import unsloth.models.rl as rl

# trl 1.19 experimental/async_distillation/async_distillation_trainer.py, the n_valid == 0 branch of _compute_loss.
_TRL_SOURCE = """
import torch


class AsyncDistillationTrainer:
    def _compute_loss(self, hidden_valid, num_teachers, scored):
        if not scored:
            local_jsd_sum = hidden_valid.new_zeros(())
            local_per_teacher_stats = hidden_valid.new_zeros(3 * num_teachers)
        else:
            local_jsd_sum = hidden_valid.float().sum()
            local_per_teacher_stats = hidden_valid.float().sum().repeat(3 * num_teachers)
        return local_jsd_sum, local_per_teacher_stats
"""


def _trainer_class(tmp_path, source = _TRL_SOURCE):
    path = tmp_path / "fake_async_distillation_trainer.py"
    path.write_text(source)
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.AsyncDistillationTrainer


def test_empty_rank_per_teacher_stats_are_float32(tmp_path):
    cls = _trainer_class(tmp_path)
    hidden = torch.zeros(0, 8, dtype = torch.bfloat16)
    assert cls()._compute_loss(hidden, 2, False)[1].dtype == torch.bfloat16
    rl._patch_async_distill_teacher_stats(cls)
    patched = cls._compute_loss
    assert patched._unsloth_teacher_stats_fp32
    empty = cls()._compute_loss(hidden, 2, False)[1]
    scored = cls()._compute_loss(torch.ones(3, 8, dtype = torch.bfloat16), 2, True)[1]
    assert empty.dtype == scored.dtype == torch.float32 and empty.shape == scored.shape == (6,)
    rl._patch_async_distill_teacher_stats(cls)
    assert cls._compute_loss is patched


def test_changed_trl_source_is_left_alone(tmp_path):
    cls = _trainer_class(
        tmp_path,
        _TRL_SOURCE.replace("new_zeros(3 * num_teachers)", "new_zeros(3 * num_teachers + 1)"),
    )
    original = cls._compute_loss
    rl._patch_async_distill_teacher_stats(cls)
    assert cls._compute_loss is original


@pytest.mark.parametrize(
    "beta, tail, warns",
    [(1.0, False, True), (1.0, True, False), (0.5, False, False), (0.0, False, False)],
)
def test_reverse_kl_without_tail_warns(beta, tail, warns, monkeypatch):
    messages = []
    monkeypatch.setattr(rl.logger, "warning", lambda message, *a, **k: messages.append(message))
    rl._warn_async_distill_zero_loss(types.SimpleNamespace(beta = beta, add_tail_bucket = tail))
    assert bool(messages) == warns
    student = torch.randn(4, 1, requires_grad = True)
    s = student - torch.logsumexp(student, -1, keepdim = True)
    loss = (s.exp() * (s - torch.zeros_like(s))).sum()
    (g,) = torch.autograd.grad(loss, student)
    assert loss.item() == 0.0 and g.abs().max().item() == 0.0


def test_installed_trl_source_is_patched():
    module = pytest.importorskip("trl.experimental.async_distillation.async_distillation_trainer")
    rl.patch_trl_async_distillation()
    assert getattr(
        module.AsyncDistillationTrainer._compute_loss, "_unsloth_teacher_stats_fp32", False
    )
