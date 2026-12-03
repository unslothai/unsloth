# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""ServerDistillation with beta=1 and loss_add_tail=False: TRL's loss renormalises the one-token reverse KL support,
so loss and gradient are exactly 0 on every batch. Unsloth keeps TRL's behaviour and warns once. CPU only."""

from __future__ import annotations

import os
import warnings

import pytest

torch = pytest.importorskip("torch")
os.environ.setdefault("UNSLOTH_COMPILE_DISABLE", "1")
import unsloth  # noqa: F401,E402

sd = pytest.importorskip("trl.experimental.server_distillation.server_distillation_trainer")
from unsloth.models import _server_distillation as usd  # noqa: E402

if not hasattr(sd.ServerDistillationTrainer, "_compute_sparse_top_1_divergence_loss"):
    pytest.skip("this TRL has no sparse top-1 ServerDistillation loss", allow_module_level = True)


def _bare(cls, beta, tail):
    trainer = object.__new__(cls)
    trainer.beta, trainer.loss_add_tail, trainer.reverse_kl_top_1_mode = beta, tail, "sampled"
    return trainer


def _top1_loss(trainer, seed = 0):
    gen = torch.Generator().manual_seed(seed)
    B, T, V = 2, 5, 11
    logits = torch.randn(B, T, V, generator = gen, dtype = torch.float64, requires_grad = True)
    student = torch.log_softmax(logits, -1)
    teacher = torch.log_softmax(torch.randn(B, T, V, generator = gen, dtype = torch.float64), -1)
    tokens = torch.randint(0, V, (B, T), generator = gen)
    top1 = teacher.argmax(-1)
    labels = tokens.clone()
    labels[1, 3:] = -100
    loss = trainer._compute_sparse_top_1_divergence_loss(
        student_log_probs = student,
        teacher_top1_token_ids = top1,
        teacher_top1_logprobs = teacher.gather(-1, top1.unsqueeze(-1)).squeeze(-1),
        reverse_token_ids = tokens,
        reverse_teacher_logprobs = teacher.gather(-1, tokens.unsqueeze(-1)).squeeze(-1),
        labels = labels,
    )
    loss.backward()
    return loss.detach(), logits.grad


def test_trl_reverse_kl_without_tail_has_no_gradient():
    loss, grad = _top1_loss(_bare(sd.ServerDistillationTrainer, 1.0, False))
    assert loss == 0 and torch.count_nonzero(grad) == 0
    # The tail bucket (TRL default) or a mixed beta gives the loss a gradient.
    for beta, tail in ((1.0, True), (0.5, False)):
        loss, grad = _top1_loss(_bare(sd.ServerDistillationTrainer, beta, tail))
        assert torch.count_nonzero(grad) > 0, (beta, tail)


def _wrapped_class():
    calls = []

    class _UnslothServerDistillationTrainer(sd.ServerDistillationTrainer):
        def compute_loss(
            self,
            model,
            inputs,
            return_outputs = False,
            num_items_in_batch = None,
        ):
            calls.append(1)
            return torch.zeros(())

    assert usd.wrap_server_distillation(_UnslothServerDistillationTrainer)
    return _UnslothServerDistillationTrainer, calls


def _zero_warnings(cls, trainer):
    with warnings.catch_warnings(record = True) as caught:
        warnings.simplefilter("always")
        for _ in range(3):
            cls.compute_loss(trainer, None, {})
    return [w for w in caught if "trains nothing" in str(w.message)]


@pytest.mark.parametrize(
    "beta,tail,warned",
    [
        (1.0, False, True),
        (1, False, True),
        (1.0, True, False),
        (0.5, False, False),
        (0.0, False, False),
    ],
)
def test_zero_reverse_kl_config_warns_once(monkeypatch, beta, tail, warned):
    monkeypatch.setenv(
        "UNSLOTH_SERVER_DISTILLATION_FUSED", "0"
    )  # TRL's own compute_loss behind the gate
    cls, calls = _wrapped_class()
    caught = _zero_warnings(cls, _bare(cls, beta, tail))
    assert len(caught) == (1 if warned else 0)
    assert calls == [1, 1, 1]  # TRL's loss still runs: parity is kept


def test_user_loss_override_is_not_flagged(monkeypatch):
    monkeypatch.setenv("UNSLOTH_SERVER_DISTILLATION_FUSED", "0")
    cls, calls = _wrapped_class()

    class User(cls):
        def _compute_sparse_top_1_divergence_loss(self, *args, **kwargs):
            return torch.ones(())

    assert not _zero_warnings(cls, _bare(User, 1.0, False))
    assert calls == [1, 1, 1]
