# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import importlib.util
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F


class _Policy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lm_head = torch.nn.Linear(2, 3)
        rows = torch.tensor(
            [[2.0, 0.0, -1.0], [0.0, 1.0, -2.0], [1.0, 3.0, 0.0], [4.0, 0.0, 0.0]]
        )
        self.logits = torch.nn.Parameter(torch.stack((rows, torch.zeros_like(rows)), dim = 1))

    def get_output_embeddings(self):
        return self.lm_head

    def forward(self, **kwargs):
        return SimpleNamespace(logits = self.logits)


def _select_logps(logits, labels):
    return logits.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)


@pytest.mark.parametrize("objective", ["sft", "hinge"])
def test_weighted_dpo_loss_and_gradients(monkeypatch, objective):
    path = Path(__file__).resolve().parents[1] / "unsloth" / "models" / "dpo.py"
    spec = importlib.util.spec_from_file_location("_unsloth_dpo_weighting_test", path)
    dpo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dpo)
    monkeypatch.setenv("UNSLOTH_FUSED_PREFERENCE_LOSS", "1")
    # A policy that returns logits uses the CPU fallback scorer and precomputed reference scores.
    monkeypatch.setattr(dpo, "_zoo_kernels", lambda: (None, None))
    monkeypatch.setattr(dpo, "_logit_transforms", lambda model: (0.0, 0.0, 0.0))
    monkeypatch.setitem(
        sys.modules,
        "trl.trainer.dpo_trainer",
        SimpleNamespace(disable_gradient_checkpointing = None, use_adapter = None),
    )
    monkeypatch.setitem(
        sys.modules, "trl.trainer.utils", SimpleNamespace(selective_log_softmax = _select_logps)
    )
    monkeypatch.setitem(sys.modules, "accelerate.utils", SimpleNamespace(is_peft_model = None))

    model = _Policy()
    input_ids = torch.tensor([[0, 0], [0, 1], [0, 2], [0, 1]])
    ref_chosen = torch.tensor([-1.3, -2.0])
    ref_rejected = torch.tensor([-0.9, -0.6])
    inputs = {
        "input_ids": input_ids,
        "completion_mask": torch.tensor([[0, 1]] * 4),
        "attention_mask": torch.ones_like(input_ids),
        "ref_chosen_logps": ref_chosen,
        "ref_rejected_logps": ref_rejected,
    }
    trainer = SimpleNamespace(
        model = model,
        loss_types = [objective],
        loss_weights = [1.0],
        precompute_ref_logps = True,
        f_divergence_type = "reverse_kl",
        beta = 0.1,
        ld_alpha = None,
        use_weighting = True,
        accelerator = SimpleNamespace(
            device = torch.device("cpu"),
            unwrap_model = lambda model: model,
            gather = lambda tensor: tensor,
            gather_for_metrics = lambda tensor: tensor,
        ),
        _metrics = {"train": defaultdict(list)},
        _total_train_tokens = 0,
    )
    loss = dpo.unsloth_fused_dpo_compute_loss_v1(trainer, model, inputs, trl_semantics = {})
    assert loss is not None
    loss.backward()

    logits = model.logits.detach().clone().requires_grad_(True)
    labels = input_ids[:, 1]
    log_probs = logits[:, 0].log_softmax(-1)
    logps = log_probs[torch.arange(len(labels)), labels]
    scores = logps - (2 * log_probs).logsumexp(-1)
    chosen_scores, rejected_scores = scores.detach().chunk(2)
    pair_weights = (chosen_scores + rejected_scores).exp()
    if objective == "sft":
        unweighted = F.cross_entropy(logits[:2, 0], labels[:2])
    else:
        chosen_ratio = logps[:2] - ref_chosen
        rejected_ratio = logps[2:] - ref_rejected
        unweighted = (1 - trainer.beta * (chosen_ratio - rejected_ratio)).clamp_min(0)
    expected = (unweighted * pair_weights).mean()
    expected.backward()
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(model.logits.grad, logits.grad)
