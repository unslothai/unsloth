# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Adafactor training expert stacks under expert parallel is refused: the whole local tensor's update RMS clips
each step, so an expert's update depends on the other experts its rank holds. CPU."""

import pytest
import torch

from unsloth import parallel_capabilities as caps


def _query(**kw):
    return caps.Query(trainer = "trainer", moe = True, torch = caps._torch_version(), **kw)


@pytest.mark.parametrize("optim", ["adafactor", "transformers.optimization.adafactor"])
@pytest.mark.parametrize("trains_experts", [dict(expert_lora = True), dict(mode = "full")])
def test_adafactor_on_experts_refused_under_expert_parallel(optim, trains_experts):
    with pytest.raises(NotImplementedError, match = r"^Unsloth: ep x optimizer: Adafactor training"):
        caps.check(_query(ep = 2, optim = optim, **trains_experts), cells = False)


def test_other_layouts_and_optimizers_unchanged():
    caps.check(_query(ep = 1, optim = "adafactor", expert_lora = True), cells = False)
    caps.check(_query(dp = 2, optim = "adafactor", expert_lora = True), cells = False)
    caps.check(_query(ep = 2, optim = "adamw_torch", expert_lora = True), cells = False)
    # LoRA off the experts: Adafactor steps only replicated tensors.
    caps.check(_query(ep = 2, optim = "adafactor"), cells = False)
    caps.check(_query(ep = 2, optim = "adafactor", mode = "qlora"), cells = False)


def test_why_an_expert_split_changes_adafactor_updates():
    # Trainer's optim="adafactor" kwargs; one expert stack stepped whole (1 GPU) and as two ep halves.
    from transformers.optimization import Adafactor

    g = torch.Generator().manual_seed(0)
    full = torch.randn(4, 6, 5, generator = g)
    grad = torch.randn(4, 6, 5, generator = g)
    grad[2:] *= 10.0

    def step(t, grad_t):
        p = torch.nn.Parameter(t.clone())
        opt = Adafactor([p], lr = 1e-3, scale_parameter = False, relative_step = False)
        for _ in range(3):
            p.grad = grad_t.clone()
            opt.step()
        return p.detach() - t

    whole = step(full, grad)
    split = torch.cat([step(full[:2], grad[:2]), step(full[2:], grad[2:])])
    assert ((whole - split).norm() / whole.norm()).item() > 1e-4
