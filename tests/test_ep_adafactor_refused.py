# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Adafactor under expert parallel is refused: an expert's update depends on the other experts its rank holds
(the whole local tensor's RMS scales the step), so ep ranks diverge from one GPU. CPU."""

import pytest
import torch

from unsloth import parallel_capabilities as caps


def _query(**kw):
    return caps.Query(trainer = "trainer", moe = True, torch = caps._torch_version(), **kw)


@pytest.mark.parametrize("optim", ["adafactor", "transformers.optimization.adafactor"])
def test_adafactor_refused_under_expert_parallel(optim):
    with pytest.raises(
        NotImplementedError, match = r"^Unsloth: ep x optimizer: Adafactor under expert parallel"
    ):
        caps.check(_query(ep = 2, optim = optim), cells = False)


def test_other_layouts_and_optimizers_unchanged():
    caps.check(_query(ep = 1, optim = "adafactor"), cells = False)
    caps.check(_query(dp = 2, optim = "adafactor"), cells = False)
    caps.check(_query(ep = 2, optim = "adamw_torch"), cells = False)


def test_why_an_expert_split_changes_adafactor_updates():
    # The defect the refusal guards: the same expert stack stepped whole (1 GPU) and as two ep halves.
    from transformers.optimization import Adafactor

    g = torch.Generator().manual_seed(0)
    full = torch.randn(4, 6, 5, generator = g)
    full[2:] *= 10.0  # experts of different scale
    grad = torch.randn(4, 6, 5, generator = g)

    def step(t, grad_t):
        p = torch.nn.Parameter(t.clone())
        p.grad = grad_t.clone()
        Adafactor([p], lr = None, relative_step = True, scale_parameter = True, warmup_init = False).step()
        return p.detach() - t

    whole = step(full, grad)
    split = torch.cat([step(full[:2], grad[:2]), step(full[2:], grad[2:])])
    rel = ((whole - split).norm() / whole.norm()).item()
    assert rel > 0.05, rel
