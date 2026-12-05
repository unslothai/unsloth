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


def test_per_expert_lists_keep_adafactor():
    # Per-expert lists keep each expert's tensors whole on its rank: nothing to refuse.
    caps.check(_query(ep = 2, optim = "adafactor", expert_lora = True, ep_stacks = False), cells = False)
    caps.check(_query(ep = 2, optim = "adafactor", mode = "full", ep_stacks = False), cells = False)


def test_ep_stacks_reads_the_shard_tags():
    from unsloth.models import ep_native
    from unsloth.models.ep_expert_lists import LIST

    def model(tag):
        m = torch.nn.Linear(2, 2)
        m.__dict__[ep_native._EP] = object()
        setattr(m.weight, ep_native._EP, tag)
        return m

    assert caps._ep_stacks(model((LIST, 4, 2)), 2) is False
    assert caps._ep_stacks(model((0, 1, 2, 4, 4, 2)), 2) is True
    assert caps._ep_stacks(model(("4bit", 4, 2)), 2) is True
    assert caps._ep_stacks(None, 2) is True


def test_ep_stacks_reads_an_unsharded_model():
    import transformers
    from transformers import Qwen3MoeConfig, Qwen3MoeForCausalLM

    config = Qwen3MoeConfig(
        vocab_size = 64,
        hidden_size = 16,
        intermediate_size = 32,
        moe_intermediate_size = 8,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        num_experts = 4,
        num_experts_per_tok = 2,
    )
    stacked = int(transformers.__version__.split(".")[0]) >= 5  # 4.x: per-expert ModuleList
    assert caps._ep_stacks(Qwen3MoeForCausalLM(config), 2) is stacked
