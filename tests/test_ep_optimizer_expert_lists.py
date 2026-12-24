# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The ep x optimizer refusal (another Muon / torch's Adafactor on sliced expert stacks) spares per-expert list layouts, whose
ranks hold every local expert tensor whole. CPU."""

import pytest
import torch

from unsloth import parallel_capabilities as caps


def _query(**kw):
    return caps.Query(trainer = "trainer", moe = True, torch = caps._torch_version(), ep = 2, **kw)


@pytest.mark.parametrize("optim", ["torch.optim.adafactor", "torch.optim.muon"])
@pytest.mark.parametrize("trains_experts", [dict(expert_lora = True), dict(mode = "full")])
def test_stacks_refused_lists_kept(optim, trains_experts):
    with pytest.raises(NotImplementedError, match = r"^Unsloth: ep x optimizer: "):
        caps.check(_query(optim = optim, **trains_experts), cells = False)
    caps.check(_query(optim = optim, ep_stacks = False, **trains_experts), cells = False)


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
