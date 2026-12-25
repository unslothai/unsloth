# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

"""The fast causal LM forwards run a lm_head that accelerate keeps in RAM (empty weight outside its own call)."""

import copy
import types

import pytest
import torch

hooks = pytest.importorskip("accelerate.hooks")

from transformers import LlamaConfig, LlamaForCausalLM, MistralConfig, MistralForCausalLM

SIZES = dict(
    vocab_size = 64,
    hidden_size = 16,
    intermediate_size = 32,
    num_hidden_layers = 1,
    num_attention_heads = 2,
    num_key_value_heads = 2,
    tie_word_embeddings = False,
)


def _llama_forward(model):
    from unsloth.models.llama import CausalLM_fast_forward
    return CausalLM_fast_forward(type(model.model).forward)


def _mistral_forward(model):
    from unsloth.models.mistral import MistralForCausalLM_fast_forward
    return MistralForCausalLM_fast_forward


@pytest.mark.parametrize(
    "config, cls, fast",
    [
        (LlamaConfig, LlamaForCausalLM, _llama_forward),
        (MistralConfig, MistralForCausalLM, _mistral_forward),
    ],
)
def test_offloaded_head_matches_a_resident_one(config, cls, fast):
    torch.manual_seed(0)
    resident = cls(config(**SIZES)).eval()
    offloaded = copy.deepcopy(resident)
    head = offloaded.lm_head
    weights = {name: value.clone() for name, value in head.state_dict().items()}
    hooks.attach_align_device_hook(head, execution_device = "cpu", offload = True, weights_map = weights)
    assert head.weight.device.type == "meta"
    ids = torch.arange(3, 12)[None]
    results = []
    for model in (resident, offloaded):
        forward = types.MethodType(fast(model), model)
        with torch.no_grad():
            whole = forward(input_ids = ids, attention_mask = torch.ones_like(ids)).logits
            last = forward(
                input_ids = ids, attention_mask = torch.ones_like(ids), num_logits_to_keep = 1
            ).logits
            one = forward(input_ids = ids[:, :1], attention_mask = torch.ones_like(ids[:, :1])).logits
        loss = forward(input_ids = ids, attention_mask = torch.ones_like(ids), labels = ids).loss
        loss.backward()
        results.append((whole, last, one, loss.detach(), model.model.embed_tokens.weight.grad))
    for a, b in zip(*results):
        assert torch.allclose(a, b, rtol = 1e-5, atol = 1e-6)
