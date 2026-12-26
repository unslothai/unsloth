# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""The FP8 copy of a model whose experts Transformers splits again when it saves (OLMoE, Qwen3 MoE)."""

import pytest
import torch

from unsloth.models import loader_utils


def _olmoe():
    import transformers

    config = transformers.OlmoeConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 32,
        num_hidden_layers = 2,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        num_experts = 4,
    )
    model = transformers.OlmoeForCausalLM(config).to(torch.bfloat16)
    if not any(p.dim() == 3 for p in model.parameters()):
        pytest.skip("this Transformers keeps every expert as its own module")
    return model


def test_the_same_files_with_and_without_room(tmp_path):
    from safetensors.torch import load_file

    model = _olmoe()
    size = sum(p.nbytes for p in model.parameters() if p.dim() == 3)
    assert loader_utils._split_experts_in_host_ram(model, free = 2 * size) is None
    state = loader_utils._split_experts_in_host_ram(model, free = size)
    assert state.keys() == model.state_dict().keys()
    for name, p in model.named_parameters():
        assert torch.equal(state[name], p)
        assert (state[name].data_ptr() == p.data_ptr()) == (p.dim() != 3), name
    model.save_pretrained(tmp_path / "card")
    model.save_pretrained(tmp_path / "host", state_dict = state)
    card, host = (load_file(tmp_path / x / "model.safetensors") for x in ("card", "host"))
    assert card.keys() == host.keys()
    assert all(torch.equal(card[k], host[k]) for k in card)
    assert any("experts.0." in k for k in card)


def test_nothing_changes_without_expert_stacks_on_a_card():
    import transformers

    config = transformers.LlamaConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 32,
        num_hidden_layers = 1,
        num_attention_heads = 2,
        num_key_value_heads = 2,
    )
    assert loader_utils._split_experts_in_host_ram(transformers.LlamaForCausalLM(config), 0) is None
    assert loader_utils._split_experts_in_host_ram(_olmoe()) is None  # nothing on a card
