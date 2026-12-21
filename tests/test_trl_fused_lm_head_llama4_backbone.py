# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""TRL's fused LM head runs `model.base_model` and reads `.last_hidden_state`. Llama4ForCausalLM declares
base_model_prefix = "language_model" but keeps its decoder at `.model`, so base_model is the causal LM itself and
SFTTrainer's first step failed. Unsloth points base_model at the decoder for each fused call only."""

from __future__ import annotations

import pytest
import torch

import unsloth  # noqa: F401  (installs the TRL patches)

tu = pytest.importorskip("trl.trainer.utils")
if not hasattr(tu, "add_fused_lm_head"):
    pytest.skip("this TRL has no fused LM head", allow_module_level = True)
transformers = pytest.importorskip("transformers")
if not hasattr(transformers, "Llama4ForCausalLM"):
    pytest.skip("this transformers has no Llama 4", allow_module_level = True)


def _tiny_llama4():
    from transformers import Llama4ForCausalLM, Llama4TextConfig

    config = Llama4TextConfig(
        vocab_size = 64,
        hidden_size = 32,
        intermediate_size = 64,
        intermediate_size_mlp = 64,
        num_hidden_layers = 2,
        num_attention_heads = 4,
        num_key_value_heads = 2,
        head_dim = 8,
        num_local_experts = 2,
        num_experts_per_tok = 1,
        interleave_moe_layer_step = 1,
        no_rope_layers = [1, 1],
        attention_chunk_size = 16,
    )
    torch.manual_seed(0)
    return Llama4ForCausalLM(config).eval()


def test_fused_lm_head_runs_the_llama4_decoder():
    model = _tiny_llama4()
    assert model.base_model is model  # the premise: base_model falls back to the causal LM
    ids = torch.randint(0, 64, (1, 8), generator = torch.Generator().manual_seed(1))
    with torch.no_grad():
        stock = model(input_ids = ids, labels = ids).loss
    tu.add_fused_lm_head(model)
    with torch.no_grad():
        fused = model(input_ids = ids, labels = ids, fused_lm_head = True).loss
    torch.testing.assert_close(fused, stock, rtol = 1e-4, atol = 1e-4)
    # The decoder is only the backbone for the call: checkpoint key handling keeps the class prefix.
    assert "base_model_prefix" not in vars(model)
    assert model.base_model_prefix == "language_model" and model.base_model is model


def test_fused_lm_head_wrapper_survives_deepcopy_and_reapplication():
    import copy

    model = _tiny_llama4()
    ids = torch.randint(0, 64, (1, 8), generator = torch.Generator().manual_seed(2))
    with torch.no_grad():
        stock = model(input_ids = ids, labels = ids).loss
    tu.add_fused_lm_head(model)
    clone = copy.deepcopy(model)
    # The copy's forward runs the copy: a perturbed copy changes the copy's loss only.
    with torch.no_grad():
        clone.lm_head.weight.mul_(2.0)
        fused = model(input_ids = ids, labels = ids, fused_lm_head = True).loss
        cloned = clone(input_ids = ids, labels = ids, fused_lm_head = True).loss
    torch.testing.assert_close(fused, stock, rtol = 1e-4, atol = 1e-4)
    assert not torch.allclose(cloned, stock)
    tu.add_fused_lm_head(model)
    with torch.no_grad():
        again = model(input_ids = ids, labels = ids, fused_lm_head = True).loss
    torch.testing.assert_close(again, stock, rtol = 1e-4, atol = 1e-4)
