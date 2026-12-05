# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""PEFT's bias = "all" / "lora_only" keeps the fused LoRA kernels on projections without a base bias.

Those settings only unfreeze base biases that exist. Llama has none in its projections, so the adapter
trains exactly the LoRA weights either way, and the fused kernels must be installed and match PEFT's
forward. A projection that has a base bias keeps PEFT's forward through its own per-layer check.
"""

from __future__ import annotations

import pytest
import torch

from real_accelerator import has_real_cuda


def _loss_and_grads(model, ids):
    model.zero_grad(set_to_none = True)
    out = model(input_ids = ids, labels = ids)
    out.loss.backward()
    grads = {
        name: param.grad.detach().float().clone()
        for name, param in model.named_parameters()
        if param.requires_grad and param.grad is not None
    }
    return out.loss.detach().float().item(), grads


@pytest.mark.gpu
@pytest.mark.skipif(
    not has_real_cuda(),
    reason = "loads a real checkpoint through FastLanguageModel; needs an accelerator",
)
@pytest.mark.parametrize("bias", ["all", "lora_only"])
def test_peft_bias_keeps_fused_lora_and_matches_peft(bias):
    from unsloth import FastLanguageModel
    from unsloth.kernels import apply_lora_o, apply_lora_qkv
    from unsloth.models import llama as llama_module

    model, _tokenizer = FastLanguageModel.from_pretrained(
        "unsloth/Llama-3.2-1B-Instruct",
        max_seq_length = 256,
        load_in_4bit = True,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r = 8,
        lora_alpha = 16,
        lora_dropout = 0,
        bias = bias,
        target_modules = [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        random_state = 0,
    )
    layers = model.base_model.model.model.layers
    assert all(layer.self_attn.apply_qkv is apply_lora_qkv for layer in layers)
    assert all(layer.self_attn.apply_o is apply_lora_o for layer in layers)
    assert all(llama_module._fused_lora_mlp_slot(layer.mlp) is not None for layer in layers)

    # No projection has a base bias, so the trainable set is the LoRA weights alone.
    trainable = [name for name, param in model.named_parameters() if param.requires_grad]
    assert trainable and all("lora_A" in name or "lora_B" in name for name in trainable), trainable

    torch.manual_seed(0)
    with torch.no_grad():
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(0, 0.02)
    model.train()
    ids = torch.randint(100, 20000, (2, 128), device = "cuda")
    loss_fused, grads_fused = _loss_and_grads(model, ids)

    # Reference: the same weights through PEFT's forward.
    n = llama_module._decline_fused_lora_for_fsdp(model, reason = "test reference")
    assert n == 3 * len(layers)
    loss_peft, grads_peft = _loss_and_grads(model, ids)

    assert grads_fused.keys() == grads_peft.keys()
    assert abs(loss_fused - loss_peft) <= 2e-3 * abs(loss_peft) + 1e-3
    num = sum((grads_fused[k] - grads_peft[k]).pow(2).sum() for k in grads_peft).sqrt()
    den = sum(grads_peft[k].pow(2).sum() for k in grads_peft).sqrt()
    assert den > 0
    assert (num / den).item() < 3e-2, (num / den).item()
