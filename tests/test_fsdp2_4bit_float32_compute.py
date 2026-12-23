# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native FSDP2 gathers frozen weights in the dtype the model computes in. On a CPU without bfloat16 a 4-bit
model computes in float32, but TRL casts its LoRA weights to bfloat16: the gather then took bfloat16, and the
lm_head met float32 hidden states ("expected m1 and m2 to have the same dtype")."""

from types import SimpleNamespace

import pytest
import torch

bnb = pytest.importorskip("bitsandbytes")


class _LoraLayer(torch.nn.Module):
    """As PEFT's Linear4bit: shows its base layer's weight, has no compute_dtype."""

    def __init__(self, compute, lora):
        super().__init__()
        self.base_layer = bnb.nn.Linear4bit(64, 64, bias = False, compute_dtype = compute)
        self.lora_A = torch.nn.Linear(64, 4, bias = False, dtype = lora)

    @property
    def weight(self):
        return self.base_layer.weight


def _model(compute, frozen, lora, config):
    model = torch.nn.Module()
    model.proj = _LoraLayer(compute, lora)
    model.norm = torch.nn.LayerNorm(64, dtype = frozen)
    model.lm_head = torch.nn.Linear(64, 32, bias = False, dtype = frozen)
    for module in (model.norm, model.lm_head):
        module.requires_grad_(False)
    model.config = SimpleNamespace(dtype = config)
    return model


@pytest.mark.parametrize("config", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("lora", [torch.bfloat16, torch.float32])
def test_float32_4bit_model_is_gathered_as_stored(lora, config):
    from unsloth.models.fsdp2_native import _compute_dtype
    assert _compute_dtype(_model(torch.float32, torch.float32, lora, config)) is None


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("compute", [None, torch.float32])
def test_16bit_models_keep_their_dtype(dtype, compute):
    """compute None: 4-bit layers in the frozen weights' own dtype; float32: only the 4-bit layers differ."""
    from unsloth.models.fsdp2_native import _compute_dtype

    model = _model(compute or dtype, dtype, torch.float32, dtype)
    assert _compute_dtype(model) == dtype
