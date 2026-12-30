# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""FastModel trains every weight of a module in modules_to_save, also those the module owns itself."""

import peft
import pytest
import torch
import transformers

import unsloth  # noqa: F401  (must precede transformers)
from unsloth.models.vision import FastBaseModel


class _Bank(torch.nn.Module):
    """Stacked experts: weights of its own, no child with a .weight."""

    def __init__(self, dtype):
        super().__init__()
        self.up = torch.nn.Parameter(torch.randn(2, 8, 8, dtype = dtype))
        self.bias = torch.nn.Parameter(torch.zeros(2, 8, dtype = dtype))

    def forward(self, x):
        return x + torch.einsum("bi,eij->bj", x, self.up) + self.bias.sum(0)


class _Mixed(torch.nn.Module):
    """A gate that is a Linear beside a scale of its own."""

    def __init__(self, dtype):
        super().__init__()
        self.gate = torch.nn.Linear(8, 8, bias = False, dtype = dtype)
        self.scale = torch.nn.Parameter(torch.ones(8, dtype = dtype))

    def forward(self, x):
        return self.gate(x) * self.scale


class _Config(transformers.PretrainedConfig):
    model_type = "saved_copy_test"


class _Model(transformers.PreTrainedModel):
    config_class = _Config

    def __init__(self, config, dtype):
        super().__init__(config)
        self.embed = torch.nn.Embedding(8, 8, dtype = dtype)
        self.q_proj = torch.nn.Linear(8, 8, bias = False, dtype = dtype)
        self.experts = _Bank(dtype)
        self.router = _Mixed(dtype)

    def get_input_embeddings(self):
        return self.embed

    def forward(self, ids):
        return self.router(self.experts(self.q_proj(self.embed(ids))))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_every_weight_of_a_saved_module_trains(dtype):
    torch.manual_seed(0)
    model = _Model(_Config(), dtype).requires_grad_(False)
    config = peft.LoraConfig(r = 2, target_modules = ["q_proj"], modules_to_save = ["experts", "router"])
    model = peft.get_peft_model(model, config)
    # trust_remote_code skips the check that a trainer import patched the training loop.
    model = FastBaseModel.post_patch_model(
        model, use_gradient_checkpointing = False, trust_remote_code = True
    )
    saved = {n: p for n, p in model.named_parameters() if ".modules_to_save." in n}
    assert len(saved) == 4 and all(p.requires_grad for p in saved.values())
    assert not any(p.requires_grad for n, p in model.named_parameters() if "original_module" in n)
    if dtype == torch.float16:
        assert all(p.dtype == torch.float32 for p in saved.values())
