# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""transformers 5.25 removed FalconMambaMixer's fused `mamba_inner_fn` branch, but its forward still computes
``self.dt_proj.weight @ time_step``. The Mamba LoRA patch only engaged on mixers that call a fused kernel, so
from 5.25 a LoRA adapter on dt_proj was silently skipped: unmerged logits stopped matching the merged model
and the adapter got no gradient."""

import importlib.util
import pathlib
import sys

import pytest
import torch

peft = pytest.importorskip("peft")
modeling = pytest.importorskip("transformers.models.falcon_mamba.modeling_falcon_mamba")

_FIX = pathlib.Path(__file__).resolve().parents[1] / "unsloth" / "models" / "_mamba_lora.py"


def _patch_fn():
    spec = importlib.util.spec_from_file_location("_unsloth_mamba_lora_raw_read", _FIX)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.patch_mamba_fused_lora


def _model():
    from transformers import FalconMambaConfig, FalconMambaForCausalLM

    torch.manual_seed(0)
    config = FalconMambaConfig(
        vocab_size = 64,
        hidden_size = 32,
        state_size = 8,
        num_hidden_layers = 2,
        expand = 2,
        conv_kernel = 4,
        time_step_rank = 4,
        use_mambapy = False,
    )
    model = FalconMambaForCausalLM(config).float()
    lora = peft.LoraConfig(
        r = 4, lora_alpha = 8, target_modules = ["x_proj", "dt_proj"], lora_dropout = 0.0
    )
    model = peft.get_peft_model(model, lora)
    for name, param in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(param, std = 0.5)
    return model


def _ids():
    return torch.randint(0, 64, (2, 12), generator = torch.Generator().manual_seed(1))


def test_eval_logits_match_the_merged_model():
    model = _model()
    _patch_fn()(model)
    model.eval()
    ids = _ids()
    with torch.no_grad():
        unmerged = model(input_ids = ids).logits
        merged = model.merge_and_unload()(input_ids = ids).logits
    assert torch.allclose(unmerged, merged, atol = 1e-5), (unmerged - merged).abs().max()


def test_dt_proj_adapter_gets_a_gradient_in_training():
    model = _model()
    _patch_fn()(model)
    model.train()
    ids = _ids()
    model(input_ids = ids, labels = ids).loss.backward()
    grads = {n: p.grad for n, p in model.named_parameters() if "dt_proj" in n and "lora_" in n}
    assert grads, "no dt_proj adapter"
    for name, grad in grads.items():
        assert grad is not None and grad.abs().sum() > 0, name
