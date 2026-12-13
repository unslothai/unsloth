# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""CPU expert parallel resume of a lora_dtype = bfloat16 run whose adapters trained (and were saved) in float32:
the rank loader upcasts the freshly built bf16 adapters before copying, as the CPU Trainer resume does for a 1-GPU
checkpoint, instead of rounding the saved float32 updates to bf16."""

import os
import sys

import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_tp_native_oracle import tpn  # noqa: E402,F401  (the unsloth package stub: no GPU / triton import)
from unsloth_models_loader import load_models_module  # noqa: E402

epn = load_models_module("ep_native")


class _Adapter(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.base = torch.nn.Parameter(torch.zeros(8, 8, dtype = torch.bfloat16), requires_grad = False)
        self.lora_A = torch.nn.ParameterDict(
            {"default": torch.nn.Parameter(torch.zeros(4, 8, dtype = torch.bfloat16))}
        )
        self.experts = torch.nn.Module()
        self.experts.lora_B = torch.nn.ParameterDict(
            {"default": torch.nn.Parameter(torch.zeros(2, 8, 4, dtype = torch.bfloat16))}
        )


def _saved(model):
    g = torch.Generator().manual_seed(0)
    # float32 values with low bits a bf16 copy would round away
    return {
        n: (torch.randn(p.shape, generator = g) * 1e-3 + 0.1).float()
        for n, p in model.named_parameters()
        if ".lora_" in "." + n
    }


def test_float32_lora_of_bf16_request_loads_exactly():
    model = torch.nn.Module()
    model.layer = _Adapter()
    model._unsloth_cpu_lora_dtype = torch.bfloat16
    weights = _saved(model)
    assert len(weights) == 2
    before = {n: p for n, p in model.named_parameters()}
    epn._load_rank_weights(model, "unused", {"weights": weights})
    after = dict(model.named_parameters())
    for n, value in weights.items():
        assert (
            after[n] is before[n]
        )  # same Parameter objects (expert metadata, optimizer references)
        assert after[n].dtype == torch.float32
        assert torch.equal(after[n].detach(), value)
    assert after["layer.base"].dtype == torch.bfloat16  # frozen base weights keep their dtype


def test_bf16_checkpoint_and_unmarked_model_keep_the_plain_copy():
    model = torch.nn.Module()
    model.layer = _Adapter()
    model._unsloth_cpu_lora_dtype = torch.bfloat16
    weights = {n: v.to(torch.bfloat16) for n, v in _saved(model).items()}
    epn._load_rank_weights(model, "unused", {"weights": weights})
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())

    model = torch.nn.Module()
    model.layer = _Adapter()
    epn._load_rank_weights(model, "unused", {"weights": _saved(model)})
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())


def _peft_model(adapter_name):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(0)
    base = torch.nn.Sequential(torch.nn.Linear(8, 8), torch.nn.ReLU(), torch.nn.Linear(8, 8))
    config = LoraConfig(r = 4, target_modules = ["0", "2"], init_lora_weights = False)
    return get_peft_model(base, config, adapter_name = adapter_name)


@pytest.mark.parametrize("adapter_name", ["default", "custom"])
@pytest.mark.parametrize("safe", [True, False])
def test_resharded_float32_checkpoint_loads_exactly(tmp_path, adapter_name, safe):
    # Another layout: the rank loader is bypassed and the saved 1-GPU adapter (any adapter name, safetensors or
    # adapter_model.bin) is resharded into the bf16 adapters.
    pr = load_models_module("portable_resume")
    writer = _peft_model(adapter_name)
    with torch.no_grad():
        for n, p in writer.named_parameters():
            if ".lora_" in n:
                p.add_(torch.randn(p.shape) * 1e-3 + 0.1)
    writer.save_pretrained(str(tmp_path), safe_serialization = safe)
    saved = {n: p.detach().clone() for n, p in writer.named_parameters() if ".lora_" in n}

    model = _peft_model(adapter_name)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if ".lora_" in n:
                p.data = p.data.to(torch.bfloat16)
    model._unsloth_cpu_lora_dtype = torch.bfloat16
    before = dict(model.named_parameters())
    pr.portable_load_weights(model, str(tmp_path), lambda w: epn._float32_lora_for(model, w))
    after = dict(model.named_parameters())
    assert set(saved) and all(after[n] is before[n] for n in before)
    for n, value in saved.items():
        assert after[n].dtype == torch.float32
        assert torch.equal(after[n].detach(), value), n


def test_frozen_float32_adapter_alone_does_not_upcast_the_trainable_ones():
    model = torch.nn.Module()
    model.layer = _Adapter()
    model.layer.lora_A["frozen"] = torch.nn.Parameter(torch.zeros(4, 8), requires_grad = False)
    model._unsloth_cpu_lora_dtype = torch.bfloat16
    weights = {n: v.to(torch.bfloat16) for n, v in _saved(model).items()}
    weights["layer.lora_A.frozen"] = torch.ones(4, 8)  # float32, but no trainable adapter holds it
    epn._float32_lora_for(model, weights)
    assert model.layer.lora_A["default"].dtype == torch.bfloat16
    assert model.layer.experts.lora_B["default"].dtype == torch.bfloat16
