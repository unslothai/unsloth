# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Training a Mamba model whose out_proj is stored packed (Nemotron-3-Nano NVFP4 / FP8), with LoRA elsewhere: the fused
training kernel reads `out_proj.weight` as a matrix, so it got packed codes and the first step crashed (PEFT refuses LoRA on out_proj for these models, so no adapter routed it away)."""

import importlib

import pytest
import torch
import torch.nn.functional as F

peft = pytest.importorskip("peft")

from unsloth.models._mamba_lora import patch_mamba_fused_lora

KERNEL = "mamba2_split_conv1d_scan_combined"


class PackedLinear(torch.nn.Linear):
    """A Linear that keeps 4-bit codes, two per byte, in `weight`."""

    def __init__(self, dense):
        super().__init__(dense.in_features, dense.out_features, bias = False, device = "meta")
        codes = (dense.weight.data * 100).round().clamp(-8, 7).to(torch.int8) & 15
        packed = (codes[:, ::2] | (codes[:, 1::2] << 4)).to(torch.uint8)
        self.weight = torch.nn.Parameter(packed, requires_grad = False)

    def dense(self):
        codes = torch.stack([self.weight & 15, self.weight >> 4], -1).flatten(-2).float()
        return torch.where(codes > 7, codes - 16, codes) / 100

    def forward(self, x):
        return F.linear(x, self.dense())


def _model(monkeypatch):
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "NemotronHForCausalLM"):
        pytest.skip("this transformers has no Nemotron-H")
    modeling = importlib.import_module("transformers.models.nemotron_h.modeling_nemotron_h")
    if not callable(getattr(modeling, KERNEL, None)):
        pytest.skip("this transformers has no fused Mamba-2 kernel")
    config = transformers.NemotronHConfig(
        vocab_size = 64,
        hidden_size = 32,
        layers_block_type = ["mamba", "mamba"],
        num_hidden_layers = 2,
        intermediate_size = 32,
        num_attention_heads = 2,
        num_key_value_heads = 2,
        tie_word_embeddings = False,
    )
    torch.manual_seed(0)
    model = transformers.NemotronHForCausalLM(config)
    seen = []

    def kernel(
        projected,
        *args,
        outproj_weight = None,
        **kwargs,
    ):
        seen.append(outproj_weight)
        width = outproj_weight.shape[1]
        return F.linear(projected[..., :width], outproj_weight)

    slot = getattr(modeling, KERNEL)
    if isinstance(slot, torch.nn.Module):
        # newer kernels package: a module whose copies sit in each mixer
        for module in [slot, *model.modules()]:
            if type(module) is type(slot):
                monkeypatch.setattr(module, "forward", kernel, raising = False)
    else:
        monkeypatch.setattr(modeling, KERNEL, kernel)
    return model, seen


def _train_step(model, targets):
    model = peft.get_peft_model(
        model, peft.LoraConfig(r = 4, lora_dropout = 0.0, target_modules = targets)
    )
    patch_mamba_fused_lora(model)
    model.train()
    ids = torch.arange(12)[None]
    loss = model(input_ids = ids, labels = ids, use_cache = False).loss
    loss.backward()
    grads = [p.grad for n, p in model.named_parameters() if "lora_B" in n]
    assert grads and all(g is not None and g.abs().sum() > 0 for g in grads)
    return loss.item()


def test_packed_out_proj_trains_without_the_fused_kernel(monkeypatch):
    model, seen = _model(monkeypatch)
    plain, _ = _model(monkeypatch)
    for a, b in zip(model.model.layers, plain.model.layers):
        a.mixer.out_proj = PackedLinear(a.mixer.out_proj)
        b.mixer.out_proj.weight.data = a.mixer.out_proj.dense()
    loss = _train_step(model, ["in_proj"])
    assert not seen
    plain.eval()
    ids = torch.arange(12)[None]
    want = plain(input_ids = ids, labels = ids, use_cache = False).loss.item()
    assert loss == pytest.approx(want, rel = 1e-5)


def test_dense_out_proj_keeps_the_fused_kernel(monkeypatch):
    model, seen = _model(monkeypatch)
    _train_step(model, ["in_proj"])
    assert len(seen) == 2 and all(w.is_floating_point() for w in seen)
