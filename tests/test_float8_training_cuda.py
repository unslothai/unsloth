# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""float8_training on a real fp8 GPU: token counts not divisible by 16 train in eager and compiled mode,
an offloaded (CPU) embedding does not block conversion of the CUDA linears, and the compiled tensorwise
weight gradient is finite (the sm89 square-tile transpose)."""

from __future__ import annotations

import importlib.util

import pytest
import torch

pytestmark = [
    pytest.mark.skipif(importlib.util.find_spec("torchao") is None, reason = "require torchao"),
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9),
        reason = "require an fp8 GPU",
    ),
]

from unsloth.models import float8_training as f8t  # noqa: E402


def _config(recipe):
    from torchao.float8 import Float8LinearConfig
    return Float8LinearConfig.from_recipe_name(recipe)


def _mlp():
    torch.manual_seed(0)
    return torch.nn.Sequential(
        torch.nn.Linear(256, 512, bias = False),
        torch.nn.GELU(),
        torch.nn.Linear(512, 256, bias = False),
    ).to("cuda", torch.bfloat16)


@pytest.mark.parametrize("recipe", ["tensorwise", "rowwise"])
@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("tokens", [1, 7, 17, 33])
def test_unaligned_token_counts_backward(recipe, compiled, tokens):
    model = _mlp()
    names = f8t.convert_model_to_float8_training(model, _config(recipe), size_filter = False)
    assert len(names) == 2
    fn = torch.compile(model) if compiled else model
    x = torch.randn(1, tokens, 256, device = "cuda", dtype = torch.bfloat16, requires_grad = True)
    fn(x).float().square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_offloaded_embedding_does_not_block_conversion():
    class M(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(
                64, 256
            )  # stays on the CPU, like offload_embedding = True
            self.body = _mlp()

    model = M()
    assert next(model.parameters()).device.type == "cpu"
    names = f8t.convert_model_to_float8_training(model, _config("rowwise"), size_filter = False)
    assert names == ["body.0", "body.2"]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_compiled_tensorwise_weight_gradient_is_finite(seed, monkeypatch):
    # L4 with pointwise autotuning: the stock path put NaN in this weight gradient (Qwen3-1.7B q / o shape) in
    # 6 of 6 fresh-cache runs on torch 2.13 / 2.14. Other GPUs install the (byte-exact) transpose by hand to
    # cover the routing.
    from torchao.float8 import float8_ops
    from unsloth.kernels import fp8_lora

    monkeypatch.setattr(float8_ops, "preprocess_addmm", float8_ops.preprocess_addmm)
    # Unsloth's import turns pointwise autotuning off, which hides the bad launch config; users can turn it back on.
    monkeypatch.setattr(torch._inductor.config.triton, "autotune_pointwise", True)
    # A compile failure must raise, not fall back to eager (where the fused kernel never runs).
    monkeypatch.setattr(torch._dynamo.config, "suppress_errors", False)
    if torch.cuda.get_device_capability() != (8, 9):
        assert f8t._install_square_transpose()
    torch._dynamo.reset()
    g = torch.Generator(device = "cuda").manual_seed(seed)
    M, K, N = 2048, 2048, 2048
    lin = torch.nn.Linear(K, N, bias = False, device = "cuda", dtype = torch.bfloat16)
    with torch.no_grad():
        lin.weight.copy_(torch.randn(N, K, generator = g, device = "cuda") * 0.02)
    x = torch.randn(M, K, generator = g, device = "cuda", dtype = torch.bfloat16)
    grad = torch.randn(M, N, generator = g, device = "cuda", dtype = torch.bfloat16)
    model = torch.nn.Sequential(lin)
    assert f8t.convert_model_to_float8_training(model, _config("tensorwise"), size_filter = False)
    fp8_lora.reset_fp8_lora_stats()
    xi = x.clone().requires_grad_(True)
    torch.compile(model, fullgraph = True)(xi).backward(grad)
    wgrad, ref = model[0].weight.grad.float(), grad.float().t() @ x.float()
    assert torch.isfinite(wgrad).all() and torch.isfinite(xi.grad).all()
    # fp8 (e5m2 x e4m3) error is ~0.06 here, 0.5+ when corrupt.
    assert (wgrad - ref).norm() / ref.norm() < 0.1
    assert fp8_lora.FP8_LORA_STATS["transpose_opaque"] > 0
    torch._dynamo.reset()
