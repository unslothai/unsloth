# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import types

import numpy as np
import pytest
import torch
import unsloth  # noqa: F401
from unsloth.kernels import dequant_cache as DC
from unsloth.kernels import fast_lora as FL
from unsloth.kernels import gguf_reference as ref
from unsloth.models import gguf_packed as gp

N = K = 256


def _gguf(name, seed = 0):
    t = ref.GGML_TYPE_IDS[name]
    elems, size = ref.GGML_BLOCK[t]
    raw = np.random.default_rng(seed).integers(0, 256, size = (N * K // elems, size), dtype = np.uint8)
    scale = np.array([0.01], dtype = np.float16).view(np.uint8)
    for offset in {"Q4_K": (0, 2), "Q6_K": (208,), "IQ4_XS": (0,)}[name]:
        raw[:, offset : offset + 2] = scale
    packed = torch.from_numpy(raw.reshape(N, ref.row_bytes(t, K)).copy())
    return gp.UnslothGGUFLinear.from_packed(packed, t, K, N, compute_dtype = torch.bfloat16)


def _run(W, state, A, B, x, dy):
    x = x.clone().requires_grad_(True)
    y = FL._apply(FL.LoRA_W, x, W, state, A, B, 1.0)
    grads = torch.autograd.grad(y, (x, A, B), dy)
    return (y.detach(), *grads)


@pytest.mark.parametrize("name", ["Q4_K", "Q6_K", "IQ4_XS"])
def test_fused_lora_on_packed_blocks(name):
    base = _gguf(name).train()
    state, w = base.mxfp4_quant_state(), base.dequantize_weight(torch.bfloat16)
    g = torch.Generator().manual_seed(1)
    x = torch.randn(1, 4096, K, generator = g).to(torch.bfloat16)
    dy = (torch.randn(1, 4096, N, generator = g) * 1e-3).to(torch.bfloat16)
    A, B = torch.randn(8, K, generator = g), torch.randn(N, 8, generator = g)
    # LoRA product at 0.02% of the weight's norm: under half a bf16 step of the base output.
    B *= 0.0002 * w.float().norm() / (B @ A).norm()
    A, B = (t.to(torch.bfloat16).requires_grad_(True) for t in (A, B))
    got = _run(base.weight_packed, state, A, B, x, dy)
    for a, b in zip(got, _run(w, None, A, B, x, dy)):
        assert torch.equal(a, b)
    off = _run(base.weight_packed, state, A, torch.zeros_like(B).requires_grad_(True), x, dy)
    a, b = A.detach().float(), B.detach().float()
    for change, exact in (
        (got[0].float() - off[0].float(), (x.float() @ a.t()) @ b.t()),
        (got[1].float() - off[1].float(), (dy.float() @ b) @ a),
    ):
        kept = (change.double() * exact.double()).sum() / exact.double().square().sum()
        assert 0.9 < kept < 1.1


def test_the_state_of_a_gguf_base_adds_the_lora_first():
    base = _gguf("Q4_K").train()
    state, w = base.mxfp4_quant_state(), base.dequantize_weight(torch.bfloat16)
    g = torch.Generator().manual_seed(2)
    x, xa = (torch.randn(300, n, generator = g).to(torch.bfloat16) for n in (K, 8))
    bt = torch.randn(8, N, generator = g).to(torch.bfloat16)
    packed = base.weight_packed
    first = torch.empty(300, N, dtype = torch.bfloat16).addmm_(xa, bt, alpha = 0.5, beta = 0)
    assert torch.equal(state.lora_first(x, packed, xa, bt, 0.5), torch.addmm(first, x, w.t()))
    assert torch.equal(state.dgrad_accum(x, packed, first.clone()), torch.addmm(first, x, w))
    assert torch.equal(state.dgrad(x, packed), x @ w)
    base.eval()
    plain = state.matmul(x, packed).addmm_(xa, bt, alpha = 0.5)
    assert torch.equal(state.lora_first(x, packed, xa, bt, 0.5), plain)


@pytest.mark.parametrize("shape", [(N,), (3, N), (1, N)])
def test_the_cached_product_returns_its_bias_gradient_in_the_shape_of_the_bias(shape):
    bias = torch.zeros(shape, requires_grad = True)
    ctx = types.SimpleNamespace(needs_input_grad = [False] * 7)
    ctx.save_for_backward = lambda *t: setattr(ctx, "saved_tensors", t)
    DC._gguf_mm_setup(ctx, (None, None, 12, (N, K), None, bias, False), None)
    grad = torch.randn(3 if len(shape) == 1 else shape[0], N)
    want = torch.autograd.grad(torch.zeros_like(grad) + bias, bias, grad)[0]
    assert torch.equal(DC._gguf_mm_backward(ctx, grad)[5], want)
