# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import pytest
from real_accelerator import (
    has_real_cuda,
)
import torch

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not has_real_cuda(), reason = "CUDA Triton kernels required"),
]

TOL = {torch.float32: 1e-4, torch.float16: 1.6e-2, torch.bfloat16: 1.6e-2}


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("cols", [64, 96, 128, 256, 384, 512])
@pytest.mark.parametrize("bias", [True, False])
def test_packed_short_rows_fwd_and_bwd(cols, bias, dtype):
    from unsloth.kernels.layernorm import fast_layernorm

    torch.manual_seed(0)
    rows = 1025
    layer = torch.nn.LayerNorm(cols, eps = 1e-5, bias = bias, device = "cuda", dtype = dtype)
    with torch.no_grad():
        layer.weight.uniform_(0.5, 1.5)
        if bias:
            layer.bias.uniform_(-0.5, 0.5)
    layer.weight.requires_grad_(False)
    if bias:
        layer.bias.requires_grad_(False)

    x = torch.randn(rows, cols, device = "cuda", dtype = dtype, requires_grad = True)
    dy = torch.randn(rows, cols, device = "cuda", dtype = dtype)
    y = fast_layernorm(layer, x)
    y.backward(dy)

    x_ref = x.detach().double().requires_grad_(True)
    w_ref = layer.weight.detach().double()
    b_ref = layer.bias.detach().double() if bias else None
    y_ref = torch.nn.functional.layer_norm(x_ref, (cols,), w_ref, b_ref, layer.eps)
    y_ref.backward(dy.double())

    for actual, exact in ((y.detach(), y_ref), (x.grad, x_ref.grad)):
        assert torch.isfinite(actual).all()
        err = (actual.double() - exact).norm() / exact.norm().clamp_min(1e-300)
        assert err < TOL[dtype], err.item()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("scale", [1e20, 3e37])
def test_packed_short_rows_large_scale_overflow(scale, dtype):
    from unsloth.kernels.layernorm import fast_layernorm

    torch.manual_seed(0)
    rows, cols = 1025, 256
    layer = torch.nn.LayerNorm(cols, eps = 1e-5, device = "cuda", dtype = dtype)
    with torch.no_grad():
        layer.weight.uniform_(0.5, 1.5)
        layer.bias.uniform_(-0.5, 0.5)
    layer.weight.requires_grad_(False)
    layer.bias.requires_grad_(False)

    x = (torch.randn(rows, cols, device = "cuda") * scale).to(dtype).requires_grad_(True)
    dy = torch.randn(rows, cols, device = "cuda", dtype = dtype)
    y = fast_layernorm(layer, x)
    y.backward(dy)

    x_ref = x.detach().double().requires_grad_(True)
    y_ref = torch.nn.functional.layer_norm(
        x_ref, (cols,), layer.weight.detach().double(), layer.bias.detach().double(), layer.eps
    )
    y_ref.backward(dy.double())

    for actual, exact in ((y.detach(), y_ref), (x.grad, x_ref.grad)):
        assert torch.isfinite(actual).all()
        err = (actual.double() - exact).norm() / exact.norm().clamp_min(1e-300)
        assert err < TOL[dtype], err.item()
