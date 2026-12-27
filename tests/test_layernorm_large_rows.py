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

TOL = {torch.float32: 1e-4, torch.bfloat16: 1.6e-2}


def _layer(cols, dtype):
    layer = torch.nn.LayerNorm(cols, eps = 1e-5, device = "cuda", dtype = dtype)
    with torch.no_grad():
        layer.weight.uniform_(0.5, 1.5)
        layer.bias.uniform_(-0.5, 0.5)
    return layer


def _fast(layer, inputs, grad):
    from unsloth.kernels.layernorm import fast_layernorm

    x = inputs.clone().requires_grad_()
    y = fast_layernorm(layer, x)
    y.backward(grad.clone())
    return y.detach(), x.grad, layer.weight.grad, layer.bias.grad


def _exact(layer, inputs, grad):
    x = inputs.double().requires_grad_()
    w = layer.weight.detach().double().requires_grad_()
    b = layer.bias.detach().double().requires_grad_()
    y = torch.nn.functional.layer_norm(x, (inputs.shape[-1],), w, b, layer.eps)
    y.backward(grad.double())
    return y, x.grad, w.grad, b.grad


def _close(actual, exact, dtype):
    assert torch.isfinite(actual).all()
    err = (actual.double() - exact).norm() / exact.norm().clamp_min(1e-300)
    assert err < TOL[dtype], err.item()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("cols", [256, 1000])
@pytest.mark.parametrize("scale", [1e20, 1e30, 3e37])
def test_large_rows_match_float64(scale, cols, dtype):
    torch.manual_seed(0)
    layer = _layer(cols, dtype)
    inputs = (torch.randn(32, cols, device = "cuda") * scale).to(dtype)
    grad = torch.randn(32, cols, device = "cuda", dtype = dtype)
    y, dx, dw, db = _fast(layer, inputs, grad)
    ey, edx, edw, edb = _exact(layer, inputs, grad)
    _close(y, ey, dtype)
    _close(dx, edx, dtype)
    _close(dw, edw, dtype)
    _close(db, edb, dtype)


def test_large_row_beside_normal_and_constant_rows():
    # A constant large row still normalizes to the bias, not NaN.
    from unsloth.kernels.layernorm import fast_layernorm

    torch.manual_seed(0)
    cols = 512
    layer = _layer(cols, torch.float32)
    normal = torch.randn(cols, device = "cuda")
    inputs = torch.stack(
        [
            torch.randn(cols, device = "cuda") * 1e20,
            normal,
            torch.full((cols,), 1e20, device = "cuda"),
        ]
    )
    with torch.no_grad():
        y = fast_layernorm(layer, inputs)
        alone = fast_layernorm(layer, normal[None])[0]
    ey = torch.nn.functional.layer_norm(
        inputs.double(), (cols,), layer.weight.double(), layer.bias.double(), layer.eps
    )
    assert torch.isfinite(y).all()
    _close(y[0], ey[0], torch.float32)
    assert torch.equal(y[1], alone)
    torch.testing.assert_close(y[2], layer.bias.detach(), rtol = 0, atol = 1e-6)


@pytest.mark.parametrize("cols", [3, 1000, 1024])
@pytest.mark.parametrize("value", [1e30, -1e30, 1e35, 3.4028234663852886e38])
def test_constant_large_rows_give_the_bias(value, cols):
    torch.manual_seed(0)
    layer = _layer(cols, torch.float32)
    inputs = torch.full((4, cols), value, device = "cuda")
    grad = torch.randn(4, cols, device = "cuda")
    y, dx, dw, _ = _fast(layer, inputs, grad)
    assert torch.equal(y, layer.bias.detach().expand_as(y))
    assert not dw.any()
    _close(dx, _exact(layer, torch.zeros_like(inputs), grad)[1], torch.float32)


def test_nonfinite_rows_stay_nan():
    from unsloth.kernels.layernorm import fast_layernorm

    inputs = torch.randn(3, 512, device = "cuda")
    layer = _layer(512, torch.float32)
    with torch.no_grad():
        clean = fast_layernorm(layer, inputs)
        inputs[0, 5], inputs[1, 9] = float("inf"), float("nan")
        y = fast_layernorm(layer, inputs)
    assert y[:2].isnan().all() and torch.equal(y[2], clean[2])
