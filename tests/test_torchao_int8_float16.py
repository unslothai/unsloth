# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""INT8 models of torchao compute in float16 without running past its largest value."""

import pytest
import torch

pytest.importorskip("torchao.quantization")
from torchao.quantization import (
    Int8DynamicActivationInt8WeightConfig,
    Int8WeightOnlyConfig,
    quantize_,
)

try:
    from torchao.quantization import Int8Tensor
except ImportError:
    pytest.skip("this torchao has no Int8Tensor", allow_module_level = True)

from unsloth.kernels import torchao_int8

CONFIGS = {"weight_only": Int8WeightOnlyConfig, "dynamic": Int8DynamicActivationInt8WeightConfig}


def _layer(
    kind,
    bias,
    dtype = torch.float16,
):
    torch.manual_seed(0)
    layer = torch.nn.Linear(1024, 64, bias = bias).to(dtype)
    with torch.no_grad():
        layer.weight.normal_(0, 0.05)
    dense = torch.nn.Linear(1024, 64, bias = bias)
    dense.load_state_dict({k: v.float() for k, v in layer.state_dict().items()})
    quantize_(layer, CONFIGS[kind](version = 2))
    assert isinstance(layer.weight, Int8Tensor)
    return layer.requires_grad_(False), dense


def _input():
    # An activation every model has: a few large features.
    return torch.randn(2, 20, 1024, generator = torch.Generator().manual_seed(1)) * 30


@pytest.fixture(autouse = True)
def installed():
    assert torchao_int8.fix_torchao_int8_float16()


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("kind", list(CONFIGS))
def test_the_output_is_finite_and_right(kind, bias):
    layer, dense = _layer(kind, bias)
    x = _input()
    got = layer(x.half())
    assert got.dtype == torch.float16 and torch.isfinite(got).all()
    want = dense(x)
    assert (got.float() - want).norm() / want.norm() < 0.02


@pytest.mark.parametrize("kind", list(CONFIGS))
def test_under_float16_autocast(kind):
    layer, dense = _layer(kind, False, torch.float32)
    x = _input()
    with torch.autocast("cpu", dtype = torch.float16):
        got = layer(x)
    assert got.dtype == torch.float16 and torch.isfinite(got).all()
    assert (got.float() - dense(x)).norm() / dense(x).norm() < 0.02


def test_the_gradient_reaches_the_layers_before():
    layer, dense = _layer("weight_only", False)
    x, y = _input().half().requires_grad_(), _input().requires_grad_()
    layer(x).float().square().mean().backward()
    dense(y).square().mean().backward()
    assert torch.isfinite(x.grad).all()
    assert (x.grad.float() - y.grad).norm() / y.grad.norm() < 0.02


@pytest.mark.parametrize("kind", list(CONFIGS))
def test_compiled_equals_eager(kind):
    layer, _ = _layer(kind, False)
    x = _input().half()
    with torch.no_grad():
        assert torch.equal(torch.compile(layer, backend = "eager", fullgraph = True)(x), layer(x))


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("kind", list(CONFIGS))
def test_other_dtypes_are_left_to_torchao(kind, dtype):
    layer, _ = _layer(kind, False, dtype)
    x = _input().to(dtype)
    table = Int8Tensor._TORCH_FN_TABLE[Int8Tensor]
    ours = table[torch.nn.functional.linear]
    got = layer(x)
    table[torch.nn.functional.linear] = ours._unsloth_original
    try:
        assert torch.equal(got, layer(x))
    finally:
        table[torch.nn.functional.linear] = ours


@pytest.mark.parametrize("kind", list(CONFIGS))
def test_torchao_alone_still_overflows(kind):
    """When this fails torchao is repaired: delete unsloth/kernels/torchao_int8.py."""
    layer, _ = _layer(kind, False)
    table = Int8Tensor._TORCH_FN_TABLE[Int8Tensor]
    ours = table[torch.nn.functional.linear]
    table[torch.nn.functional.linear] = ours._unsloth_original
    try:
        assert not torch.isfinite(layer(_input().half())).all()
    finally:
        table[torch.nn.functional.linear] = ours
