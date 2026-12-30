# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import copy
import inspect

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


@pytest.mark.parametrize("kind", list(CONFIGS))
def test_a_float32_bias_and_meta_tensors_still_run(kind):
    layer, dense = _layer(kind, True)
    layer.bias.data = layer.bias.data.float()
    x = _input()
    got = layer(x.half())
    assert got.dtype == torch.float16
    assert (got.float() - dense(x)).norm() / dense(x).norm() < 0.02
    layer = _layer(kind, False)[0].to("meta")
    for dtype in (torch.float16, torch.float32):
        out = layer(torch.empty(2, 20, 1024, dtype = dtype, device = "meta"))
        assert out.shape == (2, 20, 64) and out.dtype == dtype


def test_every_layer_of_a_chain_takes_the_scaled_product(monkeypatch):
    model = torch.nn.Sequential(
        *(torch.nn.Linear(64, 64, bias = i % 2 == 0) for i in range(8))
    ).half()
    quantize_(model, Int8WeightOnlyConfig(version = 2))
    calls, scaled = [], torchao_int8._scaled_linear
    monkeypatch.setattr(
        torchao_int8, "_scaled_linear", lambda *args: (calls.append(1), scaled(*args))[1]
    )
    x = torch.randn(2, 5, 64).half()
    model(x)
    assert len(calls) == 8
    with torch.autocast("cpu", dtype = torch.float16):
        model(x.float())
    assert len(calls) == 16
    model.bfloat16()(x.bfloat16())
    assert len(calls) == 16


@pytest.mark.skipif(
    inspect.signature(Int8WeightOnlyConfig).parameters["version"].default != 1,
    reason = "torchao 0.18 removed version 1",
)
@pytest.mark.parametrize("bias", [False, True])
def test_version_1_weights(bias):
    from torchao.dtypes import affine_quantized_tensor_ops as ops

    torch.manual_seed(0)
    layer = torch.nn.Linear(1024, 64, bias = bias)
    with torch.no_grad():
        layer.weight.normal_(0, 0.05)
    dense, x = copy.deepcopy(layer), _input()
    quantize_(layer.half(), Int8WeightOnlyConfig(version = 1))
    a, b = x.half().requires_grad_(), x.clone().requires_grad_()
    got, want = layer(a), dense(b)
    assert got.dtype == torch.float16
    assert (got.float() - want).norm() / want.norm() < 0.02
    got.float().square().mean().backward()
    want.square().mean().backward()
    assert (a.grad.float() - b.grad).norm() / b.grad.norm() < 0.02

    table, check = ops._AQT_QLINEAR_DISPATCH_TABLE, ops._linear_fp_act_int8_weight_check
    layer = torch.nn.Linear(1024, 64, bias = bias).bfloat16()
    quantize_(layer, Int8WeightOnlyConfig(version = 1))
    ours, got = table[check], layer(x.bfloat16())
    table[check] = ours._unsloth_original
    try:
        assert torch.equal(got, layer(x.bfloat16()))
    finally:
        table[check] = ours


@pytest.fixture
def card_products(monkeypatch):
    """torchao's product of up to 16 rows on a card; one entry per call: was autocast on?"""
    if inspect.signature(Int8WeightOnlyConfig).parameters["version"].default != 1:
        pytest.skip(reason = "torchao 0.18 removed version 1")
    from torchao.dtypes.uintx import plain_layout

    seen = []

    def multiply(a, b, scales):
        seen.append(torch.is_autocast_enabled("cpu"))
        return torch.matmul(a.float(), b.float()).to(torch.int32) * scales

    monkeypatch.setattr(plain_layout, "int_scaled_matmul", multiply)
    return seen


def _version_1_dynamic_chain(dtype):
    torch.manual_seed(0)
    model = torch.nn.Sequential(*(torch.nn.Linear(1024, 1024, bias = i % 2 == 0) for i in range(4)))
    quantize_(model.to(dtype), Int8DynamicActivationInt8WeightConfig(version = 1))
    return model


@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_version_1_dynamic_under_float16_autocast(dtype, card_products):
    model, x = _version_1_dynamic_chain(dtype), _input()[:, :8].to(dtype)
    want = model(x)
    with torch.autocast("cpu", dtype = torch.float16):
        got = model(x)
    assert torch.isfinite(want).all() and got.dtype == dtype and torch.equal(got, want)
    assert card_products == [False] * 8


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("autocast", [False, True])
def test_version_1_dynamic_is_torchaos_own_in_bfloat16(autocast, dtype, card_products, monkeypatch):
    from torchao.dtypes import affine_quantized_tensor_ops as ops

    model, x = _version_1_dynamic_chain(dtype), _input()[:, :8].to(dtype)
    table, check = ops._AQT_QLINEAR_DISPATCH_TABLE, ops._linear_int8_act_int8_weight_check
    with torch.autocast("cpu", dtype = torch.bfloat16, enabled = autocast):
        got = model(x)
        monkeypatch.setitem(table, check, table[check]._unsloth_original)
        assert torch.equal(got, model(x))
    assert card_products == [autocast] * 8


@pytest.mark.parametrize("autocast", [torch.float16, torch.bfloat16])
def test_version_1_dynamic_compiles_without_a_graph_break(autocast, card_products):
    model, x = _version_1_dynamic_chain(torch.float16), _input()[:, :8].half()
    with torch.no_grad(), torch.autocast("cpu", dtype = autocast):
        got = torch.compile(model, backend = "aot_eager", fullgraph = True)(x)
        assert torch.equal(got, model(x))


@pytest.mark.parametrize("rows", [1, 16, 17, 40])
def test_compiled_short_batches_pad_and_long_ones_do_not(rows, monkeypatch):
    from types import SimpleNamespace

    from unsloth import import_fixes

    def mm(op, dtype, a, b):
        assert a.shape[0] > 16
        seen.append(a.shape[0])
        return a.to(dtype) @ b.to(dtype)

    seen = []
    monkeypatch.setattr(import_fixes, "_is_fake_tensor", lambda x: False, raising = False)
    mod = SimpleNamespace(out_dtype = mm, dynamo_is_compiling = lambda: True)
    shim = import_fixes._make_safe_int_mm(mod, lambda a, b: None)

    class OnCard(torch.Tensor):
        device = SimpleNamespace(type = "cuda")

    a = torch.randint(-128, 128, (rows, 64), dtype = torch.int8)
    b = torch.randint(-128, 128, (64, 8), dtype = torch.int8)
    got = shim(a.as_subclass(OnCard), b)
    assert torch.equal(got.as_subclass(torch.Tensor), a.int() @ b.int())
    assert seen == [24 if rows <= 16 else rows]
