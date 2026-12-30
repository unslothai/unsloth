# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Packed INT4 / INT8 checkpoints and torchao integer weights: base + LoRA is rounded once."""

import pytest
import torch
from torch import nn

peft = pytest.importorskip("peft")

import unsloth  # noqa: E402, F401
from peft.tuners.lora.layer import Linear as LoraLinear  # noqa: E402
from unsloth.kernels import int4_packed  # noqa: E402
from unsloth.models.compressed_tensors_int4 import Int4PackedLinear  # noqa: E402
from unsloth.models.loader_utils import _enable_float8_tensor_backward  # noqa: E402
from unsloth_zoo.compiler import patch_lora_forwards  # noqa: E402

BF16 = torch.bfloat16
K, N, M, R = 256, 192, 1024, 8
KINDS = ["int4_packed", "torchao_int8", "torchao_int4"]


@pytest.fixture(autouse = True)
def _patched_peft(monkeypatch):
    before = LoraLinear.forward
    patch_lora_forwards({})
    assert "lora_first_forward" in LoraLinear.forward.__code__.co_names
    # The decode is a CUDA kernel: here the layer brings its dense weight.
    monkeypatch.setattr(
        int4_packed, "int4_dequantize", lambda packed, qs, dtype = None: DENSE[0].to(dtype)
    )
    yield
    LoraLinear.forward = before


DENSE = [None]


def _base(kind, bias):
    torch.manual_seed(0)
    base = nn.Linear(K, N, bias = bias, dtype = BF16)
    with torch.no_grad():
        base.weight.normal_(std = 0.02)
        if bias:
            base.bias.normal_(std = 0.01)
    base.requires_grad_(False)
    if kind == "int4_packed":
        DENSE[0] = base.weight.detach().clone()
        packed = nn.Linear.__new__(Int4PackedLinear)
        nn.Module.__init__(packed)
        packed.in_features, packed.out_features = K, N
        packed._int4_bits, packed._int4_group_size = 4, 128
        words = torch.zeros(N, K // 8, dtype = torch.int32)
        packed.weight_packed = nn.Parameter(words, requires_grad = False)
        packed.weight_scale = nn.Parameter(torch.ones(N, K // 128, dtype = BF16), requires_grad = False)
        packed.register_parameter("bias", base.bias)
        return packed, DENSE[0]
    quantization = pytest.importorskip("torchao.quantization")
    from torchao.quantization.granularity import PerGroup

    if not hasattr(quantization, "Int8Tensor"):
        pytest.skip("this torchao has no Int8Tensor")
    config = (
        quantization.Int8WeightOnlyConfig(version = 2)
        if kind == "torchao_int8"
        else quantization.IntxWeightOnlyConfig(weight_dtype = torch.int4, granularity = PerGroup(16))
    )
    model = nn.Sequential(base)
    quantization.quantize_(model, config)
    _enable_float8_tensor_backward(model)
    return base, base.weight.dequantize().detach().to(BF16)


def _wrap(
    base,
    dense,
    size = 2e-4,
):
    model = peft.get_peft_model(
        nn.Sequential(base),
        peft.LoraConfig(r = R, lora_alpha = R, target_modules = ["0"]),
        autocast_adapter_dtype = False,
    )
    layer = model.base_model.model[0]
    A, B = layer.lora_A["default"], layer.lora_B["default"]
    A.to(BF16), B.to(BF16)
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        A.weight.copy_(torch.randn(A.weight.shape, generator = g))
        b = torch.randn(B.weight.shape, generator = g)
        B.weight.copy_(b * size * dense.float().norm() / (b @ A.weight.float()).norm())
    return layer.train()


def _step(layer, x, dy):
    x = x.clone().requires_grad_()
    y = layer(x)
    params = [p for p in layer.parameters() if p.requires_grad]
    return y.detach(), torch.autograd.grad(y, [x, *params], dy)


@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_a_small_lora_keeps_its_effect(kind, bias):
    base, dense = _base(kind, bias)
    layer = _wrap(base, dense)
    g = torch.Generator().manual_seed(11)
    x = torch.randn(2, M // 2, K, generator = g, dtype = BF16)
    dy = torch.randn(2, M // 2, N, generator = g, dtype = BF16)
    y, grads = _step(layer, x, dy)

    A, B = layer.lora_A["default"].weight, layer.lora_B["default"].weight
    exact = x.float() @ dense.float().t() + (0 if base.bias is None else base.bias.float())
    term = (x.float() @ A.detach().float().t()) @ B.detach().float().t()
    kept = (y.float() - exact).mul(term).sum() / term.square().sum()
    assert 0.9 < kept < 1.1

    plain = nn.Linear(K, N, bias = bias, dtype = BF16)
    with torch.no_grad():
        plain.weight.copy_(dense)
        if bias:
            plain.bias.copy_(base.bias)
    want, want_grads = _step(_wrap(plain, dense), x, dy)
    torch.testing.assert_close(y, want, rtol = 1e-2, atol = 1e-3)
    for got, ref in zip(grads, want_grads):
        torch.testing.assert_close(got, ref, rtol = 2e-2, atol = 1e-2 * float(ref.abs().max()))


@pytest.mark.parametrize("kind", KINDS)
def test_a_compiled_layer_is_the_same(kind):
    if tuple(int(v) for v in torch.__version__.split(".")[:2]) < (2, 10):
        pytest.skip("torch < 2.10 keeps PEFT's order under compile")
    base, dense = _base(kind, True)
    layer = _wrap(base, dense)
    g = torch.Generator().manual_seed(19)
    x = torch.randn(2, 160, K, generator = g, dtype = BF16)
    dy = torch.randn(2, 160, N, generator = g, dtype = BF16)
    want, want_grads = _step(layer, x, dy)
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: saved.append(t) or t, lambda t: t):
        got, grads = _step(torch.compile(layer, backend = "aot_eager", fullgraph = True), x, dy)
    assert torch.equal(got, want)
    if kind == "int4_packed":  # no 16-bit weight
        assert not any(t.dtype is BF16 and t.numel() == N * K and t is not dense for t in saved)
    for a, b in zip(grads, want_grads):
        torch.testing.assert_close(a, b, rtol = 2e-2, atol = 1e-2 * float(b.abs().max()))


def test_generation_keeps_the_fused_kernel():
    base, dense = _base("int4_packed", False)
    rows = torch.zeros(4, K, dtype = BF16)
    assert base.train()._unsloth_lora_add(rows) is not None
    assert base.eval()._unsloth_lora_add(rows) is None


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("kind", KINDS)
def test_every_layer_of_a_chain_adds_the_lora_first(kind, compiled):
    if compiled and tuple(int(v) for v in torch.__version__.split(".")[:2]) < (2, 10):
        pytest.skip("torch < 2.10 keeps PEFT's order under compile")
    layers, taken = [_wrap(*_base(kind, False)) for _ in range(4)], []
    for i, layer in enumerate(layers):
        base = layer.base_layer
        add = base._unsloth_lora_add
        base._unsloth_lora_add = lambda x, i = i, add = add: (taken.append(i), add(x))[1]
        assert add(torch.zeros(2, K, dtype = BF16)) is not None

    def chain(x):
        for layer in layers:
            x = x + torch.nn.functional.pad(torch.tanh(layer(x)), (0, K - N))
        return x

    run = torch.compile(chain, backend = "aot_eager") if compiled else chain
    run(torch.randn(1, 32, K, dtype = BF16, requires_grad = True)).float().sum().backward()
    assert sorted(set(taken)) == [0, 1, 2, 3]
    assert all(layer.lora_B["default"].weight.grad.abs().sum() > 0 for layer in layers)


@pytest.mark.parametrize("kind", KINDS)
def test_a_forward_replaced_after_the_load_still_runs(kind):
    base, dense = _base(kind, False)
    layer = _wrap(base, dense, size = 0.0)
    x = torch.randn(1, 32, K, dtype = BF16)
    want = 2 * base(x)
    forward = base.forward
    base.forward = lambda x: 2 * forward(x)
    assert torch.equal(layer(x), want)


def test_torchao_layers_that_quantize_their_input_are_left_alone():
    quantization = pytest.importorskip("torchao.quantization")
    model = nn.Sequential(nn.Linear(K, N, bias = False))
    quantization.quantize_(model, quantization.Int8DynamicActivationInt8WeightConfig())
    _enable_float8_tensor_backward(model)
    assert "_unsloth_lora_add" not in model[0].__dict__
