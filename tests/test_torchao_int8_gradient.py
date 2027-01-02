# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""torchao layers that quantize their input too pass the gradient on, so LoRA learns in every layer."""

import sys

import pytest
import torch

pytest.importorskip("torchao.quantization")
import torchao.quantization as quantization

if not hasattr(quantization, "Int8Tensor"):
    pytest.skip("this torchao has no Int8Tensor", allow_module_level = True)

from unsloth.kernels import torchao_int8

CONFIGS = {
    "int8": lambda: quantization.Int8DynamicActivationInt8WeightConfig(version = 2),
    "int8_int4": lambda: quantization.Int8DynamicActivationIntxWeightConfig(
        weight_dtype = torch.int4, weight_granularity = quantization.granularity.PerGroup(32)
    ),
    "int8_version_1": lambda: quantization.Int8DynamicActivationInt8WeightConfig(version = 1),
}


def _layer(
    kind,
    dtype = torch.float32,
    bias = False,
):
    torch.manual_seed(0)
    layer = torch.nn.Linear(256, 64, bias = bias).to(dtype)
    dense = torch.nn.Linear(256, 64, bias = bias)
    dense.load_state_dict({k: v.float() for k, v in layer.state_dict().items()})
    try:
        config = CONFIGS[kind]()
    except ValueError:
        pytest.skip(reason = "this torchao has no version 1 weights")
    quantization.quantize_(layer, config)
    return layer.requires_grad_(False), dense


def _input(dtype = torch.float32):
    x = torch.randn(2, 20, 256, generator = torch.Generator().manual_seed(1))
    return x.to(dtype).requires_grad_()


def _table(layer):
    kind = type(layer.weight)
    return kind._TORCH_FN_TABLE[kind], torch.nn.functional.linear


@pytest.fixture(autouse = True)
def installed():
    assert torchao_int8.fix_torchao_int8_float16()
    assert torchao_int8.fix_torchao_int8_gradient()


def test_a_second_call_wraps_nothing_twice():
    table = quantization.Int8Tensor._TORCH_FN_TABLE[quantization.Int8Tensor]
    ours = table[torch.nn.functional.linear]
    torchao_int8.fix_torchao_int8_float16()
    torchao_int8.fix_torchao_int8_gradient()
    assert table[torch.nn.functional.linear] is ours


@pytest.mark.parametrize("order", ["fgfg", "gfgf", "ggff"])
def test_both_repairs_hold_in_any_order(order):
    layer, _ = _layer("int8", torch.float16)
    table, linear = _table(layer)
    ours = table[linear]
    table[linear] = ours._unsloth_original
    x = (_input().detach() * 3000).half().requires_grad_()
    try:
        for step in order:
            if step == "f":
                torchao_int8.fix_torchao_int8_float16()
            else:
                torchao_int8.fix_torchao_int8_gradient()
        both = table[linear]
        torchao_int8.fix_torchao_int8_float16()
        assert table[linear] is both
        out = layer(x)
        out.backward(torch.ones_like(out))
        layer.weight.act_quant_kwargs = None
        weight_only = layer(x)
    finally:
        table[linear] = ours
    assert all(t.isfinite().all() for t in (out, weight_only, x.grad))


def test_the_weight_by_keyword():
    layer, _ = _layer("int8_version_1", bias = True)
    x, y = _input(), _input()
    got = torch.nn.functional.linear(input = x, weight = layer.weight, bias = layer.bias)
    assert torch.equal(got, layer(y))
    got.sum().backward()
    layer(y).sum().backward()
    assert torch.equal(x.grad, y.grad)


@pytest.mark.skipif(sys.platform != "linux", reason = "Inductor needs a C++ compiler on the CPU")
@pytest.mark.skipif(
    not hasattr(getattr(torch.compiler, "config", None), "cache_key_tag"),
    reason = "torch < 2.7 has no cache key tag",
)
def test_a_graph_stored_without_the_repair_is_not_reused(tmp_path, monkeypatch):
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    layer, _ = _layer("int8")
    table, linear = _table(layer)
    ours, config = table[linear], torch.compiler.config
    tag = config.cache_key_tag
    table[linear] = ours._unsloth_original
    config.cache_key_tag = ",".join(t for t in tag.split(",") if "torchao_int8.py" not in t)
    try:
        assert not torch.compile(layer)(_input()).requires_grad
    finally:
        table[linear] = ours
        config.cache_key_tag = tag
        torch._dynamo.reset()
    assert torch.compile(layer)(_input()).requires_grad


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("kind", list(CONFIGS))
def test_the_gradient_is_the_one_of_the_dense_layer(kind, dtype):
    layer, dense = _layer(kind, dtype)
    x, y = _input(dtype), _input()
    pull = torch.randn(2, 20, 64, generator = torch.Generator().manual_seed(2))
    layer(x).backward(pull.to(dtype))
    dense(y).backward(pull)
    assert x.grad.dtype == dtype
    want = pull @ getattr(layer.weight, "original_weight_tensor", layer.weight).dequantize().float()
    assert (x.grad.float() - want).norm() / want.norm() < 0.01
    assert (x.grad.float() - y.grad).norm() / y.grad.norm() < 0.15


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("bias", [False, True])
@pytest.mark.parametrize("kind", list(CONFIGS))
def test_the_output_is_torchaos_own(kind, bias, dtype):
    layer, _ = _layer(kind, dtype, bias)
    x = _input(dtype)
    got = layer(x)
    table, linear = _table(layer)
    ours = table[linear]
    table[linear] = ours._unsloth_gradient
    try:
        alone = layer(x)
    finally:
        table[linear] = ours
    assert got.requires_grad and torch.equal(got, alone)


@pytest.mark.parametrize("kind", list(CONFIGS))
def test_a_bias_that_trains(kind):
    layer, dense = _layer(kind, bias = True)
    layer.bias.requires_grad_(True)
    layer(_input()).sum().backward()
    dense(_input()).sum().backward()
    torch.testing.assert_close(layer.bias.grad, dense.bias.grad)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
@pytest.mark.parametrize("kind", list(CONFIGS))
def test_compiled_equals_eager(kind, dtype):
    layer, _ = _layer(kind, dtype)
    x, y = _input(dtype), _input(dtype)
    got, want = torch.compile(layer, backend = "aot_eager", fullgraph = True)(x), layer(y)
    got.float().square().sum().backward()
    want.float().square().sum().backward()
    assert torch.equal(got, want) and torch.equal(x.grad, y.grad)


@pytest.mark.parametrize("kind", list(CONFIGS))
def test_lora_on_the_attention_inputs_learns(kind):
    """The layer behind an adapter has none: plain torchao leaves the loss without any gradient."""
    behind, _ = _layer(kind)
    lora = torch.nn.Linear(256, 256, bias = False)
    x = _input().detach()
    behind(x + lora(x)).square().mean().backward()
    assert lora.weight.grad is not None and lora.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("kind", list(CONFIGS))
def test_torchao_alone_still_stops_the_gradient(kind):
    """When this fails torchao is repaired: delete fix_torchao_int8_gradient."""
    layer, _ = _layer(kind)
    table, linear = _table(layer)
    ours = table[linear]
    table[linear] = ours._unsloth_original or ours._unsloth_gradient
    try:
        assert not layer(_input()).requires_grad
    finally:
        table[linear] = ours
