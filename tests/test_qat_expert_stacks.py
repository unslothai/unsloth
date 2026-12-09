# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Batched expert-stack fake quantization equals the per-expert path bit for bit (CPU)."""

import importlib.util
import pathlib

import pytest
import torch

torchao = pytest.importorskip("torchao")

_SPEC = importlib.util.spec_from_file_location(
    "qat_expert_stacks",
    pathlib.Path(__file__).resolve().parents[1] / "unsloth" / "models" / "qat_expert_stacks.py",
)
qes = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(qes)


def _base_configs():
    from torchao.quantization import (
        Float8DynamicActivationFloat8WeightConfig,
        Float8DynamicActivationInt4WeightConfig,
        Int4WeightOnlyConfig,
        Int8DynamicActivationIntxWeightConfig,
        IntxWeightOnlyConfig,
    )
    from torchao.quantization.granularity import PerAxis, PerGroup, PerRow

    out = {
        "int4": Int4WeightOnlyConfig(group_size = 128),
        "fp8-int4": Float8DynamicActivationInt4WeightConfig(),
        "fp8-fp8": Float8DynamicActivationFloat8WeightConfig(granularity = PerRow()),
        "int8-int4": Int8DynamicActivationIntxWeightConfig(
            weight_dtype = torch.int4, weight_granularity = PerGroup(32)
        ),
        "int8": IntxWeightOnlyConfig(weight_dtype = torch.int8, granularity = PerAxis(0)),
    }
    try:
        from torchao.prototype.mx_formats import NVFP4DynamicActivationNVFP4WeightConfig
        out["nvfp4"] = NVFP4DynamicActivationNVFP4WeightConfig(use_triton_kernel = False)
    except Exception:
        pass
    try:
        from torchao.prototype.mx_formats import MXDynamicActivationMXWeightConfig
        out["mxfp8"] = MXDynamicActivationMXWeightConfig()
    except Exception:
        pass
    try:
        from torchao.prototype.qat import MXFakeQuantizeConfig
        out["mxfp4-weight"] = MXFakeQuantizeConfig(dtype = torch.float4_e2m1fn_x2)
    except Exception:
        pass
    return out


CONFIGS = _base_configs()


def _quantizer(name):
    cfg = CONFIGS[name]
    if type(cfg).__name__ == "MXFakeQuantizeConfig":
        return cfg
    return qes.expert_stack_weight_fake_quantizer(cfg)


@pytest.mark.parametrize("name", sorted(CONFIGS))
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("transposed", [False, True])
def test_batched_equals_per_expert(name, dtype, transposed):
    q = _quantizer(name)
    if name == "fp8-int4" and dtype == torch.float32:
        pytest.skip("fp8-int4 targets bf16 weights")
    torch.manual_seed(0)
    E, N, K = 4, 32, 128
    w = torch.randn(E, N, K) * torch.logspace(-3, 1, E).view(E, 1, 1)  # per-expert scale spread
    w[3, 5, :40] = 0  # an all-zero group
    w = w.to(dtype)
    if transposed:
        w = w.transpose(1, 2).contiguous()  # gpt-oss (E, K, N) storage
    w.requires_grad_(True)
    batched = qes.fake_quantize_expert_stack(w, q, transposed)
    looped = qes.fake_quantize_expert_stack_per_expert(w, q, transposed)
    assert batched.shape == w.shape and batched.dtype == w.dtype
    assert torch.equal(batched, looped), (batched - looped).abs().max()
    assert not torch.equal(batched, w)  # it quantized something
    g = torch.randn_like(w)
    (ga,) = torch.autograd.grad(batched, w, g)
    (gb,) = torch.autograd.grad(looped, w, g)
    if transposed:
        # torchao's scale gradient (fp8 / intx amax paths) accumulates in a different order on the transposed
        # view: ulp-level only. The forward above is bit-identical.
        torch.testing.assert_close(ga, gb, rtol = 1e-5, atol = 1e-5)
    else:
        assert torch.equal(ga, gb)


def test_one_call_per_stack():
    q = _quantizer("int4")
    calls = []
    h = q.register_forward_hook(lambda *a: calls.append(1))
    w = torch.randn(16, 64, 128, dtype = torch.bfloat16)
    qes.fake_quantize_expert_stack(w, q)
    assert len(calls) == 1
    qes.fake_quantize_expert_stack_per_expert(w, q)
    assert len(calls) == 1 + 16
    h.remove()


def test_per_tensor_refused():
    from torchao.quantization.granularity import PerTensor
    from torchao.quantization.qat import Float8FakeQuantizeConfig
    from torchao.quantization.qat.fake_quantizer import FakeQuantizerBase

    q = FakeQuantizerBase.from_config(Float8FakeQuantizeConfig(granularity = PerTensor()))
    with pytest.raises(ValueError):
        qes.fake_quantize_expert_stack(torch.randn(2, 4, 32), q)


def test_int4_expert_stack_trains_on_the_export_values():
    # The int4 export stores the group scale and zero point in bf16; torchao's fake quantizer keeps them fp32, about a
    # third of the bf16 weights one rounding step off. The stack quantizer must match the export, like the dense path.
    if "int4" not in CONFIGS:
        pytest.skip(reason = "this torchao has no Int4WeightOnlyConfig")
    from torchao.quantization.qat.fake_quantizer import FakeQuantizerBase
    from torchao.quantization.qat.fake_quantize_config import _infer_fake_quantize_configs

    torch.manual_seed(0)
    stack = (torch.randn(4, 64, 256) * 0.05).to(torch.bfloat16).requires_grad_()
    q = _quantizer("int4")
    got = qes.fake_quantize_expert_stack(stack, q)
    ref = FakeQuantizerBase.from_config(_infer_fake_quantize_configs(CONFIGS["int4"])[1])
    w = stack.detach().reshape(-1, 256).float().view(256, -1, 128)
    lo, hi = w.amin(-1, keepdim = True), w.amax(-1, keepdim = True)
    scale = torch.clamp(hi - lo, min = 1e-6) / 15
    codes = torch.round((w - lo) / scale).clamp(0, 15) - 8
    export = (
        (codes * scale.bfloat16().float() + (lo + scale * 8).bfloat16().float())
        .view(4, 64, 256)
        .bfloat16()
    )
    assert torch.equal(got, export)
    assert (
        ref(stack.detach().reshape(-1, 256)).view(4, 64, 256) != export
    ).any()  # torchao's own values differ
    # Gradient: torchao's fake quantizer gradient, unchanged.
    g = torch.randn(4, 64, 256).bfloat16()
    (dw,) = torch.autograd.grad(got, stack, g)
    w2 = stack.detach().requires_grad_()
    (want,) = torch.autograd.grad(ref(w2.reshape(-1, 256)).view(4, 64, 256), w2, g)
    assert torch.equal(dw, want)


def test_int4_expert_stack_export_values_compile():
    # Inductor drops a .to(bf16).to(fp32) pair (emulate_precision_casts off), which would train on torchao's values.
    if "int4" not in CONFIGS:
        pytest.skip(reason = "this torchao has no Int4WeightOnlyConfig")
    from torch._dynamo.utils import counters

    torch.manual_seed(0)
    stack = (torch.randn(2, 32, 256) * 0.05).to(torch.bfloat16).requires_grad_()
    q = _quantizer("int4")
    want = qes.fake_quantize_expert_stack(stack, q)
    (want_grad,) = torch.autograd.grad(want.float().square().sum(), stack)
    for backend in ("aot_eager", "inductor"):
        torch._dynamo.reset()
        counters.clear()
        fn = torch.compile(lambda w: qes.fake_quantize_expert_stack(w, q), backend = backend)
        got = fn(stack)
        assert not counters["graph_break"], dict(counters["graph_break"])
        assert torch.equal(got, want), backend
        if backend == "aot_eager":
            (grad,) = torch.autograd.grad(got.float().square().sum(), stack)
            assert torch.equal(grad, want_grad)
    torch._dynamo.reset()
