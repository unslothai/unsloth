# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""fast_linear_forward on a PEFT LoRA projection with the input in one 16-bit dtype and an autocast to the other:
decode under forward-mode AD (the dense route) and prefill return the input dtype, as the decode path does, with a
correct tangent, eager and compiled."""

import pytest
import torch
from torch.autograd import forward_ad

pytest.importorskip("peft")
from peft import LoraConfig  # noqa: E402
from peft.tuners.lora.layer import Linear as PeftLinear  # noqa: E402

from unsloth.kernels import utils as U  # noqa: E402

MIXES = [(torch.bfloat16, torch.float16), (torch.float16, torch.bfloat16)]


def _lora(dtype):
    torch.manual_seed(3)
    base = torch.nn.Linear(64, 64, bias = False, dtype = dtype)
    proj = PeftLinear(base, "default", config = LoraConfig(r = 8, lora_alpha = 8), r = 8, lora_alpha = 8)
    proj = proj.to(dtype).eval()
    with torch.no_grad():
        proj.lora_B["default"].weight.normal_(std = 0.1)
    return proj


def _effective_weight(proj):
    A = proj.lora_A["default"].weight.float()
    B = proj.lora_B["default"].weight.float()
    return proj.base_layer.weight.float() + proj.scaling["default"] * (B @ A)


@pytest.mark.parametrize("dtype, autocast_dtype", MIXES)
@pytest.mark.parametrize("q_len", [1, 3])
def test_forward_ad_under_another_autocast_keeps_the_input_dtype(dtype, autocast_dtype, q_len):
    proj = _lora(dtype)
    x = torch.randn(2, q_len, 64, dtype = dtype)
    dx = torch.randn(2, q_len, 64, dtype = dtype)
    W = _effective_weight(proj)
    with torch.no_grad(), torch.autocast("cpu", dtype = autocast_dtype):
        with forward_ad.dual_level():
            y = U.fast_linear_forward(proj, forward_ad.make_dual(x, dx))
            primal, tangent = forward_ad.unpack_dual(y)
        plain = U.fast_linear_forward(proj, x)
    assert primal.dtype is dtype and tangent is not None and tangent.dtype is dtype
    assert plain.dtype is dtype
    expected = dx.float() @ W.t()
    rel = ((tangent.float() - expected).norm() / expected.norm()).item()
    assert rel < 2e-2, rel
    ref = x.float() @ W.t()
    rel = ((primal.float() - ref).norm() / ref.norm()).item()
    assert rel < 2e-2, rel


@pytest.mark.parametrize("dtype, autocast_dtype", MIXES)
def test_matmul_lora_under_another_autocast(dtype, autocast_dtype):
    # bf16 with fused = True takes lora-first (the fused accumulate); fp16 and fused = False take base-then-LoRA.
    proj = _lora(dtype)
    W, A, B, s = (
        proj.base_layer.weight,
        proj.lora_A["default"].weight,
        proj.lora_B["default"].weight,
        1.0,
    )
    X = torch.randn(5, 64, dtype = dtype)
    ref = X.float() @ _effective_weight(proj).t()
    for fused in (True, False):
        with torch.no_grad(), torch.autocast("cpu", dtype = autocast_dtype):
            out = U.matmul_lora(X, W, None, A, B, s, fused = fused)
        assert out.dtype is dtype
        rel = ((out.float() - ref).norm() / ref.norm()).item()
        assert rel < 2e-2, (fused, rel)


def test_plain_linear_keeps_the_autocast_under_forward_ad():
    # No adapter: the base GEMM follows the autocast, as torch does.
    base = torch.nn.Linear(64, 64, bias = False, dtype = torch.bfloat16).requires_grad_(False)
    x, dx = torch.randn(2, 1, 64, dtype = torch.bfloat16), torch.randn(2, 1, 64, dtype = torch.bfloat16)
    with torch.no_grad(), torch.autocast("cpu", dtype = torch.float16), forward_ad.dual_level():
        y = U.fast_linear_forward(base, forward_ad.make_dual(x, dx))
        primal, tangent = forward_ad.unpack_dual(y)
    assert primal.dtype is torch.float16 and tangent.dtype is torch.float16


@pytest.mark.parametrize("q_len", [1, 3])
def test_fp32_input_under_a_16bit_autocast_keeps_autocast(q_len):
    # Standard mixed precision (fp32 activations, 16-bit weights): forward AD keeps the autocast (no dtype swap).
    base = torch.nn.Linear(64, 64, bias = False, dtype = torch.bfloat16).requires_grad_(False)
    x, dx = torch.randn(2, q_len, 64), torch.randn(2, q_len, 64)
    with torch.no_grad(), torch.autocast("cpu", dtype = torch.bfloat16), forward_ad.dual_level():
        y = U.fast_linear_forward(base, forward_ad.make_dual(x, dx))
        primal, tangent = forward_ad.unpack_dual(y)
    assert primal.dtype is torch.bfloat16 and tangent is not None
    proj = _lora(torch.bfloat16)
    with torch.no_grad(), torch.autocast("cpu", dtype = torch.bfloat16), forward_ad.dual_level():
        y = U.fast_linear_forward(proj, forward_ad.make_dual(x, dx))
        assert forward_ad.unpack_dual(y).tangent is not None


@pytest.mark.parametrize("dtype, autocast_dtype", MIXES)
def test_vmap_lora_first_keeps_the_input_dtype(dtype, autocast_dtype):
    proj = _lora(dtype)
    W, A, B = proj.base_layer.weight, proj.lora_A["default"].weight, proj.lora_B["default"].weight
    X = torch.randn(3, 4, 64, dtype = dtype)
    with torch.no_grad(), torch.autocast("cpu", dtype = autocast_dtype):
        out = torch.func.vmap(lambda xi: U.matmul_lora(xi, W, None, A, B, 1.0, fused = True))(X)
    assert out.dtype is dtype


@pytest.mark.parametrize("autocast_dtype", [None, torch.float16])
def test_compiled_forward_ad_keeps_the_lora_tangent(autocast_dtype):
    # The opaque in-place addmm op has no forward-mode rule: under forward AD the LoRA update's tangent must stay.
    dtype = torch.bfloat16
    proj = _lora(dtype)
    W = _effective_weight(proj)
    x, dx = torch.randn(2, 3, 64, dtype = dtype), torch.randn(2, 3, 64, dtype = dtype)
    torch._dynamo.reset()

    def tangent_of(primal, direction):
        y = U.fast_linear_forward(proj, forward_ad.make_dual(primal, direction))
        return forward_ad.unpack_dual(y).tangent

    f = torch.compile(tangent_of, fullgraph = True, backend = "aot_eager")
    with (
        torch.no_grad(),
        torch.autocast("cpu", dtype = autocast_dtype or dtype, enabled = autocast_dtype is not None),
        forward_ad.dual_level(),
    ):
        tangent = f(x, dx)
    expected = dx.float() @ W.t()
    rel = ((tangent.float() - expected).norm() / expected.norm()).item()
    assert rel < 2e-2, rel


def test_fp16_input_under_bf16_autocast_accumulates_before_narrowing():
    # Base product 65536 (past fp16's range) and a LoRA term of -65024: PEFT adds them in the autocast dtype and gets
    # 512, which fp16 holds. Narrowing the base product to fp16 first would give inf.
    X = torch.tensor([[2.0]], dtype = torch.float16)
    W = torch.tensor([[32768.0]], dtype = torch.float16)
    A = torch.tensor([[1.0]], dtype = torch.float16)
    B = torch.tensor([[-32512.0]], dtype = torch.float16)
    for fused in (True, False):
        with torch.no_grad(), torch.autocast("cpu", dtype = torch.bfloat16):
            out = U.matmul_lora(X, W, None, A, B, 1.0, fused = fused)
        assert out.dtype is torch.float16 and out.item() == 512.0, (fused, out)


@pytest.mark.parametrize("dtype, autocast_dtype", MIXES)
@pytest.mark.parametrize("fused", [True, False])
def test_direct_matmul_lora_forward_ad_keeps_the_input_dtype(dtype, autocast_dtype, fused):
    # Callers of matmul_lora outside fast_linear_forward get the same tangent dtype.
    proj = _lora(dtype)
    W, A, B = proj.base_layer.weight, proj.lora_A["default"].weight, proj.lora_B["default"].weight
    x, dx = torch.randn(5, 64, dtype = dtype), torch.randn(5, 64, dtype = dtype)
    with torch.no_grad(), torch.autocast("cpu", dtype = autocast_dtype), forward_ad.dual_level():
        y = U.matmul_lora(forward_ad.make_dual(x, dx), W, None, A, B, 1.0, fused = fused)
        primal, tangent = forward_ad.unpack_dual(y)
    assert primal.dtype is dtype and tangent is not None and tangent.dtype is dtype
    expected = dx.float() @ _effective_weight(proj).t()
    rel = ((tangent.float() - expected).norm() / expected.norm()).item()
    assert rel < 2e-2, rel


def test_meta_lora_under_forward_ad():
    # Meta has no autocast: is_autocast_enabled("meta") raises, so the dtype check must not ask.
    proj = _lora(torch.bfloat16).to("meta")
    x = torch.empty(2, 3, 64, dtype = torch.bfloat16, device = "meta")
    with torch.no_grad(), forward_ad.dual_level():
        y = U.fast_linear_forward(proj, forward_ad.make_dual(x, torch.empty_like(x)))
    assert y.shape == (2, 3, 64) and y.dtype is torch.bfloat16


def test_compiled_dense_projection_has_no_forward_ad_guard():
    # A dense projection's graph must not recompile when the same call runs inside a dual_level().
    from torch._dynamo.testing import CompileCounter

    W = torch.randn(64, 64, dtype = torch.bfloat16)
    x = torch.randn(4, 64, dtype = torch.bfloat16)
    torch._dynamo.reset()
    counter = CompileCounter()
    f = torch.compile(lambda t: U.matmul_lora(t, W, None, None, None, None), backend = counter)
    with torch.no_grad():
        f(x)
        with forward_ad.dual_level():
            f(x)
        f(x)
    assert counter.frame_count == 1, counter.frame_count


def _scalar_lora(dtype, w, b):
    # out = x * w + x * b (A = 1, scale 1) on a 1 x 1 PEFT projection
    base = torch.nn.Linear(1, 1, bias = False, dtype = dtype)
    proj = PeftLinear(base, "default", config = LoraConfig(r = 1, lora_alpha = 1), r = 1, lora_alpha = 1)
    proj = proj.to(dtype).eval()
    with torch.no_grad():
        proj.base_layer.weight.fill_(w)
        proj.lora_A["default"].weight.fill_(1.0)
        proj.lora_B["default"].weight.fill_(b)
    return proj


def test_eager_forward_ad_fp16_under_bf16_keeps_the_autocast_range():
    # 2 * 32768 = 65536 is past fp16's range; the LoRA term brings the sum back to 512. The bf16 autocast holds the
    # base product, so forward AD must not narrow it to fp16 first.
    proj = _scalar_lora(torch.float16, 32768.0, -32512.0)
    x = torch.full((1, 3, 1), 2.0, dtype = torch.float16)
    dx = torch.full((1, 3, 1), 1.0, dtype = torch.float16)
    with torch.no_grad(), torch.autocast("cpu", dtype = torch.bfloat16), forward_ad.dual_level():
        y = U.fast_linear_forward(proj, forward_ad.make_dual(x, dx))
        primal, tangent = forward_ad.unpack_dual(y)
    assert primal.dtype is torch.float16 and tangent.dtype is torch.float16
    assert torch.all(primal == 512) and torch.all(tangent == 256), (primal, tangent)


def test_compiled_forward_ad_bf16_under_fp16_computes_in_bf16():
    # 65536 + 512 in bf16; an fp16 base product would overflow.
    proj = _scalar_lora(torch.bfloat16, 32768.0, 256.0)
    x = torch.full((1, 3, 1), 2.0, dtype = torch.bfloat16)
    dx = torch.full((1, 3, 1), 1.0, dtype = torch.bfloat16)
    torch._dynamo.reset()

    def run(primal, direction):
        return forward_ad.unpack_dual(
            U.fast_linear_forward(proj, forward_ad.make_dual(primal, direction))
        )

    f = torch.compile(run, fullgraph = True, backend = "aot_eager")
    with torch.no_grad(), torch.autocast("cpu", dtype = torch.float16), forward_ad.dual_level():
        primal, tangent = f(x, dx)
    assert primal.dtype is torch.bfloat16 and tangent.dtype is torch.bfloat16
    assert torch.all(primal == 66048) and torch.all(tangent == 33024), (primal, tangent)


def test_compiled_decode_forward_ad_keeps_the_input_dtype():
    # One-row decode with the caller's scratch: compiled forward AD takes the dense route, as eager does.
    dtype = torch.bfloat16
    proj = _lora(dtype)
    x, dx = torch.randn(1, 1, 64, dtype = dtype), torch.randn(1, 1, 64, dtype = dtype)
    torch._dynamo.reset()

    def run(primal, direction):
        out = torch.empty(1, 1, 64, dtype = dtype)
        y = U.fast_linear_forward(proj, forward_ad.make_dual(primal, direction), out = out)
        return forward_ad.unpack_dual(y)

    f = torch.compile(run, fullgraph = True, backend = "aot_eager")
    with torch.no_grad(), torch.autocast("cpu", dtype = torch.float16), forward_ad.dual_level():
        primal, tangent = f(x, dx)
    assert primal.dtype is dtype and tangent is not None and tangent.dtype is dtype
    expected = dx.float() @ _effective_weight(proj).t()
    rel = ((tangent.float() - expected).norm() / expected.norm()).item()
    assert rel < 2e-2, rel


def test_compiled_meta_matmul_lora():
    # Compiled too, is_autocast_enabled("meta") raises: the availability check must stay on the traced path.
    proj = _lora(torch.bfloat16).to("meta")
    W, A, B = proj.base_layer.weight, proj.lora_A["default"].weight, proj.lora_B["default"].weight
    x = torch.empty(5, 64, dtype = torch.bfloat16, device = "meta")
    torch._dynamo.reset()
    f = torch.compile(
        lambda t: U.matmul_lora(t, W, None, A, B, 1.0), fullgraph = True, backend = "aot_eager"
    )
    with torch.no_grad():
        assert f(x).shape == (5, 64)


def test_autocast_availability_is_a_trace_time_constant():
    # torch 2.10's Dynamo cannot trace torch._C._is_autocast_available: a graph break here fails every fullgraph
    # compile of matmul_lora. The answer depends only on the device type, so it is folded while tracing.
    from unsloth.kernels import utils as U

    torch._dynamo.reset()
    fn = torch.compile(lambda x: x + int(U._autocast_available(x.device.type)), fullgraph = True)
    for device in ("cpu", "meta"):
        x = torch.zeros(2, device = device)
        expected = int(U._autocast_available(device))
        out = fn(x)
        if device == "cpu":
            assert out.tolist() == [expected, expected]
        else:
            assert out.device.type == "meta"
