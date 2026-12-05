# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
"""fast_linear_forward on a PEFT LoRA projection with the input in one 16-bit dtype and an autocast to the other:
decode under forward-mode AD (the dense route) and prefill return the input dtype, as the decode path does, with a
correct tangent; and the one-row GEMV callers read no raw pointer under a TorchFunctionMode or of a fake weight."""

from types import SimpleNamespace
from unittest.mock import patch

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
    # Both LoRA orders: lora-first (the fused accumulate) and base-then-LoRA.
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


def _one_row_projection():
    import bitsandbytes as bnb

    x = torch.randn(1, 1, 64, dtype = torch.float16)
    w = bnb.nn.Params4bit(torch.zeros(64 * 64 // 2, 1, dtype = torch.uint8), requires_grad = False)
    q = SimpleNamespace(dtype = x.dtype, shape = (64, 64))
    w.quant_state = q
    proj = torch.nn.Module()
    proj.weight = w
    proj.bias = None
    return x, w, q, proj


def test_one_row_callers_read_no_pointer_under_a_function_mode():
    pytest.importorskip("bitsandbytes")
    from torch.overrides import TorchFunctionMode

    from unsloth.kernels import bnb_override

    class _Observe(TorchFunctionMode):
        def __torch_function__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            if func is torch.Tensor.data_ptr:
                raise AssertionError("data_ptr under a TorchFunctionMode")
            return func(*args, **(kwargs or {}))

    x, w, q, proj = _one_row_projection()
    launches = []

    def gemv(*args, **kwargs):
        launches.append(1)
        raise AssertionError("one-row GEMV launched")

    calls = (
        lambda: U.fast_linear_forward(proj, x),
        lambda: bnb_override._linear(x, w, q, None),
    )
    with (
        torch.no_grad(),
        patch.object(U, "_fast_gemv_bnb", gemv),
        patch.object(
            U, "fast_dequantize", lambda W, *a, **k: torch.zeros(64, 64, dtype = torch.float16)
        ),
        patch.object(
            U,
            "_dequant_cache",
            SimpleNamespace(
                dequantize = lambda W, *a, **k: torch.zeros(64, 64, dtype = torch.float16),
                traced_route = lambda *a, **k: False,
            ),
        ),
    ):
        for call in calls:
            with _Observe():
                call()
    assert launches == []
    # Outside a mode the GEMV still runs.
    with torch.no_grad(), patch.object(U, "_fast_gemv_bnb", gemv):
        with pytest.raises(AssertionError, match = "GEMV launched"):
            bnb_override._linear(x, w, q, None)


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
