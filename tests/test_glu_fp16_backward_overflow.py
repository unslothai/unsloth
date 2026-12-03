# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""SwiGLU / GeGLU backward kernels: fp16 keeps dg = DW * g in fp32, bf16 is unchanged.

In fp16, DW * g overflowed to inf wherever |DW * g| > 65504, so de = dg * act'(e) came out inf even
when the true value is finite (act'(e) is small for negative e), and GradScaler skipped the step.
bf16 must stay bitwise equal to the previous kernels, which are reproduced below as a reference.
"""

import math

import pytest
import torch

if not torch.cuda.is_available():
    pytest.skip("needs a CUDA or ROCm GPU for the Triton kernels", allow_module_level = True)
triton = pytest.importorskip("triton")
import triton.language as tl  # noqa: E402

from unsloth.kernels.geglu import (  # noqa: E402
    geglu_approx_backward_kernel,
    geglu_exact_backward_kernel,
)
from unsloth.kernels.swiglu import _DWf_DW_dfg_traced, swiglu_DWf_DW_dfg_kernel  # noqa: E402
from unsloth.kernels.utils import triton_tanh  # noqa: E402

KERNELS = {
    "swiglu": swiglu_DWf_DW_dfg_kernel,
    "geglu_exact": geglu_exact_backward_kernel,
    "geglu_approx": geglu_approx_backward_kernel,
}


def _derivative64(kind, e):
    e = e.double()
    if kind == "swiglu":
        se = torch.sigmoid(e)
        return se * (1 + e * (1 - se))
    if kind == "geglu_exact":
        return 0.5 * (1 + torch.erf(e / math.sqrt(2))) + e * torch.exp(-0.5 * e * e) / math.sqrt(
            2 * math.pi
        )
    a = math.sqrt(2 / math.pi) * e
    b = a * 0.044715 * e * e
    T = 1 + torch.tanh(a + b)
    return 0.5 * T - 0.5 * T * (T - 2) * (a + 3 * b)


@triton.jit
def _previous_kernel(DW, e, g, n_elements, KIND: tl.constexpr, BLOCK_SIZE: tl.constexpr):
    # The kernels as they were before, op for op (dg = DW * g in the input dtype), writing h, df, de in place.
    offsets = tl.program_id(0) * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
    mask = offsets < n_elements
    DW_row = tl.load(DW + offsets, mask = mask, other = 0)
    e_row = tl.load(e + offsets, mask = mask, other = 0).to(tl.float32)
    g_row = tl.load(g + offsets, mask = mask, other = 0)
    if KIND == 0:
        se_row = tl.sigmoid(e_row)
        f_row = se_row * e_row
        f_row = f_row.to(DW_row.dtype)
        h_row = f_row * g_row
        df_row = DW_row * f_row
        dg_row = DW_row * g_row
        de_row = dg_row.to(tl.float32) * se_row * (1.0 + e_row * (1.0 - se_row))
        de_row = de_row.to(DW_row.dtype)
    elif KIND == 1:
        f_partial_row = 0.5 * (tl.math.erf(tl.math.rsqrt(2.0) * e_row) + 1.0)
        f_row = f_partial_row * e_row
        f_row = f_row.to(DW_row.dtype)
        h_row = f_row * g_row
        df_row = DW_row * f_row
        dg_row = DW_row * g_row
        t = 0.3989422804014327
        df_de = f_partial_row + t * e_row * tl.exp(-0.5 * e_row * e_row)
        de_row = dg_row.to(tl.float32) * df_de
        de_row = de_row.to(DW_row.dtype)
    else:
        s = 0.7978845608028654
        a = s * e_row
        b = a * 0.044715 * e_row * e_row
        T = 1.0 + triton_tanh(a + b)
        T2 = 0.5 * T
        Q2 = -T2 * (T - 2.0) * (a + 3.0 * b)
        df_de = T2 + Q2
        f_row = T2 * e_row
        f_row = f_row.to(DW_row.dtype)
        h_row = f_row * g_row
        df_row = DW_row * f_row
        dg_row = DW_row * g_row
        de_row = dg_row.to(tl.float32) * df_de
        de_row = de_row.to(DW_row.dtype)
    tl.store(DW + offsets, h_row, mask = mask)
    tl.store(e + offsets, df_row, mask = mask)
    tl.store(g + offsets, de_row, mask = mask)


def _previous_de(kind, DW, e, g):
    DW, e, g = DW.clone(), e.clone(), g.clone()
    n = DW.numel()
    _previous_kernel[(triton.cdiv(n, 1024),)](
        DW,
        e,
        g,
        n,
        KIND = list(KERNELS).index(kind),
        BLOCK_SIZE = 1024,
        enable_fp_fusion = True,
    )
    return g


def _overflowing_inputs(dtype = torch.float16):
    gen = torch.Generator(device = "cuda").manual_seed(0)
    shape = (16, 4096)
    sign = lambda: torch.sign(torch.randn(shape, device = "cuda", generator = gen))
    # |DW * g| in (1e4, 1.6e5): about 60% of the products pass the fp16 maximum 65504.
    DW = (torch.rand(shape, device = "cuda", generator = gen) * 300 + 100) * sign()
    g = (torch.rand(shape, device = "cuda", generator = gen) * 300 + 100) * sign()
    e = torch.rand(shape, device = "cuda", generator = gen) * 14 - 13
    return DW.to(dtype), e.to(dtype), g.to(dtype)


@pytest.mark.parametrize("kind", list(KERNELS))
def test_fp16_de_is_finite_where_the_true_value_is(kind):
    DW, e, g = _overflowing_inputs()
    reference = DW.double() * g.double() * _derivative64(kind, e)
    overflow = (DW.double() * g.double()).abs() > torch.finfo(torch.float16).max
    representable = reference.abs() <= torch.finfo(torch.float16).max
    cases = overflow & representable
    assert int(cases.sum()) > 10_000
    _, _, de = KERNELS[kind](DW.clone(), e.clone(), g.clone())
    bad = int((~torch.isfinite(de) & cases).sum())
    assert bad == 0, f"{kind}: {bad} of {int(cases.sum())} finite de came out inf / nan"
    # Accuracy where the fp32 derivative is well conditioned (the tanh form cancels in 1 + tanh for e << 0).
    big = cases & (reference.abs() > 1.0) & (e >= -4)
    rel = ((de.double() - reference).abs() / reference.abs())[big]
    assert rel.numel() > 1000 and rel.max().item() < 2e-2, (rel.numel(), rel.max().item())


def test_fp16_traced_swiglu_de_is_finite():
    DW, e, g = _overflowing_inputs()
    reference = DW.double() * g.double() * _derivative64("swiglu", e)
    cases = reference.abs() <= torch.finfo(torch.float16).max
    _, _, de = _DWf_DW_dfg_traced(DW, e, g)
    assert int((~torch.isfinite(de) & cases).sum()) == 0


@pytest.mark.parametrize("kind", list(KERNELS))
@pytest.mark.parametrize("shape", [(3, 1000), (8, 11008)])
def test_bf16_is_unchanged(kind, shape):
    gen = torch.Generator(device = "cuda").manual_seed(1)
    for scale in (1.0, 64.0):
        DW = (torch.randn(shape, device = "cuda", generator = gen) * scale).bfloat16()
        e = (torch.randn(shape, device = "cuda", generator = gen) * 3).bfloat16()
        g = (torch.randn(shape, device = "cuda", generator = gen) * scale).bfloat16()
        expected = _previous_de(kind, DW, e, g)
        _, _, de = KERNELS[kind](DW.clone(), e.clone(), g.clone())
        assert torch.equal(de.view(torch.int16), expected.view(torch.int16)), (kind, shape, scale)


@pytest.mark.parametrize("kind", list(KERNELS))
def test_fp16_de_is_no_less_accurate(kind):
    gen = torch.Generator(device = "cuda").manual_seed(2)
    shape = (8, 11008)
    DW = torch.randn(shape, device = "cuda", generator = gen).half()
    e = (torch.randn(shape, device = "cuda", generator = gen) * 3).half()
    g = torch.randn(shape, device = "cuda", generator = gen).half()
    reference = DW.double() * g.double() * _derivative64(kind, e)
    _, _, de = KERNELS[kind](DW.clone(), e.clone(), g.clone())
    previous = _previous_de(kind, DW, e, g)
    error = (de.double() - reference).abs().mean().item()
    previous_error = (previous.double() - reference).abs().mean().item()
    assert error <= previous_error, (error, previous_error)
