# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import pytest
import torch
from real_accelerator import has_real_cuda

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not has_real_cuda(), reason = "needs a CUDA GPU"),
]
pytest.importorskip("triton")

from unsloth.kernels.geglu import (
    geglu_approx_backward_kernel,
    geglu_approx_forward_kernel,
    geglu_exact_backward_kernel,
    geglu_exact_forward_kernel,
)
from unsloth.kernels.swiglu import (
    _DWf_DW_dfg_traced,
    swiglu_DWf_DW_dfg_kernel,
    swiglu_fg_kernel,
)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "fn",
    [swiglu_fg_kernel, geglu_exact_forward_kernel, geglu_approx_forward_kernel],
    ids = ["swiglu", "geglu_exact", "geglu_approx"],
)
def test_glu_forward_non_contiguous_inputs(fn, dtype):
    gen = torch.Generator(device = "cuda").manual_seed(0)
    gate_up = torch.randn(4, 16, 256, device = "cuda", dtype = dtype, generator = gen)
    e_nc, g_nc = gate_up.chunk(2, dim = -1)
    assert not e_nc.is_contiguous() and not g_nc.is_contiguous()

    got = fn(e_nc, g_nc)
    ref = fn(e_nc.contiguous(), g_nc.contiguous())
    assert torch.equal(got, ref)

    e_t = e_nc.transpose(0, 1)
    g_t = g_nc.transpose(0, 1)
    assert torch.equal(fn(e_t, g_t), fn(e_t.contiguous(), g_t.contiguous()))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize(
    "fn",
    [swiglu_DWf_DW_dfg_kernel, geglu_exact_backward_kernel, geglu_approx_backward_kernel],
    ids = ["swiglu", "geglu_exact", "geglu_approx"],
)
def test_glu_backward_non_contiguous_preserves_adjacent_memory(fn, dtype):
    gen = torch.Generator(device = "cuda").manual_seed(1)
    rows, h = 64, 128
    gu = torch.randn(rows, 2 * h, device = "cuda", dtype = dtype, generator = gen)
    e_nc, g_nc = gu.chunk(2, dim = -1)
    dw_big = torch.randn(rows, 2 * h, device = "cuda", dtype = dtype, generator = gen)
    sentinel = dw_big[:, h:].clone()
    dw_nc = dw_big[:, :h]
    assert not dw_nc.is_contiguous() and not e_nc.is_contiguous() and not g_nc.is_contiguous()

    ref_h, ref_df, ref_de = fn(
        dw_nc.contiguous().clone(), e_nc.contiguous().clone(), g_nc.contiguous().clone()
    )
    got_h, got_df, got_de = fn(dw_nc, e_nc, g_nc)

    assert got_h is dw_nc and got_df is e_nc and got_de is g_nc
    assert torch.equal(got_h, ref_h)
    assert torch.equal(got_df, ref_df)
    assert torch.equal(got_de, ref_de)
    assert torch.equal(dw_big[:, h:], sentinel)

    gu_mixed = torch.randn(rows, 2 * h, device = "cuda", dtype = dtype, generator = gen)
    e_m, g_m = gu_mixed.chunk(2, dim = -1)
    dw_c = torch.randn(rows, h, device = "cuda", dtype = dtype, generator = gen)
    ref_mh, ref_mdf, ref_mde = fn(dw_c.clone(), e_m.contiguous().clone(), g_m.contiguous().clone())
    got_mh, got_mdf, got_mde = fn(dw_c, e_m, g_m)
    assert got_mh is dw_c and got_mdf is e_m and got_mde is g_m
    assert torch.equal(got_mh, ref_mh)
    assert torch.equal(got_mdf, ref_mdf)
    assert torch.equal(got_mde, ref_mde)


def test_swiglu_backward_non_contiguous_matches_traced():
    gen = torch.Generator(device = "cuda").manual_seed(2)
    rows, h = 32, 128
    gu = torch.randn(rows, 2 * h, device = "cuda", dtype = torch.bfloat16, generator = gen)
    e_nc, g_nc = gu.chunk(2, dim = -1)
    dw_big = torch.randn(rows, 2 * h, device = "cuda", dtype = torch.bfloat16, generator = gen)
    dw_nc = dw_big[:, :h]

    tr_h, tr_df, tr_de = _DWf_DW_dfg_traced(dw_nc.clone(), e_nc.clone(), g_nc.clone())
    got_h, got_df, got_de = swiglu_DWf_DW_dfg_kernel(dw_nc, e_nc, g_nc)

    assert torch.allclose(got_h, tr_h, atol = 1e-2, rtol = 1e-2)
    assert torch.allclose(got_df, tr_df, atol = 1e-2, rtol = 1e-2)
    assert torch.allclose(got_de, tr_de, atol = 1e-2, rtol = 1e-2)
