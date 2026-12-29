# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""Parity and int64 pointer-offset regression tests for inkling2_rel_bias_grad."""

import importlib.util
import pathlib

import pytest

torch = pytest.importorskip("torch")

_ROOT = pathlib.Path(__file__).resolve().parents[1]
_KERNEL_PATH = _ROOT / "unsloth" / "kernels" / "inkling2_rel_bias_grad.py"

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason = "CUDA only")


def _load_module(name):
    spec = importlib.util.spec_from_file_location(name, _KERNEL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@cuda
@pytest.mark.parametrize("use_visible", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_rel_bias_grad_matches_reference_cuda(use_visible, dtype):
    pytest.importorskip("triton")
    kernels = _load_module("_inkling2_rel_bias_grad_cuda")
    if not kernels.triton_available():
        pytest.skip("Triton kernel unavailable")

    generator = torch.Generator(device = "cuda").manual_seed(0)
    B, H, KV, L, D, R = 2, 4, 2, 150, 64, 40
    q = torch.randn((B, H, L, D), device = "cuda", dtype = dtype, generator = generator)
    o = torch.randn((B, H, L, D), device = "cuda", dtype = dtype, generator = generator)
    do = torch.randn((B, H, L, D), device = "cuda", dtype = dtype, generator = generator)
    k = torch.randn((B, KV, L, D), device = "cuda", dtype = dtype, generator = generator)
    v = torch.randn((B, KV, L, D), device = "cuda", dtype = dtype, generator = generator)
    rel = torch.randn((B, L, H, R), device = "cuda", dtype = dtype, generator = generator)
    lse = torch.randn((B, H, L), device = "cuda", dtype = torch.float32, generator = generator) + 5
    lse[1, :, :3] = float("-inf")
    dlse = torch.randn((B, H, L), device = "cuda", dtype = torch.float32, generator = generator)

    visible = None
    if use_visible:
        keep = torch.ones((B, L), device = "cuda", dtype = torch.bool)
        keep[1, :7] = False
        visible = kernels.band_visibility(
            lambda b, h, qi, ki: (ki <= qi) & keep[b, ki], B, L, R, "cuda"
        )

    args = (q, k, v, rel, lse, o, do, dlse, visible, D**-0.5)
    got = kernels.rel_bias_grad(*args)
    torch.cuda.synchronize()
    want = kernels.rel_bias_grad_reference(*args)
    tol = 2e-2 if dtype is torch.bfloat16 else 5e-3
    torch.testing.assert_close(got, want, rtol = tol, atol = tol)
    assert got.abs().sum() > 0


@cuda
def test_rel_bias_grad_large_offsets_int64():
    """REL/DREL element offsets above 2**31 must not overflow int32 indexing."""
    pytest.importorskip("triton")
    kernels = _load_module("_inkling2_rel_bias_grad_cuda_large")
    if not kernels.triton_available():
        pytest.skip("Triton kernel unavailable")

    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < 18 * 1024**3:
        pytest.skip("Large inkling2 rel_bias_grad test requires 18 GiB of free CUDA memory")

    # REL/DREL shape (5, 65536, 32, 256) has 2,684,354,560 > 2^31 - 1 elements;
    # batch b=4 starts at 4 * (65536 * 32 * 256) = 2,147,483,648 == 2^31.
    B, H, KV, L, D, R = 5, 32, 4, 65536, 64, 256
    dtype = torch.bfloat16
    scale = D**-0.5

    q = torch.zeros((B, H, L, D), device = "cuda", dtype = dtype)
    k = torch.zeros((B, KV, L, D), device = "cuda", dtype = dtype)
    v = torch.ones((B, KV, L, D), device = "cuda", dtype = dtype)
    rel = torch.zeros((B, L, H, R), device = "cuda", dtype = dtype)
    lse = torch.zeros((B, H, L), device = "cuda", dtype = torch.float32)
    o = torch.zeros((B, H, L, D), device = "cuda", dtype = dtype)
    do = torch.ones((B, H, L, D), device = "cuda", dtype = dtype)
    dlse = torch.zeros((B, H, L), device = "cuda", dtype = torch.float32)

    # Populate batch 4's leading 128 tokens (offsets starting at 2^31) with random values
    # so we verify exact numerical parity right across the int32 overflow boundary.
    rows = 128
    gen = torch.Generator(device = "cuda").manual_seed(42)
    q[4, :, :rows] = torch.randn((H, rows, D), device = "cuda", dtype = dtype, generator = gen)
    k[4, :, :rows] = torch.randn((KV, rows, D), device = "cuda", dtype = dtype, generator = gen)
    v[4, :, :rows] = torch.randn((KV, rows, D), device = "cuda", dtype = dtype, generator = gen)
    rel[4, :rows] = torch.randn((rows, H, R), device = "cuda", dtype = dtype, generator = gen)
    lse[4, :, :rows] = (
        torch.randn((H, rows), device = "cuda", dtype = torch.float32, generator = gen) + 5.0
    )
    o[4, :, :rows] = torch.randn((H, rows, D), device = "cuda", dtype = dtype, generator = gen)
    do[4, :, :rows] = torch.randn((H, rows, D), device = "cuda", dtype = dtype, generator = gen)
    dlse[4, :, :rows] = torch.randn(
        (H, rows), device = "cuda", dtype = torch.float32, generator = gen
    )

    drel = kernels.rel_bias_grad(q, k, v, rel, lse, o, do, dlse, None, scale)
    torch.cuda.synchronize()

    want_b4_head = kernels.rel_bias_grad_reference(
        q[4:5, :, :rows],
        k[4:5, :, :rows],
        v[4:5, :, :rows],
        rel[4:5, :rows],
        lse[4:5, :, :rows],
        o[4:5, :, :rows],
        do[4:5, :, :rows],
        dlse[4:5, :, :rows],
        None,
        scale,
    )
    torch.testing.assert_close(drel[4:5, :rows], want_b4_head, rtol = 2e-2, atol = 2e-2)
    # At b=4, l=L-1 (offset 2,684,354,559): q=0, k=0, rel=0, lse=0 -> p=1; do=1, v=1 -> dp=D=64.
    assert drel[4, -1, -1, -1].item() == float(D)
