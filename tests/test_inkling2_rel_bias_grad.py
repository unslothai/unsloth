# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.
"""The rel_logits gradient kernel against its reference, and past 2**31 elements."""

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
@pytest.mark.parametrize("B,H,L", [(1, 48, 43712), (9, 64, 4096)])
def test_rel_bias_grad_past_2_31_elements(B, H, L):
    """Row offsets (one row of 43712 tokens, 48 heads) and batch offsets (9 rows) past 2**31 elements."""
    pytest.importorskip("triton")
    kernels = _load_module("_inkling2_rel_bias_grad_cuda_large")
    if not kernels.triton_available():
        pytest.skip("Triton kernel unavailable")
    torch.cuda.empty_cache()
    if torch.cuda.mem_get_info()[0] < 11 * 1024**3:
        pytest.skip("needs 11 GiB of free CUDA memory")

    KV, D, R = 8, 16, 1024
    generator = torch.Generator(device = "cuda").manual_seed(0)

    def rand(*shape, dtype = torch.float16):
        return torch.randn(shape, device = "cuda", dtype = dtype, generator = generator)

    q, o, do = (rand(B, H, L, D) for _ in range(3))
    k, v = rand(B, KV, L, D), rand(B, KV, L, D)
    rel = rand(B, L, H, R)
    assert rel.numel() > 2**31
    lse, dlse = rand(B, H, L, dtype = torch.float32) + 5, rand(B, H, L, dtype = torch.float32)
    got = kernels.rel_bias_grad(q, k, v, rel, lse, o, do, dlse, None, D**-0.5)
    torch.cuda.synchronize()

    # The last 2048 tokens as their own small call; its first R rows miss keys.
    q, k, v, lse, o, do, dlse = (t[-1:, :, -2048:] for t in (q, k, v, lse, o, do, dlse))
    want = kernels.rel_bias_grad(q, k, v, rel[-1:, -2048:], lse, o, do, dlse, None, D**-0.5)
    assert want.any()
    assert torch.equal(got[-1:, -R:], want[:, -R:])


@pytest.mark.parametrize(
    "length,long", [(4096, False), (43690, False), (43691, True), (65536, True)]
)
def test_64_bit_offsets_only_past_2_31_elements(length, long):
    pytest.importorskip("triton")
    kernels = _load_module("_inkling2_rel_bias_grad_gate")
    if kernels.triton is None:
        pytest.skip("Triton does not import here")
    seen = {}

    class Launch:
        def __getitem__(self, grid):
            return lambda *args, **kwargs: seen.update(kwargs)

    kernels._KERNEL[:] = [Launch()]
    q, k = (torch.empty(1, heads, length, 128, device = "meta") for heads in (48, 8))
    rel = torch.empty(1, length, 48, 1024, dtype = torch.bfloat16, device = "meta")
    kernels.rel_bias_grad(q, k, k, rel, q[..., 0], q, q, q[..., 0], None, 1.0)
    assert seen["LONG_INDEXING"] is long
