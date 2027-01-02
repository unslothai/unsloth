# SPDX-License-Identifier: Apache-2.0
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""RMSNorm forward kernels keep large finite rows instead of zeroing them when X^2 overflows fp32."""

import pytest
import torch
import torch.nn as nn

if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level = True)
pytest.importorskip("triton")

from unsloth.kernels.rms_layernorm import fast_rms_layernorm
from unsloth.kernels.utils import MAX_FUSED_SIZE


class _TinyRMSNorm(nn.Module):
    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        dtype = torch.float32,
    ):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim, device = "cuda", dtype = dtype))
        self.variance_epsilon = eps


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("scale", [1e19, 1e20, 1e30, 5e37])
@pytest.mark.parametrize("gemma", [False, True])
@pytest.mark.parametrize("rows", [1, 8])
@torch.inference_mode()
def test_large_finite_rows_match_fp64(dtype, scale, gemma, rows):
    # Every other row stays small and must keep its exact bits.
    torch.manual_seed(27095)
    n_cols = 2048
    layer = _TinyRMSNorm(n_cols, eps = 1e-6, dtype = dtype)
    X = torch.randn(rows, n_cols, device = "cuda", dtype = dtype)
    small = fast_rms_layernorm(layer, X.clone(), gemma = gemma)

    X[::2] = (X[::2].float().clamp(-6, 6) * (scale / 20)).to(dtype)
    assert X.isfinite().all()

    out = fast_rms_layernorm(layer, X.clone(), gemma = gemma)
    if rows > 1:
        assert torch.equal(out[1::2], small[1::2])

    h = X[::2].double()
    normed = h * torch.rsqrt(h.square().mean(-1, keepdim = True))
    w = layer.weight.double()
    ref = normed * (w + 1.0) if gemma else normed * w
    ulp = torch.finfo(dtype).eps
    err = (out[::2].double() - ref).abs()
    assert torch.all(
        err
        <= 2 * ulp * (normed.abs() + 1e-3) * (w + (1.0 if gemma else 0.0)).abs() + ulp * ref.abs()
    )


@torch.inference_mode()
def test_rows_near_float32_max_at_widest_size():
    X = torch.full((2, MAX_FUSED_SIZE), 3.0e38, device = "cuda", dtype = torch.float32)
    X[1, ::2] = -3.0e38
    layer = _TinyRMSNorm(MAX_FUSED_SIZE, eps = 1e-6, dtype = torch.float32)
    out = fast_rms_layernorm(layer, X, gemma = False)
    assert torch.allclose(out.abs(), torch.ones_like(out), rtol = 1e-6, atol = 0)
    assert torch.equal(out.sign(), X.sign())


@torch.inference_mode()
def test_nonfinite_rows_stay_nonfinite():
    torch.manual_seed(1)
    layer = _TinyRMSNorm(2048, eps = 1e-6, dtype = torch.float32)
    X = torch.randn(3, 2048, device = "cuda", dtype = torch.float32)
    clean = fast_rms_layernorm(layer, X.clone(), gemma = False)
    X[0, 5] = float("inf")
    X[1, 9] = float("nan")
    out = fast_rms_layernorm(layer, X, gemma = False)
    assert out[0, 5].isnan() and out[1].isnan().all()
    assert torch.equal(out[2], clean[2])
