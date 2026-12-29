# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason = "needs CUDA")


class _Norm(torch.nn.Module):
    def __init__(self, weight, eps):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad = False)
        self.variance_epsilon = eps


def _ulps(a, b):
    bits = {torch.float16: torch.int16, torch.bfloat16: torch.int16, torch.float32: torch.int32}
    a_i = a.view(bits[a.dtype]).to(torch.int64)
    b_i = b.view(bits[b.dtype]).to(torch.int64)
    return (a_i - b_i).abs().max().item()


def _inputs(rows, hidden, dtype, w_dtype, seed):
    g = torch.Generator(device = "cuda").manual_seed(seed)
    X = torch.randn((rows, 1, hidden), device = "cuda", generator = g).mul_(3).to(dtype)
    R = torch.randn((rows, 1, hidden), device = "cuda", generator = g).mul_(20).to(dtype)
    W = (1 + 0.5 * torch.randn(hidden, device = "cuda", generator = g)).to(w_dtype)
    return X, R, W


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("hidden", [2048, 3072, 4096, 5120])
@pytest.mark.parametrize("rows", [1, 2, 3, 4, 5, 8])
@pytest.mark.parametrize("add", [True, False])
@torch.inference_mode()
def test_decode_step_matches_unfused(dtype, hidden, rows, add):
    from unsloth.models.llama import fast_rms_layernorm_inference
    from unsloth.kernels.fused_add_rms_layernorm import (
        fast_add_rms_layernorm_inference,
        fast_add_rms_layernorm_inference_ok,
    )

    X, R, W = _inputs(rows, hidden, dtype, dtype, seed = hidden * 10 + rows)
    norm = _Norm(W, 1e-5)
    # The decode loop's residual is a float32 buffer holding values of the model dtype.
    residual_old = R.float()
    residual_new = residual_old.clone()

    X_old = X.clone()
    XX = torch.empty_like(X_old, dtype = torch.float32)
    XX2 = torch.empty_like(XX)
    variance = torch.empty((rows, 1, 1), dtype = torch.float32, device = "cuda")
    if add:
        X_old += residual_old
    residual_old.copy_(X_old)
    out_old = fast_rms_layernorm_inference(norm, X_old, XX = XX, XX2 = XX2, variance = variance)

    X_new = X.clone()
    assert fast_add_rms_layernorm_inference_ok(X_new, residual_new, norm.weight)
    out_new = fast_add_rms_layernorm_inference(X_new, residual_new, norm.weight, 1e-5, add = add)
    assert out_new.data_ptr() == X_new.data_ptr()

    assert torch.equal(residual_new, residual_old)
    # 1 ulp in the normed row (fp32 sums in another order) can become 2 after a weight > 1.
    assert _ulps(out_new, out_old) <= 2
    assert (out_new != out_old).float().mean().item() < 0.01

    ones = torch.ones_like(W)
    unit_old = fast_rms_layernorm_inference(_Norm(ones, 1e-5), residual_old.to(dtype))
    unit_new = fast_add_rms_layernorm_inference(
        residual_old.to(dtype), residual_old.clone(), ones, 1e-5, add = False
    )
    assert _ulps(unit_new, unit_old) <= 1

    # fp64 oracle: the fused error is at most one rounding worse, with the ulp scaled by |w|.
    h = residual_old.double()
    eps = 2.0 ** -(10 if dtype == torch.float16 else 7)
    normed = (h * torch.rsqrt(h.square().mean(-1, keepdim = True) + 1e-5)).to(dtype).double()
    ref = normed * W.double()
    err_old = (out_old.double() - ref).abs()
    err_new = (out_new.double() - ref).abs()
    ulp = normed.abs() * eps * W.double().abs() + ref.abs().to(dtype).double() * eps
    assert torch.all(err_new <= err_old + ulp + 1e-12)
    assert err_new.mean().item() <= err_old.mean().item() * 1.05 + 1e-9


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("rows", [1, 4])
@torch.inference_mode()
def test_strided_rows_match_unfused(dtype, rows):
    from unsloth.models.llama import fast_rms_layernorm_inference
    from unsloth.kernels.fused_add_rms_layernorm import (
        fast_add_rms_layernorm_inference,
        fast_add_rms_layernorm_inference_ok,
    )

    X, R, W = _inputs(rows, 2048, dtype, dtype, seed = 7 + rows)
    norm = _Norm(W, 1e-5)
    wide_old = torch.full((rows, 1, 8192), 5.0, dtype = dtype, device = "cuda")
    wide_new = wide_old.clone()
    wide_old[..., :2048] = X
    wide_new[..., :2048] = X
    X_old, X_new = wide_old[..., :2048], wide_new[..., :2048]
    residual_old, residual_new = R.float(), R.float()

    X_old += residual_old
    residual_old.copy_(X_old)
    fast_rms_layernorm_inference(
        norm,
        X_old,
        XX = torch.empty_like(residual_old),
        XX2 = torch.empty_like(residual_old),
        variance = torch.empty((rows, 1, 1), device = "cuda"),
    )
    assert fast_add_rms_layernorm_inference_ok(X_new, residual_new, norm.weight)
    fast_add_rms_layernorm_inference(X_new, residual_new, norm.weight, 1e-5)

    assert torch.equal(residual_new, residual_old)
    assert _ulps(wide_new, wide_old) <= 2
    assert torch.all(wide_new[..., 2048:] == 5.0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("scale", [1e19, 1e20, 1e30, 5e37])
@pytest.mark.parametrize("add", [True, False])
@torch.inference_mode()
def test_large_finite_rows_match_fp64(dtype, scale, add):
    # Every other row stays small and must keep its bits.
    from unsloth.kernels.fused_add_rms_layernorm import fast_add_rms_layernorm_inference

    X, R, W = _inputs(8, 2048, dtype, dtype, seed = 26964)
    small = fast_add_rms_layernorm_inference(X.clone(), R.clone(), W, 1e-6, add = add)
    X[::2] = (X[::2].float().clamp(-6, 6) * (scale / 20)).to(dtype)
    R[::2] = (R[::2].float().clamp(-120, 120) * (scale / 20)).to(dtype)
    assert X.isfinite().all() and R.isfinite().all()

    residual = R.clone()
    out = fast_add_rms_layernorm_inference(X.clone(), residual, W, 1e-6, add = add)
    h = (X.float() + R.float()).to(dtype) if add else X
    assert torch.equal(residual, h)
    assert torch.equal(out[1::2], small[1::2])

    h = h[::2].double()
    normed = h * torch.rsqrt(h.square().mean(-1, keepdim = True))
    ref = normed * W.double()
    ulp = torch.finfo(dtype).eps
    err = (out[::2].double() - ref).abs()
    assert torch.all(err <= 2 * ulp * (normed.abs() + 1e-3) * W.double().abs() + ulp * ref.abs())


@torch.inference_mode()
def test_rows_near_the_float32_max_at_the_widest_size():
    from unsloth.kernels.utils import MAX_FUSED_SIZE
    from unsloth.kernels.fused_add_rms_layernorm import fast_add_rms_layernorm_inference

    X = torch.full((2, 1, MAX_FUSED_SIZE), 3.0e38, device = "cuda")
    X[1, :, ::2] = -3.0e38
    ones = torch.ones(MAX_FUSED_SIZE, device = "cuda")
    out = fast_add_rms_layernorm_inference(X.clone(), X.clone(), ones, 1e-6, add = False)
    assert torch.allclose(out.abs(), torch.ones_like(out), rtol = 1e-6, atol = 0)
    assert torch.equal(out.sign(), X.sign())


@torch.inference_mode()
def test_nonfinite_rows_stay_nonfinite():
    from unsloth.kernels.fused_add_rms_layernorm import fast_add_rms_layernorm_inference

    X, R, W = _inputs(3, 2048, torch.float32, torch.float32, seed = 1)
    clean = fast_add_rms_layernorm_inference(X.clone(), R.clone(), W, 1e-6, add = False)
    X[0, 0, 5] = float("inf")
    X[1, 0, 9] = float("nan")
    out = fast_add_rms_layernorm_inference(X.clone(), R.clone(), W, 1e-6, add = False)
    assert out[0, 0, 5].isnan() and out[1].isnan().all()
    assert torch.equal(out[2], clean[2])


@torch.inference_mode()
def test_ok_rejects_what_it_cannot_take():
    from unsloth.kernels.fused_add_rms_layernorm import fast_add_rms_layernorm_inference_ok

    X, R, W = _inputs(2, 2048, torch.bfloat16, torch.bfloat16, seed = 0)
    assert fast_add_rms_layernorm_inference_ok(X, R, W)
    assert not fast_add_rms_layernorm_inference_ok(X.cpu(), R.cpu(), W.cpu())
    assert not fast_add_rms_layernorm_inference_ok(X, R[:1], W)
    assert not fast_add_rms_layernorm_inference_ok(X.transpose(0, 2), R.transpose(0, 2), W)
    assert not fast_add_rms_layernorm_inference_ok(X[..., ::2], R[..., ::2], W[::2])
    assert not fast_add_rms_layernorm_inference_ok(X, R, W[:-1])


@torch.inference_mode()
def test_ok_rejects_broadcast_overlapping_empty_and_float64():
    from unsloth.kernels.fused_add_rms_layernorm import fast_add_rms_layernorm_inference_ok

    X, R, W = _inputs(2, 2048, torch.bfloat16, torch.bfloat16, seed = 0)
    assert fast_add_rms_layernorm_inference_ok(X, R.float(), W)
    assert fast_add_rms_layernorm_inference_ok(X[:1].expand(1, 1, 2048), R[:1], W)
    assert not fast_add_rms_layernorm_inference_ok(X[:1].expand(2, 1, 2048), R, W)
    assert not fast_add_rms_layernorm_inference_ok(X, R[:1].expand(2, 1, 2048), W)
    base = torch.randn(2049, device = "cuda", dtype = torch.bfloat16)
    overlap = base.as_strided((2, 1, 2048), (1, 2048, 1))
    assert not fast_add_rms_layernorm_inference_ok(overlap, R, W)
    assert not fast_add_rms_layernorm_inference_ok(X, overlap, W)
    assert not fast_add_rms_layernorm_inference_ok(X[:, :0, :], R[:, :0, :], W)
    assert not fast_add_rms_layernorm_inference_ok(X[..., :0], R[..., :0], W[:0])
    assert not fast_add_rms_layernorm_inference_ok(X.double(), R, W)
    assert not fast_add_rms_layernorm_inference_ok(X, R.double(), W)
    assert not fast_add_rms_layernorm_inference_ok(X, R, W.double())
