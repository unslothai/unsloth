# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

# Must round exactly as `X += residual` followed by fast_rms_layernorm_inference.

import os
import torch
import triton
import triton.language as tl
from .utils import MAX_FUSED_SIZE, torch_gpu_device
from .rms_layernorm import _launch, _eager_kernel, _settings

__all__ = [
    "fast_add_rms_layernorm_inference",
    "fast_add_rms_layernorm_inference_ok",
]

FUSED_ADD_RMSNORM = os.environ.get("UNSLOTH_FUSED_ADD_RMSNORM", "1") != "0"


@triton.jit
def _add_rms_layernorm_inference(
    X,
    R,
    W,
    X_row_stride,
    R_row_stride,
    n_cols: tl.constexpr,  # hidden size
    eps: tl.constexpr,  # norm epsilon, per model
    HAS_RESIDUAL: tl.constexpr,  # add residual before norm
    BLOCK_SIZE: tl.constexpr,  # block size, next pow2 of row width
):
    RESCALE: tl.constexpr = 2.0**-76
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK_SIZE)
    mask = cols < n_cols
    X += row * X_row_stride
    R += row * R_row_stride

    h = tl.load(X + cols, mask = mask, other = 0)
    if HAS_RESIDUAL:
        r = tl.load(R + cols, mask = mask, other = 0)
        h = (h.to(tl.float32) + r.to(tl.float32)).to(X.dtype.element_ty)
    tl.store(R + cols, h.to(R.dtype.element_ty), mask = mask)

    h = h.to(tl.float32)
    # torch.mean multiplies by 1 / n.
    variance = tl.sum(h * h, axis = 0) * (1.0 / n_cols)
    inv_var = tl.math.rsqrt(variance + tl.full((), eps, tl.float32))
    # Squares overflowed: redo the row scaled (exact, eps vanishes; fits the float32 max at MAX_FUSED_SIZE).
    # Branched: normal rows keep their exact rounding.
    if variance == float("inf"):
        h = h * RESCALE
        inv_var = tl.math.rsqrt(tl.sum(h * h, axis = 0) * (1.0 / n_cols))
    normed = (h * inv_var).to(X.dtype.element_ty)
    w = tl.load(W + cols, mask = mask, other = 0)
    y = normed.to(tl.float32) * w.to(tl.float32)
    tl.store(X + cols, y.to(X.dtype.element_ty), mask = mask)


def _rows(X):
    # Unit-stride (rows, n_cols) view or None: the batch > 1 decode MLP output is a strided slice.
    if X.stride(-1) != 1:
        return None
    try:
        rows = X.view(-1, X.shape[-1])
    except RuntimeError:
        return None
    if rows.shape[0] > 1 and rows.stride(0) < X.shape[-1]:
        return None
    return rows


def fast_add_rms_layernorm_inference_ok(X, residual, weight):
    dtypes = (torch.float16, torch.bfloat16, torch.float32)
    return (
        FUSED_ADD_RMSNORM
        and X.device.type == "cuda"
        and X.numel() > 0
        and X.dtype in dtypes
        and residual.dtype in dtypes
        and weight.dtype in dtypes
        and residual.shape == X.shape
        and residual.device == X.device
        and weight.device == X.device
        and weight.is_contiguous()
        and weight.numel() == X.shape[-1]
        and X.shape[-1] <= MAX_FUSED_SIZE
        and _rows(X) is not None
        and _rows(residual) is not None
        and not torch.compiler.is_compiling()
    )


def fast_add_rms_layernorm_inference(
    X,
    residual,
    weight,
    eps,
    add = True,
):
    """In place, no autograd: residual = X + residual (or X if not add), then X = RMSNorm(residual) * weight."""
    n_cols = X.shape[-1]
    BLOCK_SIZE, num_warps = _settings(n_cols)
    device = X.device
    with torch_gpu_device(device):
        _launch(
            _eager_kernel,
            _add_rms_layernorm_inference,
            (X.numel() // n_cols,),
            (X, residual, weight, _rows(X).stride(0), _rows(residual).stride(0)),
            3,
            dict(
                n_cols = n_cols,
                eps = eps,
                HAS_RESIDUAL = add,
                BLOCK_SIZE = BLOCK_SIZE,
            ),
            device,
            num_warps = num_warps,
            enable_fp_fusion = False,
        )
    return X
