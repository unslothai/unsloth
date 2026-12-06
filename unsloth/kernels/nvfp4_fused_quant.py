# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""One-pass Triton NVFP4 quantizer, bit-identical to torchao's eager `nvfp4_quantize` on CUDA.

torchao's eager quantizer (the one its NVFP4 QAT config uses: unswizzled scales, no MSLK kernel) runs about 15
elementwise ops with full-size float32 / int32 temporaries per call, and QAT calls it for every Linear's
activation and weight on every forward. This kernel reads each 16-value block once and writes the packed E2M1
codes and the E4M3 block scales, reproducing the eager float32 arithmetic op for op:

- block scale = amax * fp32(1 / 6) (CUDA divides by a Python scalar as a multiply by its reciprocal),
  divided by the per-tensor scale when there is one, clamped to [E4M3 tiny, 448] and rounded to E4M3
  (round to nearest even);
- data * (1 / scale) single level, or data * ((1 / per_tensor_scale) / scale) two level, each division
  correctly rounded;
- round to nearest even onto the E2M1 grid, saturating at 6, keeping the sign of negative zeros, even
  element in the low nibble.

The QAT backward's dequantize (`nvfp4_dequantize_fused`) is one pass too: it reads the packed codes and block
scales once and writes the dense tensor, bit for bit `NVFP4Tensor.dequantize` (E2M1 value times the float32
product of per-tensor and block scale, then one cast). `nvfp4_amax` reads a tensor once for the per-tensor
scale instead of materializing `abs(t)` first.

`UNSLOTH_NVFP4_FUSED_QUANT=0` keeps torchao's eager quantizer and dequantizer."""

import os
from contextlib import nullcontext as _nullcontext

import numpy as np
import torch

__all__ = [
    "NVFP4_FUSED_QUANT_ENV",
    "nvfp4_fused_quant_enabled",
    "nvfp4_quantize_fused",
    "to_nvfp4_fused",
    "nvfp4_dequantize_fused",
    "nvfp4_amax",
]

NVFP4_FUSED_QUANT_ENV = "UNSLOTH_NVFP4_FUSED_QUANT"
# float32(1) / float32(6), the reciprocal CUDA multiplies by for `max_abs / F4_E2M1_MAX`.
_INV_E2M1_MAX = float(np.float32(1.0) / np.float32(6.0))
_BLOCK_GROUPS = 128  # 16-value blocks per program

try:
    import triton
    import triton.language as tl
except Exception:  # no Triton: torchao's eager quantizer
    triton = None

if triton is not None:

    @triton.jit
    def _e4m3_round(s):
        # s is a normal E4M3 value range [2**-6, 448]: round the float32 mantissa to 3 bits, ties to even.
        bits = s.to(tl.int32, bitcast = True)
        bits = (bits + 0x7FFFF + ((bits >> 20) & 1)) & -1048576  # clear the low 20 mantissa bits
        return bits

    @triton.jit
    def _e2m1_codes(v):
        # Nearest E2M1 code of v, ties to the even code, saturating at 6; bit 3 = the float sign bit.
        a = tl.abs(v)
        mag = (
            (a > 0.25).to(tl.int32)
            + (a >= 0.75).to(tl.int32)
            + (a > 1.25).to(tl.int32)
            + (a >= 1.75).to(tl.int32)
            + (a > 2.5).to(tl.int32)
            + (a >= 3.5).to(tl.int32)
            + (a > 5.0).to(tl.int32)
        )
        sign = (v.to(tl.int32, bitcast = True) >> 28) & 8
        return mag | sign

    @triton.jit
    def _kernel(
        x_ptr,
        q_ptr,
        s_ptr,
        pts_ptr,
        n_groups,
        groups_per_scale,
        inv_e2m1_max,
        HAS_PTS: tl.constexpr,
        BLOCK_G: tl.constexpr,
    ):
        pid = tl.program_id(0)
        g = pid.to(tl.int64) * BLOCK_G + tl.arange(0, BLOCK_G).to(tl.int64)
        gmask = g < n_groups
        j = tl.arange(0, 8).to(tl.int64)
        even = g[:, None] * 16 + 2 * j[None, :]
        mask = gmask[:, None]
        x0 = tl.load(x_ptr + even, mask = mask, other = 0.0).to(tl.float32)
        x1 = tl.load(x_ptr + even + 1, mask = mask, other = 0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x0), axis = 1), tl.max(tl.abs(x1), axis = 1))
        block_scale = amax * inv_e2m1_max
        if HAS_PTS:
            pts = tl.load(pts_ptr + g // groups_per_scale, mask = gmask, other = 1.0)
            block_scale = tl.math.div_rn(block_scale, pts)
        # tl.max / tl.maximum drop NaN; torchao's block scale is NaN (0x7F), so the block dequantizes to NaN.
        nan = (block_scale != block_scale) | (
            tl.max(((x0 != x0) | (x1 != x1)).to(tl.int32), axis = 1) > 0
        )
        block_scale = tl.minimum(tl.maximum(block_scale, 0.015625), 448.0)
        bits = _e4m3_round(block_scale)
        scale = bits.to(tl.float32, bitcast = True)
        if HAS_PTS:
            recip = tl.math.div_rn(tl.math.div_rn(tl.full(pts.shape, 1.0, tl.float32), pts), scale)
        else:
            recip = tl.math.div_rn(tl.full(scale.shape, 1.0, tl.float32), scale)
        c0 = _e2m1_codes(x0 * recip[:, None])
        c1 = _e2m1_codes(x1 * recip[:, None])
        packed = (c0 | (c1 << 4)).to(tl.uint8)
        tl.store(q_ptr + g[:, None] * 8 + j[None, :], packed, mask = mask)
        code = (((bits >> 23) - 120) << 3) | ((bits >> 20) & 7)  # E4M3 exponent bias 7 = 127 - 120
        code = tl.where(nan, 127, code)
        tl.store(s_ptr + g, code.to(tl.uint8), mask = gmask)

    @triton.jit
    def _e2m1_value(c):
        # E2M1 code -> float32: 0, 0.5, 1, 1.5, 2, 3, 4, 6, bit 3 the sign (a negative zero keeps it).
        m = c & 7
        bits = tl.where(
            m >= 2, (((m >> 1) + 126) << 23) | ((m & 1) << 22), tl.where(m == 1, 126 << 23, 0)
        )
        return (bits | ((c & 8) << 28)).to(tl.float32, bitcast = True)

    @triton.jit
    def _dequant_kernel(
        q_ptr, s_ptr, pts_ptr, out_ptr, n_groups, HAS_PTS: tl.constexpr, BLOCK_G: tl.constexpr
    ):
        # torchao's NVFP4Tensor.dequantize: E2M1 value (exact in float32) * float32(per_tensor * E4M3 scale),
        # one float32 rounding per product, then one cast to the output dtype (round to nearest even).
        pid = tl.program_id(0)
        g = pid.to(tl.int64) * BLOCK_G + tl.arange(0, BLOCK_G).to(tl.int64)
        gmask = g < n_groups
        j = tl.arange(0, 8).to(tl.int64)
        mask = gmask[:, None]
        packed = tl.load(q_ptr + g[:, None] * 8 + j[None, :], mask = mask, other = 0).to(tl.int32)
        b = tl.load(s_ptr + g, mask = gmask, other = 0).to(tl.int32)
        exp = (b >> 3) & 15
        man = b & 7
        normal = (((exp + 120) << 23) | (man << 20)).to(tl.float32, bitcast = True)
        scale = tl.where(
            exp == 0, man.to(tl.float32) * 0.001953125, normal
        )  # subnormal: man * 2**-9
        scale = tl.where((b & 127) == 127, float("nan"), scale)
        scale = tl.where((b & 128) != 0, -scale, scale)
        if HAS_PTS:
            scale = tl.load(pts_ptr) * scale
        v0 = _e2m1_value(packed & 15)
        v1 = _e2m1_value(packed >> 4)
        out_ty = out_ptr.dtype.element_ty
        base = g[:, None] * 16 + 2 * j[None, :]
        tl.store(out_ptr + base, (v0 * scale[:, None]).to(out_ty), mask = mask)
        tl.store(out_ptr + base + 1, (v1 * scale[:, None]).to(out_ty), mask = mask)


def _build_kernel():
    if triton is None:
        raise RuntimeError("Unsloth: the fused NVFP4 quantizer needs Triton")
    return _kernel


def nvfp4_fused_quant_enabled() -> bool:
    return os.environ.get(NVFP4_FUSED_QUANT_ENV, "1").strip().lower() not in (
        "0",
        "false",
        "off",
        "no",
    )


def _usable(data_hp, per_tensor_scale) -> bool:
    # Under torch.compile Dynamo cannot trace the launch (graph breaks, fullgraph fails): keep torchao's path.
    if not nvfp4_fused_quant_enabled() or not data_hp.is_cuda or torch.compiler.is_compiling():
        return False
    if data_hp.dtype not in (torch.bfloat16, torch.float32) or not data_hp.is_contiguous():
        return False
    if data_hp.dim() < 2 or data_hp.shape[-1] % 16 or data_hp.numel() == 0:
        return False
    if per_tensor_scale is not None:
        if (
            not isinstance(per_tensor_scale, torch.Tensor)
            or per_tensor_scale.device != data_hp.device
        ):
            return False
    return True


def nvfp4_quantize_fused(data_hp, per_tensor_scale = None):
    """(block scales float8_e4m3fn, packed uint8) exactly as torchao's eager `nvfp4_quantize(data_hp, 16,
    per_tensor_scale)` returns them on CUDA. `per_tensor_scale` is a scalar, or one value per index of dim 0
    (torchao's 3-D per-expert form, (E, 1, 1))."""
    shape = data_hp.shape
    K = shape[-1]
    n_groups = data_hp.numel() // 16
    rows0 = shape[0]
    groups_per_row0 = n_groups // rows0
    q = torch.empty(*shape[:-1], K // 2, dtype = torch.uint8, device = data_hp.device)
    s = torch.empty(rows0, groups_per_row0, dtype = torch.uint8, device = data_hp.device)
    pts = None
    groups_per_scale = n_groups
    if per_tensor_scale is not None:
        pts = per_tensor_scale.reshape(-1).to(torch.float32).contiguous()
        if pts.numel() == 1:
            groups_per_scale = n_groups
        elif pts.numel() == rows0:
            groups_per_scale = groups_per_row0
        else:
            raise ValueError(
                f"Unsloth: NVFP4 per-tensor scale of {pts.numel()} values for a {tuple(shape)} tensor"
            )
    kernel = _build_kernel()
    grid = (max(1, -(-n_groups // _BLOCK_GROUPS)),)
    with torch.cuda.device(data_hp.device) if data_hp.is_cuda else _nullcontext():
        kernel[grid](
            data_hp,
            q,
            s,
            pts if pts is not None else s,
            n_groups,
            groups_per_scale,
            _INV_E2M1_MAX,
            HAS_PTS = pts is not None,
            BLOCK_G = _BLOCK_GROUPS,
        )
    return s.view(torch.float8_e4m3fn), q


def to_nvfp4_fused(
    data_hp,
    per_tensor_scale = None,
    is_swizzled_scales = False,
):
    """`NVFP4Tensor.to_nvfp4(data_hp, per_tensor_scale = ..., is_swizzled_scales = ...)` (eager quantizer, not the
    MSLK one) through the fused kernel, or None when the kernel cannot take this input (the caller keeps torchao's
    path). Swizzled scales take torchao's own `to_blocked` relayout, as `to_nvfp4` does."""
    if data_hp.dim() not in (2, 3) or not _usable(data_hp, per_tensor_scale):
        return None
    if is_swizzled_scales and data_hp.dim() != 2:
        return None
    try:
        from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor

        scales, qdata = nvfp4_quantize_fused(data_hp, per_tensor_scale)
        M, K = data_hp.shape[-2], data_hp.shape[-1]
        if is_swizzled_scales:
            from torchao.prototype.mx_formats.utils import (
                hp_data_dims_to_swizzled_scale_dims_nvfp4,
                to_blocked,
            )
            scales = to_blocked(scales.view(M, K // 16)).flatten()
            scales = scales.view(*hp_data_dims_to_swizzled_scale_dims_nvfp4(M, K))
        else:
            scales = scales.view(*data_hp.shape[:-1], K // 16)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception:
        return None
    # Positional: torchao 0.15 names the swizzle flag `_is_swizzled_scales`, later releases `is_swizzled_scales`.
    return NVFP4Tensor(
        qdata, scales, 16, data_hp.dtype, per_tensor_scale, None, bool(is_swizzled_scales)
    )


def nvfp4_amax(t):
    """torch.max(torch.abs(t)) in one read, without the full-size abs temporary (the per-tensor scale input).
    The maximum magnitude is exact in any reduction order; NaN propagates as torch.max does."""
    if not nvfp4_fused_quant_enabled() or not t.is_cuda or t.numel() == 0:
        return torch.max(torch.abs(t))
    return torch.linalg.vector_norm(t, ord = float("inf"))


def nvfp4_dequantize_fused(
    qdata,
    scale,
    per_tensor_scale,
    output_dtype,
    is_swizzled_scales = False,
):
    """`NVFP4Tensor(qdata, scale, 16, ..., per_tensor_scale).dequantize(output_dtype)` in one pass, bit for bit,
    for a contiguous row-major 2-D payload; None when the kernel cannot take it (the caller keeps torchao's path).
    Swizzled scales are relaid out with torchao's own `from_blocked` first (one small pass over the scales)."""
    if (
        triton is None
        or not nvfp4_fused_quant_enabled()
        or not qdata.is_cuda
        or qdata.dim() != 2
        or qdata.dtype != torch.uint8
        or not qdata.is_contiguous()
        or output_dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or qdata.numel() == 0
        or torch.compiler.is_compiling()
    ):
        return None
    M, K = qdata.shape[0], qdata.shape[1] * 2
    if K % 16:
        return None
    try:
        if is_swizzled_scales:
            from torchao.prototype.mx_formats.utils import from_blocked
            scale = from_blocked(scale, M, K // 16)
        scale = scale.contiguous().view(torch.uint8)
        if scale.numel() != M * (K // 16) or scale.device != qdata.device:
            return None
        pts = None
        if per_tensor_scale is not None:
            if per_tensor_scale.numel() != 1 or per_tensor_scale.device != qdata.device:
                return None
            pts = per_tensor_scale.reshape(1).to(torch.float32)
        return _dequantize_launch(qdata, scale, pts, output_dtype)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception:
        return None


def _dequantize_launch(qdata, scale_u8, pts, output_dtype):
    M, K = qdata.shape[0], qdata.shape[1] * 2
    out = torch.empty(M, K, dtype = output_dtype, device = qdata.device)
    n_groups = M * (K // 16)
    grid = (max(1, -(-n_groups // _BLOCK_GROUPS)),)
    with torch.cuda.device(qdata.device) if qdata.is_cuda else _nullcontext():
        _dequant_kernel[grid](
            qdata,
            scale_u8,
            pts if pts is not None else scale_u8,
            out,
            n_groups,
            HAS_PTS = pts is not None,
            BLOCK_G = _BLOCK_GROUPS,
        )
    return out
