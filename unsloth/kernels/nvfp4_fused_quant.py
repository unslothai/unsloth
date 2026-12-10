# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.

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
    "nvfp4_expert_amax",
    "NVFP4_FUSED_FAKE_QUANT_ENV",
    "nvfp4_fake_quantize_fused",
]

NVFP4_FUSED_QUANT_ENV = "UNSLOTH_NVFP4_FUSED_QUANT"
# Kill switch for the one-pass fake quantizer alone (the quantizer above still runs when only this is off).
NVFP4_FUSED_FAKE_QUANT_ENV = "UNSLOTH_NVFP4_FUSED_FAKE_QUANT"
# CUDA evaluates `max_abs / F4_E2M1_MAX` as a multiply by this float32 reciprocal.
_INV_E2M1_MAX = float(np.float32(1.0) / np.float32(6.0))
_BLOCK_GROUPS = 128

try:
    import triton
    import triton.language as tl
except Exception:
    triton = None

if triton is not None:

    @triton.jit
    def _e4m3_round(s):
        # Round to E4M3 (3 mantissa bits, ties to even); valid for normal values in [2**-6, 448].
        bits = s.to(tl.int32, bitcast = True)
        bits = (bits + 0x7FFFF + ((bits >> 20) & 1)) & -1048576
        return bits

    @triton.jit
    def _e2m1_codes(v):
        # E2M1 code of v: ties to even, saturating at 6; bit 3 is the sign of v.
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

    # Runtime counts: specializing them on 1 or 16-divisibility only adds compiled variants.
    @triton.jit(do_not_specialize = ["n_groups", "groups_per_scale"])
    def _kernel(
        x_ptr,
        q_ptr,
        s_ptr,
        pts_ptr,
        n_groups,
        groups_per_scale,
        inv_e2m1_max,
        HAS_PTS: tl.constexpr,  # a per-tensor scale is applied on top of the block scales
        BLOCK_G: tl.constexpr,  # 16-value groups per program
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
        # tl.max / tl.maximum drop NaN; torchao's NaN block scale (0x7F) must still dequantize to NaN.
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
        m = c & 7
        bits = tl.where(
            m >= 2, (((m >> 1) + 126) << 23) | ((m & 1) << 22), tl.where(m == 1, 126 << 23, 0)
        )
        return (bits | ((c & 8) << 28)).to(tl.float32, bitcast = True)

    @triton.jit(do_not_specialize = ["n_groups"])
    def _dequant_kernel(
        q_ptr,
        s_ptr,
        pts_ptr,
        out_ptr,
        n_groups,
        HAS_PTS: tl.constexpr,  # a per-tensor scale is applied on top of the block scales
        BLOCK_G: tl.constexpr,  # 16-value groups per program
    ):
        # Match torchao's float32 op order: value * (per_tensor * E4M3 scale), then one round-to-even cast.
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
        scale = tl.where(exp == 0, man.to(tl.float32) * 0.001953125, normal)
        scale = tl.where((b & 127) == 127, float("nan"), scale)
        # Sign as a bit, not a negation: Triton before 3.8 lowers -x to 0 - x, turning code 0x80 (-0.0) into +0.0.
        scale = (scale.to(tl.int32, bitcast = True) | ((b & 128) << 24)).to(tl.float32, bitcast = True)
        if HAS_PTS:
            scale = tl.load(pts_ptr) * scale
        v0 = _e2m1_value(packed & 15)
        v1 = _e2m1_value(packed >> 4)
        out_ty = out_ptr.dtype.element_ty
        base = g[:, None] * 16 + 2 * j[None, :]
        tl.store(out_ptr + base, (v0 * scale[:, None]).to(out_ty), mask = mask)
        tl.store(out_ptr + base + 1, (v1 * scale[:, None]).to(out_ty), mask = mask)

    @triton.jit(
        do_not_specialize = [
            "n_groups",
            "groups_per_row",
            "rows_per_stack",
            "stride_e",
            "stride_n",
            "stride_k",
            "pts_stride",
        ]
    )
    def _fake_quant_kernel(
        x_ptr,
        out_ptr,
        pts_ptr,
        n_groups,
        groups_per_row,
        rows_per_stack,
        stride_e,
        stride_n,
        stride_k,
        pts_stride,  # 1: one per-tensor scale per leading index (per expert), 0: one scale for the whole tensor
        inv_e2m1_max,
        HAS_PTS: tl.constexpr,  # a per-tensor scale is applied on top of the block scales
        BLOCK_G: tl.constexpr,  # 16-value groups per program
    ):
        # Quantize as _kernel does, then dequantize as _dequant_kernel does, in registers: no packed codes in memory.
        pid = tl.program_id(0)
        g = pid.to(tl.int64) * BLOCK_G + tl.arange(0, BLOCK_G).to(tl.int64)
        gmask = g < n_groups
        row = g // groups_per_row
        kb = g - row * groups_per_row
        e = row // rows_per_stack
        n = row - e * rows_per_stack
        j = tl.arange(0, 8).to(tl.int64)
        mask = gmask[:, None]
        src = (e * stride_e + n * stride_n + kb * 16 * stride_k)[:, None] + (2 * j * stride_k)[
            None, :
        ]
        x0 = tl.load(x_ptr + src, mask = mask, other = 0.0).to(tl.float32)
        x1 = tl.load(x_ptr + src + stride_k, mask = mask, other = 0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x0), axis = 1), tl.max(tl.abs(x1), axis = 1))
        block_scale = amax * inv_e2m1_max
        if HAS_PTS:
            pts = tl.load(pts_ptr + e * pts_stride, mask = gmask, other = 1.0)
            block_scale = tl.math.div_rn(block_scale, pts)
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
        v0 = _e2m1_value(_e2m1_codes(x0 * recip[:, None]))
        v1 = _e2m1_value(_e2m1_codes(x1 * recip[:, None]))
        # torchao's dequantize: E4M3 scale 0x7F is NaN; value * (per_tensor * scale) in float32, one cast.
        scale = tl.where(nan, float("nan"), scale)
        if HAS_PTS:
            scale = pts * scale
        out_ty = out_ptr.dtype.element_ty
        dst = g[:, None] * 16 + 2 * j[None, :]
        tl.store(out_ptr + dst, (v0 * scale[:, None]).to(out_ty), mask = mask)
        tl.store(out_ptr + dst + 1, (v1 * scale[:, None]).to(out_ty), mask = mask)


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


def _declined(*tensors) -> bool:
    """Fake, traced, mode-dispatched, forward-AD or functorch calls: no real pointer; tracers record empty outputs."""
    tensors = tuple(t for t in tensors if isinstance(t, torch.Tensor))
    try:
        from .nvfp4 import _raw_launch_declined
    except ImportError:  # loaded on its own (the interpreter test): the tensor and mode checks only
        stack = getattr(torch._C, "_len_torch_dispatch_stack", None)
        return (
            (stack is not None and stack() != 0)
            or torch.jit.is_tracing()
            or any(type(t) not in (torch.Tensor, torch.nn.Parameter) for t in tensors)
        )
    return _raw_launch_declined(*tensors)


def _usable(data_hp, per_tensor_scale) -> bool:
    # Dynamo cannot trace the Triton launch: under torch.compile, use torchao's path.
    if not nvfp4_fused_quant_enabled() or not data_hp.is_cuda or torch.compiler.is_compiling():
        return False
    if _declined(data_hp, per_tensor_scale):
        return False
    # The kernel reads storage: a negative view (contiguous, sign in a bit) would quantize +x.
    if (
        data_hp.dtype not in (torch.bfloat16, torch.float32)
        or not data_hp.is_contiguous()
        or data_hp.is_neg()
    ):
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
    """(E4M3 block scales, packed E2M1) of a bf16 / fp32 tensor whose last dim is a multiple of 16."""
    if data_hp.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"Unsloth: NVFP4 quantize takes bfloat16 or float32, got {data_hp.dtype}")
    if data_hp.dim() < 2 or data_hp.shape[-1] % 16:
        raise ValueError(
            f"Unsloth: NVFP4 quantize needs 2+ dims and a last dim divisible by 16, got {tuple(data_hp.shape)}"
        )
    if (
        data_hp.is_cuda
        and not torch.compiler.is_compiling()
        and _declined(data_hp, per_tensor_scale)
    ):
        from torchao.prototype.mx_formats.nvfp4_tensor import nvfp4_quantize
        scales, qdata = nvfp4_quantize(data_hp.resolve_neg().contiguous(), 16, per_tensor_scale)
        return scales.reshape(data_hp.shape[0], -1), qdata
    # The kernel indexes flat row-major storage and cannot see a negative bit.
    data_hp = data_hp.resolve_neg().contiguous()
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
            enable_fp_fusion = True,
        )
    return s.view(torch.float8_e4m3fn), q


def to_nvfp4_fused(
    data_hp,
    per_tensor_scale = None,
    is_swizzled_scales = False,
):
    """`NVFP4Tensor.to_nvfp4` via the fused kernel (eager quantizer, not MSLK), or None if the kernel cannot take it."""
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
    # Positional: this flag is `_is_swizzled_scales` in torchao 0.15, `is_swizzled_scales` later.
    return NVFP4Tensor(
        qdata, scales, 16, data_hp.dtype, per_tensor_scale, None, bool(is_swizzled_scales)
    )


def nvfp4_amax(t):
    """torch.max(torch.abs(t)) without the abs temporary on CUDA; NaN propagates as torch.max does."""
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
    """Bit-exact fused `NVFP4Tensor.dequantize`; None when the kernel cannot take the input (caller falls back to torchao)."""
    if (
        triton is None
        or not nvfp4_fused_quant_enabled()
        or not qdata.is_cuda
        or qdata.dim() != 2
        or qdata.dtype != torch.uint8
        or not qdata.is_contiguous()
        or output_dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or torch.compiler.is_compiling()
        or _declined(qdata, scale, per_tensor_scale)
        or qdata.numel() == 0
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
            enable_fp_fusion = True,
        )
    return out


def nvfp4_expert_amax(w):
    """Per-expert amax (E, 1, 1) of a 3-D stack, or the scalar amax of a 2-D tensor; no |w| temporary on CUDA."""
    dims = (1, 2) if w.dim() == 3 else None
    if not nvfp4_fused_quant_enabled() or not w.is_cuda or w.numel() == 0:
        return torch.amax(torch.abs(w), dim = dims, keepdim = True) if dims else torch.max(torch.abs(w))
    if dims is None:
        return torch.linalg.vector_norm(w, ord = float("inf"))
    return torch.linalg.vector_norm(w, ord = float("inf"), dim = dims, keepdim = True)


def nvfp4_fused_fake_quant_enabled() -> bool:
    return nvfp4_fused_quant_enabled() and os.environ.get(
        NVFP4_FUSED_FAKE_QUANT_ENV, "1"
    ).strip().lower() not in ("0", "false", "off", "no")


def nvfp4_fake_quantize_fused(w, per_tensor_scale = None):
    """`NVFP4Tensor.to_nvfp4(w, per_tensor_scale = s).dequantize(w.dtype)` in one pass for a 2-D (N, K) or 3-D
    (E, N, K) bf16 / fp32 tensor (any strides; output contiguous). `per_tensor_scale`: one value, or one per
    expert ((E,), (E, 1, 1)). Bit-identical to torchao; None when the kernel cannot take the input."""
    if (
        triton is None
        or torch.compiler.is_compiling()  # first: Dynamo cannot trace the checks below or the launch
        or not nvfp4_fused_fake_quant_enabled()
        or not isinstance(w, torch.Tensor)
        or not w.is_cuda
        or w.dim() not in (2, 3)
        or w.dtype not in (torch.bfloat16, torch.float32)
        or w.shape[-1] % 16
        or w.numel() == 0
        or w.is_neg()
        or w.is_conj()
        or _declined(w, per_tensor_scale)
    ):
        return None
    E = w.shape[0] if w.dim() == 3 else 1
    pts, pts_stride = None, 0
    if per_tensor_scale is not None:
        if not isinstance(per_tensor_scale, torch.Tensor) or per_tensor_scale.device != w.device:
            return None
        pts = per_tensor_scale.reshape(-1).to(torch.float32).contiguous()
        if pts.numel() == E and E > 1:
            pts_stride = 1
        elif pts.numel() != 1:
            return None
    try:
        return _fake_quantize_launch(w, pts, pts_stride)
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception:
        return None


def _fake_quantize_launch(w, pts, pts_stride):
    N, K = w.shape[-2], w.shape[-1]
    out = torch.empty(w.shape, dtype = w.dtype, device = w.device)
    n_groups = w.numel() // 16
    grid = (max(1, -(-n_groups // _BLOCK_GROUPS)),)
    with torch.cuda.device(w.device) if w.is_cuda else _nullcontext():
        _fake_quant_kernel[grid](
            w,
            out,
            pts if pts is not None else out,
            n_groups,
            K // 16,
            N,
            w.stride(0) if w.dim() == 3 else 0,
            w.stride(-2),
            w.stride(-1),
            pts_stride,
            _INV_E2M1_MAX,
            HAS_PTS = pts is not None,
            BLOCK_G = _BLOCK_GROUPS,
            enable_fp_fusion = True,
        )
    return out
