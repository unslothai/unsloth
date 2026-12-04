# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Merged QAT-LoRA int4 tail in one Triton pass: from the fp32 merge M = W + s B A (save.py's own addmm) write
R = Q(M16) - (M - W) in W.dtype, Q = _int4_export_numerics. Bitwise the eager result: each fp32 step is pinned
by inline PTX to what PyTorch's CUDA kernel issues (scalar division as a multiply by the fp32 reciprocal, div.rn,
cvt.rni, no fma, no flush to zero, NaN propagating max / min). NVIDIA only."""

import functools

import torch
import triton
import triton.language as tl

from ..rocm_build import is_rocm_torch

__all__ = [
    "int4_residual",
    "int4_symmetric_quantized",
    "intx_symmetric",
    "fp8_int4_quantized",
    "supported",
]

_RCP15 = float(torch.tensor(1.0, dtype = torch.float32) / torch.tensor(15.0, dtype = torch.float32))
_SYMMETRIC_BOUNDS = {4: (-8, 7), 8: (-128, 127)}


# fp32 1 / ((qmax - qmin) / 2) per bit width, computed at import: a tensor -> float inside a traced wrapper is a
# graph break (and fails fullgraph).
_SYMMETRIC_RCP = {
    bits: float(
        torch.tensor(1.0, dtype = torch.float32)
        / torch.tensor((qmax - qmin) / 2, dtype = torch.float32)
    )
    for bits, (qmin, qmax) in _SYMMETRIC_BOUNDS.items()
}


def _symmetric_rcp(bits):
    return _SYMMETRIC_RCP[bits]


_RCP448 = float(torch.tensor(1.0, dtype = torch.float32) / torch.tensor(448.0, dtype = torch.float32))
_BLOCK_ROWS = 32
_TILE = 4096  # elements per program: BLOCK_ROWS x GROUP above this spills registers (ptxas, sm75 / sm89, 4 warps)
_OUT_DTYPES = (torch.bfloat16, torch.float16)


@triton.jit
def _bin(a, b, OP: tl.constexpr):  # OP: one f32 PTX instruction with an explicit rounding mode
    return tl.inline_asm_elementwise(OP, "=r,r,r", [a, b], dtype = tl.float32, is_pure = True, pack = 1)


@triton.jit
def _max(a, b):  # NaN propagating, as torch.amax / torch.clamp
    return tl.maximum(a, b, propagate_nan = tl.PropagateNan.ALL)


@triton.jit
def _min(a, b):
    return tl.minimum(a, b, propagate_nan = tl.PropagateNan.ALL)


@triton.jit
def _int4_residual_kernel(
    M,
    W,
    OUT,
    rows,
    stride_m,
    stride_w,
    stride_o,
    RCP15: tl.constexpr,  # float32(1 / 15): PyTorch divides by the scalar 15 as a multiply by its reciprocal
    BLOCK_ROWS: tl.constexpr,  # rows per program
    GROUP: tl.constexpr,  # quantization group size (columns per program)
    QUANTIZED: tl.constexpr,  # True: write Q(M16) itself, False: the residual Q(M16) - (M - W)
):
    # BLOCK_ROWS rows x one group per program; int64 offsets (a weight may pass 2**31 elements).
    row = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS).to(tl.int64)
    col = tl.program_id(1).to(tl.int64) * GROUP + tl.arange(0, GROUP).to(tl.int64)
    mask = (row < rows)[:, None]
    m = tl.load(M + row[:, None] * stride_m + col[None, :], mask = mask, other = 0.0)
    w = tl.load(W + row[:, None] * stride_w + col[None, :], mask = mask, other = 0.0).to(tl.float32)
    x = m.to(OUT.dtype.element_ty).to(
        tl.float32
    )  # merged.to(W.dtype), then the quantizer's .to(float32)
    hi = tl.reduce(x, 1, _max)
    lo = tl.reduce(x, 1, _min)
    scale = _max(_bin(hi, lo, "sub.rn.f32 $0, $1, $2;"), 1e-6)
    scale = _bin(scale, tl.full(scale.shape, RCP15, tl.float32), "mul.rn.f32 $0, $1, $2;")
    zero = _bin(
        lo,
        _bin(scale, tl.full(scale.shape, 8.0, tl.float32), "mul.rn.f32 $0, $1, $2;"),
        "add.rn.f32 $0, $1, $2;",
    )
    q = _bin(x, tl.broadcast_to(lo[:, None], x.shape), "sub.rn.f32 $0, $1, $2;")
    q = _bin(q, tl.broadcast_to(scale[:, None], x.shape), "div.rn.f32 $0, $1, $2;")
    q = tl.inline_asm_elementwise(
        "cvt.rni.f32.f32 $0, $1;", "=r,r", [q], dtype = tl.float32, is_pure = True, pack = 1
    )
    q = _min(_max(q, 0.0), 15.0) - 8.0
    scale16 = scale.to(OUT.dtype.element_ty).to(tl.float32)
    zero16 = zero.to(OUT.dtype.element_ty).to(tl.float32)
    q = _bin(q, tl.broadcast_to(scale16[:, None], x.shape), "mul.rn.f32 $0, $1, $2;")
    q = _bin(q, tl.broadcast_to(zero16[:, None], x.shape), "add.rn.f32 $0, $1, $2;")
    q = q.to(OUT.dtype.element_ty).to(tl.float32)
    if QUANTIZED:
        out = q
    else:
        # as merged.sub_(W).neg_().add_(quantized)
        out = _bin(q, _bin(m, w, "sub.rn.f32 $0, $1, $2;"), "sub.rn.f32 $0, $1, $2;")
    tl.store(OUT + row[:, None] * stride_o + col[None, :], out.to(OUT.dtype.element_ty), mask = mask)


@triton.jit
def _symmetric_qparams(
    amax,
    RCP,
    EPS,
    LOWP_SCALE: tl.constexpr,  # scale_precision None: scale and later steps stay in the weight dtype
    DT: tl.constexpr,  # weight dtype
):
    scale = _bin(amax, tl.full(amax.shape, RCP, tl.float32), "mul.rn.f32 $0, $1, $2;")
    scale = scale.to(DT).to(tl.float32)
    scale = _max(scale, EPS)
    rcp = _bin(tl.full(scale.shape, 1.0, tl.float32), scale, "div.rn.f32 $0, $1, $2;")
    if LOWP_SCALE:
        rcp = rcp.to(DT).to(tl.float32)
    return scale, rcp


@triton.jit
def _symmetric_codes(
    x,
    scale,
    rcp,
    QMIN: tl.constexpr,  # smallest integer code, as a float
    QMAX: tl.constexpr,  # largest integer code, as a float
    LOWP_SCALE: tl.constexpr,  # scale_precision None: scale and later steps stay in the weight dtype
    DT: tl.constexpr,  # weight dtype
):
    q = _bin(x, tl.broadcast_to(rcp, x.shape), "mul.rn.f32 $0, $1, $2;")
    if LOWP_SCALE:
        q = q.to(DT).to(tl.float32)
    q = tl.inline_asm_elementwise(
        "cvt.rni.f32.f32 $0, $1;", "=r,r", [q], dtype = tl.float32, is_pure = True, pack = 1
    )
    q = _bin(
        q, tl.zeros(q.shape, tl.float32), "add.rn.f32 $0, $1, $2;"
    )  # + zero point: -0 becomes +0
    q = _min(_max(q, QMIN), QMAX)
    return _bin(q, tl.broadcast_to(scale, x.shape), "mul.rn.f32 $0, $1, $2;")


@triton.jit
def _int4_symmetric_kernel(
    M,
    W,
    OUT,
    rows,
    stride_m,
    stride_w,
    stride_o,
    RCP: tl.constexpr,  # float32(1 / ((QMAX - QMIN) / 2)): PyTorch divides by a scalar via its reciprocal
    EPS: tl.constexpr,  # torchao's default eps in the weight dtype (finfo.eps to 0.17, smallest_normal from 0.18)
    QMIN: tl.constexpr,  # smallest integer code, as a float
    QMAX: tl.constexpr,  # largest integer code, as a float
    BLOCK_ROWS: tl.constexpr,  # rows per program
    GROUP: tl.constexpr,  # quantization group size (columns per program)
    LOWP_SCALE: tl.constexpr,  # scale_precision None: scale and later steps stay in the weight dtype
    RESIDUAL: tl.constexpr,  # True: write Q(M) - (M - W), False: Q(M)
):
    DT: tl.constexpr = OUT.dtype.element_ty
    row = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS).to(tl.int64)
    col = tl.program_id(1).to(tl.int64) * GROUP + tl.arange(0, GROUP).to(tl.int64)
    mask = (row < rows)[:, None]
    m = tl.load(M + row[:, None] * stride_m + col[None, :], mask = mask, other = 0.0)
    x = m.to(DT).to(tl.float32)
    hi = _max(tl.reduce(x, 1, _max), 0.0)
    lo = _min(tl.reduce(x, 1, _min), 0.0)
    scale, rcp = _symmetric_qparams(_max(-lo, hi), RCP, EPS, LOWP_SCALE, DT)
    q = _symmetric_codes(x, scale[:, None], rcp[:, None], QMIN, QMAX, LOWP_SCALE, DT)
    if RESIDUAL:
        w = tl.load(W + row[:, None] * stride_w + col[None, :], mask = mask, other = 0.0).to(tl.float32)
        q = _bin(
            q.to(DT).to(tl.float32), _bin(m, w, "sub.rn.f32 $0, $1, $2;"), "sub.rn.f32 $0, $1, $2;"
        )
    tl.store(OUT + row[:, None] * stride_o + col[None, :], q.to(DT), mask = mask)


@triton.jit
def _intx_symmetric_row_kernel(
    M,
    W,
    OUT,
    rows,
    cols,
    stride_m,
    stride_w,
    stride_o,
    RCP: tl.constexpr,  # float32(1 / ((QMAX - QMIN) / 2)): PyTorch divides by a scalar via its reciprocal
    EPS: tl.constexpr,  # torchao's default eps in the weight dtype (finfo.eps to 0.17, smallest_normal from 0.18)
    QMIN: tl.constexpr,  # smallest integer code, as a float
    QMAX: tl.constexpr,  # largest integer code, as a float
    BLOCK_ROWS: tl.constexpr,  # rows per program
    CHUNK: tl.constexpr,  # columns per inner loop step
    LOWP_SCALE: tl.constexpr,  # scale_precision None: scale and later steps stay in the weight dtype
    RESIDUAL: tl.constexpr,  # True: write Q(M) - (M - W), False: Q(M)
):
    DT: tl.constexpr = OUT.dtype.element_ty
    row = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS).to(tl.int64)
    row_mask = row < rows
    offs = tl.arange(0, CHUNK)
    hi = tl.zeros((BLOCK_ROWS,), tl.float32)
    lo = tl.zeros((BLOCK_ROWS,), tl.float32)
    for start in range(0, cols, CHUNK):
        col = start + offs
        mask = row_mask[:, None] & (col < cols)[None, :]
        x = (
            tl.load(M + row[:, None] * stride_m + col[None, :], mask = mask, other = 0.0)
            .to(DT)
            .to(tl.float32)
        )
        hi = _max(hi, tl.reduce(x, 1, _max))
        lo = _min(lo, tl.reduce(x, 1, _min))
    scale, rcp = _symmetric_qparams(_max(-lo, hi), RCP, EPS, LOWP_SCALE, DT)
    scale = scale[:, None]
    rcp = rcp[:, None]
    for start in range(0, cols, CHUNK):
        col = start + offs
        mask = row_mask[:, None] & (col < cols)[None, :]
        m = tl.load(M + row[:, None] * stride_m + col[None, :], mask = mask, other = 0.0)
        q = _symmetric_codes(m.to(DT).to(tl.float32), scale, rcp, QMIN, QMAX, LOWP_SCALE, DT)
        if RESIDUAL:
            w = tl.load(W + row[:, None] * stride_w + col[None, :], mask = mask, other = 0.0).to(
                tl.float32
            )
            q = _bin(
                q.to(DT).to(tl.float32),
                _bin(m, w, "sub.rn.f32 $0, $1, $2;"),
                "sub.rn.f32 $0, $1, $2;",
            )
        tl.store(OUT + row[:, None] * stride_o + col[None, :], q.to(DT), mask = mask)


@triton.jit
def _round16(x, IS_BF16: tl.constexpr):  # IS_BF16: round to bf16, else to fp16
    """x rounded to the weight dtype (nearest even) and back. bf16 by integer bits: the interpreter's cast truncates."""
    if IS_BF16:
        bits = x.to(tl.int32, bitcast = True)
        bits = (bits + (0x7FFF + ((bits >> 16) & 1))) & -65536
        return tl.where(x != x, x, bits.to(tl.float32, bitcast = True))
    else:
        return x.to(tl.float16).to(tl.float32)


@triton.jit
def _round_e4m3(v):
    """float32(float8_e4m3fn(v)): only the 1.5 * 2**23 add rounds, power-of-two scaling is exact."""
    bits = v.to(tl.int32, bitcast = True)
    mag = bits & 0x7FFFFFFF
    e = tl.maximum((mag >> 23) - 127, -6)
    up = ((130 - e) << 23).to(tl.float32, bitcast = True)
    down = ((124 + e) << 23).to(tl.float32, bitcast = True)
    a = mag.to(tl.float32, bitcast = True) * up
    a = (a + 12582912.0) - 12582912.0
    r = (a * down).to(tl.int32, bitcast = True) | (bits & -2147483648)
    return tl.where(v != v, v, r.to(tl.float32, bitcast = True))


@triton.jit
def _fp8_int4_kernel(
    M,
    OUT,
    rows,
    cols,
    stride_m,
    stride_o,
    RCP448: tl.constexpr,  # float32(1 / 448): PyTorch divides by the scalar 448 as a multiply by its reciprocal
    LB: tl.constexpr,  # the row amax floor 1e-12 in the weight dtype (0 in fp16)
    EPS: tl.constexpr,  # the group scale floor 1e-6 in the weight dtype
    IS_BF16: tl.constexpr,  # the weight dtype is bf16 (else fp16)
    BLOCK_ROWS: tl.constexpr,  # rows per program
    GROUP: tl.constexpr,  # int4 group size
    GROUPS: tl.constexpr,  # groups per column chunk
):
    CHUNK: tl.constexpr = GROUP * GROUPS
    row = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS).to(tl.int64)
    row_mask = row < rows
    offs = tl.arange(0, CHUNK)
    amax = tl.zeros((BLOCK_ROWS,), tl.float32)
    for start in range(0, cols, CHUNK):
        col = start + offs
        mask = row_mask[:, None] & (col < cols)[None, :]
        m = tl.load(M + row[:, None] * stride_m + col[None, :], mask = mask, other = 0.0)
        amax = _max(amax, tl.reduce(tl.abs(_round16(m, IS_BF16)), 1, _max))
    scale = _round16(_max(amax, LB) * RCP448, IS_BF16)
    scale = tl.where(scale == 0.0, 1.0, scale)[:, None]
    for start in range(0, cols, CHUNK):
        col = start + offs
        mask = row_mask[:, None] & (col < cols)[None, :]
        x = _round16(
            tl.load(M + row[:, None] * stride_m + col[None, :], mask = mask, other = 0.0), IS_BF16
        )
        v = _min(_max(tl.math.div_rn(x, tl.broadcast_to(scale, x.shape)), -448.0), 448.0)
        y = _round16(_round_e4m3(v) * scale, IS_BF16)
        y = tl.reshape(y, (BLOCK_ROWS, GROUPS, GROUP))
        group_scale = _max(_round16(tl.reduce(tl.abs(y), 2, _max) * 0.125, IS_BF16), EPS)
        rcp = _round16(
            tl.math.div_rn(tl.full(group_scale.shape, 1.0, tl.float32), group_scale), IS_BF16
        )
        # codes multiply by the reciprocal of the scale, not divide, as torchao does
        q = _round16(y * rcp[:, :, None], IS_BF16)
        q = (
            q + 12582912.0
        ) - 12582912.0  # round half to even (|q| <= 8); the magic add also maps -0 to +0
        q = _min(_max(q, -8.0), 7.0)
        out = _round16(q * group_scale[:, :, None], IS_BF16)
        out = tl.reshape(out, (BLOCK_ROWS, CHUNK))
        tl.store(
            OUT + row[:, None] * stride_o + col[None, :], out.to(OUT.dtype.element_ty), mask = mask
        )


_CAPABILITY = {}


def _bf16_ok(device):
    """Triton emits bf16 conversions only for sm80+ (a bf16 weight on a T4 keeps the eager path)."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _CAPABILITY:
        _CAPABILITY[index] = torch.cuda.get_device_capability(index) >= (8, 0)
    return _CAPABILITY[index]


def supported(merged, W, group_size):
    """group_size 0 (per row) is intx_symmetric only: int4_residual divides by group_size."""
    return (
        not is_rocm_torch(torch)
        and W.is_cuda
        and merged.device == W.device
        and W.dim() == 2
        and merged.shape == W.shape
        and merged.dtype == torch.float32
        and W.dtype in _OUT_DTYPES
        and isinstance(group_size, int)
        and (
            # per row: torchao's PerAxis fake quantizer needs more than one column
            (group_size == 0 and W.shape[1] > 1)
            or (
                16 <= group_size <= 1024
                and group_size & (group_size - 1) == 0
                and W.shape[1] % group_size == 0
                and W.shape[1] // group_size <= 65535
            )
        )
        and merged.stride(-1) == 1
        and W.stride(-1) == 1
        and W.numel() > 0
        and (W.dtype != torch.bfloat16 or _bf16_ok(W.device))
    )


def int4_residual(
    merged,
    W,
    group_size,
    quantized = False,
):
    """R = Q(M16) - (M - W) in W.dtype (quantized = True: Q(M16) itself), bitwise the eager PyTorch result."""
    out = torch.empty(W.shape, dtype = W.dtype, device = W.device)
    rows, cols = W.shape
    # Per-row math: any row count is bitwise equal. Spilling would make the driver keep that stack reserved for good.
    block_rows = min(_BLOCK_ROWS, max(1, _TILE // group_size))
    grid = (-(-rows // block_rows), cols // group_size)
    with torch.cuda.device(W.device):
        _int4_residual_kernel[grid](
            merged,
            W,
            out,
            rows,
            merged.stride(0),
            W.stride(0),
            out.stride(0),
            RCP15 = _RCP15,
            BLOCK_ROWS = block_rows,
            GROUP = group_size,
            QUANTIZED = quantized,
            num_warps = 4,
            enable_fp_fusion = False,  # eager PyTorch rounds every multiply and add separately
        )
    return out


def int4_symmetric_quantized(
    merged,
    W,
    group_size,
    lowp_scale = True,
    eps = None,
):
    """Bitwise torchao 0.15-0.18 symmetric int4 IntxFakeQuantizer of merged; requires supported()."""
    return intx_symmetric(merged, W, group_size, lowp_scale, eps)


def intx_symmetric(
    merged,
    W,
    group_size,
    lowp_scale = True,
    eps = None,
    bits = 4,
    quantized = True,
):
    """Bitwise torchao 0.15-0.18 symmetric int4 / int8 IntxFakeQuantizer of merged; requires supported()."""
    if eps is None:
        eps = torch.finfo(W.dtype).smallest_normal
    qmin, qmax = _SYMMETRIC_BOUNDS[bits]
    out = torch.empty(W.shape, dtype = W.dtype, device = W.device)
    rows, cols = W.shape
    common = dict(
        RCP = _symmetric_rcp(bits),
        EPS = float(eps),
        QMIN = float(qmin),
        QMAX = float(qmax),
        LOWP_SCALE = bool(lowp_scale),
        RESIDUAL = not quantized,
        num_warps = 4,
    )
    with torch.cuda.device(W.device):
        if group_size == 0:
            chunk = min(_FP8_CHUNK, triton.next_power_of_2(cols))
            # At most 32 rows: more spills the per-row reductions of short rows to the stack.
            block_rows = min(_BLOCK_ROWS, max(1, _FP8_TILE // chunk))
            _intx_symmetric_row_kernel[(-(-rows // block_rows),)](
                merged,
                W,
                out,
                rows,
                cols,
                merged.stride(0),
                W.stride(0),
                out.stride(0),
                BLOCK_ROWS = block_rows,
                CHUNK = chunk,
                enable_fp_fusion = False,
                **common,
            )
        else:
            block_rows = min(_BLOCK_ROWS, max(1, _TILE // group_size))
            grid = (-(-rows // block_rows), cols // group_size)
            _int4_symmetric_kernel[grid](
                merged,
                W,
                out,
                rows,
                merged.stride(0),
                W.stride(0),
                out.stride(0),
                BLOCK_ROWS = block_rows,
                GROUP = group_size,
                enable_fp_fusion = False,
                **common,
            )
    return out


_FP8_TILE = 4096
_FP8_CHUNK = 1024


@functools.lru_cache(maxsize = None)
def _fp8_int4_floors(dtype):
    from ..models._qat_fp8_ste import int4_group_scale_floor
    zero = torch.zeros((), dtype = dtype)
    return float(zero.clamp(min = 1e-12)), int4_group_scale_floor(dtype)


def fp8_int4_quantized(merged, W, group_size):
    out = torch.empty(W.shape, dtype = W.dtype, device = W.device)
    rows, cols = W.shape
    chunk = max(group_size, min(_FP8_CHUNK, triton.next_power_of_2(cols)))
    block_rows = max(1, _FP8_TILE // chunk)
    lb, eps = _fp8_int4_floors(W.dtype)
    with torch.cuda.device(W.device):
        _fp8_int4_kernel[(-(-rows // block_rows),)](
            merged,
            out,
            rows,
            cols,
            merged.stride(0),
            out.stride(0),
            RCP448 = _RCP448,
            LB = lb,
            EPS = eps,
            IS_BF16 = W.dtype == torch.bfloat16,
            BLOCK_ROWS = block_rows,
            GROUP = group_size,
            GROUPS = chunk // group_size,
            num_warps = 4,
            enable_fp_fusion = False,
        )
    return out
