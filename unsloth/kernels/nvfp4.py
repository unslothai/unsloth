# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""W4A16 NVFP4: packed E2M1 weights dequantized to 16 bit on the fly."""

import functools
import os
import weakref

import torch
import triton
import triton.language as tl

from ..fake_tensors import cpp_is_fake
from ..rocm_build import is_rocm_torch as _is_rocm_torch

from .fp8 import _fp8_triton_device_context, _is_transposed_view, _opaque_under_compile
from .triton_launch import launch_eager

__all__ = [
    "NVFP4_GROUP_SIZE",
    "NVFP4QuantState",
    "nvfp4_dequantize",
    "NVFP4Linear_matmul",
    "NVFP4Linear_add",
    "nvfp4_linear",
    "nvfp4_linear_add",
    "nvfp4_lora_first",
]

NVFP4_GROUP_SIZE = 16
_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


class NVFP4QuantState:
    __slots__ = ("scale", "global_scale", "shape", "dtype")

    def __init__(
        self,
        scale,
        global_scale,
        shape,
        dtype = torch.bfloat16,
    ):
        self.scale = scale
        self.global_scale = global_scale
        self.shape = tuple(shape)
        self.dtype = dtype


def _nvfp4_dequantize_torch(packed, scale, global_scale, dtype):
    # Same arithmetic as compressed_tensors NVFP4PackedCompressor.decompress.
    rows, half = packed.shape
    codes = (
        torch.stack((packed & 0x0F, packed >> 4), dim = -1).reshape(rows, half * 2).to(torch.int32)
    )
    # No LUT gather: indexing sets a real device guard, which fails for fake devices the host lacks.
    mag = codes & 7
    e, m = (mag >> 1).to(torch.float32), (mag & 1).to(torch.float32)
    values = torch.where(mag >= 2, (m + 2.0) * torch.exp2(e - 2.0), m * 0.5)
    values = values * (1.0 - 2.0 * ((codes >> 3) & 1).to(torch.float32))
    group_scale = scale.to(torch.float32) / global_scale.to(torch.float32).reshape(-1).narrow(
        0, 0, 1
    )
    groups = group_scale.shape[1]
    group_scale = group_scale.unsqueeze(-1).expand(rows, groups, NVFP4_GROUP_SIZE).reshape(rows, -1)
    group_scale = group_scale.narrow(1, 0, half * 2)
    return (values * group_scale).to(dtype)


@triton.jit
def _e2m1_to_float(code):
    # fp32 bits: mag >= 2 is (1 + m / 2) * 2^(e - 1), mag 1 is 0.5, mag 0 is 0; bit 3 is the sign.
    mag = code & 7
    bits = tl.where(
        mag >= 2, (((mag >> 1) + 126) << 23) | ((mag & 1) << 22), tl.where(mag == 1, 126 << 23, 0)
    )
    return (bits | ((code & 8) << 28)).to(tl.float32, bitcast = True)


@triton.jit
def _e4m3_to_float(b):
    # No float8e4nv before sm_89: decode E4M3 by hand (bias 7, exp 0 subnormal, 0x7F/0xFF NaN).
    exp = (b >> 3) & 15
    man = b & 7
    normal = (((exp + 120) << 23) | (man << 20)).to(tl.float32, bitcast = True)
    value = tl.where(exp == 0, man.to(tl.float32) * 0.001953125, normal)
    value = tl.where((b & 127) == 127, float("nan"), value)
    # Sign as a bit, not a negation: -x can lower to 0 - x, which turns code 0x80 (-0.0) into +0.0.
    return (value.to(tl.int32, bitcast = True) | ((b & 128) << 24)).to(tl.float32, bitcast = True)


@triton.jit
def _nvfp4_dequant_kernel(
    packed_ptr,
    scale_ptr,
    global_scale_ptr,
    out_ptr,
    rows,
    half_cols,
    scale_cols,
    BLOCK_R: tl.constexpr,  # rows per program
    BLOCK_C: tl.constexpr,  # cols per program
    SCALE_E4M3_BYTES: tl.constexpr,  # scales stored as raw e4m3 bytes
    INT64_OFFSETS: tl.constexpr,  # int64 offsets past 2**31
):
    r = tl.program_id(0) * BLOCK_R + tl.arange(0, BLOCK_R)
    if INT64_OFFSETS:
        r = r.to(tl.int64)
    c = tl.program_id(1) * BLOCK_C + tl.arange(0, BLOCK_C)
    g = tl.program_id(1) * (BLOCK_C // 8) + tl.arange(0, BLOCK_C // 8)
    row_ok = r[:, None] < rows
    byte = tl.load(
        packed_ptr + r[:, None] * half_cols + c[None, :],
        mask = row_ok & (c[None, :] < half_cols),
        other = 0,
    ).to(tl.int32)
    scale = tl.load(
        scale_ptr + r[:, None] * scale_cols + g[None, :],
        mask = row_ok & (g[None, :] < scale_cols),
        other = 0.0,
    )
    scale = _e4m3_to_float(scale.to(tl.int32)) if SCALE_E4M3_BYTES else scale.to(tl.float32)
    group_scale = tl.math.div_rn(scale, tl.load(global_scale_ptr).to(tl.float32))
    values = tl.reshape(
        tl.join(_e2m1_to_float(byte & 15), _e2m1_to_float(byte >> 4)), (BLOCK_R, BLOCK_C // 8, 16)
    )
    values = tl.reshape(values * group_scale[:, :, None], (BLOCK_R, 2 * BLOCK_C))
    oc = tl.program_id(1) * (2 * BLOCK_C) + tl.arange(0, 2 * BLOCK_C)
    tl.store(
        out_ptr + r[:, None] * (2 * half_cols) + oc[None, :],
        values.to(out_ptr.dtype.element_ty),
        mask = row_ok & (oc[None, :] < 2 * half_cols),
    )


def _old_triton_pre_sm80(t):
    # Triton < 3.3 cannot assemble bf16 conversions for sm75; CUDA only: XPU has no CUDA capability.
    return _GEMV_OLD_TRITON and t.is_cuda and _device_capability(t.get_device()) < (8, 0)


def _bf16_dequant_via_fp32(packed, dtype):
    # Decode to fp32, round to bf16 in torch: both round to nearest even.
    return dtype == torch.bfloat16 and _old_triton_pre_sm80(packed)


def _fp32_scales_for_old_triton(packed, scale, global_scale):
    # The kernel converts bf16 scales to fp32, which old Triton cannot assemble for sm75.
    if (
        scale.dtype == torch.bfloat16 or global_scale.dtype == torch.bfloat16
    ) and _old_triton_pre_sm80(packed):
        if scale.dtype == torch.bfloat16:
            scale = scale.float()
        if global_scale.dtype == torch.bfloat16:
            global_scale = global_scale.float()
    return scale, global_scale


@_opaque_under_compile(
    "nvfp4_dequantize_triton",
    lambda packed, scale, global_scale, dtype: packed.new_empty(
        (packed.shape[0], packed.shape[1] * 2), dtype = dtype
    ),
)
def _nvfp4_dequantize_triton(
    packed: torch.Tensor, scale: torch.Tensor, global_scale: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    rows, half = packed.shape
    via_fp32 = _bf16_dequant_via_fp32(packed, dtype)
    scale, global_scale = _fp32_scales_for_old_triton(packed, scale, global_scale)
    out = torch.empty(
        (rows, half * 2), dtype = torch.float32 if via_fp32 else dtype, device = packed.device
    )
    BLOCK_R, BLOCK_C = 8, 256
    e4m3 = scale.dtype == torch.float8_e4m3fn
    if e4m3:
        scale = scale.view(torch.uint8)
    with _fp8_triton_device_context(packed):
        launch_eager(
            _nvfp4_dequant_kernel,
            (triton.cdiv(rows, BLOCK_R), triton.cdiv(half, BLOCK_C)),
            (packed, scale, global_scale, out, rows, half, scale.shape[1]),
            4,
            dict(
                BLOCK_R = BLOCK_R,
                BLOCK_C = BLOCK_C,
                SCALE_E4M3_BYTES = e4m3,
                # int32 offsets wrap past 2^31 elements.
                INT64_OFFSETS = rows * half * 2 >= 2**31,
            ),
            packed.device,
            num_warps = 4,
            enable_fp_fusion = True,
        )
    return out.to(dtype) if via_fp32 else out


def nvfp4_dequantize(
    packed,
    scale,
    global_scale,
    dtype = torch.bfloat16,
):
    """Dense (out, in) weight of a packed (out, in / 2) NVFP4 tensor; a transposed view stays transposed."""
    return _nvfp4_dequantize(packed, scale, global_scale, dtype, raw = True)


def _nvfp4_dequantize(packed, scale, global_scale, dtype, raw):
    if _is_transposed_view(packed):
        return _nvfp4_dequantize(packed.t(), scale, global_scale, dtype, raw).t()
    if packed.shape[1] * 2 > scale.shape[1] * NVFP4_GROUP_SIZE:
        raise ValueError(
            f"Unsloth: NVFP4 weight {tuple(packed.shape)} needs {packed.shape[1] * 2 // NVFP4_GROUP_SIZE} "
            f"group scales per row, got {tuple(scale.shape)}."
        )
    if (
        raw
        and packed.device.type in ("cuda", "xpu")
        and (torch.compiler.is_compiling() or not _raw_launch_declined(packed, scale, global_scale))
    ):
        return _nvfp4_dequantize_triton(
            packed.contiguous(), scale.contiguous(), global_scale.reshape(-1)[:1], dtype
        )
    return _nvfp4_dequantize_torch(packed, scale, global_scale, dtype)


@triton.jit
def _e2m1_to_float_bits(code):
    # Magnitude bits as fp16 exp (2) + mantissa (1) = E2M1 * 2^-14; upcast and rescale are exact.
    bits = ((code & 7) << 9) | ((code & 8) << 12)
    return bits.to(tl.int16).to(tl.float16, bitcast = True).to(tl.float32) * 16384.0


@triton.jit
def _nvfp4_weight_tile(
    packed_ptr,
    scale_ptr,
    global_scale,
    rows,
    k0,
    n_rows,
    half_cols,
    scale_cols,
    stride_pr,
    stride_pc,
    stride_sr,
    stride_sc,
    BLOCK_R: tl.constexpr,  # rows per program
    BLOCK_K: tl.constexpr,  # block size along K (in features)
    SCALE_E4M3_BYTES: tl.constexpr,  # scales stored as raw e4m3 bytes
    OUT_DTYPE: tl.constexpr,  # output dtype
    INT64_OFFSETS: tl.constexpr,  # int64 offsets past 2**31
    MASK_PAD: tl.constexpr,  # mask partial tiles (N or K ragged)
):
    # Rounded like dense: E2M1 * (block scale / global scale) in fp32, then one cast; out-of-range decodes to 0.
    c = k0 // 2 + tl.arange(0, BLOCK_K // 2)
    g = k0 // 16 + tl.arange(0, BLOCK_K // 16)
    if INT64_OFFSETS:
        c = c.to(tl.int64)
        g = g.to(tl.int64)
    row_ok = rows[:, None] < n_rows
    byte = tl.load(
        packed_ptr + rows[:, None] * stride_pr + c[None, :] * stride_pc,
        mask = row_ok & (c[None, :] < half_cols),
        other = 0,
    ).to(tl.int32)
    scale = tl.load(
        scale_ptr + rows[:, None] * stride_sr + g[None, :] * stride_sc,
        mask = row_ok & (g[None, :] < scale_cols),
        other = 0,
    )
    scale = _e4m3_to_float(scale.to(tl.int32)) if SCALE_E4M3_BYTES else scale.to(tl.float32)
    group_scale = tl.math.div_rn(scale, global_scale)
    values = tl.reshape(
        tl.join(_e2m1_to_float_bits(byte & 15), _e2m1_to_float_bits(byte >> 4)),
        (BLOCK_R, BLOCK_K // 16, 16),
    )
    w = tl.reshape(values * group_scale[:, :, None], (BLOCK_R, BLOCK_K))
    if MASK_PAD:  # a partial tile: padding stays 0 even when scaling gives 0 * inf or 0 / 0
        w = tl.where(row_ok & ((k0 + tl.arange(0, BLOCK_K))[None, :] < half_cols * 2), w, 0.0)
    return w.to(OUT_DTYPE)


@triton.jit(do_not_specialize = ["M"])
def _nvfp4_matmul_fwd_kernel(
    x_ptr,
    packed_ptr,
    scale_ptr,
    global_scale_ptr,
    y_ptr,
    M,
    N,
    K,
    half_cols,
    scale_cols,
    stride_xm,
    stride_xk,
    stride_pr,
    stride_pc,
    stride_sr,
    stride_sc,
    stride_ym,
    stride_yn,
    stride_ys,
    k_per_split,
    BLOCK_M: tl.constexpr,  # block size along M (rows)
    BLOCK_N: tl.constexpr,  # block size along N (out features)
    BLOCK_K: tl.constexpr,  # block size along K (in features)
    GROUP_M: tl.constexpr,  # M tiles per swizzle group
    SCALE_E4M3_BYTES: tl.constexpr,  # scales stored as raw e4m3 bytes
    INT64_OFFSETS: tl.constexpr,  # int64 offsets past 2**31
    MASK_PAD: tl.constexpr,  # mask partial tiles (N or K ragged)
):
    # Split K writes fp32 partials [split, M, N], summed in a fixed order afterwards (deterministic).
    pid = tl.program_id(0)
    split_id = tl.program_id(1)
    if INT64_OFFSETS:
        split_id = split_id.to(tl.int64)
    k_start = tl.program_id(1) * k_per_split
    k_end = min(k_start + k_per_split, K)
    num_m = tl.cdiv(M, BLOCK_M)
    num_n = tl.cdiv(N, BLOCK_N)
    group = GROUP_M * num_n
    first_m = (pid // group) * GROUP_M
    size_m = min(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % group) % size_m
    pid_n = (pid % group) // size_m
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    if INT64_OFFSETS:
        rm = rm.to(tl.int64)
        rn = rn.to(tl.int64)
    global_scale = tl.load(global_scale_ptr).to(tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype = tl.float32)
    for k0 in range(k_start, k_end, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        if INT64_OFFSETS:
            rk = rk.to(tl.int64)
        x = tl.load(
            x_ptr + rm[:, None] * stride_xm + rk[None, :] * stride_xk,
            mask = (rm[:, None] < M) & (rk[None, :] < k_end),
            other = 0.0,
        )
        w = _nvfp4_weight_tile(
            packed_ptr,
            scale_ptr,
            global_scale,
            rn,
            k0,
            N,
            half_cols,
            scale_cols,
            stride_pr,
            stride_pc,
            stride_sr,
            stride_sc,
            BLOCK_N,
            BLOCK_K,
            SCALE_E4M3_BYTES,
            x_ptr.dtype.element_ty,
            INT64_OFFSETS,
            MASK_PAD,
        )
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(
        y_ptr + split_id * stride_ys + rm[:, None] * stride_ym + rn[None, :] * stride_yn,
        acc.to(y_ptr.dtype.element_ty),
        mask = (rm[:, None] < M) & (rn[None, :] < N),
    )


# M only bounds the row mask: kept runtime, so row counts share one compiled variant per ROWS.
@triton.jit(do_not_specialize = ["M"])
def _nvfp4_gemv_rows_kernel(
    x_ptr,
    packed_ptr,
    scale_ptr,
    global_scale_ptr,
    y_ptr,
    M,
    N,
    K,
    half_cols,
    scale_cols,
    stride_xm,
    stride_pr,
    stride_pc,
    stride_sr,
    stride_sc,
    stride_ym,
    ROWS: tl.constexpr,  # rows of X per program (power of two), masked down to M
    BLOCK_N: tl.constexpr,  # output features per program
    BLOCK_K: tl.constexpr,  # in features per step
    SCALE_E4M3_BYTES: tl.constexpr,  # scales stored as raw e4m3 bytes
    INT64_OFFSETS: tl.constexpr,  # int64 offsets past 2**31
    MASK_PAD: tl.constexpr,  # mask partial tiles (N or K ragged)
):
    # Y[m, n] = sum_k X[m, k] * W[n, k] for a few rows of X (decode): each weight tile is decoded once, rounded to the
    # activation dtype like dense, and multiplied into every row in fp32; one reduction over K at the end.
    rn = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    m = tl.program_id(1) * ROWS + tl.arange(0, ROWS)
    if INT64_OFFSETS:
        rn = rn.to(tl.int64)
        m = m.to(tl.int64)
    # Rows past M read row M - 1 (never stored), so the X loads only need the K mask.
    x_rows = x_ptr + tl.minimum(m, M - 1)[:, None] * stride_xm
    global_scale = tl.load(global_scale_ptr).to(tl.float32)
    acc = tl.zeros((ROWS, BLOCK_N, BLOCK_K), dtype = tl.float32)
    for k0 in range(0, K, BLOCK_K):
        rk = k0 + tl.arange(0, BLOCK_K)
        if INT64_OFFSETS:
            rk = rk.to(tl.int64)
        x = tl.load(x_rows + rk[None, :], mask = (rk < K)[None, :], other = 0.0)
        w = _nvfp4_weight_tile(
            packed_ptr,
            scale_ptr,
            global_scale,
            rn,
            k0,
            N,
            half_cols,
            scale_cols,
            stride_pr,
            stride_pc,
            stride_sr,
            stride_sc,
            BLOCK_N,
            BLOCK_K,
            SCALE_E4M3_BYTES,
            x_ptr.dtype.element_ty,
            INT64_OFFSETS,
            MASK_PAD,
        )
        acc += w.to(tl.float32)[None, :, :] * x.to(tl.float32)[:, None, :]
    out = tl.reshape(tl.sum(tl.reshape(acc, (ROWS * BLOCK_N, BLOCK_K)), axis = 1), (ROWS, BLOCK_N))
    tl.store(
        y_ptr + m[:, None] * stride_ym + rn[None, :],
        out.to(y_ptr.dtype.element_ty),
        mask = (m[:, None] < M) & (rn[None, :] < N),
    )


@triton.jit(do_not_specialize = ["M"])
def _nvfp4_matmul_dx_kernel(
    g_ptr,
    packed_ptr,
    scale_ptr,
    global_scale_ptr,
    dx_ptr,
    M,
    N,
    K,
    half_cols,
    scale_cols,
    stride_gm,
    stride_gn,
    stride_pr,
    stride_pc,
    stride_sr,
    stride_sc,
    stride_dm,
    stride_dk,
    stride_ds,
    n_per_split,
    BLOCK_M: tl.constexpr,  # block size along M (rows)
    BLOCK_N: tl.constexpr,  # block size along N (out features)
    BLOCK_K: tl.constexpr,  # block size along K (in features)
    GROUP_M: tl.constexpr,  # M tiles per swizzle group
    SCALE_E4M3_BYTES: tl.constexpr,  # scales stored as raw e4m3 bytes
    INT64_OFFSETS: tl.constexpr,  # int64 offsets past 2**31
    MASK_PAD: tl.constexpr,  # mask partial tiles (N or K ragged)
):
    pid = tl.program_id(0)
    split_id = tl.program_id(1)
    if INT64_OFFSETS:
        split_id = split_id.to(tl.int64)
    n_start = tl.program_id(1) * n_per_split
    n_end = min(n_start + n_per_split, N)
    num_m = tl.cdiv(M, BLOCK_M)
    num_k = tl.cdiv(K, BLOCK_K)
    group = GROUP_M * num_k
    first_m = (pid // group) * GROUP_M
    size_m = min(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % group) % size_m
    pid_k = (pid % group) // size_m
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rk = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    if INT64_OFFSETS:
        rm = rm.to(tl.int64)
        rk = rk.to(tl.int64)
    global_scale = tl.load(global_scale_ptr).to(tl.float32)
    acc = tl.zeros((BLOCK_M, BLOCK_K), dtype = tl.float32)
    for n0 in range(n_start, n_end, BLOCK_N):
        rn = n0 + tl.arange(0, BLOCK_N)
        if INT64_OFFSETS:
            rn = rn.to(tl.int64)
        g = tl.load(
            g_ptr + rm[:, None] * stride_gm + rn[None, :] * stride_gn,
            mask = (rm[:, None] < M) & (rn[None, :] < n_end),
            other = 0.0,
        )
        w = _nvfp4_weight_tile(
            packed_ptr,
            scale_ptr,
            global_scale,
            rn,
            pid_k * BLOCK_K,
            n_end,
            half_cols,
            scale_cols,
            stride_pr,
            stride_pc,
            stride_sr,
            stride_sc,
            BLOCK_N,
            BLOCK_K,
            SCALE_E4M3_BYTES,
            g_ptr.dtype.element_ty,
            INT64_OFFSETS,
            MASK_PAD,
        )
        acc = tl.dot(g, w, acc)
    tl.store(
        dx_ptr + split_id * stride_ds + rm[:, None] * stride_dm + rk[None, :] * stride_dk,
        acc.to(dx_ptr.dtype.element_ty),
        mask = (rm[:, None] < M) & (rk[None, :] < K),
    )


_FUSED_CALLS = {"fwd": 0, "bwd": 0}


def _read_fused_env():
    # UNSLOTH_NVFP4_FUSED: 0 dense, 1 fused, unset = per-GPU row gate.
    rows = os.environ.get("UNSLOTH_NVFP4_FUSED_MAX_ROWS")
    return os.environ.get("UNSLOTH_NVFP4_FUSED", "auto").strip().lower(), int(
        rows
    ) if rows else None


_FUSED_ENV = None


def _fused_env():
    # Read once: os.environ lookups are slow for every NVFP4 linear.
    global _FUSED_ENV
    if _FUSED_ENV is None:
        _FUSED_ENV = _read_fused_env()
    return _FUSED_ENV


@functools.lru_cache(maxsize = None)
def _device_capability(index):
    return torch.cuda.get_device_capability(index)


_FUSED_OFF = ("0", "false", "off", "no")
_FUSED_FORCE = ("1", "true", "on", "yes", "force")
_IS_HIP = _is_rocm_torch(torch)


def _fused_max_rows(
    capability,
    n,
    k,
    dx = False,
):
    # Rows of X (or of the output gradient for dX) up to which fused beats dense; 0 = never.
    gate = _FUSED_ROW_GATE.get(capability)
    if gate is None or not n or not k:
        return 0
    div, c, floor, max_rows = gate[dx]
    if n % 128 or k % 128:  # masked edge tiles: fused only up to the floor
        return floor
    # A narrow reduction (forward, small K) or a wide output (dX, large K) also keeps fused ahead.
    k_rows = (k // c if dx else c // k) if c else 0
    return max(floor, min(max_rows, max(n * k // div, k_rows)))


def _fused_ok(
    A,
    packed,
    scale,
    global_scale,
    inner,
    dx = False,
):
    mode, rows = _fused_env()
    if mode in _FUSED_OFF or _IS_HIP or not A.is_cuda:
        return False
    index = A.get_device()
    if mode not in _FUSED_FORCE:
        if rows is None:
            if packed.dim() != 2:
                return False
            rows = _fused_max_rows(
                _device_capability(index), packed.shape[0], packed.shape[1] * 2, dx
            )
        if A.numel() > rows * inner:  # unmeasured GPUs (limit 0) leave here
            return False
    if A.dtype not in (torch.float16, torch.bfloat16) or A.numel() == 0 or A.shape[-1] != inner:
        return False
    if A.dtype == torch.bfloat16 and _device_capability(index) < (8, 0):
        return False
    # Triton < 3.4 cannot assemble the fused kernels for sm75.
    if _FUSED_OLD_TRITON and _device_capability(index) < (8, 0):
        return False
    return (
        packed.device == A.device
        and scale.device == A.device
        and global_scale.device == A.device
        and global_scale.numel() >= 1
        and packed.dtype == torch.uint8
        and packed.dim() == 2
        and packed.shape[0] > 0
        # N and K both 64 aligned: unaligned dX is much slower.
        and (mode in _FUSED_FORCE or (packed.shape[0] % 64 == 0 and packed.shape[1] % 32 == 0))
        and not _is_transposed_view(packed)
        and scale.dtype in (torch.float8_e4m3fn, torch.float32, torch.float16, torch.bfloat16)
        and scale.dim() == 2
        and scale.shape[0] == packed.shape[0]
        and packed.shape[1] * 2 <= scale.shape[1] * NVFP4_GROUP_SIZE
    )


# capability: ((div, c, floor, max_rows) forward, (...) dX); unmeasured GPUs stay dense.
_FUSED_ROW_GATE = {
    (8, 0): ((3 << 17, 3 << 14, 32, 64), (3 << 17, 0, 16, 64)),
    (8, 9): ((3 << 16, 3 << 14, 32, 256), (3 << 15, 0, 32, 256)),
    (12, 0): ((3 << 17, 1 << 16, 32, 128), (7 << 15, 128, 16, 256)),
}


def _scale_args(scale):
    e4m3 = scale.dtype == torch.float8_e4m3fn
    return (scale.view(torch.uint8) if e4m3 else scale), e4m3


@functools.lru_cache(maxsize = None)
def _sm_count(index):
    return torch.cuda.get_device_properties(index).multi_processor_count


def _fused_config(
    M,
    n_out,
    k_red,
    device,
    dx = False,
):
    """(BLOCK_M, BLOCK_OUT, BLOCK_RED, num_warps, num_stages, split) for an [M, k_red] @ [k_red, n_out] product."""
    index = device.index or 0
    capability = _device_capability(index)
    stages = 2 if capability < (8, 0) else 3
    if M <= 16:
        bm, bo, br, warps = (16, 128, 64, 4) if dx else (16, 64, 128, 4)
    elif M <= 64:
        bm, bo, br, warps = (32, 128, 64, 4) if dx else (32, 64, 128, 8)
    elif M <= 256:
        bm, bo, br, warps = (64, 128, 64, 4) if dx else (128, 64, 128, 8)
    else:
        bm, bo, br, warps = 128, 64, 64, 4
    tiles = triton.cdiv(M, bm) * triton.cdiv(n_out, bo)
    # On sm89, a small dX whose output fills every SM by itself is faster unsplit.
    if dx and M <= 32 and capability == (8, 9) and tiles >= _sm_count(index):
        return bm, bo, br, warps, stages, 1
    # Split under four waves; fp32 partials capped at 1/8 of the 16 bit weight.
    split = 1
    while (
        tiles * split < 4 * _sm_count(index)
        and k_red >= split * 2 * 4 * br
        and 16 * split * 2 * M <= k_red
        and split < 16
    ):
        split *= 2
    return bm, bo, br, warps, stages, split


@triton.jit
def _split_sum_kernel(
    partial_ptr,
    out_ptr,
    numel,
    SPLIT: tl.constexpr,  # split-K partials (2, 4, 8 or 16)
    BLOCK: tl.constexpr,  # block size
):
    # Fixed-order sum of the split partials (determinism), one cast. SPLIT stays constexpr: the unrolled
    # static_range is 13-34% faster than a runtime loop, and SPLIT is only ever 2, 4, 8 or 16.
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < numel
    acc = tl.load(partial_ptr + offs, mask = mask, other = 0.0)
    for i in tl.static_range(1, SPLIT):
        acc += tl.load(partial_ptr + i * numel + offs, mask = mask, other = 0.0)
    tl.store(out_ptr + offs, acc.to(out_ptr.dtype.element_ty), mask = mask)


def _split_out(M, n_out, split, dtype, device):
    out = torch.empty((M, n_out), dtype = dtype, device = device)
    if split == 1:
        return out, out, 0
    partial = torch.empty((split, M, n_out), dtype = torch.float32, device = device)
    return out, partial, partial.stride(0)


def _split_sum(partial, out):
    if partial is out:
        return out
    numel = out.numel()
    launch_eager(
        _split_sum_kernel,
        (triton.cdiv(numel, 1024),),
        (partial, out, numel),
        2,
        dict(SPLIT = partial.shape[0], BLOCK = 1024),
        out.device,
        enable_fp_fusion = True,
    )
    return out


def _needs_int64(*tensors):
    # Largest reachable element offset, not numel: a strided view can reach past 2**31 with fewer elements.
    for t in tensors:
        if t.is_contiguous():
            if t.numel() > 2**31:
                return True
        elif sum((n - 1) * abs(st) for n, st in zip(t.shape, t.stride())) >= 2**31:
            return True
    return False


def _scale_groups(packed, scale):
    # Scales past the logical width are ignored, as dense slices them off.
    return min(scale.shape[1], -(-packed.shape[1] // 8))


def _per_split(k_red, split, block):
    return triton.cdiv(triton.cdiv(k_red, split), block) * block


def _nvfp4_matmul_fwd_fused(
    X,
    packed,
    scale,
    global_scale,
    dtype = None,
):
    K = X.shape[-1]
    N = packed.shape[0]
    X2 = X.reshape(-1, K)
    M = X2.shape[0]
    scale, e4m3 = _scale_args(scale)
    BM, BN, BK, warps, stages, split = _CONFIG_HOOK(M, N, K, X.device, False)
    Y, buf, stride_s = _split_out(M, N, split, dtype or X.dtype, X.device)
    int64 = _needs_int64(X2, buf, packed, scale)
    grid = (triton.cdiv(M, BM) * triton.cdiv(N, BN), split)
    with _fp8_triton_device_context(packed):
        launch_eager(
            _nvfp4_matmul_fwd_kernel,
            grid,
            (X2, packed, scale, global_scale, buf,
             M, N, K, packed.shape[1], _scale_groups(packed, scale),
             X2.stride(0), X2.stride(1), packed.stride(0), packed.stride(1),
             scale.stride(0), scale.stride(1), buf.stride(-2), buf.stride(-1), stride_s,
             _per_split(K, split, BK)),
            5,
            dict(BLOCK_M = BM, BLOCK_N = BN, BLOCK_K = BK, GROUP_M = 8,
                 SCALE_E4M3_BYTES = e4m3, INT64_OFFSETS = int64, MASK_PAD = N % BN != 0 or K % BK != 0),
            X2.device,
            num_warps = warps, num_stages = stages, enable_fp_fusion = True,
        )  # fmt: skip
        Y = _split_sum(buf, Y)
    _FUSED_CALLS["fwd"] += 1
    return Y.view(*X.shape[:-1], N)


# Decode GEMV for 1 to 8 rows. UNSLOTH_NVFP4_GEMV: 0 off, <n> row cap, unset = per-GPU cap.
_GEMV_CALLS = {"fwd": 0}
_GEMV_MAX_ROWS = 8
# Measured row caps by GPU capability; unlisted GPUs do not use the GEMV by default.
_GEMV_ROW_CAP = {(7, 5): 8, (8, 0): 2, (8, 9): 2, (12, 0): 2, (12, 1): 8}
_GEMV_ENV = None
# Keys (device, dtypes, tile config) whose launch failed; they skip the GEMV.
_GEMV_BROKEN = set()


def _gemv_key(X, M, packed, scale, global_scale):
    ROWS, BN, BK, warps = cfg = _gemv_config(M, X.device)
    mask_pad = packed.shape[0] % BN != 0 or X.shape[-1] % BK != 0
    return (X.get_device(), X.dtype, scale.dtype, global_scale.dtype, cfg, mask_pad)


def _gemv_env():
    global _GEMV_ENV
    if _GEMV_ENV is None:
        value = os.environ.get("UNSLOTH_NVFP4_GEMV", "").strip().lower()
        if value in _FUSED_OFF:
            _GEMV_ENV = 0
        else:
            try:
                _GEMV_ENV = min(max(int(value), 0), _GEMV_MAX_ROWS)
            except ValueError:
                _GEMV_ENV = -1  # per-GPU cap
    return _GEMV_ENV


_DECLINED = None  # guards from .utils, which imports this module
_PLAIN_TYPES = (torch.Tensor, torch.nn.Parameter)
_is_tracing = getattr(torch._C, "_is_tracing", None) or torch.jit.is_tracing


def _raw_launch_declined(*tensors):
    """True for calls with no real pointers: fake, traced, mode-dispatched or wrapped tensors."""
    global _DECLINED
    if _DECLINED is None:
        from .utils import (
            _dispatch_stack,
            _forward_ad_active,
            _function_modes_active,
            _functorch_active,
            _shim_weight_declined,
        )
        _DECLINED = (
            _dispatch_stack,
            _forward_ad_active,
            _function_modes_active,
            _functorch_active,
            _shim_weight_declined,
        )
    dispatch_stack, forward_ad, function_modes, functorch_active, weight_declined = _DECLINED
    if dispatch_stack() or forward_ad() or function_modes() or _is_tracing():
        return True
    plain = True
    for t in tensors:
        if type(t) not in _PLAIN_TYPES:
            plain = False
            break
    # The first operand answers for all: torch refuses a mix of fake and real tensors.
    if plain and cpp_is_fake is not None and tensors and cpp_is_fake(tensors[0]):
        return True
    if plain and not functorch_active():
        return False
    return any(weight_declined(t) for t in tensors)


def _fake_or_dispatched(*tensors):
    """_raw_launch_declined minus functorch / forward AD, which already refuse the autograd.Function."""
    global _DECLINED
    if _DECLINED is None:
        _raw_launch_declined()
    if _DECLINED[0]() or _is_tracing():
        return True
    for t in tensors:
        if type(t) not in _PLAIN_TYPES:
            return True
    return bool(cpp_is_fake is not None and tensors and cpp_is_fake(tensors[0]))


def _gemv_ok(X, packed, scale, global_scale):
    if _IS_HIP or not X.is_cuda or X.dtype not in (torch.float16, torch.bfloat16):
        return False
    # Triton < 3.3 cannot assemble the GEMV's bf16 conversions for sm75.
    if torch.bfloat16 in (X.dtype, scale.dtype, global_scale.dtype) and _old_triton_pre_sm80(X):
        return False
    mode, fused_rows = _fused_env()
    if mode in _FUSED_OFF or mode in _FUSED_FORCE:
        return False
    if packed.dim() != 2 or scale.dim() != 2 or X.shape[-1] != packed.shape[1] * 2:
        return False
    rows = X.numel() // X.shape[-1] if X.shape[-1] else 0
    cap = _gemv_env()
    if cap < 0:  # a pinned fused row limit keeps its routing
        cap = (
            0
            if fused_rows is not None
            else _GEMV_ROW_CAP.get(_device_capability(X.get_device()), 0)
        )
        if _GEMV_OLD_TRITON:
            cap = min(cap, _GEMV_OLD_TRITON_MAX_ROWS)
    if not (0 < rows <= cap):
        return False
    if _GEMV_BROKEN and _gemv_key(X, rows, packed, scale, global_scale) in _GEMV_BROKEN:
        return False
    return (
        packed.device == X.device
        and scale.device == X.device
        and global_scale.device == X.device
        and global_scale.numel() >= 1
        and packed.dtype == torch.uint8
        and packed.shape[0] > 0
        and not _is_transposed_view(packed)
        and scale.dtype in (torch.float8_e4m3fn, torch.float32, torch.float16, torch.bfloat16)
        and scale.shape[0] == packed.shape[0]
        and packed.shape[1] * 2 <= scale.shape[1] * NVFP4_GROUP_SIZE
    )


# Per GPU: two (max rows, (ROWS, BLOCK_N, BLOCK_K, num_warps)) buckets, the first that fits M wins.
_GEMV_DEFAULT = ((2, (2, 4, 512, 2)), (8, (4, 4, 512, 2)))
_GEMV_CFG = {
    (7, 5): ((2, (2, 4, 512, 2)), (8, (4, 4, 512, 2))),
    (8, 0): ((1, (1, 8, 512, 4)), (2, (2, 4, 512, 2))),
    (8, 9): ((1, (1, 4, 512, 2)), (2, (2, 4, 512, 2))),
    (12, 0): ((1, (1, 2, 512, 2)), (2, (2, 2, 512, 2))),
    # RTX Spark
    (12, 1): ((1, (1, 1, 512, 2)), (8, (4, 4, 256, 2))),
}


# Triton < 3.3 spills registers on the 4x4x512 tile, so BLOCK_K is halved and rows are capped.
_GEMV_OLD_TRITON = tuple(int(v) for v in triton.__version__.split(".")[:2] if v.isdigit()) < (3, 3)
_FUSED_OLD_TRITON = tuple(int(v) for v in triton.__version__.split(".")[:2] if v.isdigit()) < (3, 4)
_GEMV_OLD_TRITON_MAX_ROWS = 4


def _gemv_config(M, device):
    capability = _device_capability(device.index or 0) if device.type == "cuda" else None
    buckets = _GEMV_CFG.get(capability, _GEMV_DEFAULT)
    cfg = next((cfg for rows, cfg in buckets if M <= rows), buckets[-1][1])
    ROWS, BN, BK, warps = cfg
    if _GEMV_OLD_TRITON and ROWS * BN * BK > 4096:
        BK //= 2
    return ROWS, BN, BK, warps


# CUDA 701, 209, 218, 222: refused before the kernel ran, context healthy, so falling back is safe.
_GEMV_LAUNCH_REFUSED = (
    "too many resources requested for launch",
    "no kernel image is available",
    "PTX JIT compilation failed",
    "unsupported toolchain",
)


def _gemv_error_is_fatal(error):
    message = str(error)
    if "out of memory" in message.lower():
        return True
    if "Triton Error [CUDA]" in message or "CUDA error" in message:
        return not any(refused in message for refused in _GEMV_LAUNCH_REFUSED)
    return False


def _nvfp4_matmul_fwd_gemv(X, packed, scale, global_scale):
    K = X.shape[-1]
    N = packed.shape[0]
    X2 = X.reshape(-1, K)
    if X2.stride(-1) != 1:
        X2 = X2.contiguous()
    M = X2.shape[0]
    key = (
        M,
        packed,
        scale,
        global_scale,
    )  # before _scale_args views an e4m3 scale as bytes: _gemv_ok sees the e4m3 dtype
    scale, e4m3 = _scale_args(scale)
    ROWS, BN, BK, warps = _gemv_config(M, X.device)
    Y = torch.empty((M, N), dtype = X.dtype, device = X.device)
    int64 = _needs_int64(X2, Y, packed, scale)
    grid = (triton.cdiv(N, BN), triton.cdiv(M, ROWS))
    try:
        with _fp8_triton_device_context(packed):
            launch_eager(
                _nvfp4_gemv_rows_kernel,
                grid,
                (X2, packed, scale, global_scale, Y,
                 M, N, K, packed.shape[1], _scale_groups(packed, scale),
                 X2.stride(0), packed.stride(0), packed.stride(1), scale.stride(0), scale.stride(1), Y.stride(0)),
                5,
                dict(ROWS = ROWS, BLOCK_N = BN, BLOCK_K = BK,
                     SCALE_E4M3_BYTES = e4m3, INT64_OFFSETS = int64, MASK_PAD = N % BN != 0 or K % BK != 0),
                X2.device,
                num_warps = warps, enable_fp_fusion = True,
            )  # fmt: skip
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as error:
        if type(error).__module__.startswith("torch._dynamo"):
            raise
        # Driver errors, and fake or traced operands, are no fault of this tile: raise, never mark it broken.
        if _gemv_error_is_fatal(error) or _raw_launch_declined(X, packed, scale, global_scale):
            raise
        # Triton compile / resource errors raise before launch, so falling back is safe.
        _GEMV_BROKEN.add(_gemv_key(X2, *key))
        print(f"Unsloth: NVFP4 decode GEMV failed ({error!r}); using the previous route.")
        return None
    _GEMV_CALLS["fwd"] += 1
    return Y.view(*X.shape[:-1], N)


def _nvfp4_matmul_dx_fused(grad, packed, scale, global_scale):
    N = grad.shape[-1]
    K = packed.shape[1] * 2
    G = grad.reshape(-1, N)
    M = G.shape[0]
    scale, e4m3 = _scale_args(scale)
    BM, BK, BN, warps, stages, split = _CONFIG_HOOK(M, K, N, grad.device, True)
    dX, buf, stride_s = _split_out(M, K, split, grad.dtype, grad.device)
    int64 = _needs_int64(G, buf, packed, scale)
    grid = (triton.cdiv(M, BM) * triton.cdiv(K, BK), split)
    with _fp8_triton_device_context(packed):
        launch_eager(
            _nvfp4_matmul_dx_kernel,
            grid,
            (G, packed, scale, global_scale, buf,
             M, N, K, packed.shape[1], _scale_groups(packed, scale),
             G.stride(0), G.stride(1), packed.stride(0), packed.stride(1),
             scale.stride(0), scale.stride(1), buf.stride(-2), buf.stride(-1), stride_s,
             _per_split(N, split, BN)),
            5,
            dict(BLOCK_M = BM, BLOCK_N = BN, BLOCK_K = BK, GROUP_M = 8,
                 SCALE_E4M3_BYTES = e4m3, INT64_OFFSETS = int64, MASK_PAD = N % BN != 0 or K % BK != 0),
            G.device,
            num_warps = warps, num_stages = stages, enable_fp_fusion = True,
        )  # fmt: skip
        dX = _split_sum(buf, dX)
    _FUSED_CALLS["bwd"] += 1
    return dX.view(*grad.shape[:-1], K)


_CONFIG_HOOK = _fused_config


# FlashInfer's W4A16 GEMM (sm_120/121) is slower than the Triton kernel at 32+ rows.
_FLASHINFER_ENV = "UNSLOTH_NVFP4_FLASHINFER"
_FLASHINFER_MAX_ROWS = 16
_FLASHINFER_CAPS = ((12, 0), (12, 1))
_FLASHINFER = None  # None = unchecked (not off); False = off or unavailable
_FLASHINFER_CALLS = {"fwd": 0}
_FLASHINFER_CACHE = {}


def _flashinfer_mm():
    global _FLASHINFER
    if _FLASHINFER is None:
        _FLASHINFER = False
        if os.environ.get(_FLASHINFER_ENV, "0").strip().lower() in _FUSED_FORCE and not _IS_HIP:
            try:
                from flashinfer import mm_bf16_fp4

                # Not every FlashInfer release has the cute-dsl-native backend; this import is the probe.
                import flashinfer.gemm.kernels.native_bf16_fp4.runner  # noqa: F401
                _FLASHINFER = mm_bf16_fp4
            except Exception:
                pass
    return _FLASHINFER


def _swizzle_128x4(scale, n, k_sf):
    if n % 128 == 0 and k_sf % 4 == 0:
        # A permuted copy: the index scatter below holds large int64 offsets.
        tiles = scale.view(torch.uint8).reshape(n // 128, 4, 32, k_sf // 4, 4)
        return tiles.permute(0, 3, 2, 1, 4).contiguous().view(-1)
    pad = (k_sf + 3) // 4
    out = torch.zeros(((n + 127) // 128) * pad * 512, dtype = torch.uint8, device = scale.device)
    rows = torch.arange(n, device = scale.device)[:, None]
    cols = torch.arange(k_sf, device = scale.device)[None, :]
    offset = (
        ((rows // 128) * pad + cols // 4) * 512
        + (rows % 32) * 16
        + ((rows % 128) // 32) * 4
        + (cols % 4)
    )
    out[offset.reshape(-1)] = scale.view(torch.uint8).reshape(-1)
    return out


def _weight_capability(packed):
    return _device_capability(packed.get_device()) if packed.is_cuda else None


def _flashinfer_weight_ok(packed, scale, global_scale):
    if packed.dim() != 2 or scale.dim() != 2:
        return False
    N, K = packed.shape[0], packed.shape[1] * 2
    return (
        _weight_capability(packed) in _FLASHINFER_CAPS
        and packed.dtype == torch.uint8
        and packed.is_contiguous()
        and packed.data_ptr() % 4 == 0
        and scale.dtype == torch.float8_e4m3fn
        and scale.device == packed.device
        and tuple(scale.shape) == (N, K // NVFP4_GROUP_SIZE)
        and global_scale.device == packed.device
        and global_scale.numel() >= 1
        and K % 128 == 0
        and N % 128 == 0
        and N * K < 2**31
    )


def _flashinfer_operands(packed, scale, global_scale):
    key = id(scale)
    hit = _FLASHINFER_CACHE.get(key)
    if (
        hit is not None
        and hit[0]() is scale
        and hit[1] == scale._version
        and hit[2]() is global_scale
        and hit[3] == global_scale._version
        and hit[4]() is packed
    ):
        return hit[5]
    if scale.is_inference() or global_scale.is_inference():
        return None  # inference tensors have no version counter to key the cache on
    if scale.is_cuda and torch.cuda.is_current_stream_capturing():
        return None  # the checks below sync, which graph capture forbids
    if scale.is_cuda:
        from .dequant_cache import on_graph_tree_stream
        if on_graph_tree_stream(scale.get_device()):
            return (
                None  # cudagraph tree warmup: an entry here would sit untracked in the tree's pool
            )
    operands = None
    if _flashinfer_weight_ok(packed, scale, global_scale):
        n, k_sf = scale.shape
        gs = global_scale.reshape(-1)[:1].to(torch.float32)
        # Dense propagates NaN scales and a zero or non-finite global scale; keep those on the dense path.
        bad = (
            ((scale.view(torch.uint8) & 0x7F) == 0x7F).any()  # E4M3FN NaN codes
            | ~torch.isfinite(gs).all()
            | (gs == 0).any()
        )
        if not bool(bad):
            sf = _swizzle_128x4(scale, n, k_sf)
            operands = (sf, (1.0 / gs).contiguous(), packed.shape[1] * 2, packed.get_device())
    # Replaced operands live as long as the scales: a captured CUDA graph may still read them.
    retired = () if hit is None or hit[0]() is not scale else hit[6] + (hit[5],)
    _FLASHINFER_CACHE[key] = (
        weakref.ref(scale, lambda _, key = key: _FLASHINFER_CACHE.pop(key, None)),
        scale._version,
        weakref.ref(global_scale),
        global_scale._version,
        weakref.ref(packed),
        operands,
        retired,
    )
    return operands


def _capturing_on(X):
    if not X.is_cuda:
        return False
    with torch.cuda.device(X.device):
        return torch.cuda.is_current_stream_capturing()


def _flashinfer_capture_refusal(error, X):
    # Matches FlashInfer's refusal for a cold shape captured in a CUDA graph; an eager call warms it.
    if type(error) is not RuntimeError:
        return False
    message = str(error)
    return (
        message.startswith("Warm ")
        and message.endswith(("before capture", "before graph capture"))
        and _capturing_on(X)
    )


def _nvfp4_matmul_fwd_flashinfer(X, packed, scale, global_scale):
    global _FLASHINFER
    mm = _FLASHINFER if _FLASHINFER is not None else _flashinfer_mm()
    if not mm or X.dtype != torch.bfloat16 or packed.dim() != 2:
        return None
    K = packed.shape[1] * 2
    if X.shape[-1] != K or X.numel() > _FLASHINFER_MAX_ROWS * K or X.numel() == 0:
        return None
    if _fused_env()[0] in _FUSED_OFF:
        return None
    operands = _flashinfer_operands(packed, scale, global_scale)
    if operands is None or X.get_device() != operands[3]:
        return None
    sf, alpha = operands[0], operands[1]
    try:
        with _fp8_triton_device_context(packed, static_device_count = True):
            Y = mm(X.reshape(-1, K).contiguous(), packed, sf, alpha, backend = "cute-dsl-native")
    except torch.cuda.OutOfMemoryError:
        raise
    except Exception as error:
        # A fake or traced operand is not a route fault: raise, do not disable the route.
        if _raw_launch_declined(X, packed, sf, alpha):
            raise
        if _flashinfer_capture_refusal(error, X):
            return None
        # Refusals raise before any launch, so falling back is safe; any other error disables the route.
        _FLASHINFER = False
        print(f"Unsloth: FlashInfer NVFP4 forward failed ({error!r}); using the Triton kernel.")
        return None
    _FLASHINFER_CALLS["fwd"] += 1
    return Y.view(*X.shape[:-1], packed.shape[0])


def _nvfp4_matmul_fwd_packed(X, packed, scale, global_scale):
    if _FLASHINFER is not False:
        Y = _nvfp4_matmul_fwd_flashinfer(X, packed, scale, global_scale)
        if Y is not None:
            return Y
    if _gemv_ok(X, packed, scale, global_scale):
        Y = _nvfp4_matmul_fwd_gemv(X, packed, scale, global_scale.reshape(-1)[:1])
        if Y is not None:
            return Y
    if _fused_ok(X, packed, scale, global_scale, packed.shape[1] * 2):
        return _nvfp4_matmul_fwd_fused(X, packed, scale, global_scale.reshape(-1)[:1])
    return None


# Opaque to torch.compile, else AOTAutograd saves every layer's dequantized weight for backward.
@_opaque_under_compile(
    "nvfp4_matmul_fwd",
    lambda X, packed, scale, global_scale: X.new_empty(X.shape[:-1] + (packed.shape[0],)),
)
def _nvfp4_matmul_fwd(
    X: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor, global_scale: torch.Tensor
) -> torch.Tensor:
    # Direct NVFP4Linear_matmul callers skip nvfp4_linear's dispatch check.
    if _fake_or_dispatched(X, packed, scale, global_scale):
        return torch.matmul(
            X, _nvfp4_dequantize(packed, scale, global_scale, X.dtype, raw = False).t()
        )
    Y = _nvfp4_matmul_fwd_packed(X, packed, scale, global_scale)
    if Y is not None:
        return Y
    return torch.matmul(X, nvfp4_dequantize(packed, scale, global_scale, X.dtype).t())


# Short prompts take the packed kernels (two roundings), as Mxfp4PackedState does; longer inputs are rounded once.
_LORA_PACKED_MAX_ROWS = 64


@_opaque_under_compile(
    "nvfp4_lora_first",
    lambda X, packed, scale, global_scale, XA, Bt, alpha: X.new_empty(
        (X.shape[0], packed.shape[0])
    ),
)
def nvfp4_lora_first(
    X: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    global_scale: torch.Tensor,
    XA: torch.Tensor,
    Bt: torch.Tensor,
    alpha: float,
) -> torch.Tensor:
    raw = not _fake_or_dispatched(X, packed, scale, global_scale)
    if raw and X.shape[0] <= _LORA_PACKED_MAX_ROWS:
        Y = _nvfp4_matmul_fwd_packed(X, packed, scale, global_scale)
        if Y is not None:
            return Y.addmm_(XA, Bt, alpha = alpha)
    decode = nvfp4_dequantize if raw else functools.partial(_nvfp4_dequantize, raw = False)
    out = X.new_empty((X.shape[0], packed.shape[0])).addmm_(XA, Bt, beta = 0, alpha = alpha)
    return out.addmm_(X, decode(packed, scale, global_scale, X.dtype).t())


# Up to this many rows (tokens of the batch) the LoRA is added after the 4-bit product, which is faster there.
LORA_ADD_FEW_ROWS = 256


@_opaque_under_compile(
    "nvfp4_matmul_add_fwd",
    lambda delta, X, packed, scale, global_scale: delta.new_empty((X.shape[0], packed.shape[0])),
)
def _nvfp4_matmul_add_fwd(
    delta: torch.Tensor,
    X: torch.Tensor,
    packed: torch.Tensor,
    scale: torch.Tensor,
    global_scale: torch.Tensor,
) -> torch.Tensor:
    """delta + X @ W.t() for X [M, K], rounded once. Where UNSLOTH_NVFP4_FUSED_MAX_ROWS lets the packed kernel run for
    that many rows it still does, and hands over its float32 sum."""
    raw = not _fake_or_dispatched(delta, X, packed, scale, global_scale)
    if raw and _fused_ok(X, packed, scale, global_scale, packed.shape[1] * 2):
        Y = _nvfp4_matmul_fwd_fused(
            X, packed, scale, global_scale.reshape(-1)[:1], dtype = torch.float32
        )
        return Y.add_(delta).to(delta.dtype)
    decode = nvfp4_dequantize if raw else functools.partial(_nvfp4_dequantize, raw = False)
    return torch.addmm(delta, X, decode(packed, scale, global_scale, X.dtype).t())


@_opaque_under_compile(
    "nvfp4_matmul_bwd",
    lambda grad, packed, scale, global_scale: grad.new_empty(
        grad.shape[:-1] + (packed.shape[1] * 2,)
    ),
)
def _nvfp4_matmul_bwd(
    grad: torch.Tensor, packed: torch.Tensor, scale: torch.Tensor, global_scale: torch.Tensor
) -> torch.Tensor:
    # Backward may run under FakeTensorMode or make_fx after an eager forward: no kernel launch.
    if _raw_launch_declined(grad, packed, scale, global_scale):
        return torch.matmul(
            grad, _nvfp4_dequantize(packed, scale, global_scale, grad.dtype, raw = False)
        )
    # create_graph: the raw launch has no autograd history, so differentiate through the dense matmul.
    if not (grad.requires_grad and torch.is_grad_enabled()) and _fused_ok(
        grad, packed, scale, global_scale, packed.shape[0], dx = True
    ):
        return _nvfp4_matmul_dx_fused(grad, packed, scale, global_scale.reshape(-1)[:1])
    return torch.matmul(grad, nvfp4_dequantize(packed, scale, global_scale, grad.dtype))


_AUTOCAST_CASTS = (torch.float16, torch.bfloat16, torch.float32)


def _autocast_operand(X):
    # Cast outside the opaque op so fused, dense and fake impl all return the autocast dtype.
    if X.is_cuda and X.dtype in _AUTOCAST_CASTS and torch.is_autocast_enabled("cuda"):
        dtype = torch.get_autocast_dtype("cuda")
        if dtype != X.dtype:
            return X.to(dtype)
    return X


class NVFP4Linear_matmul(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        X,
        packed,
        scale,
        global_scale,
        bias = None,
    ):
        X_mm = _autocast_operand(X)
        output = _nvfp4_matmul_fwd(X_mm, packed, scale, global_scale)
        if bias is not None:
            output = output + bias
            # A no-op .to() aliases, zeroing dX under torch 2.11 compile.
            if output.dtype != X_mm.dtype:
                output = output.to(X_mm.dtype)
        ctx.save_for_backward(packed, scale, global_scale)
        ctx.bias_grad = bias is not None and bias.requires_grad
        ctx.dtype = X.dtype
        return output

    @staticmethod
    def backward(ctx, grad_output):
        packed, scale, global_scale = ctx.saved_tensors
        if not torch.compiler.is_compiling() and grad_output.is_neg():
            grad_output = grad_output.resolve_neg()
        grad_X = None
        if ctx.needs_input_grad[0]:
            grad_X = _nvfp4_matmul_bwd(grad_output, packed, scale, global_scale)
            if grad_X.dtype != ctx.dtype:
                grad_X = grad_X.to(ctx.dtype)
        grad_bias = None
        if ctx.bias_grad:
            grad_bias = grad_output.reshape(-1, grad_output.shape[-1]).sum(0)
        return grad_X, None, None, None, grad_bias


def nvfp4_linear(
    X,
    packed,
    scale,
    global_scale,
    bias = None,
):
    if not torch.compiler.is_compiling():
        if (
            _raw_launch_declined(X, packed, scale, global_scale)
            if bias is None
            else _raw_launch_declined(X, packed, scale, global_scale, bias)
        ):
            return _nvfp4_linear_dispatched(X, packed, scale, global_scale, bias)
        # Kernels read storage, so resolve negative views.
        if X.is_neg():
            X = X.resolve_neg()
    return NVFP4Linear_matmul.apply(X, packed, scale, global_scale, bias)


def _nvfp4_linear_dispatched(X, packed, scale, global_scale, bias):
    X_mm = _autocast_operand(X)
    packed, scale, global_scale = packed.detach(), scale.detach(), global_scale.detach()
    W = _nvfp4_dequantize(packed, scale, global_scale, X_mm.dtype, raw = False)
    output = torch.matmul(X_mm, W.t())
    if bias is not None:
        output = output + bias
        if output.dtype != X_mm.dtype:
            output = output.to(X_mm.dtype)
    return output


class NVFP4Linear_add(torch.autograd.Function):
    @staticmethod
    def forward(ctx, delta, X, packed, scale, global_scale):
        X_mm = _autocast_operand(X)
        delta_mm = delta if delta.dtype == X_mm.dtype else delta.to(X_mm.dtype)
        output = _nvfp4_matmul_add_fwd(delta_mm, X_mm, packed, scale, global_scale)
        ctx.save_for_backward(packed, scale, global_scale)
        ctx.x_dtype = X.dtype
        ctx.delta_dtype = delta.dtype
        return output

    @staticmethod
    def backward(ctx, grad_output):
        packed, scale, global_scale = ctx.saved_tensors
        if not torch.compiler.is_compiling() and grad_output.is_neg():
            grad_output = grad_output.resolve_neg()
        grad_delta = None
        if ctx.needs_input_grad[0]:
            grad_delta = (
                grad_output
                if grad_output.dtype == ctx.delta_dtype
                else grad_output.to(ctx.delta_dtype)
            )
        grad_X = None
        if ctx.needs_input_grad[1]:
            grad_X = _nvfp4_matmul_bwd(grad_output, packed, scale, global_scale)
            if grad_X.dtype != ctx.x_dtype:
                grad_X = grad_X.to(ctx.x_dtype)
        return grad_delta, grad_X, None, None, None


def nvfp4_linear_add(delta, X, packed, scale, global_scale):
    if not torch.compiler.is_compiling():
        if _raw_launch_declined(delta, X, packed, scale, global_scale):
            X_mm = _autocast_operand(X)
            delta_mm = delta if delta.dtype == X_mm.dtype else delta.to(X_mm.dtype)
            W = _nvfp4_dequantize(
                packed.detach(), scale.detach(), global_scale.detach(), X_mm.dtype, raw = False
            )
            return torch.addmm(delta_mm, X_mm, W.t())
        if X.is_neg():
            X = X.resolve_neg()
        if delta.is_neg():
            delta = delta.resolve_neg()
    return NVFP4Linear_add.apply(delta, X, packed, scale, global_scale)
