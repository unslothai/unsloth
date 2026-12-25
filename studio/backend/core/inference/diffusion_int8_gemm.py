# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""int8 GEMM with torchao dequant epilogue in Triton, bf16 out; sm80/sm89/sm120 measured (sm8x on Triton >= 3.8
only behind diffusion_triton_prefetch, without which its int8 dot spills), other sm80+ behind a bit-exact probe and a latency check
(UNSLOTH_DIFFUSION_INT8_GEMM_UNLISTED=0 keeps them stock), sm100 / sm103 stock (ROCm and CPU never reach it);
Linear output bit-identical, compiled block not end to end; sm120 loads its operands through TMA descriptors (UNSLOTH_DIFFUSION_INT8_GEMM_TMA=0 keeps pointer loads);
an uncompiled denoiser gets the bit-identical subset (``install_eager``: dense rotation kernel, no SwiGLU fusion;
UNSLOTH_DIFFUSION_INT8_GEMM_EAGER=0 keeps torchao's eager path), also when the pinned prefetcher streams it
(``install_streamed_eager``, call-time device check; UNSLOTH_DIFFUSION_INT8_GEMM_STREAMED_EAGER=0 keeps torchao's
path there); UNSLOTH_DIFFUSION_INT8_GEMM=0 disables."""

from __future__ import annotations

import contextlib
import contextvars
import os
import sys
import threading
import types
from functools import lru_cache, partial
from typing import Any, Optional
from .rocm_bf16 import is_rocm_torch
from .triton_closure_globals import publishes_closure_globals
from . import diffusion_int8_lora_columns as _lora_columns
from .diffusion_compiling import is_compiling as _thread_compiling

INT8_GEMM_ENV = "UNSLOTH_DIFFUSION_INT8_GEMM"
INT8_GEMM_CONVROT_ENV = "UNSLOTH_DIFFUSION_INT8_GEMM_CONVROT"
INT8_GEMM_STREAMED_ENV = "UNSLOTH_DIFFUSION_INT8_GEMM_STREAMED"
INT8_GEMM_TILES_ENV = "UNSLOTH_DIFFUSION_INT8_GEMM_TILES"
INT8_SWIGLU_STREAMED_ENV = "UNSLOTH_DIFFUSION_INT8_SWIGLU_STREAMED"
INT8_GEMM_UNLISTED_ENV = "UNSLOTH_DIFFUSION_INT8_GEMM_UNLISTED"
INT8_GEMM_TMA_ENV = "UNSLOTH_DIFFUSION_INT8_GEMM_TMA"
INT8_GEMM_RACE_ENV = "UNSLOTH_DIFFUSION_INT8_GEMM_RACE"
INT8_GEMM_EAGER_ENV = "UNSLOTH_DIFFUSION_INT8_GEMM_EAGER"
INT8_GEMM_STREAMED_EAGER_ENV = "UNSLOTH_DIFFUSION_INT8_GEMM_STREAMED_EAGER"
_MIN_TRITON = (3, 2)
# torch._int_mm needs M > 16; below that the stock path (safe_int_mm padding) stays in charge.
_MIN_ROWS = 17
_K_ALIGN = 64
_N_ALIGN = 16
_OP_NAMESPACE = "unsloth_studio"
_OP_NAME = "int8_mm_dequant"
_REC = "_unsloth_i8_gemm"
_MARK = "_unsloth_i8_gemm_prev"
# The bound ``_linear_forward`` the swap installed: a traced forward checks the instance ``forward`` by identity with
# it (dynamo resolves ``forward.__func__ is _linear_forward`` to False, so the shared paths never engaged compiled).
_FWD = "_unsloth_i8_gemm_fwd"
# Set by install_eager: dense bit-identical rotation kernel only.
_EXACT = "_unsloth_i8_gemm_exact"
# on a SwiGLU MLP whose down projection takes its codes from the gate / value halves
_FF_MARK = "_unsloth_i8_gemm_swiglu_prev"
# fp16 input runs the sm75 prebuilt kernel
_F16 = "_unsloth_i8_gemm_f16"
_OP16_NAME = "int8_mm_dequant_f16"
# class -> its (gate, value, down) Linears
_SWIGLU_FF_CLASSES = {
    "QwenImage21SwiGLUFeedForward": ("gate_layer", "proj", "out"),
    "Krea2SwiGLU": ("gate", "up", "down"),
}
_NO_PREV = object()
_LOCK = threading.Lock()
_OP_HANDLE: Any = None
# Engagement census; never read inside a traced region.
_CALLS = [0]
_TMA_CALLS = [0]

# (BLOCK_M, BLOCK_N, BLOCK_K, GROUP_M, num_warps, num_stages) per (major, minor), tuned on DiT shapes. Absent = off.
_ARCH_CONFIG = {
    (8, 0): (
        128,
        128,
        128,
        8,
        4,
        3,
    ),  # A100
    (8, 9): (256, 128, 128, 8, 8, 3),  # L4
    (12, 0): (128, 128, 64, 8, 4, 4),  # RTX PRO 6000
}
# When the arch tile does not fit this part's shared memory, and the unlisted archs' tile (64 KB of stages: fits 99 KB).
_FALLBACK_CONFIG = (128, 128, 64, 8, 4, 4)
# Measured slower than cuBLAS: not probed unless forced.
_UNLISTED_SKIP = ((10, 0), (10, 3))
# Raced against the fallback on unlisted archs; a tile overflowing shared memory fails the probe and drops out.
_UNLISTED_RACE_TILES = (
    (128, 128, 128, 8, 4, 3),
    (256, 128, 128, 8, 8, 3),
)

# First match wins, bounds inclusive. No L4 rule on purpose: power-capped clocks lose end to end.
# (major, minor) -> ((N_lo, N_hi, K_lo, K_hi, tile), ...), M >= _SHAPE_MIN_M only.
_SHAPE_TILES: dict = {
    (12, 0): (
        # MiniMax-H3 fused QKV / FFN in
        (16384, 32768, 4096, 6144, (128, 128, 64, 32, 4, 4)),
        # deep K: H3 out / FFN down, Qwen-Image-2.1 MLP out, Z-Image w2
        (1, 8192, 7168, 16384, (256, 128, 128, 8, 8, 3)),
    ),
}
_SHAPE_MIN_M = 1024

# Same kernel and epilogue with host TMA descriptors for A / W, one tile for M >= _SHAPE_MIN_M (replaces
# _SHAPE_TILES there); below that the pointer-load kernel is faster.
_TMA_CONFIG = {(12, 0): (128, 128, 64, 8, 4, 4)}


_LORA_WIDE_K = _lora_columns.WIDE_K


def int8_gemm_mode() -> str:
    """'off', 'force' or 'auto' from the environment."""
    raw = (os.environ.get(INT8_GEMM_ENV) or "").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return "off"
    if raw in ("1", "on", "true", "yes", "force"):
        return "force"
    return "auto"


def eager_enabled() -> bool:
    raw = (os.environ.get(INT8_GEMM_EAGER_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def streamed_eager_enabled() -> bool:
    raw = (os.environ.get(INT8_GEMM_STREAMED_EAGER_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def convrot_enabled() -> bool:
    raw = (os.environ.get(INT8_GEMM_CONVROT_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def streamed_enabled() -> bool:
    raw = (os.environ.get(INT8_GEMM_STREAMED_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def swiglu_streamed_enabled() -> bool:
    raw = (os.environ.get(INT8_SWIGLU_STREAMED_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def tiles_enabled() -> bool:
    raw = (os.environ.get(INT8_GEMM_TILES_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def tma_enabled() -> bool:
    raw = (os.environ.get(INT8_GEMM_TMA_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def tma_config(capability: Optional[tuple]) -> Optional[tuple]:
    if capability is None or not tma_enabled():
        return None
    return _TMA_CONFIG.get((int(capability[0]), int(capability[1])))


def _triton_version_ok(version: Optional[str] = None) -> bool:
    if version is None:
        try:
            import triton
            version = str(triton.__version__)
        except Exception:  # noqa: BLE001
            return False
    import re

    match = re.match(r"(\d+)\.(\d+)", version)
    return bool(match) and (int(match.group(1)), int(match.group(2))) >= _MIN_TRITON


@lru_cache(maxsize = None)
def _triton_at_least(major: int, minor: int) -> bool:
    try:
        import triton
    except Exception:  # noqa: BLE001
        return False
    import re

    match = re.match(r"(\d+)\.(\d+)", str(triton.__version__))
    return bool(match) and (int(match.group(1)), int(match.group(2))) >= (major, minor)


def _triton38_sm8x(cap: tuple) -> bool:
    """Triton >= 3.8 spills sm8x int8 tiles (triton-lang/triton#12486) unless the prefetch fix compiles them."""
    if cap[0] != 8 or not _triton_at_least(3, 8):
        return False
    try:
        from .diffusion_triton_prefetch import fix_triton_sm8x_8bit_prefetch
        return not fix_triton_sm8x_8bit_prefetch()
    except Exception:  # noqa: BLE001 - no fix means the spilling tiles stay off
        return True


def unlisted_mode() -> str:
    """'off', 'force' (no latency check) or 'auto' for the sm80+ archs without an ``_ARCH_CONFIG`` tile."""
    gemm = int8_gemm_mode()
    if gemm != "auto":
        return gemm
    raw = (os.environ.get(INT8_GEMM_UNLISTED_ENV) or "").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return "off"
    if raw in ("1", "on", "true", "yes", "force"):
        return "force"
    return "auto"


def unlisted_arch(capability: Optional[tuple]) -> bool:
    if capability is None:
        return False
    cap = (int(capability[0]), int(capability[1]))
    return cap >= (8, 0) and cap not in _ARCH_CONFIG


def unlisted_wanted(capability: Optional[tuple], mode: Optional[str] = None) -> bool:
    mode = unlisted_mode() if mode is None else mode
    if mode == "off" or not unlisted_arch(capability):
        return False
    if mode == "force":
        return True
    cap = (int(capability[0]), int(capability[1]))
    return cap not in _UNLISTED_SKIP and not _triton38_sm8x(cap)


def arch_config(capability: Optional[tuple], mode: Optional[str] = None) -> Optional[tuple]:
    """The tile for this compute capability, or None where the lever stays off."""
    mode = int8_gemm_mode() if mode is None else mode
    if mode == "off" or capability is None:
        return None
    cap = (int(capability[0]), int(capability[1]))
    cfg = _ARCH_CONFIG.get(cap)
    if mode == "auto" and _triton38_sm8x(cap):
        return None
    if cfg is None and mode == "force" and cap >= (8, 0):
        return _FALLBACK_CONFIG
    return cfg


@lru_cache(maxsize = 1)
@publishes_closure_globals
def _kernels() -> Optional[types.SimpleNamespace]:
    try:
        import triton
        import triton.language as tl
    except Exception:  # noqa: BLE001 - no Triton means the stock path
        return None
    globals().update(triton = triton, tl = tl)
    try:
        from .diffusion_triton_prefetch import fix_triton_sm8x_8bit_prefetch
        fix_triton_sm8x_8bit_prefetch()
    except Exception:  # noqa: BLE001 - kernels compile as stock Triton would
        pass

    @triton.jit
    def _rbf16(x):
        return x.to(tl.bfloat16).to(tl.float32)

    @triton.jit(do_not_specialize = ["M"])
    def i8mm_dq(
        a_ptr,
        w_ptr,
        xs_ptr,
        ws_ptr,
        b_ptr,
        c_ptr,
        r_ptr,
        g_ptr,
        M,
        N,
        K,
        stride_am,
        stride_wn,
        stride_cm,
        stride_rm,
        T,
        stride_gb,
        stride_gt,
        HAS_BIAS: tl.constexpr,
        XS_FP32: tl.constexpr,
        WS_FP32: tl.constexpr,
        EVEN_K: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
        PREFETCH_FIX: tl.constexpr,  # cache key only: compiled with the sm_8x 8-bit prefetch fix
        NATIVE: tl.constexpr = False,  # NativeWeightOnlyLinear epilogue: fp32 acc * xs * ws (+ bias), one bf16 round
        RES: tl.constexpr = False,  # gated residual: r + bf16(linear out) * g, rows of T tokens per batch
        ACT: tl.constexpr = 0,  # 1: tanh GELU of the bf16 Linear out (Inductor's decomposition, fp32, one bf16 round)
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m

        # int64 row / column offsets: M * K overflows int32 on large video token grids.
        offs_m = pid_m.to(tl.int64) * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n.to(tl.int64) * BLOCK_N + tl.arange(0, BLOCK_N)
        rm = tl.max_contiguous(tl.multiple_of(offs_m % M, BLOCK_M), BLOCK_M)
        rn = tl.max_contiguous(tl.multiple_of(offs_n % N, BLOCK_N), BLOCK_N)
        offs_k = tl.arange(0, BLOCK_K)
        a_ptrs = a_ptr + rm[:, None] * stride_am + offs_k[None, :]
        w_ptrs = w_ptr + rn[None, :] * stride_wn + offs_k[:, None]
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype = tl.int32)
        for k in range(0, tl.cdiv(K, BLOCK_K)):
            if EVEN_K:
                a = tl.load(a_ptrs)
                b = tl.load(w_ptrs)
            else:
                kmask = offs_k < K - k * BLOCK_K
                a = tl.load(a_ptrs, mask = kmask[None, :], other = 0)
                b = tl.load(w_ptrs, mask = kmask[:, None], other = 0)
            acc = tl.dot(a, b, acc, out_dtype = tl.int32)
            a_ptrs += BLOCK_K
            w_ptrs += BLOCK_K

        # torchao epilogue, every rounding kept: (int32 * xs) -> xs dtype, * ws -> ws dtype, -> bf16, + bias.
        xs = tl.load(xs_ptr + rm).to(tl.float32)
        ws = tl.load(ws_ptr + rn).to(tl.float32)
        if NATIVE:
            # ``_int_mm_rows``: torch.mul(acc, x_scale), .mul_(w_scale) or addcmul(bias.float(), out, w_scale), -> bf16
            y = tl.extra.cuda.libdevice.mul_rn(
                tl.extra.cuda.libdevice.int2float_rn(acc), xs[:, None]
            )
            if HAS_BIAS:
                # addcmul on CUDA is one fused multiply-add
                y = tl.extra.cuda.libdevice.fma_rn(
                    y, ws[None, :], tl.load(b_ptr + rn).to(tl.float32)[None, :]
                )
            else:
                y = tl.extra.cuda.libdevice.mul_rn(y, ws[None, :])
            if RES:
                # the block's ``residual + out * gate`` as Inductor compiles it: bf16 Linear out, one FMA, one bf16 round
                gb = (rm // T) * stride_gb + (rm % T) * stride_gt
                g = tl.load(g_ptr + gb[:, None] + rn[None, :]).to(tl.float32)
                r = tl.load(r_ptr + rm[:, None] * stride_rm + rn[None, :]).to(tl.float32)
                y = tl.extra.cuda.libdevice.fma_rn(_rbf16(y), g, r)
            if ACT == 1:
                y = _rbf16(y)
                inner = (y + y * y * y * 0.044715) * 0.7978845608028654
                y = (y * 0.5) * (tl.extra.cuda.libdevice.tanh(inner) + 1.0)
        else:
            if XS_FP32:
                y = acc.to(tl.float32)
            else:
                # int32 -> fp32 -> bf16 rounds twice; Triton folds ``acc.to(fp32).to(bf16)`` into one rounding.
                y = _rbf16(tl.extra.cuda.libdevice.int2float_rn(acc))
            y = _rbf16(y * xs[:, None])
            # *_rn: ptxas fuses packed f32x2 mul + add into an FMA on sm_100 even with fp fusion off.
            y = tl.extra.cuda.libdevice.mul_rn(y, ws[None, :])
            if not WS_FP32:
                y = _rbf16(y)
            if HAS_BIAS:
                y = tl.extra.cuda.libdevice.add_rn(y, tl.load(b_ptr + rn).to(tl.float32)[None, :])
        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :]
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptrs, y.to(tl.bfloat16), mask = mask)

    @triton.jit(do_not_specialize = ["M"])
    def i8mm_dq_tma(
        a_desc,
        w_desc,
        xs_ptr,
        ws_ptr,
        b_ptr,
        c_ptr,
        r_ptr,
        g_ptr,
        M,
        N,
        K,
        stride_cm,
        stride_rm,
        T,
        stride_gb,
        stride_gt,
        HAS_BIAS: tl.constexpr,
        XS_FP32: tl.constexpr,
        WS_FP32: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
        NATIVE: tl.constexpr = False,  # i8mm_dq's native epilogue, op for op
        RES: tl.constexpr = False,
        ACT: tl.constexpr = 0,
    ):
        pid = tl.program_id(0)
        num_pid_m = tl.cdiv(M, BLOCK_M)
        num_pid_n = tl.cdiv(N, BLOCK_N)
        num_pid_in_group = GROUP_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m
        om = pid_m * BLOCK_M
        on = pid_n * BLOCK_N
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype = tl.int32)
        for k in range(0, tl.cdiv(K, BLOCK_K)):
            a = a_desc.load([om, k * BLOCK_K])
            b = w_desc.load([on, k * BLOCK_K])
            acc = tl.dot(a, b.T, acc, out_dtype = tl.int32)

        offs_m = om.to(tl.int64) + tl.arange(0, BLOCK_M)
        offs_n = on.to(tl.int64) + tl.arange(0, BLOCK_N)
        rm = offs_m % M
        rn = offs_n % N
        xs = tl.load(xs_ptr + rm).to(tl.float32)
        ws = tl.load(ws_ptr + rn).to(tl.float32)
        if NATIVE:
            y = tl.extra.cuda.libdevice.mul_rn(
                tl.extra.cuda.libdevice.int2float_rn(acc), xs[:, None]
            )
            if HAS_BIAS:
                y = tl.extra.cuda.libdevice.fma_rn(
                    y, ws[None, :], tl.load(b_ptr + rn).to(tl.float32)[None, :]
                )
            else:
                y = tl.extra.cuda.libdevice.mul_rn(y, ws[None, :])
            if RES:
                gb = (rm // T) * stride_gb + (rm % T) * stride_gt
                g = tl.load(g_ptr + gb[:, None] + rn[None, :]).to(tl.float32)
                r = tl.load(r_ptr + rm[:, None] * stride_rm + rn[None, :]).to(tl.float32)
                y = tl.extra.cuda.libdevice.fma_rn(_rbf16(y), g, r)
            if ACT == 1:
                y = _rbf16(y)
                inner = (y + y * y * y * 0.044715) * 0.7978845608028654
                y = (y * 0.5) * (tl.extra.cuda.libdevice.tanh(inner) + 1.0)
        else:
            if XS_FP32:
                y = acc.to(tl.float32)
            else:
                y = _rbf16(tl.extra.cuda.libdevice.int2float_rn(acc))
            y = _rbf16(y * xs[:, None])
            y = tl.extra.cuda.libdevice.mul_rn(y, ws[None, :])
            if not WS_FP32:
                y = _rbf16(y)
            if HAS_BIAS:
                y = tl.extra.cuda.libdevice.add_rn(y, tl.load(b_ptr + rn).to(tl.float32)[None, :])
        c_ptrs = c_ptr + offs_m[:, None] * stride_cm + offs_n[None, :]
        mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(c_ptrs, y.to(tl.bfloat16), mask = mask)

    return types.SimpleNamespace(i8mm_dq = i8mm_dq, i8mm_dq_tma = i8mm_dq_tma)


# device index -> probed tile (None = stock).
_DEVICE_CFG: dict = {}
_DEVICE_TMA: dict = {}
# device index -> the per-shape rules whose tile passed the probe on that device.
_DEVICE_TILES: dict = {}


def reference(a: Any, w: Any, xs: Any, ws: Any, bias: Any) -> Any:
    """Eager torchao epilogue, same ops and order as the stock linear."""
    import torch

    m = a.shape[0]
    if m < _MIN_ROWS:  # _int_mm's row floor: pad, then drop the pad rows (exact)
        a = torch.cat([a, a.new_zeros((_MIN_ROWS - m, a.shape[1]))])
    c = torch._int_mm(a, w.t())[:m]
    y = (c * xs.reshape(-1, 1)).to(torch.bfloat16)
    y = y * ws.reshape(-1)
    if bias is not None:
        y = y + bias
    return y.to(torch.bfloat16)


def _launch(
    a: Any,
    w: Any,
    xs: Any,
    ws: Any,
    bias: Any,
    cfg: tuple,
    native: bool = False,
    residual: Any = None,
    gate: Any = None,
    tokens: int = 1,
    act: int = 0,
) -> Any:
    """``residual`` [m, n] (unit last stride) and ``gate`` [B, T | 1, n] (unit last stride, B * tokens == m) add the
    gated residual in the native epilogue; ``act`` 1 applies a tanh GELU to its output."""
    import torch

    k = _kernels()
    m, kk = a.shape
    n = w.shape[0]
    bm, bn, bk, gm, warps, stages = cfg
    out = torch.empty((m, n), device = a.device, dtype = torch.bfloat16)
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    res = residual is not None
    if res:
        sgb = gate.stride(0) if gate.shape[0] > 1 else 0
        sgt = gate.stride(1) if gate.shape[1] > 1 else 0
    with torch.cuda.device(a.device):
        k.i8mm_dq[grid](
            a,
            w,
            xs,
            ws,
            bias if bias is not None else ws,
            out,
            residual if res else out,
            gate if res else ws,
            m,
            n,
            kk,
            a.stride(0),
            w.stride(0),
            out.stride(0),
            residual.stride(0) if res else 0,
            max(1, int(tokens)),
            sgb if res else 0,
            sgt if res else 0,
            HAS_BIAS = bias is not None,
            XS_FP32 = xs.dtype == torch.float32,
            WS_FP32 = ws.dtype != torch.bfloat16,
            EVEN_K = kk % bk == 0,
            BLOCK_M = bm,
            BLOCK_N = bn,
            BLOCK_K = bk,
            GROUP_M = gm,
            PREFETCH_FIX = _prefetch_fix_key(),
            NATIVE = bool(native),
            RES = res,
            ACT = int(act),
            num_warps = warps,
            num_stages = stages,
            enable_fp_fusion = False,
        )
    return out


_PREFETCH_FIX_ON = None


def _prefetch_fix_key() -> bool:
    """True once the sm_8x prefetch fix is installed: keeps cubins compiled without it (an older Studio, or the fix
    switched off) out of the Triton cache entries the fixed route reuses. Settled once: _kernels() already tried the
    install, and a False answer re-asked on every launch costs microseconds per Linear."""
    global _PREFETCH_FIX_ON
    if _PREFETCH_FIX_ON is None:
        try:
            from .diffusion_triton_prefetch import fix_triton_sm8x_8bit_prefetch
            _PREFETCH_FIX_ON = bool(fix_triton_sm8x_8bit_prefetch())
        except Exception:  # noqa: BLE001 - no fix: the key stays False
            _PREFETCH_FIX_ON = False
    return _PREFETCH_FIX_ON


@lru_cache(maxsize = 1)
def _tensor_descriptor() -> Any:
    try:
        from triton.tools.tensor_descriptor import TensorDescriptor
    except Exception:  # noqa: BLE001 - Triton before host descriptors
        return None
    return TensorDescriptor


def _launch_tma(
    a: Any,
    w: Any,
    xs: Any,
    ws: Any,
    bias: Any,
    cfg: tuple,
    native: bool = False,
    residual: Any = None,
    gate: Any = None,
    tokens: int = 1,
    act: int = 0,
) -> Any:
    """``_launch`` with host TMA descriptors for A / W; same epilogues and arguments."""
    import torch
    import triton

    k = _kernels()
    desc = _tensor_descriptor()
    m, kk = a.shape
    n = w.shape[0]
    bm, bn, bk, gm, warps, stages = cfg
    out = torch.empty((m, n), device = a.device, dtype = torch.bfloat16)
    grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
    res = residual is not None
    if res:
        sgb = gate.stride(0) if gate.shape[0] > 1 else 0
        sgt = gate.stride(1) if gate.shape[1] > 1 else 0
    with torch.cuda.device(a.device):
        k.i8mm_dq_tma[grid](
            desc.from_tensor(a, [bm, bk]),
            desc.from_tensor(w, [bn, bk]),
            xs,
            ws,
            bias if bias is not None else ws,
            out,
            residual if res else out,
            gate if res else ws,
            m,
            n,
            kk,
            out.stride(0),
            residual.stride(0) if res else 0,
            max(1, int(tokens)),
            sgb if res else 0,
            sgt if res else 0,
            HAS_BIAS = bias is not None,
            XS_FP32 = xs.dtype == torch.float32,
            WS_FP32 = ws.dtype != torch.bfloat16,
            BLOCK_M = bm,
            BLOCK_N = bn,
            BLOCK_K = bk,
            GROUP_M = gm,
            num_warps = warps,
            num_stages = stages,
            enable_fp_fusion = False,
            NATIVE = bool(native),
            RES = res,
            ACT = int(act),
        )
    return out


def _aligned(a: Any, w: Any) -> bool:
    """K, N, both row strides and both int8 base pointers on 16 bytes. Triton specialises on these, and an off-16 variant
    spills; the driver then reserves that local memory device-wide for the process, outside PyTorch's allocator."""
    return (
        a.shape[1] % 16 == 0
        and w.shape[0] % 16 == 0
        and a.stride(0) % 16 == 0
        and w.stride(0) % 16 == 0
        and a.data_ptr() % 16 == 0
        and w.data_ptr() % 16 == 0
    )


def tile_for(index: Any, m: int, n: int, k: int) -> Optional[tuple]:
    """The probed tile this device runs an ``[m, k] x [n, k]`` GEMM with: a per-shape rule, else the arch default."""
    cfg = _DEVICE_CFG.get(index)
    if cfg is None or m < _SHAPE_MIN_M:
        return cfg
    for n_lo, n_hi, k_lo, k_hi, tile in _DEVICE_TILES.get(index, ()):
        if n_lo <= n <= n_hi and k_lo <= k <= k_hi:
            return tile
    return cfg


def tma_tile_for(index: Any, m: int) -> Optional[tuple]:
    tile = _DEVICE_TMA.get(index)
    return None if m < _SHAPE_MIN_M else tile


_SM100_CARDS: set = set()


def _sm100_gemm(a: Any, w: Any, xs: Any, ws: Any, bias: Any) -> Any:
    from . import diffusion_int8_sm100 as sm100
    try:
        return sm100.gemm(a, w, xs, ws, bias)
    except Exception as exc:  # noqa: BLE001
        if _is_oom(exc):
            raise
        _SM100_CARDS.discard(a.device.index)
        return None


def _sm100_route(
    index: int,
    transformer: Any,
    logger: Any = None,
) -> bool:
    """Arm or disarm card ``index`` for sm_100; runs the probes, so call outside any trace."""
    from . import diffusion_convrot_quant as cq
    from . import diffusion_int8_sm100 as sm100

    try:
        import torch
        wanted = sm100.wanted(torch.cuda.get_device_capability(index))
        ok = wanted and sm100.family_ok(transformer) and sm100.gemm_ok(index)
    except Exception:  # noqa: BLE001
        wanted = ok = False
    if ok:
        _SM100_CARDS.add(index)
    else:
        _SM100_CARDS.discard(index)
        cq.sm100_disarm(index)
    if logger is not None and wanted:
        logger.info(
            "diffusion.int8_gemm: sm_100 int8 kernels %s on cuda:%d (%s)",
            "armed" if ok else "not used",
            index,
            type(transformer).__name__,
        )
    return ok


_IDLE_RACING: list = []


def _idle_batch_racing() -> bool:
    """Idle-race renders queue no CUTLASS row race: a request arriving would wait on it, then re-record CUDA graphs."""
    if not _IDLE_RACING:
        try:
            from .diffusion_batch_idle_race import racing
        except Exception:  # noqa: BLE001
            racing = lambda: False  # noqa: E731
        _IDLE_RACING.append(racing)
    return bool(_IDLE_RACING[0]())


def _run(a: Any, w: Any, xs: Any, ws: Any, bias: Any) -> Any:
    """Op body: race-won CUTLASS tile, else probed Triton tile, else the stock epilogue."""
    _CALLS[0] += 1
    a = a if a.stride(-1) == 1 else a.contiguous()
    index = a.device.index
    if index in _SM100_CARDS:
        out = _sm100_gemm(a, w, xs, ws, bias)
        if out is not None:
            return out
    # a GEMM widened by LoRA columns runs the tile its layer's own K won with: the race code only sees that K
    own = _LORA_WIDE_K.get(a.shape[1])
    ka, kw = (a, w) if own is None else (a[:, :own], w[:, :own])
    notes = (_CUT_DEFER_KEYS.get(index) or _CUT_PLAN.get(index)) and not _idle_batch_racing()
    if notes and _CUT_DEFER_KEYS.get(index):
        _defer_note_rows(index, ka, kw, xs, ws, bias)
    if _CUT_HUGE_UNSEEN.get(index) and a.shape[0] >= _CUT_HUGE_M and not _idle_batch_racing():
        _huge_later(index, kw, xs, ws, bias)
    if index in _CUT_SETTLED:
        _settle_call(index, kw, xs, ws, bias)
    elif notes and _CUT_PLAN.get(index):
        if index in _CUT_LIVE_LATER:
            _live_race_later(
                index, ka, kw, xs, ws, bias
            )  # an image load: never a race inside the render
        else:
            _live_row_race(index, ka, kw, xs, ws, bias)
    mix = _CUT_MIX.get(index)
    if mix is not None:
        _count_step_call(mix, ka, kw, xs, ws, bias)
    tile = _cutlass_tile(index, ka, kw, xs, ws, bias)
    if tile is not None:
        import torch
        from . import diffusion_int8_cutlass as cut
        try:
            return cut.launch(a, w, xs, ws, bias, _CUT_FAMILY[index], tile, torch.bfloat16)
        except Exception as exc:  # noqa: BLE001
            if _is_oom(exc):
                raise  # the fallbacks need as much memory or ~4x: keep the kernel
            _CUT_PLAN.pop(index, None)
    cfg = tile_for(index, a.shape[0], w.shape[0], ka.shape[1])
    if cfg is not None and w.stride(-1) == 1 and w.device == a.device and _aligned(a, w):
        tma = tma_tile_for(index, a.shape[0])
        if tma is not None:
            try:
                out = _launch_tma(a, w, xs, ws, bias, tma)
                _TMA_CALLS[0] += 1
                return out
            except Exception as exc:  # noqa: BLE001
                if _is_oom(exc):
                    raise
                _DEVICE_TMA[index] = None
        try:
            return _launch(a, w, xs, ws, bias, cfg)
        except Exception as exc:  # noqa: BLE001
            if _is_oom(exc):
                raise
            if cfg != _DEVICE_CFG.get(index) and _DEVICE_TILES.get(index):
                _DEVICE_TILES[index] = ()  # drop the shape tiles, keep the probed default
                return _run(a, w, xs, ws, bias)
            _DEVICE_CFG[index] = None
            if index in _UNLISTED_CARDS:
                _UNLISTED_PROBE[index] = False
    return reference(a, w, xs, ws, bias)


# index -> {(N, K, xs dtype, ws dtype, bias): {race M: tile or None}}; a large-M tile runs ``_cutlass_fused``
_CUT_PLAN: dict = {}
_CUT_FAMILY: dict = {}
_CUT_RACES: dict = {}
# index -> every shape key already planned (winners and losers), so a later load races only new shapes
_CUT_DONE: dict = {}
_CUT_LARGE_M = 1024
_CUT_CACHE_NAME = "diffusion_int8_cutlass_race.json"
_CUT_CACHE_MAX = 512


def _cut_forget_card(index: Any) -> None:
    """Drop card ``index``'s in-process plan, races and row records: the paired-rows switch changed, so verdicts
    raced under the other setting must not be reused (the disk cache key splits the same way). Already swapped
    Linears fall back to today's path until this load's plan publishes, as after a failed launch."""
    for d in (
        _CUT_PLAN,
        _CUT_DONE,
        _CUT_RACES,
        _CUT_LIVE,
        _CUT_ROWS,
        _CUT_ROWS_PENDING,
        _CUT_CKEY,
        _CUT_MIX,
        _CUT_STEP,
        _CUT_STEP_QUEUED,
        _CUT_STEP_HOOK,
        _CUT_STEP_LOWMEM,
        _CUT_LIVE_LATER,
        _CUT_INHERITED,
        _CUT_HUGE_UNSEEN,
        _CUT_HUGE_SEEN,
        _CUT_HUGE_PACE,
        _CUT_HUGE_VETO,
        _CUT_PLACE,
        _CUT_VETOED,
        _CUT_LOAD_OWNER,
        _CUT_STEP_SESSION,
        _CUT_SETTLED,
        _CUT_REFUSED,
    ):
        d.pop(index, None)


def _cut_key(n: int, k: int, xs_dtype: Any, ws_dtype: Any, bias: bool) -> tuple:
    return (int(n), int(k), str(xs_dtype), str(ws_dtype), bool(bias))


def _cutlass_tile(
    index: Any,
    a: Any,
    w: Any,
    xs: Any,
    ws: Any,
    bias: Any,
    out_dtype: Any = None,
) -> Optional[int]:
    plan = _CUT_PLAN.get(index)
    if not plan:
        return None
    key = _cut_key(w.shape[0], w.shape[1], xs.dtype, ws.dtype, bias is not None)
    entry = plan.get(key)
    if not entry:
        return None
    from . import diffusion_int8_cutlass as cut

    m = int(a.shape[0])
    if _CUT_ROWS_PENDING.get(index) or cut._LARGE_M <= m < cut._HUGE_M:
        _note_rows(index, key, m)
    tile = cut.slot(m, entry)
    if tile is None:
        return None
    import torch

    return tile if cut.eligible(a, w, xs, ws, bias, out_dtype or torch.bfloat16) else None


# index -> {shape key: [row buckets of its large calls, first seen first]}; recorded for the next load's plan
_CUT_ROWS: dict = {}
_CUT_ROWS_PENDING: dict = {}
# index -> the race cache key its plan used (hashing the sources per call would cost a file read)
_CUT_CKEY: dict = {}
_CUT_ROWS_MAX = 4


def _rows_cache_key(ckey: str) -> str:
    return ckey + "|rows"


def _inherit_cache_key(ckey: str) -> str:
    return ckey + "|inherited"


def _inherited_sources(table: dict, ckey: Optional[str]) -> dict:
    found = table.get(_inherit_cache_key(ckey)) if ckey else None
    return found if isinstance(found, dict) else {}


def _sift_inherited(hit: dict, sources: Any) -> tuple:
    from . import diffusion_int8_cutlass as cut

    if not isinstance(sources, dict) or not sources:
        return hit, {}
    band = cut.decided_rows()
    hit, kept = dict(hit), {}
    for b_, p_ in sources.items():
        try:
            b, p = int(b_), int(p_)
        except (TypeError, ValueError):
            continue
        if b not in hit:
            continue
        if band and abs(p - b) < band and p in hit and hit[p] == hit[b] and hit[b] != _CUT_SKIPPED:
            kept[b] = p
        else:
            del hit[b]
    return hit, kept


def _forget_inherited(table: dict, ckey: str, skey: str, buckets: Any) -> None:
    ikey = _inherit_cache_key(ckey)
    sources = table.get(ikey)
    if not isinstance(sources, dict) or not isinstance(sources.get(skey), dict):
        return
    for b in buckets:
        sources[skey].pop(str(b), None)
    if not sources[skey]:
        sources.pop(skey)


def _note_rows(index: int, key: tuple, m: int) -> None:
    """Record a large call's row bucket for the next load's race; writes the cache only outside capture."""
    from . import diffusion_int8_cutlass as cut

    if cut._LARGE_M <= m:
        seen = _CUT_ROWS.setdefault(index, {}).setdefault(key, [])
        b = cut.row_bucket(m) if m < cut._HUGE_M else cut._RACE_M_HUGE
        if b not in seen:
            seen.append(b)
            _keep_rows(seen)
            _CUT_ROWS_PENDING[index] = True
    if not _CUT_ROWS_PENDING.get(index):
        return
    ckey = _CUT_CKEY.get(index)
    if not ckey or not cut.row_race_enabled():
        _CUT_ROWS_PENDING[index] = False
        return
    import torch

    try:
        busy = torch.cuda.is_current_stream_capturing() or _thread_compiling()
    except Exception:  # noqa: BLE001 - no CUDA runtime: nothing records a graph
        busy = False
    if busy:
        return
    _CUT_ROWS_PENDING[index] = False
    table = _cut_cache_read()
    rkey = _rows_cache_key(ckey)
    stored = table.get(rkey) if isinstance(table.get(rkey), dict) else {}
    changed = False
    for k_, buckets in (_CUT_ROWS.get(index) or {}).items():
        old = [int(b) for b in stored.get(repr(k_), []) if isinstance(b, int)]
        new = [b for b in old if b not in buckets] + list(buckets)
        _keep_rows(new)
        if new != old:
            stored[repr(k_)] = new
            changed = True
    if changed:
        table.pop(rkey, None)
        table[rkey] = stored
        _cut_cache_write(table)


def _keep_rows(rows: list) -> None:
    from . import diffusion_int8_cutlass as cut

    huge = cut._RACE_M_HUGE in rows
    rest = [b for b in rows if b != cut._RACE_M_HUGE][-_CUT_ROWS_MAX:]
    rows[:] = rest + ([cut._RACE_M_HUGE] if huge else [])


# index -> {(shape key, row bucket)} raced live this process (or found unsafe to race): each is tried once
_CUT_LIVE: dict = {}
# index -> {(shape key, serving point): buckets ``_persist_inherited`` wrote this load}; a step veto undoes them
_CUT_INHERITED: dict = {}
# index -> whether the load's plan raced today's Triton path (True) or cuBLAS / the stock epilogue
_CUT_TRITON_ON: dict = {}


def _live_row_race(index: Any, a: Any, w: Any, xs: Any, ws: Any, bias: Any) -> None:
    """Race a large call's row bucket the first time this load sees it, before it runs, so the first launch already
    takes the tile its real row count wants (``row_bucket``; a 4176-row FLUX.3 call on the 4096-row winner's 256-row
    tile leaves a 17th row tile 31% full). Same race and verdict as a later load's plan at that bucket (``cut.race``),
    stored in the same cache entry, so that load races nothing. Only outside capture / compile, with room for the
    race's operands; anything else leaves the call on the 4096-row winner, as before. The real weight is timed (a
    random draw of it would cost a weight-sized allocation). ``UNSLOTH_DIFFUSION_INT8_CUTLASS_LIVE_RACE=0`` keeps the
    next-load race only."""
    from . import diffusion_int8_cutlass as cut

    m = int(a.shape[0])
    if not (cut._LARGE_M <= m < cut._HUGE_M):
        return
    key = _cut_key(w.shape[0], w.shape[1], xs.dtype, ws.dtype, bias is not None)
    entry = (_CUT_PLAN.get(index) or {}).get(key)
    b = cut.row_bucket(m)
    if not entry or b in entry:
        return
    tried = _CUT_LIVE.setdefault(index, set())
    if (key, b) in tried or sum(1 for k_, _b in tried if k_ == key) >= cut._MAX_ROW_RACES:
        return
    if not cut.live_race_enabled():
        return
    import torch

    try:
        if _thread_compiling():
            return
        import contextlib
        with torch.cuda.device(a.device) if a.is_cuda else contextlib.nullcontext():
            if torch.cuda.is_current_stream_capturing():
                return
    except Exception:  # noqa: BLE001 - no CUDA runtime: nothing to race
        return
    # a call the prebuilt kernel cannot take (bias dtype, alignment, strides) must not decide its shape's bucket
    if not cut.eligible(a, w, xs, ws, bias, torch.bfloat16):
        return
    from .diffusion_cuda_graph import hold_off_capture

    with hold_off_capture() as safe:
        if not safe:
            return  # another thread records a graph: a later call races
        tried.add((key, b))
        dev = a.device
        n, k = int(w.shape[0]), int(w.shape[1])
        if not _huge_race_fits(dev, b, n, k):
            return
        if _CUT_TRITON_ON.get(index):
            today = lambda a_, w_, x_, s_, b_: _launch_or_ref(index, a_, w_, x_, s_, b_)  # noqa: E731
        else:
            today = None  # cuBLAS lower bound, as the plan's large-M race
        try:
            r = cut.race(index, w, ws, bias, xs.dtype, today, b)
        except Exception:  # noqa: BLE001 - a failed race keeps the call on the plan's slot
            return
        if not r.get("us"):
            return  # nothing was timed: no verdict to keep
        if cut.mode() == "force":
            best = min((t for t in r["us"] if t.isdigit()), key = lambda t: r["us"][t], default = None)
            r["tile"] = int(best) if best is not None else None
        r["live"] = True
        entry[b] = r["tile"]
        skey = repr(key)
        _CUT_RACES.setdefault(index, {}).setdefault(skey, {})[b] = r
        _note_rows(index, key, m)
        ckey = _CUT_CKEY.get(index)
        if ckey:
            table = _cut_cache_read()
            cached = table.get(ckey) if isinstance(table.get(ckey), dict) else {}
            hit = cached.get(skey) if isinstance(cached.get(skey), dict) else {}
            hit[str(b)] = r["tile"]
            cached[skey] = hit
            _forget_inherited(table, ckey, skey, (b,))
            table.pop(ckey, None)
            table[ckey] = cached
            _cut_cache_write(table)


def _cutlass_fused(index: Any, n: int, k: int, xs_dtype: Any, ws_dtype: Any, bias: bool) -> bool:
    from . import diffusion_int8_cutlass as cut
    entry = (_CUT_PLAN.get(index) or {}).get(_cut_key(n, k, xs_dtype, ws_dtype, bias))
    return bool(entry) and any(t is not None for t in cut.large_slots(entry))


def cutlass_wanted(capability: Optional[tuple]) -> bool:
    """The prebuilt kernel could serve this arch (switch, family, library loads); before any probe."""
    try:
        from . import diffusion_int8_cutlass as cut
        return (
            int8_gemm_mode() != "off"
            and cut.mode() != "off"
            and cut.family(capability) in (75, 80)
            and cut.library() is not None
        )
    except Exception:  # noqa: BLE001
        return False


# What decides a CUTLASS race verdict, by module: today's path it races (Triton kernel, launch, tile pick, eager
# epilogue), the race itself (points, timing, margin, candidates, how a cached entry is read back) and the prebuilt
# kernels' launch. Hashed as parsed code: a comment, a docstring or an edit anywhere else keeps the cached verdicts.
_RACE_SOURCES = {
    "diffusion_int8_gemm": (
        "_kernels",
        "_launch",
        "_prefetch_fix_key",
        "reference",
        "_launch_or_ref",
        "tile_for",
        "_aligned",
        "_cutlass_tile",
        "_cutlass_plan",
        # the live race of a new row bucket writes its verdict into the same cache entry _cutlass_plan reads back
        "_live_row_race",
        "_huge_race_fits",
        "_HUGE_RACE_HEADROOM",
        "_CUT_LARGE_M",
        "_CUT_SKIPPED",
        "_SHAPE_MIN_M",
        "_MIN_ROWS",
        # the probe input that admits a tile to the race
        "tie_operands",
        # what the race is handed: the weight payload, the activation-scale dtype and the act quant it is read off
        "_payload",
        "_xs_dtype",
        "_act_quant_v1",
        "_act_quant_v2",
        "_cut_key",
        "cutlass_wanted",
        "int8_gemm_mode",
        # which row buckets the next load races, and how a cached entry is written and read back
        "_note_rows",
        "_rows_cache_key",
        "_cut_cache_path",
        "_cut_cache_read",
        "_cut_cache_write",
        "_CUT_UNSEEN",
        "_CUT_HUGE_M",
        "_huge_waits",
        "_keep_rows",
        "_huge_unit_run",
    ),
    "diffusion_int8_cutlass": (
        "ABI_VERSION",
        "_bind",
        "_MARGIN",
        "_RACE_M",
        "_RACE_M_HUGE",
        "_HUGE_M",
        "_LARGE_M",
        "ROW_BUCKET",
        "_MAX_ROW_RACES",
        "live_race_enabled",
        "row_bucket",
        "large_points",
        "race_points",
        "slot",
        "large_slots",
        "family",
        "out_dtype_for",
        "_kind",
        "EPI_TORCHAO",
        "EPI_NATIVE",
        "has_kernel",
        "eligible",
        "launch",
        "reference",
        "reference_native",
        "_SUSTAIN_S",
        "sustained_for",
        "_CLOCK_DRIFT",
        "sustained_decides",
        # a deferred image race's short-timing winner by a wide margin skips the sustained timings
        "_QUICK_WIN",
        "quick_race_enabled",
        "quick_on",
        "quick_decides",
        "_CLOCK_PROBE_NK",
        "_clock_key",
        "clock_stable",
        "_clock_note",
        "time_sustained_us",
        "time_us",
        "race",
        # sustained winners re-timed in pairs with today's path (the clock a denoise step shares)
        "paired_enabled",
        "paired_for",
        "PAIRED_ROW_FAMILIES",
        "paired_rows",
        "paired_cost_us",
        # how a race picks among its near-tied winners
        "_FILL_TIE",
        "last_tile_fill",
        "pick",
        "_NATIVE_LARGE_M",
        "native_prepare",
        "_NATIVE_RACE_M",
        "native_served_kind",
        "_native_today",
        "native_mm",
        # which tiles the race times: a probe that admits more tiles must re-race
        "tiles",
        "_PROBE_SHAPES",
        "_scale_dtypes",
        "_probe_tile",
        # the probe's out-of-memory check
        "_is_oom",
        "probed_tiles",
        # the switches the race and the pick read (their env values are keyed by _cut_cache_key / race_points)
        "mode",
        "fill_ties_enabled",
        "huge_race_enabled",
        "row_race_enabled",
        "sustained_mode",
        "_native_cache_key",
        "_native_cache_get",
        "_native_cache_put",
    ),
    # the sm_8x prefetch fix's version: bumped with any change to what it does to the Triton kernel's codegen
    "diffusion_triton_prefetch": ("_TRITON_PREFETCH_SALT",),
}
# Called by keyed code but deliberately unkeyed (call-closure test fails on any other): key builders, the library
# loader (file hashed by bytes), tile-probe persistence (keyed by diffusion_probe_cache's file fingerprint) and the hooks
# that stop a race early (a stopped point stores nothing).
_RACE_UNKEYED = {
    "diffusion_int8_gemm": (
        "_code",
        "_sources_digest",
        "_cut_cache_key",
        "_today_tiles",
        "_inherit_cache_key",
        "_inherited_sources",
        "_sift_inherited",
        "_forget_inherited",
    ),
    "diffusion_int8_cutlass": (
        "library",
        "library_path",
        "_candidate_paths",
        "_store_tiles",
        "_stored_tiles",
        "_probe_store",
        "_probe_extra",
        "_alloc_failures",
        "race_stop",
        "_race_check",
        "race_price",
        "_price_check",
        "RaceYield",
    ),
    "diffusion_triton_prefetch": (),
}
# Bump to re-race every card on purpose: a change outside the code above that moves race results.
_RACE_FORMAT = 1


def _code(path: str, names: tuple) -> str:
    """``names``' top-level definitions in ``path``, docstrings dropped, as ``ast.unparse`` prints them: formatting and
    comments do not reach the key, and a name no longer defined there reads ``<missing>``."""
    import ast

    tree = ast.parse(open(path, "rb").read())
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if (
            isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            and body
            and isinstance(body[0], ast.Expr)
            and isinstance(body[0].value, ast.Constant)
            and isinstance(body[0].value.value, str)
        ):
            node.body = body[1:] or [ast.Pass()]
    found: dict = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            found[node.name] = node
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            for target in node.targets if isinstance(node, ast.Assign) else (node.target,):
                if isinstance(target, ast.Name):
                    found[target.id] = node
    return "\n".join(
        f"{name}: " + (ast.unparse(found[name]) if name in found else "<missing>") for name in names
    )


@lru_cache(maxsize = 4)
def _sources_digest(lib: Optional[str]) -> str:
    """The race code (``_RACE_SOURCES``) and the loaded library, hashed once per process: the plan asks once per weight
    shape."""
    import hashlib
    import sys

    from . import diffusion_int8_cutlass as cut
    from . import diffusion_triton_prefetch as prefetch

    h = hashlib.sha256(f"race-format={_RACE_FORMAT}\n".encode())
    for module in (sys.modules[__name__], cut, prefetch):
        h.update(_code(module.__file__, _RACE_SOURCES[module.__name__.rsplit(".", 1)[-1]]).encode())
    if lib:
        h.update(open(lib, "rb").read())
    return h.hexdigest()[:20]


def _today_tiles(index: int) -> str:
    """The Triton tiles today's path runs on this card (settled by ``device_config`` before any plan): an arch table,
    shape rule or unlisted-card race edit re-races only the cards whose tile it moves."""
    cfg = _DEVICE_CFG.get(index)
    if cfg is None:
        return "today=stock"
    return f"today={cfg}+{_DEVICE_TILES.get(index, ())}+fix={_prefetch_fix_key()}"


_POWER_LIMIT_W: dict = {}
_POWER_LIMIT_TTL_S = 5.0


def _nvml_library() -> Any:
    import ctypes

    names = ("nvml.dll",) if os.name == "nt" else ("libnvidia-ml.so.1", "libnvidia-ml.so")
    for name in names:
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


def _card_power_limit_w(index: int) -> str:
    import time

    now = time.monotonic()
    hit = _POWER_LIMIT_W.get(index)
    if hit is not None and now - hit[1] < _POWER_LIMIT_TTL_S:
        return hit[0]
    found = ""
    try:
        import ctypes

        import torch

        uuid = (
            ""
            if is_rocm_torch(torch)
            else str(getattr(torch.cuda.get_device_properties(index), "uuid", "") or "")
        )
        lib = _nvml_library() if uuid else None
        if lib is not None and lib.nvmlInit_v2() == 0:
            try:
                uuid = uuid if uuid.startswith(("GPU-", "MIG-")) else f"GPU-{uuid}"
                handle, mw = ctypes.c_void_p(), ctypes.c_uint(0)
                if (
                    lib.nvmlDeviceGetHandleByUUID(uuid.encode(), ctypes.byref(handle)) == 0
                    and lib.nvmlDeviceGetPowerManagementLimit(handle, ctypes.byref(mw)) == 0
                    and mw.value > 0
                ):
                    found = str(int(round(mw.value / 1000.0)))
            finally:
                lib.nvmlShutdown()
    except Exception:  # noqa: BLE001
        found = ""
    _POWER_LIMIT_W[index] = (found, now)
    return found


def _card_driver() -> str:
    try:
        from .diffusion_probe_cache import _driver_identity
        return str(_driver_identity(False) or "")
    except Exception:  # noqa: BLE001
        return ""


def _cut_cache_key(index: int) -> Optional[str]:
    try:
        import torch

        from . import diffusion_int8_cutlass as cut

        digest = _sources_digest(cut.library_path())
        try:
            import triton as _triton
            tv = _triton.__version__
        except Exception:  # noqa: BLE001
            tv = "none"
        cap = torch.cuda.get_device_capability(index)
        return "|".join(
            (
                torch.cuda.get_device_name(index),
                f"{cap[0]}.{cap[1]}",
                f"power_w={_card_power_limit_w(index)}",
                f"driver={_card_driver()}",
                torch.__version__,
                str(torch.version.cuda),
                tv,
                os.environ.get(INT8_GEMM_TILES_ENV, ""),
                os.environ.get(INT8_GEMM_UNLISTED_ENV, ""),
                # the timing mode decides the huge-race winners: a plan raced the other way is re-raced
                f"sustained={cut.sustained_mode()}",
                # paired timings veto sustained winners: a plan raced without them is re-raced
                f"paired={cut.paired_enabled()}",
                # force keeps the fastest tile even when it loses to today's path
                f"cutlass={cut.mode()}",
                # deferred image races decided on wide short-timing wins (QUICK_RACE_ENV=0: sustained as before)
                f"quick={cut.quick_race_enabled()}",
                # near-ties broken by the last row tile's fill (FILL_TIE_ENV=0: the fastest winner)
                f"fill_ties={cut.fill_ties_enabled()}",
                _today_tiles(index),
                digest,
            )
        ) + (
            # paired-family verdicts must not be shared with unpaired loads
            "|paired_rows" if cut.paired_rows(index) else ""
        )
    except Exception:  # noqa: BLE001
        return None


def _cut_cache_path() -> Optional[Any]:
    try:
        from pathlib import Path
        from utils.paths.storage_roots import cache_root
        return Path(cache_root()) / _CUT_CACHE_NAME
    except Exception:  # noqa: BLE001
        return None


def _cut_cache_read() -> dict:
    path = _cut_cache_path()
    try:
        import json
        table = (
            json.loads(path.read_text(encoding = "utf-8"))
            if path is not None and path.is_file()
            else {}
        )
        return table if isinstance(table, dict) else {}
    except Exception:  # noqa: BLE001
        return {}


def _cut_cache_write(table: dict) -> None:
    path = _cut_cache_path()
    if path is None:
        return
    try:
        import json

        kept = dict(list(table.items())[-_CUT_CACHE_MAX:])
        # without its inheritance record, inherited buckets would read back as raced winners
        for ckey in list(kept):
            ikey = _inherit_cache_key(ckey)
            if ikey not in kept and ikey in table:
                kept[ikey] = table[ikey]
        table = kept
        path.parent.mkdir(parents = True, exist_ok = True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(table), encoding = "utf-8")
        os.replace(tmp, path)
    except Exception:  # noqa: BLE001
        pass


def _xs_dtype(
    kind: str,
    weight: Any,
    k: int,
    device: Any,
    dtype: Any = None,
) -> Any:
    """Activation-scale dtype of this Linear's act quant, read off a one-row quant."""
    import torch

    dtype = dtype or torch.bfloat16
    x = torch.ones((_MIN_ROWS, k), device = device, dtype = dtype)
    if dtype == torch.float16:
        from .diffusion_int8_fused import _act_quant
        return _act_quant(x, weight)[1].dtype
    _, xs = _act_quant_v1(x) if kind == "v1" else _act_quant_v2(x, weight)
    return xs.dtype


def _cutlass_plan(
    index: int,
    recs: list,
    triton_on: bool,
    logger: Any = None,
) -> dict:
    """Race each int8 weight shape vs today's path, publish winners to ``_CUT_PLAN``; outside any capture."""
    import torch

    from . import diffusion_int8_cutlass as cut

    try:
        cap = torch.cuda.get_device_capability(index)
        if not cutlass_wanted(cap) or torch.cuda.is_current_stream_capturing():
            return {}
        if _thread_compiling():
            return {}
    except Exception:  # noqa: BLE001
        return {}
    done = _CUT_DONE.setdefault(index, set())
    gated = _HUGE_GATE.get() and cut.huge_race_enabled()
    plan: dict = dict(_CUT_PLAN.get(index) or {})
    races: dict = dict(_CUT_RACES.get(index) or {})
    try:
        if not cut.probed_tiles(index):
            _CUT_PLAN[index] = {}
            return {}
        fam = cut.family(cap)
        act = cut.out_dtype_for(fam)
        ckey = _cut_cache_key(index)
        if ckey:
            _CUT_CKEY[index] = ckey
        table = _cut_cache_read() if ckey else {}
        cached = table.get(ckey) if ckey else None
        cached = cached if isinstance(cached, dict) else {}
        recorded = table.get(_rows_cache_key(ckey)) if ckey else None
        recorded = recorded if isinstance(recorded, dict) else {}
        sources = _inherited_sources(table, ckey)
        raced: dict = {}
        dev = torch.device("cuda", index)
        g = torch.Generator(device = "cpu").manual_seed(11)
        seen: dict = {}
        for module, rec in recs:
            kind, weight = rec[0], rec[3]
            wq, ws = _payload(kind, weight)
            n, k = int(wq.shape[0]), int(wq.shape[1])
            bias = getattr(module, "bias", None)
            if fam == 75 and kind != "v2":
                continue  # fp16 family: torchao Int8Tensor only
            xs_dt = seen.get(("xs", kind, k))
            if xs_dt is None:
                xs_dt = _xs_dtype(kind, weight, k, dev, act)
                seen[("xs", kind, k)] = xs_dt
            key = _cut_key(n, k, xs_dt, ws.dtype, bias is not None)
            unseen = _CUT_HUGE_UNSEEN.get(index) or {}
            if (key in plan or key in done) and (gated or key not in unseen):
                continue  # video re-plans what an image load left without its 16384-row point
            done.add(key)
            unseen.pop(key, None)
            skey = repr(key)
            hit = cached.get(skey)
            points = cut.race_points(recorded.get(skey))
            hit = (
                {int(m): v for m, v in hit.items()}
                if isinstance(hit, dict)
                and all(
                    (v is None or v in (_CUT_SKIPPED, _CUT_UNSEEN) or v in cut.probed_tiles(index))
                    for v in hit.values()
                )
                else {}
            )
            hit, inherited = _sift_inherited(hit, sources.get(skey))
            wait_huge = gated and _huge_waits(index, key, hit, recorded.get(skey), points)
            if wait_huge:
                points = tuple(m for m in points if m != cut._RACE_M_HUGE)
            # a cache missing a fixed point (older format) races everything again
            fixed = {min(cut._RACE_M)} | (
                {cut._RACE_M_HUGE} if cut._RACE_M_HUGE in points else set()
            )
            # skipped or unseen points are raced again, never read as a lost race
            entry = (
                {
                    m: hit[m]
                    for m in points
                    if m in hit and hit[m] not in (_CUT_SKIPPED, _CUT_UNSEEN)
                }
                if fixed <= set(hit)
                else {}
            )
            for b, p in inherited.items():
                if b in entry:
                    _CUT_INHERITED.setdefault(index, {}).setdefault((key, p), set()).add(b)
            if len(entry) == len(points):
                if wait_huge:
                    entry[cut._RACE_M_HUGE] = None
                    _CUT_HUGE_UNSEEN.setdefault(index, {})[key] = dict(entry)
                plan[key] = entry
                continue
            # random operands: a streamed weight need not be resident
            if cut.quick_on() and dev.type == "cuda" and torch.cuda.is_available():
                # a deferred unit's render waits on it: a CPU draw of an 18432 x 3072 weight took ~0.3 s
                gd = torch.Generator(device = dev).manual_seed(11)
                w = torch.randint(-127, 128, (n, k), generator = gd, dtype = torch.int8, device = dev)
                wsr = (torch.rand(n, generator = gd, device = dev) * 1e-3 + 1e-5).to(ws.dtype)
                br = (
                    (torch.randn(n, generator = gd, device = dev) * 0.1).to(act)
                    if bias is not None
                    else None
                )
            else:
                w = torch.randint(-127, 128, (n, k), generator = g, dtype = torch.int8).to(dev)
                wsr = (torch.rand(n, generator = g) * 1e-3 + 1e-5).to(ws.dtype).to(dev)
                br = (
                    (torch.randn(n, generator = g) * 0.1).to(act).to(dev)
                    if bias is not None
                    else None
                )
            skipped = set()
            for m in points:
                if m in entry:
                    continue
                if m == cut._RACE_M_HUGE and not _huge_race_fits(dev, m, n, k):
                    # no room to time it: today's path at that size, never an untimed 4096-row winner
                    entry[m] = None
                    skipped.add(m)
                    races.setdefault(skey, {})[m] = {
                        "tile": None,
                        "us": {},
                        "m": m,
                        "skipped": "memory",
                    }
                    continue
                if triton_on:
                    today = lambda a, w_, x_, s_, b_: _launch_or_ref(index, a, w_, x_, s_, b_)  # noqa: E731
                elif m >= _CUT_LARGE_M:
                    today = None  # cuBLAS lower bound
                else:
                    today = lambda a, w_, x_, s_, b_: cut.reference(a, w_, x_, s_, b_, act)  # noqa: E731
                # a quick unit that gave way to a render keeps the points it finished (``defer.eager``)
                part = (
                    _CUT_PARTIAL.setdefault((_CUT_CKEY.get(index), index, key), {})
                    if cut.quick_on()
                    else None
                )
                r = part.get(m) if part is not None else None
                if r is None:
                    r = cut.race(index, w, wsr, br, xs_dt, today, m)
                    if part is not None:
                        part[m] = r
                if cut.mode() == "force" and r.get("us"):
                    r["tile"] = min(
                        (t for t in r["us"] if t.isdigit()), key = lambda t: r["us"][t], default = None
                    )
                    r["tile"] = int(r["tile"]) if r["tile"] is not None else None
                entry[m] = r["tile"]
                races.setdefault(skey, {})[m] = r
                raced.setdefault(skey, set()).add(m)
                if m == cut._RACE_M_HUGE:
                    # hand the race's ~1-2 GB of operands / outputs back before the next shape or the first forward
                    torch.cuda.synchronize(dev)
                    torch.cuda.empty_cache()
            _CUT_PARTIAL.pop((_CUT_CKEY.get(index), index, key), None)
            cached[skey] = {str(m): (_CUT_SKIPPED if m in skipped else v) for m, v in entry.items()}
            if wait_huge:
                entry[cut._RACE_M_HUGE] = (
                    None  # today's path at 8192+ rows, never the 4096-row winner
                )
                cached[skey][str(cut._RACE_M_HUGE)] = _CUT_UNSEEN
                _CUT_HUGE_UNSEEN.setdefault(index, {})[key] = dict(entry)
            plan[key] = entry
            del w, wsr, br
        if ckey:
            table = _cut_cache_read()
            for skey, ms in raced.items():
                _forget_inherited(table, ckey, skey, ms)
            table.pop(ckey, None)
            table[ckey] = cached
            _cut_cache_write(table)
    except Exception as exc:  # noqa: BLE001
        if logger is not None:
            logger.info(
                "diffusion.int8_gemm: prebuilt CUTLASS race failed on cuda:%d (%s)", index, exc
            )
        plan = dict(_CUT_PLAN.get(index) or {})
    plan = {k_: v for k_, v in plan.items() if any(t is not None for t in v.values())}
    _CUT_PLAN[index] = plan
    _CUT_FAMILY[index] = cut.family(torch.cuda.get_device_capability(index))
    _CUT_RACES[index] = races
    return plan


# (race cache key, card, shape key) -> {race M: race result} of a quick unit that gave way to a render
_CUT_PARTIAL: dict = {}
# disk-cache value for a race point skipped for lack of free memory: a later load races that point again
_CUT_SKIPPED = "skipped"
_CUT_UNSEEN = "unseen"
_CUT_HUGE_M = 8192
_CUT_HUGE_UNSEEN: dict = {}
_CUT_HUGE_SEEN: dict = {}
# index -> owner whose render check sent the winners back: its 16384-row races publish nothing
_CUT_HUGE_VETO: dict = {}
# index -> shape keys whose 16384-row race paces: those main's eager race takes (``_huge_main_races``)
_CUT_HUGE_PACE: dict = {}


def _huge_main_races(
    index: Any,
    key: tuple,
    rows: Any = None,
) -> bool:
    """Whether main's eager race would race ``key``'s 16384-row point: a call already needed it (this load or a recorded one)."""
    from . import diffusion_int8_cutlass as cut

    if key in (_CUT_HUGE_SEEN.get(index) or ()):
        return True
    if isinstance(rows, list) and cut._RACE_M_HUGE in rows:
        return True
    return cut._RACE_M_HUGE in ((_CUT_ROWS.get(index) or {}).get(key) or ())


# image loads only: the 16384-row point waits for a call that needs it; else raced at load
_HUGE_GATE: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "unsloth_int8_cutlass_huge_gate", default = False
)


def _huge_waits(index: int, key: tuple, hit: dict, rows: Any, points: tuple) -> bool:
    from . import diffusion_int8_cutlass as cut
    from . import diffusion_int8_cutlass_defer as defer

    if cut._RACE_M_HUGE not in points:
        return False
    if not defer.huge_later():
        if key in (_CUT_HUGE_SEEN.get(index) or ()):
            return False
        if isinstance(rows, list) and cut._RACE_M_HUGE in rows:
            return False
    return hit.get(cut._RACE_M_HUGE, _CUT_UNSEEN) in (_CUT_UNSEEN, _CUT_SKIPPED)


# huge-race free memory in (operand + output) units: today's output, cached outputs, streaming slack
_HUGE_RACE_HEADROOM = 4.0


def _huge_race_fits(dev: Any, m: int, n: int, k: int) -> bool:
    import torch

    try:
        free, _total = torch.cuda.mem_get_info(dev)
    except Exception:  # noqa: BLE001
        return False
    need = m * k + m * n * 2
    return free >= _HUGE_RACE_HEADROOM * need


def _launch_or_ref(index: int, a: Any, w: Any, xs: Any, ws: Any, bias: Any) -> Any:
    cfg = tile_for(index, a.shape[0], w.shape[0], a.shape[1])
    if cfg is not None and _aligned(a, w):
        return _launch(a, w, xs, ws, bias, cfg)
    return reference(a, w, xs, ws, bias)


# index -> shape keys whose CUTLASS race waits for the first image to end (diffusion_int8_cutlass_defer)
_CUT_DEFER_KEYS: dict = {}
# index -> the race cache key a shipped pre-raced table was offered to this process (``diffusion_int8_cutlass_preraced``)
_CUT_PRERACED: dict = {}


def _cut_misses(index: int, recs: list) -> tuple:
    """(recs whose every race point ``_cutlass_plan`` would read back from the race cache, [(module, rec, shape key)]
    of the ones it would race). Reads the cache as ``_cutlass_plan`` does, without probing a tile or racing. With no
    stored tile verdict (a fresh card, or one whose tile key moved with an upgrade) a complete race entry still counts
    as ready: the load probes the tiles, as before this deferral, and serves the stored winners from the first image.
    Advisory only: a shape called ready that the plan still races (a stored winner failed the probe) is raced at
    load, as before."""
    import torch

    from . import diffusion_int8_cutlass as cut

    fam = cut.family(torch.cuda.get_device_capability(index))
    if fam is None:
        return list(recs), []
    act = cut.out_dtype_for(fam)
    ckey = _cut_cache_key(index)
    if ckey:
        _CUT_CKEY[index] = (
            ckey  # rows of the first image's calls are recorded under it for the deferred race
        )
    table = _cut_cache_read() if ckey else {}
    cached = table.get(ckey) if ckey else None
    cached = cached if isinstance(cached, dict) else {}
    recorded = table.get(_rows_cache_key(ckey)) if ckey else None
    recorded = recorded if isinstance(recorded, dict) else {}
    sources = _inherited_sources(table, ckey)
    stored = cut._PROBED[index] if index in cut._PROBED else cut._stored_tiles(index, fam)

    def known(tile: Any) -> bool:
        if stored is not None:
            return tile in stored
        # no tile verdict to check against: the load's probe decides (a stored winner it rejects is raced at load)
        return type(tile) is int and tile >= 0

    planned = _CUT_PLAN.get(index) or {}
    done = _CUT_DONE.get(index) or set()
    dev = torch.device("cuda", index)
    seen: dict = {}
    ready, missed = [], []
    from . import diffusion_int8_cutlass_defer as defer

    # with ``huge_later``, a skipped 16384-row point counts as ready, as an unseen one does
    huge_later = defer.huge_later()
    for module, rec in recs:
        kind, weight = rec[0], rec[3]
        wq, ws = _payload(kind, weight)
        k = int(wq.shape[1])
        if (kind, k) not in seen:
            seen[(kind, k)] = _xs_dtype(kind, weight, k, dev, act)
        key = _cut_key(
            wq.shape[0], k, seen[(kind, k)], ws.dtype, getattr(module, "bias", None) is not None
        )
        if key in planned or key in done:
            ready.append((module, rec))
            continue
        skey = repr(key)
        hit = cached.get(skey)
        points = cut.race_points(recorded.get(skey))
        try:
            hit = (
                {int(m): v for m, v in hit.items()}
                if isinstance(hit, dict)
                and all(
                    v is None or v in (_CUT_SKIPPED, _CUT_UNSEEN) or known(v) for v in hit.values()
                )
                else {}
            )
        except (TypeError, ValueError):
            hit = {}
        hit = _sift_inherited(hit, sources.get(skey))[0]
        fixed = {min(cut._RACE_M)} | ({cut._RACE_M_HUGE} if cut._RACE_M_HUGE in points else set())
        waits = cut.huge_race_enabled() and _huge_waits(index, key, hit, recorded.get(skey), points)
        if fixed <= set(hit) and all(
            m in hit
            and (
                hit[m] not in (_CUT_SKIPPED, _CUT_UNSEEN)
                or (waits and m == cut._RACE_M_HUGE and (hit[m] == _CUT_UNSEEN or huge_later))
            )
            for m in points
        ):
            ready.append((module, rec))
            if waits and huge_later and _huge_main_races(index, key, recorded.get(skey)):
                _CUT_HUGE_PACE.setdefault(index, set()).add(key)
        else:
            missed.append((module, rec, key))
    return ready, missed


# index -> True while this load's shapes wait for a lost card's held race (``_lost_defer``): they take the op meanwhile
_CUT_LOST: dict = {}


def _lost_defer(index: Any) -> bool:
    """An unlisted card (sm_86: RTX 30) whose fused-dequant Triton tile passed its probe and lost only the latency check
    to cuBLAS (by 0.3-3.7% on an RTX 3060, 13 of 16 loads): its image load holds the CUTLASS race until the load
    returns (``defer.hold``) instead of racing inside it. Not inside a render (a merged Q/K/V shape planned by the first
    forward races there, as before); ``UNSLOTH_DIFFUSION_INT8_CUTLASS_DEFER_LOST=0`` races at load."""
    from . import diffusion_int8_cutlass_defer as defer
    return bool(
        defer.lost_enabled()
        and not defer.rendering()
        and index in _UNLISTED_CARDS
        and gemm_lost_latency(index)
    )


def _won_defer(index: Any) -> bool:
    """sm_86 card whose Triton GEMM won its latency check: CUTLASS races after the load, not after the first image."""
    import torch

    from . import diffusion_int8_cutlass as cut
    from . import diffusion_int8_cutlass_defer as defer

    if index not in _UNLISTED_CARDS or not defer.won_enabled():
        return False
    if not (cut.quick_race_enabled() and defer.race_idle() and defer.per_render()):
        return False
    if tuple(torch.cuda.get_device_capability(index)) != (8, 6):
        return False
    key = _UNLISTED_KEY.get(index)
    return bool(
        key is not None
        and key[1] != "force"
        and _UNLISTED_PROBE.get(index)
        and _UNLISTED_OK.get(key)
    )


def _lost_after(index: int, owner: Any, logger: Any, missed: tuple) -> int:
    """The held race's finalizer: drop its keys (``_defer_after``); a shape no large-row tile won goes back to the
    stock forward it ran on main (cuBLAS with its epilogue fused by the compiler), not the op's eager epilogue."""
    won = _defer_after(index, owner)
    back = 0
    for module, rec, key in missed:
        if not _cutlass_fused(index, *key) and key in (_CUT_HUGE_UNSEEN.get(index) or {}):
            # main raced the 16384-row point at load; the stock forward never asks for it (``_huge_later``)
            try:
                won += int(_huge_unit_run(index, key, int(key[0]), int(key[1])) or 0)
            except Exception:  # noqa: BLE001 - the shape keeps cuBLAS
                pass
        if _cutlass_fused(index, *key):
            continue
        d = getattr(module, "__dict__", {})
        cur = d.get(_REC)
        if cur is not None and cur[4] and cur[3] is rec[3]:
            d[_REC] = (*cur[:4], False)
            back += 1
    if back and logger is not None:
        logger.info(
            "diffusion.int8_gemm: %d int8 Linear(s) on cuda:%d keep cuBLAS (no CUTLASS tile won their shape)",
            back,
            index,
        )
    return won


# index -> its settled (small, large) tiles (``cut.settled_tiles``): no row count is raced live
_CUT_SETTLED: dict = {}
# index -> shape keys the settled tiles have no kernel for
_CUT_REFUSED: dict = {}


def _settle_call(index: int, w: Any, xs: Any, ws: Any, bias: Any) -> None:
    """Plan a shape no load planned (the MiniMax-H3 VAE, grouped Linears): the Triton tile a settled card keeps was
    never raced against cuBLAS. Runs inside a render: no timing, no probe."""
    plan = _CUT_PLAN.get(index)
    if plan is None:
        return  # a CUTLASS launch failed
    key = _cut_key(w.shape[0], w.shape[1], xs.dtype, ws.dtype, bias is not None)
    if key in plan or key in _CUT_REFUSED.get(index, ()) or key in _CUT_VETOED.get(index, ()):
        return
    from . import diffusion_int8_cutlass as cut

    entry = cut.settled_entry(index, _CUT_SETTLED[index], xs.dtype, ws.dtype, bias is not None)
    if entry is None:
        _CUT_REFUSED.setdefault(index, set()).add(key)
    else:
        _CUT_PLAN[index] = {**plan, key: entry}


def _settle(index: int, recs: list) -> bool:
    """Plan every shape the settled CUTLASS tiles take, ahead of ``_cutlass_plan``, which then races none of them and
    reads no stored verdict. True when the card has settled tiles. Outside ``_RACE_SOURCES``: other cards keep theirs."""
    import torch

    from . import diffusion_int8_cutlass as cut

    if _thread_compiling():
        return False
    _CUT_SETTLED.pop(index, None)
    pair = _cutlass_settled(index)
    if pair is None:
        return False
    act = cut.out_dtype_for(cut.family(torch.cuda.get_device_capability(index)))
    dev = torch.device("cuda", index)
    plan = dict(_CUT_PLAN.get(index) or {})
    seen: dict = {}
    for module, rec in recs:
        kind, weight = rec[0], rec[3]
        wq, ws = _payload(kind, weight)
        n, k = int(wq.shape[0]), int(wq.shape[1])
        if (kind, k) not in seen:
            seen[(kind, k)] = _xs_dtype(kind, weight, k, dev, act)
        xs_dt, bias = seen[(kind, k)], getattr(module, "bias", None) is not None
        entry = cut.settled_entry(index, pair, xs_dt, ws.dtype, bias)
        if entry is not None:
            plan[_cut_key(n, k, xs_dt, ws.dtype, bias)] = entry
    _CUT_PLAN[index] = plan
    _CUT_SETTLED[index] = pair
    return True


def _plan_or_defer(
    index: int,
    recs: list,
    triton_gemm: bool,
    f16_card: bool,
    logger: Any = None,
) -> dict:
    """``_cutlass_plan``, except on an image load (``diffusion_int8_cutlass_defer.allow``) whose shapes lack a stored
    verdict: the stored ones are planned now and the rest race after the first image. Until then those shapes run the
    probed Triton kernel, bit for bit the same output (both pass ``_probe``'s check against the same eager epilogue).
    Only where the Triton path serves (the race's incumbent) and the race picks (``cutlass`` auto); the sm75 family
    and ``UNSLOTH_DIFFUSION_INT8_CUTLASS_DEFER=0`` race at load, as before."""
    from . import diffusion_int8_cutlass as cut
    from . import diffusion_int8_cutlass_defer as defer
    from .diffusion_int8_cutlass_preraced import confirm as _preraced_confirm
    from .diffusion_int8_cutlass_preraced import seed as _preraced_seed

    ready: list = []
    missed: list = []
    lost = won = False
    try:
        import torch

        # an RTX 30 card whose Triton GEMM lost its latency check: cuBLAS serves the shapes until the race ran
        lost = bool(recs and not triton_gemm and not f16_card and _lost_defer(index))
        won = bool(recs and triton_gemm and not f16_card and _won_defer(index))
        image_load = bool(
            recs
            and (triton_gemm or lost)
            and not f16_card
            and defer.allowed()
            and cut.mode() == "auto"
            and cut.family(torch.cuda.get_device_capability(index)) == 80
            and cutlass_wanted(torch.cuda.get_device_capability(index))
            and not _thread_compiling()
            and not torch.cuda.is_current_stream_capturing()
        )
        from .diffusion_int8_cutlass_preraced import in_video_load

        # a video backend load races at load (it arms no deferred race); same gates as an image load otherwise
        video_load = bool(
            recs
            and not image_load
            and triton_gemm
            and not f16_card
            and in_video_load()
            and defer.current_owner() is None
            and cut.mode() == "auto"
            and cut.family(torch.cuda.get_device_capability(index)) == 80
            and cutlass_wanted(torch.cuda.get_device_capability(index))
            and not _thread_compiling()
            and not torch.cuda.is_current_stream_capturing()
        )
        settled = bool(recs) and not f16_card and _settle(index, recs)
        if recs and not settled:
            # a fresh card starts from the verdicts shipped for its model and build (none: it races, as before);
            # image and video loads are seeded, any load honours the kill switch
            _preraced_seed(index, logger, image_load, video_load = video_load)
            if video_load:
                _preraced_confirm(index, recs, logger)
        if image_load:
            ready, missed = _cut_misses(index, recs)
    except Exception:  # noqa: BLE001 - anything unreadable races at load, as before
        missed = []
    if ready or missed:
        _CUT_STEP_SESSION[index] = True
        _CUT_LIVE_LATER[index] = {
            "want": [],
            "hooked": False,
            "logger": logger,
            "owner": defer.current_owner() or 0,
        }
        if cut.step_check_enabled() and not lost:
            # a lost card's race keeps the load-time race's verdicts unchecked, as before (no Triton side to step)
            _CUT_MIX.setdefault(index, {})
    gate = _HUGE_GATE.set(bool(ready or missed))
    try:
        if not missed:
            plan = _cutlass_plan(index, recs, triton_gemm, logger)
            if ready:
                _step_after_plan(index, logger)
                plan = _CUT_PLAN.get(index) or {}
            return plan
        if ready:
            _cutlass_plan(index, ready, triton_gemm, logger)
        else:
            import torch
            _CUT_PLAN.setdefault(index, {})
            _CUT_FAMILY[index] = cut.family(torch.cuda.get_device_capability(index))
    finally:
        _HUGE_GATE.reset(gate)
    from functools import partial

    # the arming load owns these shapes: its failed-load rollback drops only them
    owner = defer.current_owner() or 0
    keys = _CUT_DEFER_KEYS.setdefault(index, {})
    units = []
    for module, rec, key in missed:
        if key not in keys:
            keys[key] = owner
            units.append(partial(_defer_unit, index, module, rec, key, logger))
    if units and lost:
        _CUT_LOST[index] = True
        defer.hold(
            index,
            units,
            logger,
            before = partial(_defer_before, index),
            after = partial(_lost_after, index, owner, logger, tuple(missed)),
            owner = owner,
        )
        if logger is not None:
            logger.info(
                "diffusion.int8_gemm: CUTLASS race of %d weight shape(s) on cuda:%d runs right after the load, not "
                "inside it (the Triton GEMM lost its latency check); until it ends they run cuBLAS, and only a "
                "render arriving before that waits for it (%s=0 races inside the load)",
                len(units),
                index,
                defer.LOST_ENV,
            )
    elif units and won:
        # no ``defer.verify``: after an idle load the winners land before any render ran on the Triton kernel
        defer.hold(
            index,
            units,
            logger,
            before = partial(_defer_before, index),
            after = partial(_defer_after_then_step, index, owner, logger),
            owner = owner,
            give_way = True,
        )
        if logger is not None:
            logger.info(
                "diffusion.int8_gemm: CUTLASS race of %d weight shape(s) on cuda:%d starts right after the load, not "
                "after the first image (the Triton GEMM won its latency check); until it ends they run the Triton "
                "kernel, same output, and it gives way to the first image (%s=0 races after the first image)",
                len(units),
                index,
                defer.WON_ENV,
            )
    elif units:
        defer.schedule(
            index,
            units,
            logger,
            before = partial(_defer_before, index),
            after = partial(_defer_after_then_step, index, owner, logger),
            owner = owner,
        )
        # quick, resumable races between renders: no render waits on them (``defer.eager``); their winners stay
        # only if the renders run faster on them (``defer.verify``)
        if defer.eager(index, owner):
            defer.verify(partial(_render_verdict, index, logger))
        if logger is not None:
            logger.info(
                "diffusion.int8_gemm: CUTLASS race of %d weight shape(s) on cuda:%d runs after the first image; "
                "until then they run the Triton kernel, same output (%s=0 races at load)",
                len(units),
                index,
                defer.DEFER_ENV,
            )
    return _CUT_PLAN.get(index) or {}


# Sustained whole-step check of CUTLASS winners (image loads, deferred); why: ``cut.time_round_us``.
# index -> {shape key: [large-row calls since load, last row bucket]}, model order
_CUT_MIX: dict = {}
_CUT_STEP: dict = {}
_CUT_STEP_QUEUED: dict = {}
# a merged Q/K/V plan comes back through ``_step_after_plan``
_CUT_STEP_HOOK: dict = {}
# index -> step checks skipped for low driver-free memory this load
_CUT_STEP_LOWMEM: dict = {}
# index -> this load's placement (diffusion.py's offload policy, ``note_placement``); None until the load notes it
_CUT_PLACE: dict = {}
# "place" -> the placement the current load noted, so a first-forward ``_swap_on`` (deferred install, after the load
# noted it) keeps it; an unload (``cancel_deferred_race``) clears it
_NOTED_PLACE: dict = {}
# "owner" -> the defer owner of the load that noted ``_NOTED_PLACE``: that load's own cancel (a failed or cancelled
# load, no unload) forgets it too
_NOTED_OWNER: dict = {}
# index -> the defer owner (one per armed load / render, ``defer.current_owner``) whose swap last reset the card: a
# swap under another owner (or none) is a new load's first, so a failed load's leftovers never count as this load's
_CUT_LOAD_OWNER: dict = {}
# index -> True once that owner's swap runs an image step session on the card (``_plan_or_defer``)
_CUT_STEP_SESSION: dict = {}
# index -> shape keys a step / render veto sent back; the next load plans them from the race cache again, as a new
# process would, so only its own placement's vetoes apply
_CUT_VETOED: dict = {}
_STEP_LOWMEM_TRIES = 3
_STEP_ROUND_CALLS = 24
# an edit to the step check re-checks (race verdicts key on ``_RACE_SOURCES`` alone)
_STEP_SOURCES = {
    "diffusion_int8_gemm": (
        "_STEP_ROUND_CALLS",
        "_step_mix",
        "_step_reps",
        "_step_sig",
        "_step_operands",
        "_step_pair",
        "_step_apply",
    ),
    "diffusion_int8_cutlass": (
        "_STEP_SETTLE_S",
        "_STEP_MEASURE_S",
        "_STEP_PAIRS",
        "_STEP_UNIT_S",
        "_STEP_YIELDS",
        "_STEP_VETO",
        "time_round_us",
        "step_verdict",
    ),
}
_STEP_KEEP = 32
_RENDER_SOURCES = {
    "diffusion_int8_gemm": ("_render_verdict",),
    "diffusion_int8_cutlass_defer": ("_CHECK_RENDERS", "_CHECK_MARGIN", "_check_end"),
}


@lru_cache(maxsize = 1)
def _step_digest() -> str:
    import hashlib
    import sys

    from . import diffusion_int8_cutlass as cut

    h = hashlib.sha256(b"step-format=2\n")
    for module in (sys.modules[__name__], cut):
        h.update(_code(module.__file__, _STEP_SOURCES[module.__name__.rsplit(".", 1)[-1]]).encode())
    return h.hexdigest()[:12]


@lru_cache(maxsize = 1)
def _render_digest() -> str:
    import hashlib
    import sys

    from . import diffusion_int8_cutlass_defer as defer

    h = hashlib.sha256(b"render-format=1\n")
    for module in (sys.modules[__name__], defer):
        h.update(
            _code(module.__file__, _RENDER_SOURCES[module.__name__.rsplit(".", 1)[-1]]).encode()
        )
    return h.hexdigest()[:12]


def _verdict_holds(verdict: dict, index: Any = None) -> bool:
    """A sustained whole-step veto times the GEMMs alone and holds anywhere. A render check's veto times whole
    renders, so it holds only for loads placed as the one it ran on (``note_placement``): renders of a streamed
    denoiser (block-streamed CUDA graphs, encoder groups paged in per prompt) are no verdict on a resident one."""
    if "render_s" not in verdict:
        return True
    from . import diffusion_int8_cutlass_defer as defer

    place = _CUT_PLACE.get(index)
    return (
        place is not None
        and defer.render_check_enabled()
        and verdict.get("rc") == _render_digest()
        and verdict.get("place") == place
    )


def _step_reset(index: int) -> None:
    """A new load on card ``index``: drop step check state."""
    for d in (
        _CUT_MIX,
        _CUT_STEP,
        _CUT_STEP_QUEUED,
        _CUT_STEP_HOOK,
        _CUT_STEP_LOWMEM,
        _CUT_LIVE_LATER,
        _CUT_INHERITED,
        _CUT_PLACE,
    ):
        d.pop(index, None)


def _swap_reset(index: int) -> None:
    """The INT8 swap on card ``index``: a new load's step state, keeping the placement this load already noted."""
    from . import diffusion_int8_cutlass_defer as defer

    owner = defer.current_owner()
    if owner is None or _CUT_LOAD_OWNER.get(index) != owner:
        # first swap on the card this load: shapes an earlier load vetoed plan from the race cache again (a second
        # denoiser on the card keeps this load's vetoes)
        _CUT_STEP_SESSION.pop(index, None)
        _CUT_LOST.pop(index, None)
        vetoed = _CUT_VETOED.pop(index, None) or ()
        plan, done = _CUT_PLAN.get(index), _CUT_DONE.get(index)
        for key in vetoed:
            if plan is not None:
                plan.pop(key, None)
            if done is not None:
                done.discard(key)
    _step_reset(index)
    _CUT_LOAD_OWNER[index] = owner
    if "place" in _NOTED_PLACE:
        _CUT_PLACE[index] = _NOTED_PLACE["place"]


def _count_step_call(mix: dict, a: Any, w: Any, xs: Any, ws: Any, bias: Any) -> None:
    from . import diffusion_int8_cutlass as cut

    m = int(a.shape[0])
    if m < cut._LARGE_M or m >= cut._HUGE_M:
        return
    key = _cut_key(w.shape[0], w.shape[1], xs.dtype, ws.dtype, bias is not None)
    # prompt-moved rows in a decided band are that point's workload: no new step signature
    entry = (_CUT_PLAN.get(a.device.index) or {}).get(key)
    point = cut.decided_point(m, entry) if entry else None
    b = point if point is not None else cut.row_bucket(m)
    rec = mix.get(key)
    if rec is None:
        mix[key] = [1, b]
    else:
        rec[0] += 1
        rec[1] = b


def _step_mix(index: int) -> list:
    """[(shape key, row bucket, CUTLASS tile its calls take or None, calls)] of this load's large-row int8 calls, in
    model order; [] when none of them runs a CUTLASS tile (nothing to check)."""
    from . import diffusion_int8_cutlass as cut

    calls = _CUT_MIX.get(index)
    if not calls:
        return []
    plan = _CUT_PLAN.get(index) or {}
    out = []
    for key, (count, b) in list(calls.items()):
        entry = plan.get(key)
        out.append((key, int(b), cut.slot(int(b), entry) if entry else None, int(count)))
    return out if any(tile is not None for _, _, tile, _ in out) else []


def _step_reps(mix: list) -> list:
    total = sum(count for _, _, _, count in mix) or 1
    return [max(1, round(count * _STEP_ROUND_CALLS / total)) for _, _, _, count in mix]


def _step_sig(mix: list) -> str:
    """Workload key: shapes, rows, tiles and call shares (other proportions = another workload)."""
    return ";".join(
        f"{key!r}@{rows}:{tile}x{reps}" for (key, rows, tile, _), reps in zip(mix, _step_reps(mix))
    )


def _step_key(index: int) -> Optional[str]:
    ckey = _CUT_CKEY.get(index)
    return f"{ckey}|step={_step_digest()}" if ckey else None


def _step_table(index: int) -> dict:
    key = _step_key(index)
    got = _cut_cache_read().get(key) if key else None
    return got if isinstance(got, dict) else {}


def _render_sig(sig: str, place: Any) -> str:
    """Where a render check's verdict is stored: per placement, never over the placement-free sustained verdict."""
    return f"{sig}|place={place}"


def _step_stored(index: int, sig: str) -> Optional[dict]:
    sigs = _step_table(index).get("sigs")
    if not isinstance(sigs, dict):
        return None
    place = _CUT_PLACE.get(index)
    for key in ((_render_sig(sig, place),) if place is not None else ()) + (sig,):
        hit = sigs.get(key)
        if (
            isinstance(hit, dict)
            and isinstance(hit.get("keep"), bool)
            and _verdict_holds(hit, index)
        ):
            return hit
    return None


def _step_store(index: int, mix: list, sig: str, verdict: dict) -> None:
    key = _step_key(index)
    if not key:
        return
    table = _cut_cache_read()
    cur = table.get(key) if isinstance(table.get(key), dict) else {}
    sigs = cur.get("sigs") if isinstance(cur.get("sigs"), dict) else {}
    sigs.pop(sig, None)
    sigs[sig] = dict(
        verdict,
        shapes = [repr(k_) for k_, _, _, _ in mix],
        tiles = [[repr(k_), int(b), tile] for k_, b, tile, _ in mix if tile is not None],
    )
    table.pop(key, None)
    table[key] = {"sigs": dict(list(sigs.items())[-_STEP_KEEP:])}
    _cut_cache_write(table)


def _step_back(index: int, losers: list) -> None:
    """Send [(shape key, row bucket)] back to today's path on card ``index``."""
    plan = _CUT_PLAN.get(index) or {}
    inherited = _CUT_INHERITED.get(index) or {}
    dropped = [(key, ib) for key, b in losers for ib in inherited.pop((key, int(b)), ())]
    _CUT_VETOED.setdefault(index, set()).update(key for key, _ in (*losers, *dropped))
    for key, b in losers:
        entry = plan.get(key)
        if entry:
            entry[int(b)] = None  # ``slot`` reads the bucket's own entry first
    for key, b in dropped:
        entry = plan.get(key)
        if entry and int(b) in entry:
            entry[int(b)] = None
    _CUT_PLAN[index] = {k_: v for k_, v in plan.items() if any(t is not None for t in v.values())}
    if dropped:
        try:
            _unpersist_inherited(index, dropped)
        except Exception:  # noqa: BLE001
            pass


def _step_publish(index: int, mix: list, sig: str, verdict: dict, logger: Any, how: str) -> int:
    """Apply ``verdict`` to card ``index``'s plan; returns how many calls of the step went back to today's path."""
    from . import diffusion_int8_cutlass as cut

    _CUT_STEP[index] = dict(verdict, sig = sig, how = how)
    shapes = sum(1 for _, _, tile, _ in mix if tile is not None)
    rows = "/".join(str(r) for r in sorted({r for _, r, tile, _ in mix if tile is not None}))
    mhz, w = verdict.get("mhz") or (), verdict.get("w") or ()

    def med(pairs: Any, i: int) -> Any:
        vals = sorted(p[i] for p in pairs if p and p[i] is not None)
        return vals[len(vals) // 2] if vals else "?"

    detail = (
        f"CUTLASS / Triton {verdict.get('ratio')}, SM {med(mhz, 0)} vs {med(mhz, 1)} MHz, "
        f"{med(w, 0)} vs {med(w, 1)} W, {how}"
    )
    if verdict["keep"]:
        if logger is not None:
            logger.info(
                "diffusion.int8_gemm: %d CUTLASS weight shape(s) on cuda:%d keep the prebuilt GEMM at %s rows "
                "(sustained whole-step check: %s)",
                shapes,
                index,
                rows,
                detail,
            )
        return 0
    _step_back(index, [(k_, b) for k_, b, tile, _ in mix if tile is not None])
    if logger is not None:
        logger.info(
            "diffusion.int8_gemm: %d weight shape(s) on cuda:%d go back to the Triton kernel at %s rows: their "
            "CUTLASS tiles won the per-shape race but ran the sustained whole step slower (%s; %s=0 keeps them)",
            shapes,
            index,
            rows,
            detail,
            cut.STEP_CHECK_ENV,
        )
    return sum(count for _, _, tile, count in mix if tile is not None)


def _step_apply(index: int, logger: Any) -> int:
    """Re-apply a stored step veto only if this load's plan runs that exact workload; returns entries moved."""
    from . import diffusion_int8_cutlass as cut

    if not cut.step_check_enabled():
        return 0
    sigs = _step_table(index).get("sigs")
    if not isinstance(sigs, dict) or not sigs:
        return 0
    plan = _CUT_PLAN.get(index) or {}
    by_repr = {repr(k_): k_ for k_ in plan}
    # includes Triton winners, which the plan omits
    raced = {repr(k_) for k_ in (_CUT_DONE.get(index) or ())} | set(by_repr)
    losers = []
    for verdict in sigs.values():
        if (
            not isinstance(verdict, dict)
            or verdict.get("keep") is not False
            or not _verdict_holds(verdict, index)
        ):
            continue
        shapes, tiles = verdict.get("shapes"), verdict.get("tiles")
        if not isinstance(shapes, list) or not isinstance(tiles, list) or not tiles:
            continue
        if any(s_ not in raced for s_ in shapes):
            continue
        moved = []
        try:
            for s_, b, tile in tiles:
                key, b = by_repr[s_], int(b)
                if not (cut._LARGE_M <= b < cut._HUGE_M) or cut.slot(b, plan[key]) != tile:
                    moved = None
                    break
                moved.append((key, b))
        except (KeyError, TypeError, ValueError):
            continue
        if moved:
            losers.extend(kb for kb in moved if kb not in losers)
    if losers:
        _step_back(index, losers)
        _CUT_STEP[index] = {
            "keep": False,
            "how": "stored",
            "back": [[repr(k_), b] for k_, b in losers],
        }
        if logger is not None:
            logger.info(
                "diffusion.int8_gemm: %d weight shape(s) on cuda:%d keep the Triton kernel at %s rows: a stored "
                "sustained whole-step check found their CUTLASS tiles slower (%s=0 keeps them)",
                len({k_ for k_, _ in losers}),
                index,
                "/".join(str(b) for b in sorted({b for _, b in losers})),
                cut.STEP_CHECK_ENV,
            )
    return len(losers)


def note_placement(
    placement: Any,
    logger: Any = None,
    indices: Any = None,
) -> int:
    """The load placed its denoiser (diffusion.py's offload policy: ``none``, ``group``, ``streaming`` ...): render
    check vetoes measured under the same placement go back to the Triton kernel now, before the first image; those of
    another placement do not (``_verdict_holds``). Returns the plan entries moved."""
    moved = 0
    place = (str(placement).strip() or None) if placement is not None else None
    from . import diffusion_int8_cutlass_defer as defer

    owner = defer.current_owner()
    _NOTED_PLACE["place"] = place
    _NOTED_OWNER["owner"] = owner
    if indices is None:
        # cards this load (its defer owner) swapped and runs an image step session on: never one an earlier or a
        # failed load left
        indices = [
            i for i in _CUT_STEP_SESSION if owner is not None and _CUT_LOAD_OWNER.get(i) == owner
        ]
    for index in list(indices):
        _CUT_PLACE[index] = place
        try:
            moved += _step_apply(index, logger)
        except Exception:  # noqa: BLE001 - the race verdicts stand
            pass
    return moved


def _step_operands(index: int, mix: list) -> Optional[list]:
    """Random operands on card ``index`` for one round of ``mix`` (as the race draws them), or None without room."""
    import torch

    from . import diffusion_int8_cutlass as cut

    dev = torch.device("cuda", index)
    need = sum(
        int(key[0]) * int(key[1]) + rows * int(key[1]) + 4 * rows * int(key[0])
        for key, rows, _, _ in mix
    )
    try:
        free, _total = torch.cuda.mem_get_info(dev)
    except Exception:  # noqa: BLE001
        return None
    if free < 2.0 * need:
        return None
    act = torch.bfloat16
    g = torch.Generator(device = dev).manual_seed(13)
    ops = []
    for (key, rows, tile, _count), reps in zip(mix, _step_reps(mix)):
        n, k = int(key[0]), int(key[1])
        xs_dt = getattr(torch, str(key[2]).rsplit(".", 1)[-1])
        ws_dt = getattr(torch, str(key[3]).rsplit(".", 1)[-1])
        w = torch.randint(-127, 128, (n, k), generator = g, dtype = torch.int8, device = dev)
        ws = (torch.rand(n, generator = g, device = dev) * 1e-3 + 1e-5).to(ws_dt)
        a = torch.randint(-127, 128, (rows, k), generator = g, dtype = torch.int8, device = dev)
        xs = (torch.rand(rows, generator = g, device = dev) * 0.02 + 1e-4).to(xs_dt)
        b = (torch.randn(n, generator = g, device = dev) * 0.1).to(act) if key[4] else None
        if tile is not None and not cut.eligible(a, w, xs, ws, b, act):
            return None
        ops.append((a, w, xs, ws, b, tile, reps))
    return ops


def _step_pair(
    index: int,
    mix: list,
    cutlass_first: bool,
    yields: bool = True,
) -> Optional[dict]:
    """One interleaved pair: {"cutlass": ..., "triton": ...} (``cut.time_round_us``) of one round of the step's int8
    GEMMs in model order, every shape at its recorded rows, on its CUTLASS tile or all on today's path."""
    import torch

    from . import diffusion_int8_cutlass as cut
    from . import diffusion_int8_cutlass_defer as defer

    ops = _step_operands(index, mix)
    if not ops:
        return None
    fam, act = _CUT_FAMILY.get(index), torch.bfloat16

    def one(cutlass: bool, a, w, xs, ws, b, tile):
        if cutlass and tile is not None:
            return lambda: cut.launch(a, w, xs, ws, b, fam, tile, act)
        return lambda: _launch_or_ref(index, a, w, xs, ws, b)

    def arm(cutlass: bool):
        parts = [
            one(cutlass, a, w, xs, ws, b, tile)
            for a, w, xs, ws, b, tile, reps in ops
            for _ in range(reps)
        ]

        def run() -> None:
            for part in parts:
                part()

        run.parts = parts
        return run

    stop = defer.should_yield if yields else partial(defer.should_yield, False)
    out = {}
    try:
        for name in ("cutlass", "triton") if cutlass_first else ("triton", "cutlass"):
            out[name] = cut.time_round_us(arm(name == "cutlass"), index, stop = stop)
    except cut.StepYield:
        return {}
    finally:
        del ops
    return out


def _step_unit(index: int, state: dict, logger: Any) -> Any:
    """One interleaved pair; ``False`` (not 0) asks the worker to retry; 1 = tiles sent back."""
    import torch

    from . import diffusion_int8_cutlass as cut
    from . import diffusion_int8_cutlass_defer as defer
    from .diffusion_cuda_graph import hold_device_off_capture

    if state["done"]:
        return 0
    mix = _step_mix(index)
    if not mix:
        state["done"] = True
        return 0
    sig = _step_sig(mix)
    if sig != state["sig"]:
        # plan / rows moved since (a live race): start over
        state.update(sig = sig, pairs = [], mhz = [], w = [], yields = 0)
        stored = _step_stored(index, sig)
        if stored is not None:
            state["done"] = True
            return int(_step_publish(index, mix, sig, stored, logger, "stored") > 0)
    state["left"] = state.get("left", cut._STEP_PAIRS) - 1
    while True:
        with hold_device_off_capture(index) as safe:
            if not safe:
                state["left"] += 1
                return False
            with torch.cuda.device(index), _empty_cache_outside_capture():
                got = _step_pair(
                    index,
                    mix,
                    cutlass_first = len(state["pairs"]) % 2 == 0,
                    # ``defer.race_idle``: an idle-spell pair always gives way; else it ignores renders after a few tries
                    yields = defer.race_idle() or state.get("yields", 0) < cut._STEP_YIELDS,
                )
        if got == {}:
            state["yields"] = state.get("yields", 0) + 1
            state["left"] += 1
            return False
        state["yields"] = 0
        if got is None:
            # Back off instead of re-queueing every render; the race verdicts stand.
            state["done"] = True
            skips = _CUT_STEP_LOWMEM[index] = _CUT_STEP_LOWMEM.get(index, 0) + 1
            if skips == 1 and logger is not None:
                logger.info(
                    "diffusion.int8_gemm: sustained whole-step check on cuda:%d skipped: not enough free memory "
                    "for its operands; the race winners stand (tried again at most %d times this load)",
                    index,
                    _STEP_LOWMEM_TRIES - 1,
                )
            return 0
        c, t = got["cutlass"], got["triton"]
        state["pairs"].append((c["us"], t["us"]))
        state["mhz"].append((c.get("mhz"), t.get("mhz")))
        state["w"].append((c.get("w"), t.get("w")))
        # a reset dropped earlier pairs: queued units cannot finish, so this one takes the rest
        if cut._STEP_PAIRS - len(state["pairs"]) <= max(state["left"], 0):
            break
    if len(state["pairs"]) < cut._STEP_PAIRS:
        return 0
    state["done"] = True
    v = cut.step_verdict(state["pairs"])
    verdict = {
        "keep": v["keep"],
        "ratio": v["ratio"],
        "us": [[round(c_, 1), round(t_, 1)] for c_, t_ in state["pairs"]],
        "mhz": [list(p) for p in state["mhz"]],
        "w": [list(p) for p in state["w"]],
    }
    _step_store(index, mix, sig, verdict)
    return int(_step_publish(index, mix, sig, verdict, logger, "measured") > 0)


def _step_done(index: int, state: dict) -> int:
    state["done"] = True
    _CUT_STEP_QUEUED.pop(index, None)
    return 0


def _queue_step(
    index: int,
    logger: Any,
    owner: Any = None,
    retries: int = 0,
) -> bool:
    """After a render: apply a stored verdict, else queue ``_STEP_PAIRS`` idle-only units (``retries`` is unused)."""
    from functools import partial

    from . import diffusion_int8_cutlass as cut
    from . import diffusion_int8_cutlass_defer as defer

    if not cut.step_check_enabled() or index not in _CUT_MIX:
        return False
    _arm_step_watch(index, logger, owner if owner is not None else (defer.current_owner() or 0))
    if _CUT_STEP_QUEUED.get(index):
        return False
    retry = _CUT_STEP_LOWMEM.get(index, 0)
    if retry >= _STEP_LOWMEM_TRIES:
        return False  # never had room this load: the race verdicts stand, checked again next load
    mix = _step_mix(index)
    if not mix:
        return False
    sig = _step_sig(mix)
    stored = _step_stored(index, sig)
    if stored is not None:
        if _step_publish(index, mix, sig, stored, logger, "stored"):
            defer.request_refresh()
        return False
    _CUT_STEP_QUEUED[index] = True
    state = {"sig": None, "pairs": [], "mhz": [], "w": [], "done": False, "left": cut._STEP_PAIRS}
    defer.schedule(
        index,
        [partial(_step_unit, index, state, logger) for _ in range(cut._STEP_PAIRS)],
        None,  # its own log lines (``_step_publish``), not the race's shape tally
        before = partial(_defer_before, index),
        after = partial(_step_done, index, state),
        owner = owner if owner is not None else (defer.current_owner() or 0),
        # idle only: drained into a back-to-back render, its pairs held that render ~12 s (tester R11)
        drain = False,
    )
    if logger is not None and not retry:
        logger.info(
            "diffusion.int8_gemm: sustained whole-step check of the CUTLASS winners on cuda:%d runs after this "
            "image (%s=0 skips it)",
            index,
            cut.STEP_CHECK_ENV,
        )
    return True


def _step_after_plan(index: int, logger: Any) -> None:
    """A load whose plan came whole from the race cache: the stored whole-step vetoes now (before the first image),
    and the check of what the first image ran once it ends (``_queue_step``)."""
    from functools import partial

    from . import diffusion_int8_cutlass_defer as defer

    try:
        _step_apply(index, logger)
        _arm_step_watch(index, logger, defer.current_owner() or 0)
    except Exception:  # noqa: BLE001 - the race verdicts stand
        pass


def _arm_step_watch(index: int, logger: Any, owner: Any) -> None:
    """Once per load: after every render, a step that now runs a signature with no verdict this load (another
    resolution's cached buckets, a live race's tiles) gets its own check (``_queue_step``)."""
    from functools import partial

    from . import diffusion_int8_cutlass_defer as defer

    if _CUT_STEP_HOOK.get(index) is not None:
        return
    token = _CUT_STEP_HOOK[index] = object()

    def watch() -> None:
        if _CUT_STEP_HOOK.get(index) is not token:
            return  # a later load owns this card
        defer.after_render(watch, owner)
        try:
            mix = _step_mix(index)
            if mix and _step_sig(mix) != (_CUT_STEP.get(index) or {}).get("sig"):
                _queue_step(index, logger, owner)
        except Exception:  # noqa: BLE001 - the race verdicts stand
            pass

    defer.after_render(watch, owner)


_CUT_LIVE_LATER: dict = {}


def _live_race_later(index: Any, a: Any, w: Any, xs: Any, ws: Any, bias: Any) -> None:
    """Image load: a new row bucket races after the render, unless ``cut.decided_point`` decides it for the load."""
    from . import diffusion_int8_cutlass as cut

    m = int(a.shape[0])
    if m < cut._LARGE_M or m >= cut._HUGE_M:
        return
    later = _CUT_LIVE_LATER.get(index)
    key = _cut_key(w.shape[0], w.shape[1], xs.dtype, ws.dtype, bias is not None)
    entry = (_CUT_PLAN.get(index) or {}).get(key)
    b = cut.row_bucket(m)
    if later is None or not entry or b in entry or (key, b) in later["want"]:
        return
    point = cut.decided_point(m, entry)
    if point is not None:
        _inherit_later(index, later, key, b, point)
        return
    tried = _CUT_LIVE.get(index) or set()
    if (key, b) in tried or sum(1 for k_, _b in tried if k_ == key) >= cut._MAX_ROW_RACES:
        return
    if not cut.live_race_enabled():
        return
    later["want"].append((key, b))
    _hook_live_units(index, later)


def _hook_live_units(index: int, later: dict) -> None:
    if not later["hooked"]:
        from functools import partial

        from . import diffusion_int8_cutlass_defer as defer

        later["hooked"] = True
        defer.after_render(partial(_live_units, index), later["owner"])


def _inherit_later(index: int, later: dict, key: tuple, b: int, point: int) -> None:
    seen = later.setdefault("inherited", set())
    if (key, b) in seen:
        return
    seen.add((key, b))
    later.setdefault("inherit", []).append((key, b, point))
    _hook_live_units(index, later)


def _persist_inherited(index: int, items: list) -> None:
    """Cache each in-band bucket under its point's verdict, so the next load does not race it; never overwrites."""
    from . import diffusion_int8_cutlass as cut

    ckey = _CUT_CKEY.get(index)
    if not ckey or not cut.row_race_enabled():
        return
    table = _cut_cache_read()
    cached = table.get(ckey) if isinstance(table.get(ckey), dict) else {}
    plan = _CUT_PLAN.get(index) or {}
    changed = False
    for key, b, point in items:
        hit = cached.get(repr(key))
        if not isinstance(hit, dict) or str(point) not in hit or str(b) in hit:
            continue
        if hit[str(point)] == _CUT_SKIPPED:
            continue
        # a step veto unsets the point in the plan only: inherit just the tile it serves now, not the vetoed one
        entry = plan.get(key)
        if not entry or cut.slot(point, entry) is None or cut.slot(point, entry) != hit[str(point)]:
            continue
        hit[str(b)] = hit[str(point)]
        _CUT_INHERITED.setdefault(index, {}).setdefault((key, int(point)), set()).add(int(b))
        ikey = _inherit_cache_key(ckey)
        sources = table.pop(ikey, None)
        sources = sources if isinstance(sources, dict) else {}
        sources.setdefault(repr(key), {})[str(b)] = int(point)
        table[ikey] = sources
        changed = True
    if changed:
        table.pop(ckey, None)
        table[ckey] = cached
        _cut_cache_write(table)


def _unpersist_inherited(index: int, items: list) -> None:
    """Undo ``_persist_inherited`` for a step veto: the next load races those buckets rather than the vetoed tile."""
    ckey = _CUT_CKEY.get(index)
    if not ckey:
        return
    table = _cut_cache_read()
    cached = table.get(ckey) if isinstance(table.get(ckey), dict) else {}
    changed = False
    for key, b in items:
        hit = cached.get(repr(key))
        if isinstance(hit, dict) and hit.pop(str(b), None) is not None:
            changed = True
        _forget_inherited(table, ckey, repr(key), (b,))
    if changed:
        table.pop(ckey, None)
        table[ckey] = cached
        _cut_cache_write(table)


def _live_units(index: int) -> None:
    """Render end: persist the inherited verdicts, then queue one deferred race per new (shape, bucket)."""
    from functools import partial

    from . import diffusion_int8_cutlass_defer as defer

    later = _CUT_LIVE_LATER.get(index)
    if not later:
        return
    want, later["want"], later["hooked"] = list(later["want"]), [], False
    inherit, later["inherit"] = list(later.get("inherit") or []), []
    if inherit:
        try:
            _persist_inherited(index, inherit)
        except Exception:  # noqa: BLE001 - the next load races those buckets, as before
            pass
    if not want:
        return
    from . import diffusion_int8_cutlass as cut

    huge_idle = defer.huge_idle()
    groups = (
        (
            [w for w in want if w[1] != cut._RACE_M_HUGE],
            [w for w in want if w[1] == cut._RACE_M_HUGE],
        )
        if huge_idle
        else (want, [])
    )
    rows, huge = groups
    pace = _CUT_HUGE_PACE.get(index) or set()
    paced = (
        [w for w in huge if w[0] in pace] if defer.huge_later() and defer.huge_pace_after() else []
    )
    for drain, units, pace_after in (
        (True, rows, 0),
        (False, [w for w in huge if w not in paced], 0),
        (False, paced, defer.huge_pace_after()),
    ):
        if not units:
            continue
        defer.schedule(
            index,
            [partial(_live_unit, index, key, b) for key, b in units],
            later["logger"],
            before = partial(_defer_before, index),
            after = partial(_live_after, index, later["owner"], later["logger"]),
            owner = later["owner"],
            drain = drain,
            pace_after = pace_after,
        )


def _live_unit(index: int, key: tuple, b: int) -> Any:
    """One deferred live race: ``_live_row_race`` on random operands of ``key`` at ``b`` rows (as the load's race
    draws them), outside capture. False = a capture held it off (retried); 1 = a tile won (graphs re-record)."""
    from . import diffusion_int8_cutlass as cut
    from .diffusion_cuda_graph import hold_device_off_capture

    n, k = int(key[0]), int(key[1])
    if b == cut._RACE_M_HUGE:
        if key not in (_CUT_HUGE_UNSEEN.get(index) or {}):
            return 0
        import torch
        with hold_device_off_capture(index) as safe:
            if not safe:
                return False
            with torch.cuda.device(index), _empty_cache_outside_capture():
                return _huge_unit_run(index, key, n, k)
    entry = (_CUT_PLAN.get(index) or {}).get(key)
    if not entry or b in entry or (key, b) in (_CUT_LIVE.get(index) or set()):
        return 0

    with hold_device_off_capture(index) as safe:
        if not safe:
            return False
        return _live_unit_run(index, key, b, n, k)


def _live_unit_run(index: int, key: tuple, b: int, n: int, k: int) -> Any:
    import torch

    from . import diffusion_int8_cutlass as cut
    from . import diffusion_int8_cutlass_defer as defer

    with torch.cuda.device(index), _empty_cache_outside_capture():
        dev = torch.device("cuda", index)
        g = torch.Generator(device = dev).manual_seed(11)
        a = torch.randint(-127, 128, (b, k), generator = g, dtype = torch.int8, device = dev)
        w = torch.randint(-127, 128, (n, k), generator = g, dtype = torch.int8, device = dev)
        xs = (torch.rand(b, generator = g, device = dev) * 0.02 + 1e-4).to(
            getattr(torch, str(key[2]).rsplit(".", 1)[-1])
        )
        ws = (torch.rand(n, generator = g, device = dev) * 1e-3 + 1e-5).to(
            getattr(torch, str(key[3]).rsplit(".", 1)[-1])
        )
        bias = (
            (torch.randn(n, generator = g, device = dev) * 0.1).to(torch.bfloat16) if key[4] else None
        )
        stop = defer.unit_stop()
        with cut.race_stop(stop):
            _live_row_race(index, a, w, xs, ws, bias)
        del a, w, xs, ws, bias
    if stop is not None and stop.fired:
        # gave way to a render: nothing was recorded; the bucket races again in a later idle spell
        (_CUT_LIVE.get(index) or set()).discard((key, b))
        return False
    if (key, b) not in (_CUT_LIVE.get(index) or set()):
        return False  # a capture was recording: the race did not start
    if ((_CUT_PLAN.get(index) or {}).get(key) or {}).get(b) is not None:
        return 1
    # a loss still moves this bucket off the nearest slot the render captured: graphs re-record on Triton
    defer.request_refresh()
    return 0


def _huge_later(index: Any, w: Any, xs: Any, ws: Any, bias: Any) -> None:
    key = _cut_key(w.shape[0], w.shape[1], xs.dtype, ws.dtype, bias is not None)
    _huge_ask(index, key)


def _stored_rows(index: Any, key: tuple) -> Any:
    try:
        ckey = _CUT_CKEY.get(index)
        rows = _cut_cache_read().get(_rows_cache_key(ckey)) if ckey else None
        return rows.get(repr(key)) if isinstance(rows, dict) else None
    except Exception:  # noqa: BLE001
        return None


def _huge_ask(index: Any, key: tuple) -> None:
    """Queue the idle-spell 16384-row race of ``key`` (its point unseen this load) after the next render, once."""
    from . import diffusion_int8_cutlass as cut

    if key not in (_CUT_HUGE_UNSEEN.get(index) or {}):
        return
    later = _CUT_LIVE_LATER.get(index)
    # asked once per load; a load after an unload that dropped the race asks again
    asked = later.setdefault("huge", set()) if later is not None else _CUT_HUGE_SEEN.get(index, ())
    if key in asked:
        return
    _CUT_HUGE_SEEN.setdefault(index, set()).add(key)
    _note_rows(index, key, cut._RACE_M_HUGE)
    if later is None:
        return
    asked.add(key)
    later["want"].append((key, cut._RACE_M_HUGE))
    from . import diffusion_int8_cutlass_defer as defer

    if defer.rendering():
        _hook_live_units(index, later)
    else:
        # no render under way: queue now, or the pause after the request goes unused
        _live_units(index)


def _huge_unit_run(index: int, key: tuple, n: int, k: int) -> Any:
    """The deferred 16384-row race: 1 if a tile won (graphs re-record), else 0 (today's path keeps 8192+ rows)."""
    import torch

    from . import diffusion_int8_cutlass as cut

    m = cut._RACE_M_HUGE
    entry = (_CUT_HUGE_UNSEEN.get(index) or {}).pop(key, None)
    if entry is None:
        return 0
    _CUT_LIVE.setdefault(index, set()).add((key, m))
    dev = torch.device("cuda", index)
    if not _huge_race_fits(dev, m, n, k):
        # no room: back to unseen, so a later load races it
        _CUT_HUGE_UNSEEN.setdefault(index, {})[key] = entry
        return 0
    fam = _CUT_FAMILY.get(index) or cut.family(torch.cuda.get_device_capability(index))
    act = cut.out_dtype_for(fam)
    # drawn on the card: a CPU draw of an 18432 x 3072 weight took ~0.3 s, before the race's first stop check
    on = dev if torch.cuda.is_available() else torch.device("cpu")
    g = torch.Generator(device = on).manual_seed(11)
    w = torch.randint(-127, 128, (n, k), generator = g, dtype = torch.int8, device = on).to(dev)
    ws_dt = getattr(torch, str(key[3]).rsplit(".", 1)[-1])
    wsr = (torch.rand(n, generator = g, device = on) * 1e-3 + 1e-5).to(ws_dt).to(dev)
    br = (torch.randn(n, generator = g, device = on) * 0.1).to(act).to(dev) if key[4] else None
    xs_dt = getattr(torch, str(key[2]).rsplit(".", 1)[-1])
    if _CUT_TRITON_ON.get(index):
        today = lambda a, w_, x_, s_, b_: _launch_or_ref(index, a, w_, x_, s_, b_)  # noqa: E731
    else:
        today = None
    from . import diffusion_int8_cutlass_defer as defer

    stop = defer.huge_unit_should_yield if defer.huge_idle() else None
    r: Optional[dict] = None
    try:
        with cut.race_stop(stop):
            r = cut.race(index, w, wsr, br, xs_dt, today, m)
    except cut.RaceYield:
        r = None
    finally:
        del w, wsr, br
        # outside capture: frees the race's operands
        torch.cuda.synchronize(dev)
        torch.cuda.empty_cache()
    if r is None:
        _CUT_HUGE_UNSEEN.setdefault(index, {})[key] = entry
        live = _CUT_LIVE.get(index)
        if live is not None:
            live.discard((key, m))
        return False
    if not r.get("us"):
        return 0
    if index in _CUT_HUGE_VETO and _CUT_HUGE_VETO[index] == (_CUT_LIVE_LATER.get(index) or {}).get(
        "owner"
    ):
        return 0
    if cut.mode() == "force":
        best = min((t for t in r["us"] if t.isdigit()), key = lambda t: r["us"][t], default = None)
        r["tile"] = int(best) if best is not None else None
    skey = repr(key)
    _CUT_RACES.setdefault(index, {}).setdefault(skey, {})[m] = r
    # the live plan, not the snapshot: later verdicts and step vetoes must stand
    cur = (_CUT_PLAN.get(index) or {}).get(key)
    entry = dict(cur) if cur is not None else {p: None for p in entry}
    entry[m] = r["tile"]
    if any(t is not None for t in entry.values()):
        _CUT_PLAN.setdefault(index, {})[key] = entry
    ckey = _CUT_CKEY.get(index)
    if ckey:
        table = _cut_cache_read()
        cached = table.get(ckey) if isinstance(table.get(ckey), dict) else {}
        hit = cached.get(skey) if isinstance(cached.get(skey), dict) else {}
        hit[str(m)] = r["tile"]
        cached[skey] = hit
        table.pop(ckey, None)
        table[ckey] = cached
        _cut_cache_write(table)
    return 1 if r["tile"] is not None else 0


def _live_after(index: int, owner: Any, logger: Any) -> int:
    """After the deferred live races: the stored whole-step vetoes, then the step check of what they published."""
    try:
        _step_apply(index, logger)
        _queue_step(index, logger, owner)
    except Exception:  # noqa: BLE001 - the race verdicts stand
        pass
    return 0


def _defer_after_then_step(index: int, owner: Any, logger: Any) -> int:
    """The deferred race's finalizer (``_defer_after``), then the whole-step check of what it published."""
    won = _defer_after(index, owner)
    try:
        _step_apply(index, logger)
        _queue_step(index, logger, owner)
    except Exception:  # noqa: BLE001 - the race verdicts stand
        pass
    return won


def _defer_note_rows(index: Any, a: Any, w: Any, xs: Any, ws: Any, bias: Any) -> None:
    """Record a deferred shape's large-call rows, so the race times the real count (4176 for a 1024^2 FLUX.3 joint call)."""
    from . import diffusion_int8_cutlass as cut

    m = int(a.shape[0])
    if m < cut._LARGE_M and not _CUT_ROWS_PENDING.get(index):
        return
    key = _cut_key(w.shape[0], w.shape[1], xs.dtype, ws.dtype, bias is not None)
    if key in (_CUT_DEFER_KEYS.get(index) or ()):
        if m >= cut._HUGE_M:
            _CUT_HUGE_SEEN.setdefault(index, set()).add(key)
        _note_rows(index, key, m)


def _defer_before(index: int) -> bool:
    """Ahead of the deferred race: write the row buckets the first image recorded (a capture held them back)."""
    if _CUT_ROWS.get(index):
        _CUT_ROWS_PENDING[index] = True
        _note_rows(index, None, 0)
    return True


def _defer_unit(index: int, module: Any, rec: tuple, key: Any, logger: Any) -> Any:
    """1 = a tile won (graphs re-record), 0 = lost, False = a capture held it off or it gave way to a render (retried).

    Under ``defer.race_idle`` the race stops at its next timing check once a render begins (``defer.unit_stop``):
    ``_cutlass_plan`` then publishes and stores nothing for the shape, and the shape is put back as it was queued. A
    race point that would start its sustained timings when no render may wait for them (``defer.unit_stop().price``)
    stops the same way, keeping the points it finished."""
    import torch

    from . import diffusion_int8_cutlass as cut
    from . import diffusion_int8_cutlass_defer as defer
    from .diffusion_cuda_graph import hold_device_off_capture

    stop = defer.unit_stop()
    with hold_device_off_capture(index) as safe:
        if not safe:
            return False
        races = _CUT_RACES.get(index)
        races = dict(races) if races is not None else None
        unseen = (_CUT_HUGE_UNSEEN.get(index) or {}).get(key)
        gate = _HUGE_GATE.set(True)
        try:
            with (
                torch.cuda.device(index),
                _empty_cache_outside_capture(),
                cut.race_stop(stop),
                cut.race_price(stop.price if stop is not None else None),
                cut.quick_scope(),
            ):
                plan = _cutlass_plan(
                    index,
                    [(module, rec)],
                    bool(_CUT_TRITON_ON.get(index)),
                    _QuietOnYield(logger, stop)
                    if stop is not None and logger is not None
                    else logger,
                )
        finally:
            _HUGE_GATE.reset(gate)
        if stop is not None and stop.fired:
            (_CUT_DONE.get(index) or set()).discard(key)
            if races is None:
                _CUT_RACES.pop(index, None)
            else:
                _CUT_RACES[index] = races
            if unseen is not None:
                _CUT_HUGE_UNSEEN.setdefault(index, {})[key] = unseen
            return False
    if key in (_CUT_HUGE_UNSEEN.get(index) or {}) and _huge_main_races(
        index, key, _stored_rows(index, key)
    ):
        # later renders may replay CUDA graphs and never call ``_huge_later``: ask now; main's eager race would take it, so it paces
        _CUT_HUGE_PACE.setdefault(index, set()).add(key)
        _huge_ask(index, key)
    return 1 if key in plan else 0


class _QuietOnYield:
    """``_cutlass_plan``'s logger for a deferred unit: a race that gave way to a render is not a failed race."""

    def __init__(self, logger: Any, stop: Any) -> None:
        self._logger, self._stop = logger, stop

    def info(self, *args: Any, **kwargs: Any) -> None:
        if not self._stop.fired:
            self._logger.info(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._logger, name)


@contextlib.contextmanager
def _empty_cache_outside_capture():
    """``empty_cache`` runs only when no graph records anywhere; editing ``_cutlass_plan`` invalidates stored verdicts."""
    import torch

    from .diffusion_cuda_graph import device_held_here, run_if_capture_idle

    real = torch.cuda.empty_cache

    def empty_cache() -> None:
        if not device_held_here():
            return real()
        try:
            run_if_capture_idle(real)
        except Exception:  # noqa: BLE001 - memory hand-back is best effort
            pass

    torch.cuda.empty_cache = empty_cache
    try:
        yield
    finally:
        if torch.cuda.empty_cache is empty_cache:
            torch.cuda.empty_cache = real


def _render_verdict(index: int, logger: Any, keep: bool, triton_s: float, cutlass_s: float) -> None:
    """``defer.verify``'s verdict: renders on the eager race's winners ran ``cutlass_s`` against ``triton_s`` on the
    Triton kernel (fastest render of each side). Not slower: kept, and the CUDA graphs record once more on them. Slower:
    every CUTLASS entry of the plan goes back to the Triton kernel, the large-row ones stored as a step veto
    (``_step_apply`` re-applies it to a later load that serves those tiles)."""
    from . import diffusion_int8_cutlass_defer as defer

    if keep:
        if logger is not None:
            logger.info(
                "diffusion.int8_gemm: renders on cuda:%d keep the CUTLASS race's winners (%.3f s per render vs "
                "%.3f s on the Triton kernel)",
                index,
                cutlass_s,
                triton_s,
            )
        # record them once more: graphs recorded at the render that switched to them ran 0.550 s per render on an
        # A100 (FLUX.2 klein 4B INT8), recorded again after the check 0.535 s, as main's (which switch later)
        defer.request_refresh()
        return
    # slower on the winners: no 16384-row race of this load publishes more (one in flight included)
    _CUT_HUGE_UNSEEN.pop(index, None)
    _CUT_HUGE_PACE.pop(index, None)
    _CUT_HUGE_VETO[index] = (_CUT_LIVE_LATER.get(index) or {}).get("owner")
    plan = _CUT_PLAN.get(index) or {}
    losers = [
        (k_, b) for k_, entry in plan.items() for b, tile in entry.items() if tile is not None
    ]
    if not losers:
        return
    try:
        mix = _step_mix(index)
        place = _CUT_PLACE.get(index)
        # a load that never noted its placement: the veto holds for this load only
        if mix and place is not None:
            sig = _step_sig(mix)
            verdict = {
                "keep": False,
                "ratio": round(cutlass_s / triton_s, 4) if triton_s else None,
                "us": [],
                "mhz": [],
                "w": [],
                "render_s": [round(cutlass_s, 4), round(triton_s, 4)],
                "rc": _render_digest(),
                # whole renders: the verdict of this placement only (``_verdict_holds``)
                "place": place,
            }
            _step_store(index, mix, _render_sig(sig, place), verdict)
            _CUT_STEP[index] = dict(verdict, sig = sig, how = "render check")
    except Exception:  # noqa: BLE001 - the plan still goes back below
        pass
    _step_back(index, losers)
    defer.request_refresh()
    if logger is not None:
        logger.info(
            "diffusion.int8_gemm: %d weight shape(s) on cuda:%d go back to the Triton kernel: renders on the CUTLASS "
            "race's winners ran %.3f s against %.3f s on Triton (%s=0 keeps them)",
            len({k_ for k_, _ in losers}),
            index,
            cutlass_s,
            triton_s,
            defer.RENDER_CHECK_ENV,
        )


def _defer_after(index: int, owner: Any = None) -> int:
    """Once the owner's deferred shapes are done: drop their keys (not another load's), return how many won."""
    keys = _CUT_DEFER_KEYS.get(index) or {}
    mine = [k_ for k_, o in list(keys.items()) if owner is None or o == owner]
    for k_ in mine:
        keys.pop(k_, None)
    if not keys:
        _CUT_DEFER_KEYS.pop(index, None)
    plan = _CUT_PLAN.get(index) or {}
    return sum(1 for k_ in mine if k_ in plan)


def deferred_race_status() -> dict:
    """The deferred CUTLASS race: state none / pending / running / done / cancelled, wall times, shape counts."""
    from . import diffusion_int8_cutlass_defer as defer
    return defer.status()


def cancel_deferred_race(owner: Any = None) -> None:
    """Unload / a new load (``owner`` None): drop every queued shape; a failed load: only the shapes its own arm queued.
    They race again on the next load that needs them. Returns once a unit or finalizer of theirs in flight ended."""
    from . import diffusion_int8_cutlass_defer as defer

    defer.cancel(owner = owner)
    try:
        from . import diffusion_int8_cutlass as cut
        cut.native_cancel(owner)  # the sm75 native tile race's queued shapes
    except Exception:  # noqa: BLE001 - teardown is best effort
        pass
    if owner is None:
        _CUT_DEFER_KEYS.clear()
        _NOTED_PLACE.clear()
        _NOTED_OWNER.clear()
        return
    if _NOTED_OWNER.get("owner", None) == owner:
        # the load that noted the placement failed or was cancelled: the next load notes its own
        _NOTED_PLACE.clear()
        _NOTED_OWNER.clear()
    for index in list(_CUT_DEFER_KEYS):
        _defer_after(index, owner)


def cutlass_call_count() -> int:
    from . import diffusion_int8_cutlass as cut
    return cut._CALLS[0]


def _run16(a: Any, w: Any, xs: Any, ws: Any, bias: Any) -> Any:
    """fp16 op body (sm75 family): the race winner, else torchao's fp16 epilogue after cuBLAS."""
    import torch

    from . import diffusion_int8_cutlass as cut

    _CALLS[0] += 1
    a = a if a.stride(-1) == 1 else a.contiguous()
    index = a.device.index
    tile = _cutlass_tile(index, a, w, xs, ws, bias, torch.float16)
    if tile is not None:
        try:
            return cut.launch(a, w, xs, ws, bias, _CUT_FAMILY[index], tile, torch.float16)
        except Exception as exc:  # noqa: BLE001
            if _is_oom(exc):
                raise  # the reference needs more memory too: keep the plan, as _run does
            _CUT_PLAN.pop(index, None)
    return cut.reference(a, w, xs, ws, bias, torch.float16)


@lru_cache(maxsize = 1)
def _op16() -> Any:
    """``unsloth_studio::int8_mm_dequant_f16`` (opaque to Inductor), or None."""
    try:
        import torch
    except Exception:  # noqa: BLE001
        return None
    ns = getattr(torch.ops, _OP_NAMESPACE, None)
    if ns is not None and hasattr(ns, _OP16_NAME):
        return getattr(ns, _OP16_NAME)
    custom_op = getattr(getattr(torch, "library", None), "custom_op", None)
    if custom_op is None:
        return None
    try:

        @custom_op(
            f"{_OP_NAMESPACE}::{_OP16_NAME}",
            mutates_args = (),
            schema = "(Tensor a, Tensor w, Tensor xs, Tensor ws, Tensor? bias) -> Tensor",
        )
        def _int8_mm_dequant_f16(a, w, xs, ws, bias):
            return _run16(a, w, xs, ws, bias)

        @_int8_mm_dequant_f16.register_fake
        def _(a, w, xs, ws, bias):
            return a.new_empty((a.shape[0], w.shape[0]), dtype = torch.float16)
    except Exception:  # noqa: BLE001
        return None
    return getattr(torch.ops, _OP_NAMESPACE).int8_mm_dequant_f16


def _linear_forward_f16(self: Any, x: Any, rec: tuple) -> Any:
    """sm75 fp16 forward via the prebuilt kernel, bit for bit the stock forward."""
    import torch

    kind, group, _rotq, weight, _fused = rec
    if self.weight is not weight or _OP16_HANDLE is None:
        return type(self).forward(self, x)
    wq, ws = _payload(kind, weight)
    if wq.device != x.device or x.numel() < _MIN_ROWS * x.shape[-1]:
        return type(self).forward(self, x)
    lead = x.shape[:-1]
    if group is not None:
        from .diffusion_convrot import build_convrot_hadamard, rotate_convrot_activation
        x = rotate_convrot_activation(
            x, build_convrot_hadamard(group, device = x.device, dtype = x.dtype), group
        )
    from .diffusion_int8_fused import _act_quant

    xq, xs = _act_quant(x.reshape(-1, x.shape[-1]), weight)
    y = _OP16_HANDLE(xq, wq, xs.reshape(-1), ws, self.bias)
    return y.reshape(*lead, y.shape[-1])


_OP16_HANDLE: Any = None


@lru_cache(maxsize = 1)
def _op() -> Any:
    """``unsloth_studio::int8_mm_dequant`` (opaque to Inductor; no host sync, allocation only), or None."""
    try:
        import torch
    except Exception:  # noqa: BLE001
        return None
    ns = getattr(torch.ops, _OP_NAMESPACE, None)
    if ns is not None and hasattr(ns, _OP_NAME):
        return getattr(ns, _OP_NAME)
    custom_op = getattr(getattr(torch, "library", None), "custom_op", None)
    if custom_op is None:  # torch < 2.4
        return None
    try:

        @custom_op(
            f"{_OP_NAMESPACE}::{_OP_NAME}",
            mutates_args = (),
            schema = "(Tensor a, Tensor w, Tensor xs, Tensor ws, Tensor? bias) -> Tensor",
        )
        def _int8_mm_dequant(a, w, xs, ws, bias):
            return _run(a, w, xs, ws, bias)

        @_int8_mm_dequant.register_fake
        def _(a, w, xs, ws, bias):
            return a.new_empty((a.shape[0], w.shape[0]), dtype = torch.bfloat16)
    except Exception:  # noqa: BLE001 - a registration failure keeps the stock path
        return None
    return getattr(torch.ops, _OP_NAMESPACE).int8_mm_dequant


def shape_tiles(capability: Optional[tuple]) -> tuple:
    """This arch's per-shape rules, or () (``UNSLOTH_DIFFUSION_INT8_GEMM_TILES=0``, unmeasured arch)."""
    if capability is None or not tiles_enabled():
        return ()
    return tuple(_SHAPE_TILES.get((int(capability[0]), int(capability[1])), ()))


def _tma_probe(index: int, capability: tuple) -> Optional[tuple]:
    """This arch's TMA tile when its kernel matches the eager epilogue bit for bit (``_probe``), else None."""
    tma = tma_config(capability)
    try:
        ok = (
            tma is not None
            and _tensor_descriptor() is not None
            and _stored_probe(index, f"tma|{_cfg_key(tma)}", lambda: _probe(index, tma, tma = True))
        )
    except Exception:  # noqa: BLE001 - pointer loads stay
        ok = False
    return tma if ok else None


def device_config(index: int) -> Optional[tuple]:
    """Probed once per device (arch gate, Triton, op registration, bit-exact match with the eager
    torchao epilogue); None keeps the stock path, a failing per-shape tile falls back to the
    default, and unlisted archs re-read unlisted_config per call."""
    if index in _UNLISTED_CARDS:
        return unlisted_config(index)
    if index in _DEVICE_CFG:
        return _DEVICE_CFG[index]
    _DEVICE_TMA.pop(index, None)
    cfg = None
    rules: tuple = ()
    try:
        import torch
        if (
            torch.cuda.is_available()
            and not is_rocm_torch(torch)
            and _triton_version_ok()
            and _kernels() is not None
            and _op() is not None
        ):
            cap = torch.cuda.get_device_capability(index)
            if unlisted_arch(cap):
                _UNLISTED_CARDS.add(index)
                return unlisted_config(index)
            want = arch_config(cap)
            stored = _stored_cfg(index, cap, want) if want is not None else None
            if stored is not None:
                cfg, ok = stored
            else:
                ooms = _PROBE_OOMS[0]
                for cand in (want, _FALLBACK_CONFIG) if want is not None else ():
                    if cand is not None and _settled_probe(index, cand):
                        cfg = cand
                        break
                ok = {}
                if cfg is not None:
                    for rule in shape_tiles(cap):
                        tile = rule[4]
                        if tile not in ok:
                            ok[tile] = tile == cfg or _settled_probe(index, tile)
                    _store_cfg(index, cap, want, cfg, ok, ooms)
            if cfg is not None:
                rules = tuple(rule for rule in shape_tiles(cap) if ok[rule[4]])
                tma = _tma_probe(index, cap)
                if tma is not None:
                    _DEVICE_TMA[index] = tma
    except Exception:  # noqa: BLE001
        cfg = None
    _DEVICE_TILES[index] = rules if cfg is not None else ()
    _DEVICE_CFG[index] = cfg
    return cfg


_UNLISTED_CARDS: set = set()
_UNLISTED_PROBE: dict = {}
_UNLISTED_OK: dict = {}
# (index, mode, tile) -> the latency check completed (or was stored) and the Triton GEMM lost it
_UNLISTED_LOST: dict = {}
_UNLISTED_KEY: dict = {}  # index -> the key of the latest unlisted_config decision
_UNLISTED_TIMING: dict = {}
# (M, N, K): Qwen-Image-2.1 attention projection, MLP in, MLP down
_UNLISTED_LATENCY_SHAPES = ((2048, 4096, 4096), (2048, 12288, 4096), (2048, 4096, 12288))
# Hold per tile (then as long timed): long enough for a power-capped part (L4: 72 W) to settle its clock.
_UNLISTED_RACE_SHAPES = tuple((4096, n, k) for _m, n, k in _UNLISTED_LATENCY_SHAPES)
_RACE_HOLD_S = 0.3


def _unlisted_latency(index: int, cfg: tuple) -> dict:
    """{"fused": us, "stock": us} summed over ``_UNLISTED_LATENCY_SHAPES``, each arm captured in a CUDA graph and
    replayed, best of seven interleaved rounds. Stock = cuBLAS ``_int_mm``; its epilogue fuses into the consumer, so
    each arm ends in one read of its output (int32 for stock, bf16 here) standing in for that consumer."""
    return _graph_latency(
        index,
        {
            "fused": lambda a, w, xs, ws: _launch(a, w, xs, ws, None, cfg).amax(),
            "stock": lambda a, w, xs, ws: _int_mm_stock(a, w).amax(),
        },
    )


def _int_mm_stock(a: Any, w: Any) -> Any:
    import torch
    return torch._int_mm(a, w.t())


def _unlisted_race(index: int, cfgs: tuple) -> dict:
    """{tile: us}, each held under load: a power-capped part clocks down under a tile that draws more, so a short
    burst would rank tiles by boost-clock speed, not render speed."""
    fns = {}
    for cfg in cfgs:
        fns[cfg] = lambda a, w, xs, ws, cfg = cfg: _launch(a, w, xs, ws, None, cfg).amax()
    return _graph_latency(index, fns, _UNLISTED_RACE_SHAPES, hold_s = _RACE_HOLD_S)


def random_int8(rows: int, cols: int, g: Any) -> Any:
    import torch

    from .diffusion_triton_build import stop_point

    parts, step = [], max(1, (8 << 20) // cols)
    for at in range(0, rows, step):
        stop_point()
        shape = (min(step, rows - at), cols)
        parts.append(torch.randint(-127, 128, shape, generator = g, dtype = torch.int8))
    return torch.cat(parts)


def _graph_latency(
    index: int,
    fns: dict,
    shapes: tuple = _UNLISTED_LATENCY_SHAPES,
    hold_s: float = 0.0,
) -> dict:
    """{name: us} per CUDA-graph arm: best of seven interleaved rounds, or held ``hold_s`` then timed ``hold_s``."""
    import torch
    from .diffusion_cuda_graph import _capturing, card_graph, synchronize_outside_capture
    from .diffusion_triton_build import stop_point

    dev = torch.device("cuda", index)
    g = torch.Generator(device = "cpu").manual_seed(5)
    ops = []
    for m, n, k in shapes:
        a, w = random_int8(m, k, g).to(dev), random_int8(n, k, g).to(dev)
        xs = torch.full((m,), 1e-3, device = dev, dtype = torch.bfloat16)
        ws = torch.full((n,), 1e-3, device = dev, dtype = torch.bfloat16)
        ops.append((a, w, xs, ws))
    reps = 2
    graphs = {}
    with torch.cuda.device(dev):
        side = torch.cuda.Stream(dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):
            for fn in fns.values():
                for op in ops:
                    stop_point()
                    fn(*op)  # compile / autotune outside the capture
        torch.cuda.current_stream(dev).wait_stream(side)
        synchronize_outside_capture(dev)
        for name, fn in fns.items():
            stop_point()
            graph = torch.cuda.CUDAGraph()
            # This card's own capture stream: a bare torch.cuda.graph on a second card records an empty graph.
            with _capturing(index), card_graph(graph, index):
                for _ in range(reps):
                    for op in ops:
                        fn(*op)
            graphs[name] = graph
        for graph in graphs.values():
            graph.replay()
        synchronize_outside_capture(dev)
        start, end = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
        best = {name: float("inf") for name in graphs}
        if hold_s > 0:
            for name, graph in graphs.items():
                best[name] = _held_us(graph, hold_s, start, end) / reps
            del graphs
            return best
        for _ in range(7):
            stop_point()
            for name, graph in graphs.items():
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                best[name] = min(best[name], start.elapsed_time(end) * 1000.0 / reps)
        del graphs
    return best


def _held_us(graph: Any, hold_s: float, start: Any, end: Any) -> float:
    """us per replay of ``graph`` after ``hold_s`` of back-to-back replays, averaged over ``hold_s`` more."""
    import time

    from .diffusion_triton_build import stop_point

    t0 = time.perf_counter()
    while time.perf_counter() - t0 < hold_s:
        graph.replay()
        end.record()
        end.synchronize()
        stop_point()
    n = 0
    start.record()
    t0 = time.perf_counter()
    while n == 0 or time.perf_counter() - t0 < hold_s:
        graph.replay()
        n += 1
        if n % 2 == 0:
            end.record()
            end.synchronize()
            stop_point()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 1000.0 / n


def _cutlass_settled(index: int, probe: bool = True) -> Optional[tuple]:
    try:
        import torch

        from . import diffusion_int8_cutlass as cut

        if not cutlass_wanted(torch.cuda.get_device_capability(index)):
            return None
        return cut.settled_tiles(index) if probe else cut.settles(index)
    except Exception:  # noqa: BLE001 - it races
        return None


def native_config(index: int) -> Optional[tuple]:
    """``device_config`` for a kernel that never reaches the CUTLASS plan (``diffusion_native_w8a8_cuda``): a settled
    card's Triton tile still has to win its race and its latency check there."""
    cfg = device_config(index)
    if cfg is None or index not in _CUT_SETTLED:
        return cfg
    return unlisted_config(index, settled = False)


def unlisted_config(index: int, settled: bool = True) -> Optional[tuple]:
    """Unlisted sm80+ card: the race winner if the fallback passed the probe and the winner the latency check, else
    None. Force skips race and check and runs the fallback. Outside any trace / capture. ``settled`` False: the raced
    decision of a settled card, leaving the card's own tile as it is."""
    import torch

    mode = unlisted_mode()
    cfg = None
    if settled:
        _UNLISTED_KEY.pop(index, None)
    try:
        if unlisted_wanted(torch.cuda.get_device_capability(index), mode):
            if index not in _UNLISTED_PROBE:
                _UNLISTED_PROBE[index] = _stored_probe(
                    index,
                    f"unlisted|{_cfg_key(_FALLBACK_CONFIG)}",
                    lambda: _probe(index, _FALLBACK_CONFIG),
                )
            pair = _cutlass_settled(index) if settled and mode != "force" else None
            if _UNLISTED_PROBE[index] and pair is not None:
                cfg = _FALLBACK_CONFIG  # CUTLASS serves every shape it takes: no tile race, no latency check
                _CUT_FAMILY[index] = 80
                _CUT_PLAN.setdefault(index, {})
                _CUT_SETTLED[index] = pair
            elif _UNLISTED_PROBE[index]:
                tile = _FALLBACK_CONFIG if mode == "force" else _unlisted_tile(index)
                key = (index, mode, tile)
                if key not in _UNLISTED_OK:
                    ok = True
                    lost = False
                    if mode != "force":
                        slot = f"latency|{_cfg_key(tile)}"
                        stored = _stored_latency(index, slot)
                        if stored is not None:
                            ok, timing = stored
                            _UNLISTED_TIMING[index] = dict(timing)
                            lost = _lost_check(ok, timing)
                        else:
                            try:
                                timing = _unlisted_latency(index, tile)
                                _UNLISTED_TIMING[index] = {
                                    k: round(v, 1) for k, v in timing.items()
                                }
                                ok = timing["fused"] <= timing["stock"]
                                lost = _lost_check(ok, timing)
                                if _latency_clear(timing):
                                    _store_latency(index, slot, ok, _UNLISTED_TIMING[index])
                            except Exception:  # noqa: BLE001
                                ok = False
                        if index in _UNLISTED_TIMING:
                            _UNLISTED_TIMING[index].update(_UNLISTED_RACE.get(index) or {})
                    _UNLISTED_OK[key] = ok
                    _UNLISTED_LOST[key] = lost
                if settled:
                    _UNLISTED_KEY[index] = key
                cfg = tile if _UNLISTED_OK[key] else None
    except Exception:  # noqa: BLE001
        cfg = None
    if not settled:
        return cfg
    _DEVICE_TILES[index] = ()
    _DEVICE_CFG[index] = cfg
    return cfg


_UNLISTED_TILE: dict = {}
_UNLISTED_RACE: dict = {}  # index -> {"tile": kept tile, "race": {tile: us}} for the log
_RACE_CACHE_NAME = "diffusion_int8_tile_race.json"
_RACE_CACHE_MAX = 16


def race_enabled() -> bool:
    raw = (os.environ.get(INT8_GEMM_RACE_ENV) or "").strip().lower()
    return raw not in ("0", "off", "false", "no")


def _race_cache_file() -> Optional[Any]:
    try:
        from pathlib import Path
        from utils.paths.storage_roots import cache_root
        return Path(cache_root()) / _RACE_CACHE_NAME
    except Exception:  # noqa: BLE001 - no resolvable root: race every process
        return None


def _race_key(index: int) -> Optional[str]:
    """Card, toolchain and this file's source: any change re-races."""
    try:
        import hashlib
        import torch
        import triton as _triton

        src = hashlib.sha256(open(__file__, "rb").read()).hexdigest()[:16]
        cap = torch.cuda.get_device_capability(index)
        return "|".join(
            (
                torch.cuda.get_device_name(index),
                f"{cap[0]}.{cap[1]}",
                torch.__version__,
                str(torch.version.cuda),
                _triton.__version__,
                src,
            )
        )
    except Exception:  # noqa: BLE001
        return None


def _race_cache_load(key: Optional[str]) -> Optional[tuple]:
    path = _race_cache_file() if key else None
    try:
        import json
        tile = (
            json.loads(path.read_text(encoding = "utf-8")).get(key)
            if path is not None and path.is_file()
            else None
        )
    except Exception:  # noqa: BLE001 - unreadable or corrupt: a miss
        return None
    tile = tuple(tile) if isinstance(tile, list) else None
    return tile if tile == _FALLBACK_CONFIG or tile in _UNLISTED_RACE_TILES else None


def _race_cache_store(key: Optional[str], tile: tuple) -> None:
    path = _race_cache_file() if key else None
    if path is None:
        return
    try:
        import json

        try:
            table = json.loads(path.read_text(encoding = "utf-8")) if path.is_file() else {}
        except Exception:  # noqa: BLE001
            table = {}
        table = {k: v for k, v in table.items() if k != key and isinstance(v, list)}
        table = dict(list(table.items())[-(_RACE_CACHE_MAX - 1) :])
        table[key] = list(tile)
        path.parent.mkdir(parents = True, exist_ok = True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(table), encoding = "utf-8")
        os.replace(tmp, path)
    except Exception:  # noqa: BLE001 - persistence is best-effort
        pass


def _unlisted_tile(index: int) -> tuple:
    """Once per device: fastest probe-passing tile vs the fallback (ties keep the fallback), persisted per card and
    toolchain. Any failure, or UNSLOTH_DIFFUSION_INT8_GEMM_RACE=0, keeps the fallback."""
    if (
        not race_enabled()
    ):  # read per load, ahead of the kept winner, so the switch acts between loads
        return _FALLBACK_CONFIG
    if index not in _UNLISTED_TILE:
        best = _FALLBACK_CONFIG
        try:
            key = _race_key(index) if race_enabled() else None
            cached = _race_cache_load(key)
            if cached is not None and (cached == _FALLBACK_CONFIG or _probe(index, cached)):
                best = cached
                _UNLISTED_RACE[index] = {"tile": best}
            elif race_enabled():
                ooms = _PROBE_OOMS[0]
                cands = tuple(
                    t for t in _UNLISTED_RACE_TILES if t != _FALLBACK_CONFIG and _probe(index, t)
                )
                if cands:
                    timing = _unlisted_race(index, (_FALLBACK_CONFIG,) + cands)
                    for tile in cands:
                        if timing[tile] < timing[best]:
                            best = tile
                    _UNLISTED_RACE[index] = {
                        "tile": best,
                        "race": {t: round(us, 1) for t, us in timing.items()},
                    }
                    # a tile that ran out of memory never raced: no verdict to keep
                    if _PROBE_OOMS[0] == ooms:
                        _race_cache_store(key, best)
        except Exception:  # noqa: BLE001 - the fallback stays
            best = _FALLBACK_CONFIG
        _UNLISTED_TILE[index] = best
    return _UNLISTED_TILE[index]


# (M, N, K, bias, fp32 scales). Ragged N / K stay on 16: an off-16 probe compiles the spilling variant (see ``_aligned``).
_PROBE_SHAPES = (
    (257, 384, 512, False, False),
    (33, 208, 144, True, True),
    (300, 528, 1040, True, False),
)


def _probe(
    index: int,
    cfg: tuple,
    tma: bool = False,
) -> bool:
    import torch

    from .diffusion_triton_build import stop_point

    launch = _launch_tma if tma else _launch
    dev = torch.device("cuda", index)
    g = torch.Generator(device = "cpu").manual_seed(0)
    try:
        for m, n, k, bias, xs32 in _PROBE_SHAPES:
            stop_point()
            a = torch.randint(-127, 128, (m, k), generator = g, dtype = torch.int8).to(dev)
            w = torch.randint(-127, 128, (n, k), generator = g, dtype = torch.int8).to(dev)
            xs = (torch.rand(m, generator = g) * 0.02 + 1e-4).to(torch.bfloat16)
            xs = (xs.float() if xs32 else xs).to(dev)
            ws = (torch.rand(n, generator = g) * 0.002 + 1e-5).to(torch.bfloat16).to(dev)
            ws = ws.float() if xs32 else ws
            b = (torch.randn(n, generator = g) * 0.1).to(torch.bfloat16).to(dev) if bias else None
            if not torch.equal(launch(a, w, xs, ws, b, cfg), reference(a, w, xs, ws, b)):
                return False
        a, w = tie_operands(dev)
        xs = torch.ones(a.shape[0], device = dev, dtype = torch.bfloat16)
        ws = torch.ones(w.shape[0], device = dev, dtype = torch.bfloat16)
        if not torch.equal(launch(a, w, xs, ws, None, cfg), reference(a, w, xs, ws, None)):
            return False
        m, n, k = _PROBE_SHAPES[0][:3]
        a = torch.randint(-127, 128, (m, k), generator = g, dtype = torch.int8).to(dev)
        w = torch.randint(-127, 128, (n, k), generator = g, dtype = torch.int8).to(dev)
        xs = (torch.rand(m, generator = g) * 0.02 + 1e-4).to(torch.bfloat16).to(dev)
        ws = (torch.rand(n, generator = g) * 0.002 + 1e-5).to(torch.float16).to(dev)
        b = (torch.randn(n, generator = g) * 0.1).to(torch.bfloat16).to(dev)
        if not torch.equal(launch(a, w, xs, ws, b, cfg), reference(a, w, xs, ws, b)):
            return False
        from .diffusion_cuda_graph import synchronize_outside_capture

        synchronize_outside_capture(dev)
        return True
    except Exception as exc:  # noqa: BLE001 - out of shared memory, compile failure, ...
        if _is_oom(exc):
            _PROBE_OOMS[0] += 1
        else:
            _PROBE_ERRORS[0] += 1
        return False


def _settled_probe(index: int, cfg: tuple) -> bool:
    """``_probe``, retried once when it raised (a compile or launch error) rather than ran and mismatched: device_config
    persists its verdicts, so a one-off error must not pin the fallback tile (or drop a shape tile) across restarts.
    A rejection is then stable: a bit-exact mismatch, or the same error twice (a tile past the card's shared memory)."""
    errors = _PROBE_ERRORS[0]
    passed = _probe(index, cfg)
    if passed or _PROBE_ERRORS[0] == errors:
        return passed
    return _probe(index, cfg)


def _is_oom(exc: BaseException) -> bool:
    try:
        import torch
        if isinstance(exc, torch.OutOfMemoryError):
            return True
    except Exception:  # noqa: BLE001
        pass
    return "out of memory" in str(exc).lower()


# ``_probe``'s own out-of-memory failures (torch's num_ooms stays 0 under cudaMallocAsync): a verdict decided beside one
# is never persisted.
_PROBE_OOMS: list = [0]
# ``_probe``'s other exceptions (compile / launch errors), told apart from a bit-exact mismatch by ``_settled_probe``.
_PROBE_ERRORS: list = [0]
# device_config's bit-exact verdict (tile, per-shape tiles) persists per card like the CUTLASS tile probe: card uuid,
# driver, torch / CUDA / Triton / torchao and the env switches (diffusion_probe_cache.fingerprint), these sources (the
# kernel, its probe, the arch tables, the sm_8x prefetch fix) and the toolchain the kernel compiles with (_cfg_extra).
# A returning process then skips the probe launches and their compiles. UNSLOTH_DIFFUSION_PROBE_CACHE=0 turns it off.
CFG_PERSIST_SOURCES = (
    "diffusion_int8_gemm.py",
    "diffusion_triton_prefetch.py",
    "triton_closure_globals.py",
)


def _ptxas_version(arch: int) -> str:
    """The ptxas Triton assembles for ``arch`` with (3.3+ picks one per arch, Blackwell has its own; 3.2 takes no arch)."""
    import inspect

    from triton.backends.nvidia.compiler import get_ptxas_version

    try:
        takes_arch = bool(inspect.signature(get_ptxas_version).parameters)
    except (TypeError, ValueError):
        takes_arch = True
    got = get_ptxas_version(arch) if takes_arch else get_ptxas_version()
    return " ".join(str(got).split())[-40:]


def _libdevice_path() -> str:
    """The libdevice Triton links: ``knobs.nvidia.libdevice_path`` (3.4+); before knobs (3.2 / 3.3, torch 2.6 / 2.7)
    CUDAOptions reads TRITON_LIBDEVICE_PATH, else the bundled lib/libdevice.10.bc, which is what this mirrors."""
    try:
        from triton import knobs
        lib = knobs.nvidia.libdevice_path
    except (ImportError, AttributeError):
        lib = os.environ.get("TRITON_LIBDEVICE_PATH")
    if not lib:
        from pathlib import Path

        import triton.backends.nvidia.compiler as nvc
        lib = str(Path(nvc.__file__).parent / "lib" / "libdevice.10.bc")
    return lib


def _cfg_extra(index: int) -> dict:
    """What the probed cubin depends on beyond the fingerprint: libdevice (torch / Studio repoint it at the CUDA
    toolkit's under emulate_precision_casts), ptxas for card ``index`` (not the thread's current card), Triton's own
    version (the triton-windows distribution has no ``triton`` metadata) and the prefetch fix's state."""
    import hashlib

    import triton

    import torch

    lib = _libdevice_path()
    with open(lib, "rb") as f:
        lib_sha = hashlib.sha256(f.read()).hexdigest()[:16]
    # the probed card's ptxas (Blackwell has its own); the fingerprint already keys the card itself
    major, minor = torch.cuda.get_device_capability(int(index))
    return {
        "libdevice": lib_sha,
        "ptxas": _ptxas_version(major * 10 + minor),
        "triton": str(getattr(triton, "__version__", "")),
        "prefetch_fix": _prefetch_fix_key(),
    }


def _cfg_store(index: int) -> Any:
    """A fresh view per call: Namespace caches a card's slot with the extra key it saw first, and the early prewarm
    thread asks before the libdevice pin while device_config asks after it."""
    from .diffusion_probe_cache import Namespace
    return Namespace("int8_gemm_cfg", CFG_PERSIST_SOURCES, extra = lambda: _cfg_extra(index))


def _cfg_slot(cap: tuple, want: tuple) -> str:
    return f"cfg|{int(cap[0])}.{int(cap[1])}|{','.join(str(int(v)) for v in want)}"


def _stored_cfg(index: int, cap: tuple, want: tuple) -> Optional[tuple]:
    """(tile, {shape tile: passed}) persisted for this card, or None (missing, stale, malformed). Never raises."""
    try:
        got = _cfg_store(index).get(f"cuda:{int(index)}", _cfg_slot(cap, want))
        if not isinstance(got, dict) or not isinstance(got.get("cfg"), list):
            return None
        cfg = tuple(int(v) for v in got["cfg"])
        if cfg not in (tuple(want), tuple(_FALLBACK_CONFIG)):
            return None
        ok = {tuple(int(v) for v in t): bool(p) for t, p in got.get("tiles") or []}
        rules = shape_tiles(cap)
        if any(rule[4] != cfg and rule[4] not in ok for rule in rules):
            return None
        ok[cfg] = True
        return cfg, ok
    except Exception:  # noqa: BLE001
        return None


def _cfg_key(cfg: tuple) -> str:
    return ",".join(str(int(v)) for v in cfg)


def _stored_probe(index: int, slot: str, probe: Any) -> bool:
    try:
        found = _cfg_store(index).get(f"cuda:{int(index)}", slot)
    except Exception:  # noqa: BLE001
        found = None
    if isinstance(found, bool):
        return found
    ooms, errors = _PROBE_OOMS[0], _PROBE_ERRORS[0]
    passed = bool(probe())
    if _PROBE_OOMS[0] == ooms and _PROBE_ERRORS[0] == errors:
        try:
            _cfg_store(index).put(f"cuda:{int(index)}", slot, passed)
        except Exception:  # noqa: BLE001
            pass
    return passed


def _stored_latency(index: int, slot: str) -> Optional[tuple]:
    try:
        got = _cfg_store(index).get(f"cuda:{int(index)}", slot)
        if isinstance(got, dict) and isinstance(got.get("ok"), bool):
            timing = got.get("timing") if isinstance(got.get("timing"), dict) else {}
            return got["ok"], timing
    except Exception:  # noqa: BLE001
        pass
    return None


# Stored verdicts stick until the key changes: only a clear race is stored, a close one is re-measured.
_LATENCY_STORE_MARGIN = 0.05


def _latency_clear(timing: dict) -> bool:
    import math

    fused, stock = float(timing["fused"]), float(timing["stock"])
    if not (math.isfinite(fused) and math.isfinite(stock) and fused > 0 and stock > 0):
        return False  # a broken timer is no verdict
    return abs(fused - stock) >= _LATENCY_STORE_MARGIN * max(fused, stock)


def _store_latency(index: int, slot: str, ok: bool, timing: dict) -> None:
    try:
        _cfg_store(index).put(f"cuda:{int(index)}", slot, {"ok": bool(ok), "timing": dict(timing)})
    except Exception:  # noqa: BLE001
        pass


def _store_cfg(index: int, cap: tuple, want: tuple, cfg: tuple, ok: dict, ooms: int) -> None:
    """Persist a passing verdict decided with no out-of-memory failure, on a context that still syncs."""
    try:
        if _PROBE_OOMS[0] != ooms:
            return
        import torch

        torch.cuda.synchronize(index)
        _cfg_store(index).put(
            f"cuda:{int(index)}",
            _cfg_slot(cap, want),
            {"cfg": list(cfg), "tiles": [[list(t), bool(p)] for t, p in ok.items()]},
        )
    except Exception:  # noqa: BLE001 - the next process probes again
        pass


def tie_operands(
    device: Any,
    rows: int = 32,
    k: int = 4096,
) -> tuple:
    """int8 (a, w) whose int32 products sit one or two units off a bf16 midpoint in [2^24, 2^26), both signs."""
    import torch

    k2 = 128
    k1 = k - k2
    targets = []
    for e in (24, 25):
        for mult in (0, 3, 50, 100):
            mid = (1 << e) + mult * (1 << (e - 7)) + (1 << (e - 8))
            for d in (-1, 1, -2, 2):
                targets += [mid + d, -(mid + d)]
    w = torch.zeros(len(targets), k, dtype = torch.int8)
    for j, t in enumerate(targets):
        s1, s2 = divmod(abs(t), 127)
        full, rem = divmod(s1, 127)
        sign = 1 if t >= 0 else -1
        w[j, :full] = 127 * sign
        if rem:
            w[j, full] = rem * sign
        w[j, k1] = s2 * sign
    a = torch.ones(rows, k, dtype = torch.int8)
    a[:, :k1] = 127
    return a.to(device), w.to(device)


def _v1_parts(w: Any) -> Optional[tuple]:
    """(int8 [N, K], scale [N]) of a torchao v1 ``LinearActivationQuantizedTensor`` over a plain-layout symmetric
    per-channel ``AffineQuantizedTensor`` with the per-token reduced-range activation quant, else None."""
    try:
        if type(w).__name__ != "LinearActivationQuantizedTensor":
            return None
        fn = getattr(w, "input_quant_func", None)
        if getattr(fn, "__name__", "") != "_int8_symm_per_token_reduced_range_quant":
            return None
        if getattr(w, "quant_kwargs", None):
            return None
        aqt = w.original_weight_tensor
        if type(aqt).__name__ != "AffineQuantizedTensor":
            return None
        impl = aqt.tensor_impl
        if (
            type(impl).__name__ != "PlainAQTTensorImpl"
            or type(getattr(impl, "_layout", None)).__name__ != "PlainLayout"
        ):
            return None
        data, scale, zp = impl.int_data, impl.scale, getattr(impl, "zero_point", None)
        import torch

        if data.dtype != torch.int8 or data.dim() != 2 or scale.numel() != data.shape[0]:
            return None
        if zp is not None and bool((zp != 0).any()):
            return None
        if tuple(getattr(aqt, "block_size", ())) != (1, data.shape[1]):
            return None
        return data, scale.reshape(-1)
    except Exception:  # noqa: BLE001
        return None


def _v2_parts(w: Any, check_zero_point: bool = True) -> Optional[tuple]:
    """(int8 [N, K], scale [N]) of a plain dynamic symmetric per-row torchao ``Int8Tensor``, else None.
    ``check_zero_point=False`` inside a traced forward: the check is a host sync and a graph break."""
    try:
        from .diffusion_int8_fused import _plain_int8_weight

        if not _plain_int8_weight(w):
            return None
        if (
            check_zero_point
            and getattr(w, "zero_point", None) is not None
            and bool((w.zero_point != 0).any())
        ):
            return None
        return w.qdata, w.scale.reshape(-1)
    except Exception:  # noqa: BLE001
        return None


def _act_quant_v1(x2d: Any) -> tuple:
    from .diffusion_convrot_quant import act_quant_v1
    return act_quant_v1(x2d)


def _act_quant_v2(x2d: Any, weight: Any) -> tuple:
    from .diffusion_int8_fused import _mlp_act_quant
    return _mlp_act_quant(x2d, weight)


@lru_cache(maxsize = 4)
def _v1_act_quant_matches(index: int) -> bool:
    """The subclass-free v1 activation quant must equal torchao's own, bit for bit, on this torchao."""
    try:
        import torch
        from torchao.quantization.quant_api import _int8_symm_per_token_reduced_range_quant

        g = torch.Generator(device = "cpu").manual_seed(1)
        x = (torch.randn(67, 256, generator = g) * 3).to(torch.bfloat16)
        x[5] = 0
        x[9, :7] *= 300
        x = x.to(torch.device("cuda", index))
        ref = _int8_symm_per_token_reduced_range_quant(x)
        q, s = _act_quant_v1(x)
        impl = ref.tensor_impl
        return bool(
            torch.equal(q, impl.int_data) and torch.equal(s.reshape(-1), impl.scale.reshape(-1))
        )
    except Exception:  # noqa: BLE001
        return False


def stock_gemm(xq: Any, wq: Any, xs: Any, ws: Any, bias: Any) -> Any:
    """torchao's int8 Linear after its act quant, op for op: cuBLAS ``_int_mm``, ``* x_scale`` in the scale's dtype,
    bf16, ``* w_scale``, ``+ bias``, bf16 (``reference`` minus the small-M padding; callers keep M >= 17). torchao 0.17's
    zero-point pass subtracts an exact zero for this symmetric quant and is skipped."""
    import torch

    y = (torch._int_mm(xq, wq.t()) * xs.reshape(-1, 1)).to(torch.bfloat16)
    y = y * ws.reshape(-1)
    if bias is not None:
        y = y + bias
    return y.to(torch.bfloat16)


def _payload(kind: str, weight: Any) -> tuple:
    """(int8 [N, K], scale [N]) off the live parameter, never a cached alias (a moved weight must not go stale)."""
    if kind == "v1":
        impl = weight.original_weight_tensor.tensor_impl
        return impl.int_data, impl.scale.reshape(-1)
    return weight.qdata, weight.scale.reshape(-1)


def _linear_forward(self: Any, x: Any) -> Any:
    """``nn.Linear.forward`` for a torchao int8 dynamic weight: torchao's activation quant (fused with the ConvRot
    rotation where that kernel is on), then the fused-dequant GEMM, or cuBLAS + torchao's epilogue where it is not."""
    import torch

    rec = self.__dict__.get(_REC)
    if rec is None or not x.is_cuda:
        return type(self).forward(self, x)
    if self.__dict__.get(_F16):
        if x.dtype == torch.float16:
            return _linear_forward_f16(self, x, rec)
        return type(self).forward(self, x)
    if x.dtype != torch.bfloat16:
        return type(self).forward(self, x)
    kind, group, rotq, weight, fused = rec
    if self.weight is not weight:  # weight replaced since install (reload / LoRA bake): stock
        return type(self).forward(self, x)
    wq, ws = _payload(kind, weight)
    if wq.device != x.device:
        return type(self).forward(self, x)
    lead = x.shape[:-1]
    if x.numel() < _MIN_ROWS * x.shape[-1]:
        return type(self).forward(self, x)
    q = None
    if rotq:
        from .diffusion_convrot_quant import convrot_act_quant
        q = convrot_act_quant(
            x.reshape(-1, x.shape[-1]), group, kind == "v2", bool(self.__dict__.get(_EXACT))
        )
    if q is not None:
        xq, xs = q
    elif not fused:
        # rotation kernel not covering this call and no fused GEMM: the module's own stock forward
        return type(self).forward(self, x)
    else:
        if group is not None:
            from .diffusion_convrot import build_convrot_hadamard, rotate_convrot_activation
            x = rotate_convrot_activation(
                x, build_convrot_hadamard(group, device = x.device, dtype = x.dtype), group
            )
        x2d = x.reshape(-1, x.shape[-1])
        if kind == "v1":
            xq, xs = _act_quant_v1(x2d)
        else:
            xq, xs = _act_quant_v2(x2d, weight)
    if fused:
        y = _OP_HANDLE(xq, wq, xs.reshape(-1), ws, self.bias)
    else:
        y = stock_gemm(xq, wq, xs, ws, self.bias)
    return y.reshape(*lead, y.shape[-1])


def _hooked(module: Any) -> bool:
    """A forward (pre-)hook, own or global, or an instance ``forward``: a fused path skipping ``module`` would bypass it."""
    import torch

    d = module.__dict__
    if "forward" in d or d.get("_forward_hooks") or d.get("_forward_pre_hooks"):
        return True
    nn_module = torch.nn.modules.module
    return bool(nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks)


def _swapped_rec(module: Any) -> Optional[tuple]:
    """Record of a Linear we swapped with its install-time weight and no offload / forward hook or override, else None:
    the shared paths run the GEMM without calling the module, so any of those would be bypassed."""
    import torch

    d = module.__dict__
    rec = d.get(_REC)
    if rec is None or _MARK not in d or "_diffusers_hook" in d or "_hf_hook" in d:
        return None
    fwd = d.get("forward")
    if _thread_compiling():
        if fwd is None or fwd is not d.get(_FWD):
            return None
    elif getattr(fwd, "__func__", None) is not _linear_forward:
        return None
    if d.get("_forward_hooks") or d.get("_forward_pre_hooks"):
        return None
    nn_module = torch.nn.modules.module
    if nn_module._global_forward_hooks or nn_module._global_forward_pre_hooks:
        return None
    if module.weight is not rec[3]:
        return None
    return rec


# PEFT's lora.Linear.forward, resolved eagerly (resolve_peft_forward): an import under the trace is a graph break
_PEFT_FWD: list = [None, False]


def _peft_original(forward: Any) -> Any:
    """PEFT's own forward under Studio's addmm patch (``_unsloth_original``)."""
    return getattr(forward, "_unsloth_original", None) or forward


def resolve_peft_forward() -> Any:
    """PEFT's unwrapped forward: the addmm patch installs with the first adapter, so a cache taken before it would
    make every later LoRA layer read as unsupported."""
    if not _PEFT_FWD[1]:
        try:
            from peft.tuners.lora.layer import Linear
            _PEFT_FWD[0] = _peft_original(Linear.forward)
        except Exception:  # noqa: BLE001
            _PEFT_FWD[0] = None
        _PEFT_FWD[1] = True
    return _PEFT_FWD[0]


def lora_split(module: Any) -> Optional[tuple]:
    """``(base_layer, adapters)`` for a PEFT LoRA Linear on PEFT's own forward: ``adapters`` are the active ones whose
    ``lora_B(lora_A(dropout(x))) * scaling`` it adds to ``base_layer(x)`` (empty while its adapters are off).
    ``(module, ())`` for a layer that is not a LoRA wrapper; None for one this cannot reproduce op for op (merged, a
    variant such as DoRA, a hook or an override on the wrapper)."""

    d = module.__dict__
    base = d.get("_modules", {}).get("base_layer")
    if base is None or not isinstance(d.get("scaling"), dict):
        return module, ()
    fwd = _PEFT_FWD[0] if _PEFT_FWD[1] or _thread_compiling() else resolve_peft_forward()
    if fwd is None or _peft_original(type(module).forward) is not fwd or _hooked(module):
        return None
    if d.get("merged_adapters"):
        return None
    if d.get("_disable_adapters", False):
        return base, ()
    names = tuple(a for a in module.active_adapters if a in module.lora_A)
    variants = d.get("lora_variant") or {}
    use_dora = d.get("use_dora") or {}
    if any(a in variants or use_dora.get(a) for a in names):
        return None
    return base, names


def lora_base(module: Any, off: bool = False) -> Any:
    """The base Linear of a LoRA layer (``module`` itself when it is none), None for a layer ``lora_split`` refuses and,
    with ``off``, for one with an active adapter."""
    split = lora_split(module)
    return None if split is None or (off and split[1]) else split[0]


def lora_output(module: Any, adapters: tuple, x: Any, result: Any) -> Any:
    """``lora.Linear.forward`` after its ``base_layer(x)`` call, op for op: the shared paths run the base GEMM themselves
    and then add the adapters exactly as the wrapper would (PEFT's sum, or Studio's addmm epilogue once installed)."""
    if not adapters:
        return result
    if getattr(type(module).forward, "_unsloth_original", None) is not None:
        from .diffusion_lora_addmm import add_adapters
        y = add_adapters(module, x, result)
        if y is not None:
            return y
    torch_result_dtype = result.dtype
    for name in adapters:
        lora_A = module.lora_A[name]
        lora_B = module.lora_B[name]
        dropout = module.lora_dropout[name]
        scaling = module.scaling[name]
        cast = getattr(module, "_cast_input_dtype", None)
        x = cast(x, lora_A.weight.dtype) if cast is not None else x.to(lora_A.weight.dtype)
        result = result + lora_B(lora_A(dropout(x))) * scaling
    return result.to(torch_result_dtype)


CUDA_NATIVE_SHARED_ROTQ_ENV = "UNSLOTH_NATIVE_INT8_CUDA_SHARED_ROTQ"


def cuda_native_shared_rotq_enabled() -> bool:
    return (os.environ.get(CUDA_NATIVE_SHARED_ROTQ_ENV) or "").strip().lower() not in (
        "0",
        "off",
        "false",
        "no",
    )


# Measured: L4 (sm89) -3.1% per step; RTX 5090 (sm120) +2.6%.
CUDA_NATIVE_SHARED_ROTQ_CAPS = frozenset({(8, 9)})
_CUDA_SHARED_ROTQ_CAP: dict = {}


def cuda_native_shared_rotq_on(device: Any = None) -> bool:
    if not cuda_native_shared_rotq_enabled():
        return False
    import torch
    try:
        if is_rocm_torch(torch) or not torch.cuda.is_available():
            return False
        index = getattr(device, "index", None) if getattr(device, "type", None) == "cuda" else None
        if index is None:
            index = torch.cuda.current_device()
        hit = _CUDA_SHARED_ROTQ_CAP.get(index)
        if hit is None:
            hit = tuple(torch.cuda.get_device_capability(index)) in CUDA_NATIVE_SHARED_ROTQ_CAPS
            _CUDA_SHARED_ROTQ_CAP[index] = hit
        return hit
    except Exception:  # noqa: BLE001
        return False


def cuda_native_rotated(module: Any) -> bool:
    """Traced: plain attribute reads only."""
    return (
        type(module).__name__ == "NativeWeightOnlyLinear"
        and bool(getattr(module, "act_int8", False))
        and getattr(module, "rot_group", 0) == 256
        and bool(getattr(module, "_cuda_eager_load", True))
        and bool(getattr(module, "_cuda_rotq_load", True))
        and not bool(getattr(module, "_rdna", False))
        and not bool(getattr(module, "_rdna_rocm", False))
    )


def _cuda_native_shared(x: Any, linears: tuple) -> Optional[list]:
    """``[m(x) for m in linears]`` via one shared rotation + act quant (bit-identical); None to fall back."""
    if _thread_compiling() or not cuda_native_shared_rotq_on(x.device):
        return None
    if not all(cuda_native_rotated(m) and not _hooked(m) for m in linears):
        return None
    d0 = linears[0]
    k = d0.in_features
    if x.shape[-1] != k or any(m.in_features != k for m in linears):
        return None
    for m in linears:
        d = m.__dict__
        if "_diffusers_hook" in d or "_hf_hook" in d:
            return None
        if m.weight_q.device != x.device:
            return None
    if not all(m._cuda_eager_on(x) for m in linears):
        return None
    from . import diffusion_native_w8a8_cuda as cuda_rotq

    x2 = x.reshape(-1, k)
    xq, xs = cuda_rotq._launch(x2, d0.rot_group)
    lead = x.shape[:-1]
    return [m._forward_cuda_eager_from_q(x2, xq, xs, lead, x.dtype) for m in linears]


def rdna_native_rotated(module: Any) -> bool:
    """Native int8 Linear on the RDNA W8A8 kernels with ConvRot group 256. Traced: plain attribute reads only."""
    return (
        type(module).__name__ == "NativeWeightOnlyLinear"
        and bool(getattr(module, "act_int8", False))
        and bool(getattr(module, "_rdna", False))
        and getattr(module, "rot_group", 0) == 256
    )


def _rdna_shared(x: Any, linears: tuple) -> Optional[list]:
    """``[m(x) for m in linears]`` for native RDNA W8A8 Linears with one rotation + act quant: each Linear's own
    forward (``_forward_rdna``) on the same codes, so bit-identical. None when any is not on that path for ``x``."""
    import torch

    if not all(rdna_native_rotated(m) and not _hooked(m) for m in linears):
        return None
    d0 = linears[0]
    k = d0.in_features
    if x.shape[-1] != k or any(m.in_features != k for m in linears):
        return None
    if not all(m._rdna_on(x) for m in linears):
        return None
    for m in linears:
        d = m.__dict__
        if "_diffusers_hook" in d or "_hf_hook" in d:
            return None
        if m.weight_q.device != x.device:
            return None
    from . import diffusion_native_w8a8_rdna as rdna

    # [..., K] in, [..., N] out: no reshape around the ops (a compiled reshape fed them an unbound size symbol)
    xq, xs = rdna.rotq(x, d0.rot_group)
    return [
        rdna.w8a8_mm(xq, xs, m.weight_q, m.weight_scale.view(torch.float32), m.bias, x.dtype)
        for m in linears
    ]


def _rdna_lora_sums(x: Any, linears: tuple, splits: list) -> Optional[list]:
    """The layers' outputs with their adapters added inside the RDNA GEMMs (``diffusion_rdna_lora``), or None."""
    if not all(rdna_native_rotated(sp[0]) for sp in splits):
        return None
    if any(
        sp[1] and not hasattr(type(m).forward, "_unsloth_original")
        for m, sp in zip(linears, splits)
    ):
        return None
    from . import diffusion_lora_addmm, diffusion_rdna_lora

    actives = []
    for m, sp in zip(linears, splits):
        active = diffusion_lora_addmm._active(m, x) if sp[1] else []
        if active is None:
            return None
        actives.append(active)
    return diffusion_rdna_lora.sums(x, tuple(sp[0] for sp in splits), linears, actives)


class _MergedWeight:
    """Merged rows as a weight for the CUTLASS race; other attributes come from the first part."""

    def __init__(self, qdata: Any, scale: Any, part: Any):
        self.qdata, self.scale, self._part = qdata, scale, part

    def __getattr__(self, name: str) -> Any:
        return getattr(self.__dict__["_part"], name)


def merge_payloads(linears: tuple, logger: Any = None) -> Optional[tuple]:
    """Concatenate same-input int8 rows into one buffer and repoint each weight to its slice (one copy; LoRA merges
    write through). Undone if another holder keeps an old payload. Returns ``(wq, ws, n, path)`` or None. Eager only."""
    import sys

    import torch

    recs = [_swapped_rec(m) for m in linears]
    if not linears or any(r is None for r in recs):
        return None
    if (
        len({(r[0], r[1], bool(r[2]), bool(r[4])) for r in recs}) != 1
        or recs[0][0] != "v2"
        or not recs[0][2]
    ):
        return None
    if any(getattr(m, "bias", None) is not None for m in linears):
        return None
    weights = [r[3] for r in recs]
    if any(type(w) is not type(weights[0]) for w in weights):
        return None
    qd = [getattr(w, "qdata", None) for w in weights]
    sc = [getattr(w, "scale", None) for w in weights]
    q0, s0 = qd[0], sc[0]
    for q, s in zip(qd, sc):
        if not (torch.is_tensor(q) and torch.is_tensor(s)):
            return None
        if (
            q.dtype != torch.int8
            or q.dim() != 2
            or not q.is_contiguous()
            or q.shape[1] != q0.shape[1]
            or q.device != q0.device
        ):
            return None
        if (
            s.dim() == 0
            or s.shape[0] != q.shape[0]
            or s.shape[1:] != s0.shape[1:]
            or s.dtype != s0.dtype
        ):
            return None
        if s.device != q.device or not s.is_contiguous():
            return None
    wq, ws = torch.cat(qd, 0), torch.cat(sc, 0)
    olds = list(zip(qd, sc))
    del qd, sc, q, s, q0, s0
    rows = 0
    for w, (q, s) in zip(weights, olds):
        n = q.shape[0]
        w.qdata, w.scale = wq[rows : rows + n], ws[rows : rows + n]
        rows += n
    del q, s
    # each old payload is now held by ``olds`` alone (+ the loop name + getrefcount's argument)
    if any(sys.getrefcount(t) > 3 for pair in olds for t in pair):
        for w, (q, s) in zip(weights, olds):
            w.qdata, w.scale = q, s
        if logger is not None:
            logger.info(
                "diffusion.int8_gemm: Q/K/V rows kept apart (another holder keeps their payloads)"
            )
        return None
    del olds
    fused = bool(recs[0][4])
    try:
        index = wq.device.index if wq.is_cuda else None
        if index is not None and fused and _CUT_PLAN.get(index) is not None:
            _plan_or_defer(
                index,
                [
                    (
                        types.SimpleNamespace(bias = None),
                        ("v2", recs[0][1], ws.reshape(-1), _MergedWeight(wq, ws, weights[0]), True),
                    )
                ],
                device_config(index) is not None,
                False,
                logger,
            )
    except Exception as exc:  # noqa: BLE001 - the merged shape runs the Triton path
        if logger is not None:
            logger.info("diffusion.int8_gemm: merged Q/K/V shape not raced (%s)", exc)
    return wq, ws.reshape(-1), len(linears), fused


def shared_rotq_linears(
    x: Any,
    linears: tuple,
    merged: Any = None,
) -> Optional[list]:
    """``[m(x) for m in linears]`` with one shared rotation + act quant; None when any is not covered. ``merged``
    (``merge_payloads`` of the first ``merged[2]`` Linears): those run as one GEMM, their outputs column views of
    it, bit for bit what their own GEMMs give (int32 accumulation, per-row x per-column dequant). A PEFT LoRA layer
    shares its base Linear's quant and adds its adapters after the GEMM, as its own forward does (``lora_split``)."""
    import torch

    splits = [lora_split(m) for m in linears]
    if any(sp is None for sp in splits):
        return None
    if any(sp[0] is not m for sp, m in zip(splits, linears)):
        columns = _lora_columns.active_group(linears)
        if columns is not None:
            outs = _shared_with_columns(x, linears, splits, merged, columns)
            if outs is not None:
                return outs
        outs = _rdna_lora_sums(x, linears, splits)
        if outs is not None:
            return outs
        outs = shared_rotq_linears(x, tuple(sp[0] for sp in splits), merged)
        if outs is None:
            return None
        return [lora_output(m, sp[1], x, y) for m, sp, y in zip(linears, splits, outs)]
    if linears and rdna_native_rotated(linears[0]):
        return _rdna_shared(x, linears)
    if linears and cuda_native_rotated(linears[0]):
        return _cuda_native_shared(x, linears)
    # records first: an unswapped Linear must bail before the row-count guard or the trace specializes on rows
    recs = [_swapped_rec(m) for m in linears]
    if any(r is None or not r[2] for r in recs):
        return None
    if x.dtype != torch.bfloat16 or not x.is_cuda or x.numel() < _MIN_ROWS * x.shape[-1]:
        return None
    kind, group = recs[0][0], recs[0][1]
    if any(r[0] != kind or r[1] != group for r in recs):
        return None
    parts = [_payload(r[0], r[3]) for r in recs]
    if any(wq.device != x.device for wq, _ in parts):
        return None
    from .diffusion_convrot_quant import convrot_act_quant

    # every Linear on the eager routes: the shared quant is then the dense kernel each would run alone
    exact = all(m.__dict__.get(_EXACT) for m in linears)
    q = convrot_act_quant(x.reshape(-1, x.shape[-1]), group, kind == "v2", exact)
    if q is None:
        return None
    xq, xs = q
    return _shared_gemms(xq, xs, x.shape[:-1], x.device, linears, recs, parts, merged)


def _shared_with_columns(
    x: Any, linears: tuple, splits: list, merged: Any, columns: Any
) -> Optional[list]:
    import torch

    bases = tuple(sp[0] for sp in splits)
    recs = [_swapped_rec(m) for m in bases]
    if any(r is None for r in recs) or x.dtype != torch.bfloat16 or not _lora_columns.on_card(x):
        return None
    if x.numel() < _MIN_ROWS * x.shape[-1]:
        return None
    from .diffusion_convrot_quant import convrot_act_quant

    q = convrot_act_quant(x.reshape(-1, x.shape[-1]), recs[0][1], True, columns = columns)
    if q is None:
        return None
    parts = [
        (_lora_columns.weight_of(columns, m), _payload("v2", r[3])[1])
        for m, r in zip(linears, recs)
    ]
    if merged is not None:
        merged = None if columns.merged is None else (columns.merged, *merged[1:])
    return _shared_gemms(q[0], q[1], x.shape[:-1], x.device, bases, recs, parts, merged)


def _down_parts(down: Any) -> Optional[tuple]:
    """(base, swap record, column group or None) of a down projection whose input a fused kernel builds; None for a LoRA layer that needs the input itself."""
    base, columns = lora_base(down, off = True), None
    if _lora_columns.REC in down.__dict__:
        columns = _lora_columns.active_group((down,))
        if columns is not None:
            base = lora_base(down)
    rec = None if base is None else _swapped_rec(base)
    return None if rec is None else (base, rec, columns)


def _down_gemm(down: Any, base: Any, rec: tuple, columns: Any, xq: Any, xs: Any) -> Any:
    wq, ws = _payload(rec[0], rec[3])
    if columns is not None:
        wq = _lora_columns.weight_of(columns, down)
    if rec[4]:
        return _OP_HANDLE(xq, wq, xs.reshape(-1), ws, base.bias)
    return stock_gemm(xq, wq, xs, ws, base.bias)


def _shared_gemms(
    xq: Any,
    xs: Any,
    lead: Any,
    device: Any,
    linears: tuple,
    recs: list,
    parts: list,
    merged: Any = None,
) -> list:
    """The GEMMs of ``shared_rotq_linears`` on its codes ``xq`` / scales ``xs``."""
    outs = []
    first = 0
    if merged is not None:
        wq_m, ws_m, n_m, fused_m = merged
        if (
            n_m <= len(linears)
            and wq_m.device == device
            and all(
                bool(r[4]) == fused_m and m.bias is None for m, r in zip(linears[:n_m], recs[:n_m])
            )
        ):
            if fused_m:
                y = _OP_HANDLE(xq, wq_m, xs.reshape(-1), ws_m, None)
            else:
                y = stock_gemm(xq, wq_m, xs, ws_m, None)
            y = y.reshape(*lead, y.shape[-1])
            outs.extend(y.split([int(wq.shape[0]) for wq, _ in parts[:n_m]], dim = -1))
            first = n_m
    for m, r, (wq, ws) in zip(linears[first:], recs[first:], parts[first:]):
        if r[4]:
            y = _OP_HANDLE(xq, wq, xs.reshape(-1), ws, m.bias)
        else:
            y = stock_gemm(xq, wq, xs, ws, m.bias)
        outs.append(y.reshape(*lead, y.shape[-1]))
    return outs


def _swiglu_down(down: Any, gate: Any, value: Any) -> Optional[Any]:
    """``down(silu(gate) * value)`` via the fused SwiGLU rotation + quant, else None (also for a LoRA layer with an
    adapter on: its input product is needed; one with its adapters off runs its base Linear)."""
    import torch

    found = _down_parts(down)
    if found is None:
        return None
    base, rec, columns = found
    kind, group, rotq, weight, _fused = rec
    if (
        not rotq
        or gate.dtype != torch.bfloat16
        or value.dtype != torch.bfloat16
        or not gate.is_cuda
        or gate.shape != value.shape
        or gate.shape[-1] != base.in_features
        or gate.numel() < _MIN_ROWS * gate.shape[-1]
    ):
        return None
    wq, _ws = _payload(kind, weight)
    if wq.device != gate.device:
        return None
    from .diffusion_convrot_quant import convrot_swiglu_act_quant

    k = gate.shape[-1]
    q = convrot_swiglu_act_quant(
        gate.reshape(-1, k), value.reshape(-1, k), group, kind == "v2", columns
    )
    if q is None:
        return None
    xq, xs = q
    y = _down_gemm(down, base, rec, columns, xq, xs)
    return y.reshape(*gate.shape[:-1], y.shape[-1])


def producer_linear(down: Any, prefix: Any, gate: Any, value: Any) -> Optional[Any]:
    """``down(cat([prefix.flatten(-2), silu(gate) * value], -1))`` (no prefix: ``down(silu(gate) * value)``) with the
    product, concat, rotation and act quant in one kernel reading the producers' buffers, else None (caller: stock).
    ``gate`` / ``value``: ``[..., F]`` halves of one projection output; ``prefix``: the attention output
    ``[B, S, H, D]`` as the attention backend returned it."""
    import torch

    found = _down_parts(down)
    if found is None:
        return None
    base, rec, columns = found
    kind, group, rotq, weight, _fused = rec
    lead = gate.shape[:-1]
    f = gate.shape[-1]
    width = f if prefix is None else f + prefix.shape[-2] * prefix.shape[-1]
    if (
        not rotq
        or group != 256
        or gate.dtype != torch.bfloat16
        or not gate.is_cuda
        or gate.shape != value.shape
        or width != base.in_features
        or gate.numel() < _MIN_ROWS * f
    ):
        return None
    if prefix is not None and (prefix.dim() != 4 or prefix.shape[:2] != lead):
        return None
    wq, _ws = _payload(kind, weight)
    if wq.device != gate.device:
        return None
    from .diffusion_convrot_quant import convrot_producer_act_quant

    q = convrot_producer_act_quant(
        prefix, gate.reshape(-1, f), value.reshape(-1, f), group, kind == "v2", columns
    )
    if q is None:
        return None
    xq, xs = q
    y = _down_gemm(down, base, rec, columns, xq, xs)
    return y.reshape(*lead, y.shape[-1])


def gelu_linear(down: Any, prefix: Any, gate: Any) -> Optional[Any]:
    """``down(cat([prefix.flatten(-2), gelu_tanh(gate)], -1))`` (no prefix: ``down(gelu_tanh(gate))``) for FLUX.1's
    MLPs, with the activation, concat, rotation and act quant in one kernel reading the producers' buffers, else None
    (caller: stock). ``gate``: ``[..., F]`` projection output; ``prefix``: the attention output ``[B, S, H, D]``."""
    import torch

    found = _down_parts(down)
    if found is None:
        return None
    base, rec, columns = found
    kind, group, rotq, weight, _fused = rec
    lead = gate.shape[:-1]
    f = gate.shape[-1]
    width = f if prefix is None else f + prefix.shape[-2] * prefix.shape[-1]
    if (
        not rotq
        or group != 256
        or gate.dtype != torch.bfloat16
        or not gate.is_cuda
        or width != base.in_features
        or gate.numel() < _MIN_ROWS * f
    ):
        return None
    if prefix is not None and (prefix.dim() != 4 or prefix.shape[:2] != lead):
        return None
    wq, _ws = _payload(kind, weight)
    if wq.device != gate.device:
        return None
    from .diffusion_convrot_quant import convrot_gelu_act_quant

    q = convrot_gelu_act_quant(prefix, gate.reshape(-1, f), group, kind == "v2", columns)
    if q is None:
        return None
    xq, xs = q
    y = _down_gemm(down, base, rec, columns, xq, xs)
    return y.reshape(*lead, y.shape[-1])


def situ_linear(down: Any, gate: Any, value: Any) -> Optional[Any]:
    """``down(situ(value, gate))`` for MOSS-Image's SiTU-GLU MLP, with the product, rotation and act quant in one kernel
    reading the projection's two halves (``[..., F]`` views of one output), else None (caller: stock)."""
    import torch

    rec = _swapped_rec(down)
    if rec is None:
        return None
    kind, group, rotq, weight, fused = rec
    f = gate.shape[-1]
    if (
        not rotq
        or group != 256
        or gate.dtype != torch.bfloat16
        or not gate.is_cuda
        or gate.shape != value.shape
        or f != down.in_features
        or gate.numel() < _MIN_ROWS * f
    ):
        return None
    wq, ws = _payload(kind, weight)
    if wq.device != gate.device:
        return None
    from .diffusion_convrot_quant import convrot_situ_act_quant

    q = convrot_situ_act_quant(gate.reshape(-1, f), value.reshape(-1, f), group, kind == "v2")
    if q is None:
        return None
    xq, xs = q
    if fused:
        y = _OP_HANDLE(xq, wq, xs.reshape(-1), ws, down.bias)
    else:
        y = stock_gemm(xq, wq, xs, ws, down.bias)
    return y.reshape(*gate.shape[:-1], y.shape[-1])


def _plain_silu(act: Any) -> bool:
    """``act`` is an exact, unhooked ``nn.SiLU`` (the fused prologue hard-codes SiLU); ``type() is`` avoids a graph break."""
    from torch import nn
    return type(act) is nn.SiLU and not _hooked(act)


def _swiglu_ff_forward(self: Any, hidden_states: Any) -> Any:
    """``QwenImage21SwiGLUFeedForward.forward`` on the shared and SwiGLU-fused quants."""
    pair = shared_rotq_linears(hidden_states, (self.gate_layer, self.proj))
    if pair is None:
        gate, value = self.gate_layer(hidden_states), self.proj(hidden_states)
    else:
        gate, value = pair
    y = _swiglu_down(self.out, gate, value) if _plain_silu(self.activation_fn) else None
    if y is None:
        return self.out(self.activation_fn(gate) * value)
    return y


def _krea2_ff_forward(self: Any, hidden_states: Any) -> Any:
    from torch.nn.functional import silu

    pair = shared_rotq_linears(hidden_states, (self.gate, self.up))
    if pair is None:
        gate, value = self.gate(hidden_states), self.up(hidden_states)
    else:
        gate, value = pair
    y = _swiglu_down(self.down, gate, value)
    if y is None:
        return self.down(silu(gate) * value)
    return y


def _swiglu_on(index: int) -> bool:
    from .diffusion_convrot_quant import _SWIGLU_DEVICE, rotquant_swiglu_enabled
    return rotquant_swiglu_enabled() and bool(_SWIGLU_DEVICE.get(index))


def _swiglu_ff_eligible(module: Any) -> bool:
    from torch import nn

    names = _SWIGLU_FF_CLASSES.get(type(module).__name__)
    if names is None or "forward" in module.__dict__:
        return False
    krea2 = names[0] == "gate"
    if krea2:
        from .diffusion_krea2_prefix_kv import cuda_shared_swiglu_ok
        if not cuda_shared_swiglu_ok(type(module)):
            return False
    parts = [getattr(module, n, None) for n in names]
    if any(p is None for p in parts):
        return False
    # a baked LoRA's PEFT layers by their swapped base Linears: the forward adds the adapters (shared_rotq_linears) and
    # an active adapter on the down projection takes the wrapper (_swiglu_down declines it)
    splits = [lora_split(p) for p in parts]
    if any(sp is None for sp in splits):
        return False
    bases = [sp[0] for sp in splits]
    if any(_REC not in b.__dict__ for b in bases):
        return False
    if not krea2:
        act = getattr(module, "activation_fn", None)
        if type(act) is not nn.SiLU or "forward" in act.__dict__:
            return False
    # only a rotated down projection on the fused rotation kernel gains (its input is the product)
    return bool(bases[2].__dict__[_REC][2])


def _install_swiglu_ff(
    transformer: Any,
    index: int,
    streamed: bool = False,
) -> int:
    """Patch the eligible SwiGLU MLPs on card ``index`` (``streamed``: also host-resident ones)."""
    count = 0
    for module in transformer.modules():
        if _FF_MARK in module.__dict__:
            count += 1
            continue
        if not _swiglu_ff_eligible(module):
            continue
        names = _SWIGLU_FF_CLASSES.get(type(module).__name__, ("gate_layer", "proj", "out"))
        card = _weight_card(getattr(module, names[2]))
        if card != index and not (streamed and card is None):
            continue
        module.__dict__[_FF_MARK] = True
        forward = _krea2_ff_forward if names[0] == "gate" else _swiglu_ff_forward
        module.forward = types.MethodType(forward, module)
        count += 1
    return count


def linear_from_q(q: Any, xs: Any, weight: Any, bias: Any) -> Optional[Any]:
    """For ``diffusion_int8_fused``: the down projection on an already-quantized activation, or None (stock)."""
    import torch

    if _OP_HANDLE is None or int8_gemm_mode() == "off" or q.device.index is None:
        return None
    # The fused MLP already admitted this weight (symmetric, and its stock epilogue ignores the zero point too).
    parts = _v2_parts(weight, check_zero_point = False)
    if _DEVICE_CFG.get(q.device.index) is None and not (
        parts is not None
        and _cutlass_fused(
            q.device.index,
            parts[0].shape[0],
            parts[0].shape[1],
            xs.dtype,
            parts[1].dtype,
            bias is not None,
        )
    ):
        return None
    if (
        parts is None
        or q.shape[0] < _MIN_ROWS
        or parts[1].dtype not in (torch.bfloat16, torch.float32)
    ):
        return None
    if parts[0].shape[1] % _K_ALIGN or parts[0].shape[0] % _N_ALIGN:
        return None
    if bias is not None and bias.dtype != torch.bfloat16:
        return None
    return _OP_HANDLE(q, parts[0], xs.reshape(-1), parts[1], bias)


def _rotation_group(module: Any) -> Optional[int]:
    """The ConvRot group the forward above can reproduce, else None."""
    try:
        from .diffusion_convrot import convrot_linear_class, is_power_of_four

        if type(module) is not convrot_linear_class():
            return None
        group = module.convrot_groupsize
        if not is_power_of_four(group) or module.in_features % group:
            return None
        return int(group)
    except Exception:  # noqa: BLE001
        return None


def _eligible(module: Any) -> Optional[tuple]:
    """(kind, rotation group or None, scale, weight) for a Linear the fused GEMM can run, else None."""
    from torch import nn

    group = None
    if type(module) is not nn.Linear:
        # any other subclass transforms its input in a way this forward would skip
        group = _rotation_group(module) if convrot_enabled() else None
        if group is None:
            return None
    w = module.weight
    bias = module.bias
    import torch

    # fp16 bias only reaches the sm75 kernel (``_swap_on`` filters per card)
    if bias is not None and bias.dtype not in (torch.bfloat16, torch.float16):
        return None
    # off-grid K runs masked loads, far slower than cuBLAS
    out_f, in_f = getattr(module, "out_features", 0), getattr(module, "in_features", 0)
    if in_f % _K_ALIGN or out_f % _N_ALIGN:
        return None
    parts = _v1_parts(w)
    if parts is not None and parts[1].dtype == torch.bfloat16:
        return ("v1", group, parts[1], w)
    parts = _v2_parts(w)
    if parts is not None and parts[1].dtype in (torch.bfloat16, torch.float32, torch.float16):
        return ("v2", group, parts[1], w)
    return None


def _card_dtypes_ok(module: Any, rec: tuple, f16_card: bool) -> bool:
    import torch

    bias = getattr(module, "bias", None)
    if f16_card:
        return rec[0] == "v2" and (bias is None or bias.dtype == torch.float16)
    scale_dtype = getattr(rec[2], "dtype", None)
    return (bias is None or bias.dtype == torch.bfloat16) and scale_dtype in (
        None,
        torch.bfloat16,
        torch.float32,
    )


def candidates(transformer: Any, rotated_only: bool = False) -> int:
    try:
        recs = (_eligible(m) for m in transformer.modules())
        return sum(1 for r in recs if r is not None and (r[1] is not None or not rotated_only))
    except Exception:  # noqa: BLE001
        return 0


def _gates(capability: Optional[tuple]) -> tuple:
    """(fused GEMM on this arch, rotation kernel on this arch), before any probe."""
    from .diffusion_convrot_quant import rotquant_config

    gemm = arch_config(capability) is not None
    rotq = convrot_enabled() and rotquant_config(capability) is not None
    return gemm, rotq


ROTQ_WITHOUT_GEMM_ENV = "UNSLOTH_DIFFUSION_INT8_ROTQ_WITHOUT_GEMM"
ROTQ_WITHOUT_GEMM_ATTR = "_unsloth_rotq_without_gemm"
# Only sm86 is measured (RTX 3060 / 3090); sm87/sm90/sm121 also race the Triton GEMM but keep today's route.
ROTQ_WITHOUT_GEMM_ARCHS = frozenset({(8, 6)})
# Generic speed layer denoisers opt in by class: each measured faster on sm86 with the passing-check route's bytes.
# Z-Image-Turbo is out: its images differ from both routes.
ROTQ_WITHOUT_GEMM_CLASSES = frozenset(
    {
        "Flux3Transformer2DModel",
        "Flux2Transformer2DModel",
        "QwenImage21Transformer2DModel",
        "MiniMaxH3Transformer3DModel",
        "Krea2Transformer2DModel",
    }
)


def rotq_without_gemm_wanted(transformer: Any) -> bool:
    raw = (os.environ.get(ROTQ_WITHOUT_GEMM_ENV) or "").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return False
    if type(transformer).__name__ in ROTQ_WITHOUT_GEMM_CLASSES:
        return True
    return bool(getattr(transformer, "__dict__", {}).get(ROTQ_WITHOUT_GEMM_ATTR))


def _lost_check(ok: bool, timing: Any) -> bool:
    import math
    try:
        fused, stock = float(timing["fused"]), float(timing["stock"])
    except (KeyError, TypeError, ValueError):
        return False
    return not ok and math.isfinite(fused) and math.isfinite(stock) and stock > 0


def gemm_lost_latency(index: int) -> bool:
    """True only when the latest decision for this card was a completed or stored latency loss to cuBLAS (not a failed
    probe, a raised timer, or force mode); never another tile's stale timing."""
    key = _UNLISTED_KEY.get(index)
    return bool(key is not None and _UNLISTED_PROBE.get(index) and _UNLISTED_LOST.get(key))


def fused_gemm_state(module: Any) -> Optional[bool]:
    """True if any swapped int8 Linear runs the fused GEMM, False if all are rotation-only, None if none is swapped."""
    seen = False
    for m in module.modules() if hasattr(module, "modules") else ():
        rec = getattr(m, "__dict__", {}).get(_REC)
        if rec is None:
            continue
        seen = True
        if len(rec) > 4 and rec[4]:
            return True
    return False if seen else None


def _unlisted_rotated(index: int) -> bool:
    """Unlisted card: ``rotq_h16`` armed for it (probe + its own latency check). Takes no ``diffusion_int8_fused``
    lock: its SwiGLU fusion reaches this through ``rotated_ff`` while holding it."""
    if not convrot_enabled():
        return False
    try:
        from . import diffusion_convrot_quant as cq
        from .diffusion_int8_fused import _act_quant_device_ok, _act_quant_op

        actq = None
        if (index, cq.unlisted_mode()) not in cq._UNLISTED_DEVICE:
            actq = _act_quant_op() if _act_quant_device_ok(index) else None
        return bool(cq.unlisted_device_ok(index, actq))
    except Exception:  # noqa: BLE001
        return False


def rotated_swapped(index: int) -> Optional[bool]:
    """On an unlisted card (outside any trace): True when rotated Linears go through this swap (fused GEMM and the
    ``rotq_h16`` rotation + act quant both on), so the Qwen-Image-2.1 / Z-Image stock fusions stand down. False keeps
    them, exactly as on main. None on a listed arch (``_gates`` decides)."""
    import torch

    cap = torch.cuda.get_device_capability(index)
    if not unlisted_arch(cap) or _gates(cap)[1] or int8_gemm_mode() == "off":
        return None
    return _unlisted_rotated(index) and device_config(index) is not None


def install(
    transformer: Any,
    logger: Any = None,
    offload_active: bool = False,
    device: Any = None,
    exact: bool = False,
) -> int:
    """Idempotent, returns the candidate count; must run before the first compiled forward; block-streamed denoisers need device or keep stock path.
    ``exact``: only the routes bit-identical to torchao's eager Linear (``install_eager``)."""
    if int8_gemm_mode() == "off" or transformer is None:
        return 0
    if device is not None:
        if not streamed_enabled():
            return 0
        return _finalize(transformer, logger, device = device, exact = exact)
    if offload_active:
        return 0
    from .diffusion_int8_fused import resident_cuda_device, run_on_first_call

    if resident_cuda_device(transformer) is not None:
        return _finalize(transformer, logger, exact = exact)
    # Weights not on the GPU yet: arch gate now (status never claims a stock arch), probe + swap at the first forward.
    try:
        import torch

        if not torch.cuda.is_available() or is_rocm_torch(torch):
            return 0
        cap = torch.cuda.get_device_capability(torch.cuda.current_device())
        from . import diffusion_int8_sm100 as _sm100

        sm100 = _sm100.wanted(cap) and _sm100.family_ok(transformer)
        prebuilt = cutlass_wanted(cap) or sm100
        if not prebuilt and (not _triton_version_ok() or _kernels() is None):
            return 0
        gemm, rotq = _gates(cap)
        gemm = gemm or unlisted_wanted(cap) or prebuilt
        if not (gemm or rotq):
            return 0
    except Exception:  # noqa: BLE001
        return 0
    n = candidates(transformer, rotated_only = not gemm)
    if n:
        if sm100:
            # probe at load: the first forward's swap only reads the verdicts
            index = torch.cuda.current_device()
            if _sm100.gemm_ok(index):
                _sm100.rotq_ok(index)
        run_on_first_call(transformer, "int8_gemm", lambda t: _finalize(t, logger, exact = exact))
    return n


def install_eager(
    transformer: Any,
    logger: Any = None,
    offload_active: bool = False,
) -> int:
    """Uncompiled denoiser: only the routes bit-identical to torchao's eager int8 Linear (~3x a bf16 Linear on sm_120):
    fused-dequant GEMM + dense rotation kernel, never ``rotq_h16``, no SwiGLU fusion."""
    if not eager_enabled():
        return 0
    return install(transformer, logger, offload_active = offload_active, exact = True)


def install_streamed_eager(
    transformer: Any,
    device: Any,
    logger: Any = None,
) -> int:
    """``install_eager``'s routes, taken only while a Linear's weight is on the activation's card. Needs a streamer
    that copies into the same parameters; one that swaps them would always fall back."""
    if not (eager_enabled() and streamed_eager_enabled()) or device is None:
        return 0
    return install(transformer, logger, device = device, exact = True)


def _finalize(
    transformer: Any,
    logger: Any = None,
    device: Any = None,
    exact: bool = False,
) -> int:
    count = _swap(transformer, logger, device = device, exact = exact)
    try:
        transformer._unsloth_int8_gemm = count  # the deferred install recorded the candidate count
    except Exception:  # noqa: BLE001
        pass
    return count


def _swap(
    transformer: Any,
    logger: Any = None,
    device: Any = None,
    exact: bool = False,
) -> int:
    from .diffusion_int8_fused import resident_cuda_device

    import torch

    if device is not None:
        try:
            dev = torch.device(device)
        except Exception:  # noqa: BLE001
            return 0
        if dev.type != "cuda" or is_rocm_torch(torch) or not torch.cuda.is_available():
            return 0
    else:
        dev = resident_cuda_device(transformer)
        if dev is None:
            cards = _split_cards(transformer)
            if cards:
                count = sum(_swap_on(transformer, logger, index, exact = exact) for index in cards)
                return count
    if dev is None:
        return 0

    index = dev.index if dev.index is not None else torch.cuda.current_device()
    return _swap_on(transformer, logger, index, streamed = device is not None, exact = exact)


def _split_cards(transformer: Any) -> tuple:
    """The CUDA ordinals of a layer-split denoiser whose every weight sits on a card (NVIDIA), else ()."""
    try:
        import torch

        from .diffusion_layer_split import is_layer_split

        if is_rocm_torch(torch) or not is_layer_split(transformer):
            return ()
        devices = {p.device for p in transformer.parameters()}
    except Exception:  # noqa: BLE001
        return ()
    if not devices or any(d.type != "cuda" or d.index is None for d in devices):
        return ()
    return tuple(sorted(d.index for d in devices))


def _weight_card(module: Any) -> Optional[int]:
    weight = getattr(module, "weight", None)
    dev = getattr(weight, "device", None)
    return dev.index if dev is not None and dev.type == "cuda" else None


def _gemm_probe_jobs(index: int) -> list:
    """``device_config``'s cold-card compiles as warm-up jobs: the arch tile's and the per-shape tiles' ``_probe``, the
    TMA probe, and on an unlisted arch ``unlisted_config``'s (``_unlisted_probe_jobs``). The fallback tile, probed only
    when the arch tile fails, compiles then. Only the serial probes decide; a job just fills the kernel cache."""
    from functools import partial

    import torch

    if index in _DEVICE_CFG or index in _UNLISTED_CARDS:
        return []
    if not (_triton_version_ok() and _kernels() is not None):
        return []
    cap = torch.cuda.get_device_capability(index)
    if unlisted_arch(cap):
        return _unlisted_probe_jobs(index, cap)
    want = arch_config(cap)
    if want is None:
        return []
    jobs: list = []
    if _stored_cfg(index, cap, want) is None:  # stored: a later process reads the verdict back
        cfgs: list = []
        for cfg in (want, *(rule[4] for rule in shape_tiles(cap))):
            if cfg is not None and cfg not in cfgs:
                cfgs.append(cfg)
        jobs = [partial(_probe, index, cfg) for cfg in cfgs]
    tma = tma_config(cap)
    if (
        tma is not None
        and _tensor_descriptor() is not None
        and not isinstance(_stored_verdict(index, f"tma|{_cfg_key(tma)}"), bool)
    ):
        jobs.append(partial(_probe, index, tma, tma = True))
    return jobs


def _stored_verdict(index: int, slot: str) -> Any:
    """The persisted verdict in ``slot`` for card ``index``, or None. Never raises."""
    try:
        return _cfg_store(index).get(f"cuda:{int(index)}", slot)
    except Exception:  # noqa: BLE001
        return None


def _unlisted_probe_jobs(
    index: int,
    cap: tuple,
    settled: bool = True,
) -> list:
    """``unlisted_config``'s cold-card compiles as warm-up jobs: the fallback's probe and each race tile's probe (or the
    stored winner's). Without these an unlisted card (RTX 3090 / 3060 / A10 ...) compiled each one serially on the load
    thread. The race and the latency check launch the variant ``_PROBE_SHAPES[0]`` compiles (M is not specialized; N, K
    on the 16 grid, K a multiple of every BLOCK_K, no bias, bf16 scales), so they need no job of their own.
    ``settled`` False: ``native_config``'s race, which also runs where a settled CUTLASS tile is taken."""
    from functools import partial

    mode = unlisted_mode()
    if not unlisted_wanted(cap, mode):
        return []
    fallback = _stored_verdict(index, f"unlisted|{_cfg_key(_FALLBACK_CONFIG)}")
    if fallback is False:
        return []  # a refused fallback ends unlisted_config: no race, no latency check
    jobs: list = []
    if not isinstance(fallback, bool):
        jobs.append(partial(_probe, index, _FALLBACK_CONFIG))
    if mode == "force" or not race_enabled():
        return jobs
    if settled and _cutlass_settled(index, probe = False):
        return jobs
    cached = _race_cache_load(_race_key(index))
    if cached is None:
        jobs += [partial(_probe, index, t) for t in _UNLISTED_RACE_TILES if t != _FALLBACK_CONFIG]
    elif cached != _FALLBACK_CONFIG:
        jobs.append(partial(_probe, index, cached))
    return jobs


# card index -> the early warm-up thread, and once it ran: (rotq, producer, gemm jobs, launches, gelu)
_EARLY_PREWARM: dict = {}
_EARLY_DONE: dict = {}
_EARLY_STOP: dict = {}  # card -> Event a Stop sets: the ROCm builds not started yet are skipped
# cards an open page warmed for no model: the next load adds its attention builds
_EARLY_AHEAD: set = set()
_EARLY_LOCK = threading.Lock()


def _early_prewarm_run(
    index: int,
    rotated: bool,
    producer: bool,
    logger: Any,
    gelu: bool = False,
) -> None:
    try:
        from .diffusion_convrot_quant import (
            gelu_probe_pending,
            prewarm_probe_kernels,
            producer_probe_pending,
            rotq_probes_pending,
        )

        rotq = bool(rotated) and rotq_probes_pending(index)
        prod = bool(rotated and producer) and producer_probe_pending(index)
        gel = bool(rotated and gelu) and gelu_probe_pending(index)
        extra = tuple(_gemm_probe_jobs(index))
        ran = (
            prewarm_probe_kernels(
                index,
                rotq = rotq,
                producer = prod,
                extra = extra,
                logger = logger,
                **({"gelu": True} if gel else {}),
            )
            if (extra or rotq or prod or gel)
            else 0
        )
        _EARLY_DONE[index] = (rotq, prod, len(extra), ran, gel)
    except Exception:  # noqa: BLE001
        pass


def start_early_probe_prewarm(
    index: int,
    *,
    rotated: bool,
    producer: bool,
    logger: Any = None,
    gelu: bool = False,
    attention: Optional[tuple] = None,
) -> bool:
    """Run ``_prewarm_probes``' compiles in a thread during the disk-bound load (saved 10-14 s on a new L4).

    Joined once the pipeline is built, before any timed probe, so no timing runs beside it. Never raises."""
    try:
        from .diffusion_convrot_quant import probe_prewarm_enabled

        if not probe_prewarm_enabled():
            return False
        import torch

        if is_rocm_torch(torch):
            return torch.cuda.is_available() and _start_rdna_parity_prewarm(index, attention)
        if int8_gemm_mode() == "off":
            return False
        from .diffusion_convrot_quant import verdict_file_present

        if verdict_file_present():
            # Pending checks are unreliable this early (verdict keys not settled yet); the swap loads them.
            return False
        # Imported here, not first on the worker: the load may start early, beside the pipeline's own imports.
        from . import diffusion_cuda_graph, diffusion_probe_cache  # noqa: F401

        if not torch.cuda.is_available():
            return False
        with _EARLY_LOCK:
            if index in _EARLY_PREWARM or index in _EARLY_DONE:
                return False
            thread = threading.Thread(
                target = _early_prewarm_run,
                args = (index, rotated, producer, logger) + ((True,) if gelu else ()),
                name = "unsloth-probe-prewarm-early",
                daemon = True,
            )
            # Start before releasing the lock: a joiner that sees the entry must find a started thread
            # (``join()`` on an unstarted one raises and would return before the warm-up ran).
            try:
                thread.start()
            except Exception:  # noqa: BLE001
                return False
            _EARLY_PREWARM[index] = thread
        return True
    except Exception:  # noqa: BLE001
        return False


def _rdna_parity_run(
    index: int,
    attention: Optional[tuple] = None,
    stop: Any = None,
) -> None:
    builds = None
    try:
        import torch

        from .diffusion_native_w8a8_rdna import first_start, prepare

        device = torch.device("cuda", int(index))
        if attention is not None and first_start(device):
            from .diffusion_int8_attention import prebuild_check_kernels
            builds = threading.Thread(
                target = prebuild_check_kernels,
                args = (index, *attention, stop),
                name = "unsloth-int8-attention-early",
                daemon = True,
            )
            builds.start()
        prepare(device, stop)
        if stop is None or not stop.is_set():
            _EARLY_DONE[index] = ("rdna_parity",)
    except Exception:  # noqa: BLE001
        pass
    finally:
        # joined with this thread, so no timed check runs beside a build
        if builds is not None and builds.ident is not None:
            builds.join()


def _rdna_attention_run(index: int, attention: tuple, stop: Any, earlier: Any) -> None:
    from .diffusion_int8_attention import prebuild_check_kernels
    prebuild_check_kernels(index, *attention, stop)
    if earlier is not None:
        earlier.join()


def _start_rdna_parity_prewarm(index: int, attention: Optional[tuple] = None) -> bool:
    """ROCm RDNA: ``diffusion_native_w8a8_rdna.prepare`` (cold Triton compiles) beside the load's reads; its lock
    makes the load's own call wait for it. ``attention`` = (heads, head dim) of a DiT whose INT8 attention check
    follows: its kernels are built beside it on a first start. Never raises."""
    try:
        from .diffusion_native_w8a8_rdna import rdna_triton_disabled

        if rdna_triton_disabled():
            return False
        with _EARLY_LOCK:
            stop = threading.Event()
            target, args = _rdna_parity_run, (index, attention, stop)
            ahead = index in _EARLY_AHEAD
            _EARLY_AHEAD.discard(index)
            if index in _EARLY_PREWARM or index in _EARLY_DONE:
                if attention is None or not ahead:
                    return False
                stop = _EARLY_STOP.get(index, stop)
                target = _rdna_attention_run
                args = (index, attention, stop, _EARLY_PREWARM.get(index))
            thread = threading.Thread(
                target = target,
                args = args,
                name = "unsloth-rdna-parity-early",
                daemon = True,
            )
            try:
                thread.start()
            except Exception:  # noqa: BLE001
                return False
            _EARLY_PREWARM[index] = thread
            _EARLY_STOP[index] = stop
        return True
    except Exception:  # noqa: BLE001
        return False


def early_builds_running(index: int) -> bool:
    with _EARLY_LOCK:
        thread = _EARLY_PREWARM.get(index)
    return thread is not None and thread.is_alive()


def stop_early_probe_prewarm() -> None:
    """A Stop: skip the ROCm builds that have not started, then join. A later load builds what is missing."""
    with _EARLY_LOCK:
        for stop in _EARLY_STOP.values():
            stop.set()
    join_early_probe_prewarm()


def join_early_probe_prewarm(index: Optional[int] = None) -> None:
    """Wait for card ``index``'s early warm-up (all when None). No-op under tracing / graph capture. Never raises."""
    native = sys.modules.get(f"{__package__}.diffusion_native_w8a8_cuda")
    if native is not None:
        native.join_prebuild(index)
    with _EARLY_LOCK:
        if not _EARLY_PREWARM:
            return  # nothing started: no torch import, no CUDA query
    try:
        import torch

        if _thread_compiling():
            return
        try:
            capturing = torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()
        except Exception:  # noqa: BLE001
            capturing = False
        if capturing:
            return
        with _EARLY_LOCK:
            items = [(i, t) for i, t in _EARLY_PREWARM.items() if index is None or i == index]
        for i, thread in items:
            thread.join()
            with _EARLY_LOCK:
                if _EARLY_PREWARM.get(i) is thread:
                    del _EARLY_PREWARM[i]
                    _EARLY_STOP.pop(i, None)
    except Exception:  # noqa: BLE001
        pass


def _prewarm_probes(index: int, transformer: Any, rotated: bool, logger: Any) -> int:
    join_early_probe_prewarm(index)
    try:
        from .diffusion_convrot_quant import (
            gelu_probe_pending,
            prewarm_probe_kernels,
            probe_prewarm_enabled,
            producer_probe_pending,
            rotq_probes_pending,
        )

        if not probe_prewarm_enabled():
            return 0
        from .diffusion_flux_convrot_fused import gelu_probe_expected, producer_probe_expected

        rotq = bool(rotated) and rotq_probes_pending(index)
        producer = (
            bool(rotated) and producer_probe_expected(transformer) and producer_probe_pending(index)
        )
        gelu = bool(rotated) and gelu_probe_expected(transformer) and gelu_probe_pending(index)
        extra = tuple(_gemm_probe_jobs(index))
        if not (extra or rotq or producer or gelu):
            return 0
        early = _EARLY_DONE.get(index)
        if (
            early is not None
            and early[0] >= rotq
            and early[1] >= producer
            and early[2] >= len(extra)
            and (early[4] if len(early) > 4 else False) >= gelu
        ):
            return early[3]
        return prewarm_probe_kernels(
            index,
            rotq = rotq,
            producer = producer,
            extra = extra,
            logger = logger,
            **({"gelu": True} if gelu else {}),
        )
    except Exception as exc:  # noqa: BLE001 - a warm-up only
        if logger is not None:
            logger.info(
                "diffusion.int8_gemm: probe prewarm skipped (%s: %s)", type(exc).__name__, exc
            )
        return 0


def _swap_on(
    transformer: Any,
    logger: Any,
    index: int,
    streamed: bool = False,
    exact: bool = False,
) -> int:
    """Swap the eligible int8 Linears of ``transformer`` against card ``index``'s probed kernels. On a layer split
    (several cards) only the Linears whose weight sits on ``index``. ``exact``: see ``install_eager``."""
    global _OP_HANDLE
    import torch

    from . import diffusion_int8_cutlass as _cut

    # before any plan (and any early return) of this swap
    was = _cut.paired_rows(index)
    if _cut.set_paired_rows(index, transformer) != was:
        _cut_forget_card(index)
    multi = len(_split_cards(transformer)) > 1
    recs = [(m, _eligible(m)) for m in transformer.modules()]
    recs = [(m, r) for m, r in recs if r is not None and (not multi or _weight_card(m) == index)]
    if streamed:
        # a Linear carrying its own offload hook (a Linear directly in a top-level ModuleList / Sequential): the
        # swapped forward would replace the hooked one and skip its onload
        recs = [
            (m, r)
            for m, r in recs
            if not ("_diffusers_hook" in m.__dict__ or "_hf_hook" in m.__dict__)
        ]
    if not recs:
        return 0
    from .diffusion_convrot_quant import rotquant_device_config

    f16_card = tuple(torch.cuda.get_device_capability(index)) == (7, 5)
    if f16_card:
        recs = [(m, r) for m, r in recs if _card_dtypes_ok(m, r, True)]
        if not recs:
            return 0
    rotated = any(r[1] is not None for _, r in recs)
    sm100 = not f16_card and _sm100_route(index, transformer, logger)
    if sm100:
        join_early_probe_prewarm(index)
    else:
        _prewarm_probes(index, transformer, rotated, logger)
    gemm = device_config(index) is not None or sm100
    triton_gemm = gemm
    rotq = rotated and rotquant_device_config(index) is not None
    if sm100 and rotated and not rotq:
        # exact keeps bit-identical routes only: no sm_100 rotation
        if not exact:
            from .diffusion_convrot_quant import sm100_arm
            rotq = sm100_arm(index)
    elif (
        not gemm
        and not exact
        and rotated
        and not rotq
        and index in _UNLISTED_CARDS
        and tuple(torch.cuda.get_device_capability(index)) in ROTQ_WITHOUT_GEMM_ARCHS
        and unlisted_wanted(torch.cuda.get_device_capability(index))
        and gemm_lost_latency(index)
        and rotq_without_gemm_wanted(transformer)
    ):
        # Triton GEMM lost the sm86 check by 2% (RTX 3060); the rotation + act quant kernel has its own probe and check.
        rotq = _unlisted_rotated(index)
    elif gemm and rotated and not rotq and index in _UNLISTED_CARDS:
        # unlisted card: rotated Linears only with rotq_h16; else the stock fusions keep them, as on main
        rotq = _unlisted_rotated(index)
        if not rotq:
            recs = [(m, r) for m, r in recs if r[1] is None]
            if logger is not None:
                logger.info(
                    "diffusion.int8_gemm: rotated Linears keep the stock path on cuda:%d (rotq_h16 off)",
                    index,
                )
    if not gemm and logger is not None and _UNLISTED_TIMING.get(index):
        t = _UNLISTED_TIMING[index]
        logger.info(
            "diffusion.int8_gemm: fused-dequant GEMM kept off on cuda:%d (latency check: %.0f vs %.0f us cuBLAS)",
            index,
            t["fused"],
            t["stock"],
        )
    if any(r[0] == "v1" for _, r in recs) and not _v1_act_quant_matches(index):
        recs = [(m, r) for m, r in recs if r[0] != "v1"]
    # bf16 cards: the Triton path takes any bias dtype; only the prebuilt kernel needs bf16 bias
    cut_recs = [(m, r) for m, r in recs if f16_card or _card_dtypes_ok(m, r, False)]
    _CUT_TRITON_ON[index] = bool(triton_gemm)
    _swap_reset(index)
    plan = _plan_or_defer(index, cut_recs, triton_gemm, f16_card, logger) if cut_recs else {}
    cut_fused: dict = {}
    # a lost card's held race (``_lost_defer``): its shapes take the op now (cuBLAS until the race, then the winners)
    waiting = (
        set((_CUT_DEFER_KEYS.get(index) or {}).keys())
        if not triton_gemm and not f16_card and _CUT_LOST.get(index)
        else set()
    )
    if plan or waiting:
        import torch as _torch

        dev = _torch.device("cuda", index)
        xs_seen: dict = {}
        act = _torch.float16 if f16_card else _torch.bfloat16
        for m, r in cut_recs:
            wq, ws_ = _payload(r[0], r[3])
            k = int(wq.shape[1])
            if (r[0], k) not in xs_seen:
                xs_seen[(r[0], k)] = _xs_dtype(r[0], r[3], k, dev, act)
            key = (
                wq.shape[0],
                k,
                xs_seen[(r[0], k)],
                ws_.dtype,
                getattr(m, "bias", None) is not None,
            )
            cut_fused[id(m)] = _cutlass_fused(index, *key) or (
                bool(waiting) and _cut_key(*key) in waiting
            )
        gemm = gemm or any(cut_fused.values())
    if not triton_gemm:
        recs = [(m, r) for m, r in recs if (rotq and r[1] is not None) or cut_fused.get(id(m))]
    if not recs:
        return 0
    count = 0
    global _OP16_HANDLE
    with _LOCK:
        if f16_card:
            _OP16_HANDLE = _op16()
            if _OP16_HANDLE is None:
                return 0
        elif gemm:
            _OP_HANDLE = _op()
            if _OP_HANDLE is None:
                return 0
        for module, rec in recs:
            fused = (triton_gemm or bool(cut_fused.get(id(module)))) and not f16_card
            if f16_card:
                module.__dict__[_F16] = True
            if exact:
                module.__dict__[_EXACT] = True
            else:
                module.__dict__.pop(_EXACT, None)
            if _MARK in module.__dict__:
                if multi:
                    module.__dict__[_REC] = (
                        rec[0],
                        rec[1],
                        bool(rotq and rec[1] is not None),
                        rec[3],
                        fused,
                    )
                count += 1
                continue
            # kind, rotation group, fused rotation + act quant on, the Parameter (no payload alias), fused GEMM on
            module.__dict__[_REC] = (
                rec[0],
                rec[1],
                bool(rotq and rec[1] is not None),
                rec[3],
                fused,
            )
            module.__dict__[_MARK] = module.__dict__.get("forward", _NO_PREV)
            module.forward = types.MethodType(_linear_forward, module)
            module.__dict__[_FWD] = module.forward
            count += 1
        ff = (
            _install_swiglu_ff(
                transformer,
                index,
                streamed = streamed and not multi and swiglu_streamed_enabled(),
            )
            if rotq and not exact
            else 0
        )
    if logger is not None and plan:
        n_cut = sum(1 for v in cut_fused.values() if v)
        logger.info(
            "diffusion.int8_gemm: %d int8 Linear(s) on cuda:%d run the prebuilt CUTLASS GEMM (%d weight shape(s) %s)",
            n_cut,
            index,
            len(plan),
            "on this card family's fixed tile, no race"
            if index in _CUT_SETTLED
            else "won the race against " + ("the Triton kernel" if triton_gemm else "cuBLAS"),
        )
    if logger is not None and count:
        from .diffusion_convrot_quant import _H16_DEVICE
        timing = _UNLISTED_TIMING.get(index) if gemm else None
        logger.info(
            "diffusion.int8_gemm: %d int8 Linear(s) %s on sm_%d%d%s%s%s%s",
            count,
            (
                "run the fused-dequant GEMM (bf16 out"
                + (", TMA loads)" if _DEVICE_TMA.get(index) else ")")
            )
            if gemm
            else "keep cuBLAS",
            *torch.cuda.get_device_capability(index),
            f" (latency check: {timing['fused']:.0f} vs {timing['stock']:.0f} us cuBLAS"
            + (f", tile {timing['tile']}" if timing.get("tile") else "")
            + (
                " of "
                + " / ".join(
                    f"{t[0]}x{t[1]}x{t[2]} {us:.0f} us" for t, us in timing["race"].items()
                )
                + " held"
                if timing.get("race")
                else ""
            )
            + ")"
            if timing
            else "",
            (
                ", ConvRot rotation fused into the act quant ("
                + (
                    "prebuilt sm_100 butterfly kernel"
                    if _H16_DEVICE.get(index) == "sm100" and not exact
                    else "H16 x H16 kernel"
                    if _H16_DEVICE.get(index) and not exact
                    else "dense rotation kernel"
                )
                + ")"
            )
            if rotq
            else "",
            (
                f", one act quant for gate / value on {ff} SwiGLU MLP(s)"
                + (
                    " + the SiLU product fused into the down projection's act quant"
                    if _swiglu_on(index)
                    else ""
                )
            )
            if ff
            else "",
            ", eager: bit-identical routes only" if exact else "",
        )
    return count


def after_layer_split(transformer: Any, logger: Any = None) -> dict:
    """Run once a layer split placed ``transformer``'s blocks, before its first forward: re-home the fused int8 / QKV
    records built while it sat on one card (``diffusion_int8_fused.relocate_after_layer_split``), and probe each card's
    GEMM tiles so the int8 Linears swapped before the split run their own card's kernel; each RoPE patch's probe map
    covers every card. Idempotent; a no-op on a denoiser that is not split."""
    out: dict = {"cards": (), "gemm": 0}
    cards = _split_cards(transformer)
    if len(cards) < 2:
        return out
    out["cards"] = cards
    try:
        from .diffusion_int8_fused import relocate_after_layer_split
        out.update(relocate_after_layer_split(transformer, logger))
    except Exception as exc:  # noqa: BLE001 - the stock paths stay correct
        if logger is not None:
            logger.warning(
                "diffusion.int8_gemm: fused record re-home after the layer split failed (%s)", exc
            )
    try:
        from .diffusion_qwenimage21_rope import probe_split_cards
        out["rope_cards"] = probe_split_cards(cards)
    except Exception:  # noqa: BLE001 - an unprobed card keeps the complex RoPE
        pass
    try:
        from .diffusion_zimage_fused import probe_split_cards as zimage_probe
        out["zimage_rope_cards"] = zimage_probe(cards)
    except Exception:  # noqa: BLE001 - an unprobed card keeps the complex RoPE
        pass
    if int8_gemm_mode() != "off" and any(_MARK in m.__dict__ for m in transformer.modules()):
        try:
            # an eager install keeps its bit-identical routes on every card
            exact = any(
                m.__dict__.get(_EXACT) for m in transformer.modules() if _MARK in m.__dict__
            )
            out["gemm"] = sum(_swap_on(transformer, logger, index, exact = exact) for index in cards)
        except Exception as exc:  # noqa: BLE001
            if logger is not None:
                logger.warning(
                    "diffusion.int8_gemm: per-card swap after the layer split failed (%s)", exc
                )
    return out


def uninstall(transformer: Any = None) -> None:
    if transformer is None:
        return
    from .diffusion_int8_fused import cancel_first_call

    cancel_first_call(transformer, "int8_gemm")
    with _LOCK:
        for module in transformer.modules():
            if module.__dict__.pop(_FF_MARK, None) is not None:
                fwd = module.__dict__.get("forward")
                if getattr(fwd, "__func__", None) in (_swiglu_ff_forward, _krea2_ff_forward):
                    module.__dict__.pop("forward", None)
            module.__dict__.pop(_F16, None)
            module.__dict__.pop(_EXACT, None)
            prev = module.__dict__.pop(_MARK, None)
            if prev is None:
                continue
            module.__dict__.pop(_REC, None)
            module.__dict__.pop(_FWD, None)
            if prev is _NO_PREV:
                module.__dict__.pop("forward", None)
            else:
                module.forward = prev


def is_installed(module: Any) -> bool:
    d = getattr(module, "__dict__", {})
    return _MARK in d or _FF_MARK in d


def call_count() -> int:
    return _CALLS[0]


def tma_call_count() -> int:
    return _TMA_CALLS[0]
