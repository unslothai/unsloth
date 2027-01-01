# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Fused ConvRot rotation and int8 per-row quant, bit-identical to stock except the H16 variant."""

from __future__ import annotations

import os
import types
from functools import lru_cache
from typing import Any, Optional
from .rocm_bf16 import is_rocm_torch
from .triton_closure_globals import publishes_closure_globals
from . import diffusion_int8_lora_columns as _lora_columns
from .diffusion_compiling import is_compiling as _thread_compiling

INT8_ROTQUANT_ENV = "UNSLOTH_DIFFUSION_INT8_ROTQUANT"
INT8_ROTQUANT_H16_ENV = "UNSLOTH_DIFFUSION_INT8_ROTQUANT_H16"
INT8_ROTQUANT_SWIGLU_ENV = "UNSLOTH_DIFFUSION_INT8_ROTQUANT_SWIGLU"
INT8_ROTQUANT_PRODUCER_ENV = "UNSLOTH_DIFFUSION_INT8_ROTQUANT_PRODUCER"
_OP_NAMESPACE = "unsloth_studio"
_ROTQ_OP_NAME = "convrot_act_quant_int8"
_SWIGLU_OP_NAME = "convrot_swiglu_act_quant_int8"
_PRODUCER_OP_NAME = "convrot_producer_act_quant_int8"
_SITU_OP_NAME = "convrot_situ_act_quant_int8"
_GELU_OP_NAME = "convrot_gelu_act_quant_int8"

# (BLOCK_M group rows, BLOCK_K, num_warps, num_stages) per (major, minor); absent = stock unless forced.
_ROTQ_CONFIG = {
    (8, 0): (128, 32, 8, 3),  # A100
    (8, 9): (128, 32, 8, 3),  # L4
    (12, 0): (128, 32, 8, 4),  # RTX PRO 6000
}
_ROTQ_FALLBACK = (128, 32, 8, 3)
_ROTQ_GROUPS = (256,)
# Per-K tiles: first match wins, bounds inclusive; tiles whose BLOCK_M can't hold a row skipped.
_ROTQ_NARROW = (64, 32, 4, 3)
_ROTQ_K_TILES: dict = {
    cap: ((256, 8192, _ROTQ_NARROW), (11264, 16384, _ROTQ_NARROW))
    for cap in ((8, 0), (8, 9), (12, 0))
}

# (QMIN, QMAX, DIV, EPS); v1 is torchao's reduced-range quant, v2 is Int8Tensor.from_hp(PerRow).
_ROTQ_QPARAMS = {
    "v1": (-127.0, 127.0, 127.0, 1e-5),
    "v2": (-128.0, 127.0, 127.5, 1.1920928955078125e-07),
    # EPS is the clamp floor; DIV is fp32(1 / 127), which ATen's CUDA div_(127.0) multiplies by.
    "native": (-127.0, 127.0, 0.007874015718698502, 1e-12),
}
# device index -> probed rotq tile (None = stock)
_ROTQ_DEVICE: dict = {}
_ROTQ_DEVICE_K: dict = {}
_ROTQ_CALLS = [0]
# Traced forwards read this: dynamo must not trace into the lru_cache'd registration.
_ROTQ_HANDLE: Any = None
# device index -> passing rotq_h16 mode ("ieee" / "tf32x3"; falsy = dense rotq_i8)
_H16_DEVICE: dict = {}
_SWIGLU_DEVICE: dict = {}
_H16_CALLS = [0]
_SWIGLU_CALLS = [0]
_SWIGLU_HANDLE: Any = None
_PRODUCER_DEVICE: dict = {}
_PRODUCER_CALLS = [0]
_PRODUCER_HANDLE: Any = None
_PRODUCER_VERDICT_OFF: set = (
    set()
)  # devices whose last load had the switch off; the probe verdict is kept
_SITU_DEVICE: dict = {}
_SITU_CALLS = [0]
_SITU_HANDLE: Any = None
_SITU_OFF: set = set()
_GELU_DEVICE: dict = {}
_GELU_CALLS = [0]
_GELU_HANDLE: Any = None
_GELU_OFF: set = set()
# 128 tile rows overflow 100 KB of shared memory.
_H16_TILE_ROWS = 16
_H16_WARPS = 4
_H16_WARPS_TWO_PASS = 8
# tf32x3 where the fp32 FMA rate is a fraction of tf32; sm86 / sm89 / sm120 keep IEEE FMAs.
_H16_TF32X3_ARCHS = ((8, 0), (9, 0), (10, 0), (10, 3))
# max chunks per row to unroll (a longer unrolled row overflows sm100 TMEM)
_H16_UNROLL_MAX = 4


def _env_mode(name: str) -> str:
    raw = (os.environ.get(name) or "").strip().lower()
    if raw in ("0", "off", "false", "no"):
        return "off"
    if raw in ("1", "on", "true", "yes", "force"):
        return "force"
    return "auto"


def rotquant_enabled() -> bool:
    return _env_mode(INT8_ROTQUANT_ENV) != "off"


def rotquant_h16_enabled() -> bool:
    return _env_mode(INT8_ROTQUANT_H16_ENV) != "off"


def rotquant_swiglu_enabled() -> bool:
    return _env_mode(INT8_ROTQUANT_SWIGLU_ENV) != "off"


def rotquant_producer_enabled() -> bool:
    return _env_mode(INT8_ROTQUANT_PRODUCER_ENV) != "off"


def rotquant_mode() -> str:
    """UNSLOTH_DIFFUSION_INT8_GEMM is the master switch: 0 turns this off, 1 forces it unless this is 0."""
    gemm = _env_mode("UNSLOTH_DIFFUSION_INT8_GEMM")
    own = _env_mode(INT8_ROTQUANT_ENV)
    if gemm == "off" or own == "off":
        return "off"
    if gemm == "force" or own == "force":
        return "force"
    return "auto"


def rotquant_config(capability: Optional[tuple], mode: Optional[str] = None) -> Optional[tuple]:
    """The fused rotation tile for this compute capability, or None (stock rotation)."""
    mode = rotquant_mode() if mode is None else mode
    if mode == "off" or capability is None or not rotquant_enabled():
        return None
    cap = (int(capability[0]), int(capability[1]))
    cfg = _ROTQ_CONFIG.get(cap)
    if cfg is None and mode == "force" and cap >= (8, 0):
        return _ROTQ_FALLBACK
    return cfg


def rotq_k_tiles(capability: Optional[tuple]) -> tuple:
    if capability is None or _env_mode("UNSLOTH_DIFFUSION_INT8_GEMM_TILES") == "off":
        return ()
    return tuple(_ROTQ_K_TILES.get((int(capability[0]), int(capability[1])), ()))


def _triton_ok() -> bool:
    try:
        import re

        import triton

        match = re.match(r"(\d+)\.(\d+)", str(triton.__version__))
        return bool(match) and (int(match.group(1)), int(match.group(2))) >= (3, 2)
    except Exception:  # noqa: BLE001
        return False


def _hip_backend() -> bool:
    try:
        import torch
        return is_rocm_torch(torch)
    except Exception:  # noqa: BLE001
        return False


@lru_cache(maxsize = 1)
@publishes_closure_globals
def _kernels() -> Optional[types.SimpleNamespace]:
    try:
        import triton
        import triton.language as tl
        from triton.language.extra import libdevice
    except Exception:  # noqa: BLE001 - no Triton means the stock path
        return None

    @triton.jit
    def _rbf16(x):
        return x.to(tl.bfloat16).to(tl.float32)

    @triton.jit
    def _swiglu_bf16(g, v):
        # Matches Inductor's silu(g) * v rounding, not ATen's IEEE-divide form.
        gf = g.to(tl.float32)
        silu = _rbf16(gf * tl.sigmoid(gf))
        return (silu * v.to(tl.float32)).to(tl.bfloat16)

    @triton.jit
    def _situ_bf16(g, v):
        # MOSS-Image SiTU-GLU: (4 tanh(g / 4) sigmoid(g)) * (25 tanh(v / 25)) in fp32, one bf16 rounding
        gf = g.to(tl.float32)
        vf = v.to(tl.float32)
        gate = 4.0 * libdevice.tanh(gf / 4.0) * tl.sigmoid(gf)
        return (gate * (25.0 * libdevice.tanh(vf / 25.0))).to(tl.bfloat16)

    if _hip_backend():
        # ROCm's libdevice has no *_rn; with fp fusion off at launch the plain ops are the same IEEE ops
        @triton.jit
        def _gelu_bf16(g):
            y = g.to(tl.float32)
            inner = 0.7978845608028654 * (y + 0.044715 * (y * y * y))
            return (0.5 * y * (1.0 + libdevice.tanh(inner))).to(tl.bfloat16)

    else:

        @triton.jit
        def _gelu_bf16(g):
            # ATen's tanh GELU op for op; *_rn since ptxas FMA-fuses packed f32x2 on sm_100 even with fusion off
            y = g.to(tl.float32)
            cube = libdevice.mul_rn(libdevice.mul_rn(y, y), y)
            inner = libdevice.mul_rn(0.7978845608028654, libdevice.fma_rn(0.044715, cube, y))
            t = libdevice.add_rn(1.0, libdevice.tanh(inner))
            # Plain multiplies: libdevice's mul_rn flushes subnormals, while ATen keeps 0.5 * y there.
            return ((0.5 * y) * t).to(tl.bfloat16)

    @triton.jit
    def gelu_bf16(x_ptr, o_ptr, N, BLOCK: tl.constexpr):
        # ``_gelu_bf16`` alone, for the exhaustive bf16 check (``gelu_matches_reference``)
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = offs < N
        tl.store(o_ptr + offs, _gelu_bf16(tl.load(x_ptr + offs, mask = m, other = 0.0)), mask = m)

    @triton.jit(do_not_specialize = ["M"])
    def rotq_i8(
        x_ptr,
        h_ptr,
        q_ptr,
        s_ptr,
        pa_ptr,
        pb_ptr,
        M,
        NG,
        T,
        stride_pb,
        stride_pt,
        G: tl.constexpr,  # rotation group width
        BLOCK_M: tl.constexpr,  # group rows per program
        BLOCK_K: tl.constexpr,  # K step inside a group
        ROWS: tl.constexpr,  # activation rows per program (from K)
        ROWS_P2: tl.constexpr,  # ROWS next pow2
        QMIN: tl.constexpr,  # int8 clamp min
        QMAX: tl.constexpr,  # int8 clamp max
        DIV: tl.constexpr,  # amax divisor (127)
        EPS: tl.constexpr,  # norm epsilon, per model
        FP32_SCALE: tl.constexpr,  # scale kept in fp32 (torchao >= 0.18)
        NATIVE: tl.constexpr = False,  # NativeWeightOnlyLinear's quant: fp32 s = max(amax, EPS) * DIV, fp32 1 / s
        PRO: tl.constexpr = 0,  # prologue on the loaded bf16 x: 0 none, 2 RMSNorm (no affine) [+ AdaLN]
        MOD: tl.constexpr = False,  # PRO 2: x * (1 + pa) + pb, pa / pb rows (row // T, row % T)
        NORM_EPS: tl.constexpr = 1e-6,  # PRO 2: RMSNorm epsilon
    ):
        # one program = ROWS whole activation rows, so the per-row amax closes inside the tile
        pid = tl.program_id(0)
        t = tl.arange(0, BLOCK_M)
        lr = t // NG
        row = pid.to(tl.int64) * ROWS + lr
        live = (lr < ROWS) & (row < M)
        rg = tl.where(live, row * NG + (t % NG), 0)
        offs_k = tl.arange(0, BLOCK_K)
        offs_n = tl.arange(0, G)
        j = tl.arange(0, ROWS_P2)
        sel = lr[:, None] == j[None, :]
        acc = tl.zeros((BLOCK_M, G), dtype = tl.float32)
        a_ptrs = x_ptr + rg[:, None] * G + offs_k[None, :]
        h_ptrs = h_ptr + offs_k[:, None] * G + offs_n[None, :]
        if PRO == 2:
            # whole-row sum of squares first (fp32), then rs = rsqrt(mean + eps) per row, back on every group row
            ss = tl.zeros((BLOCK_M,), dtype = tl.float32)
            for _k in range(0, G // BLOCK_K):
                a = tl.load(a_ptrs, mask = live[:, None], other = 0.0).to(tl.float32)
                ss += tl.sum(a * a, axis = 1)
                a_ptrs += BLOCK_K
            a_ptrs -= G
            rss = tl.sum(tl.where(sel, ss[:, None], 0.0), axis = 0)
            rs = libdevice.rsqrt(rss / (NG * G) + NORM_EPS)
            rs_t = tl.max(tl.where(sel, rs[None, :], 0.0), axis = 1)
            if MOD:
                pbase = (row // T) * stride_pb + (row % T) * stride_pt + (t % NG) * G
                p_off = pbase[:, None] + offs_k[None, :]
        for _k in range(0, G // BLOCK_K):
            a = tl.load(a_ptrs, mask = live[:, None], other = 0.0)
            if PRO == 2:
                # diffusers RMSNorm (bf16 out), then the block's AdaLN modulation in fp32, one bf16 round
                a = _rbf16(a.to(tl.float32) * rs_t[:, None])
                if MOD:
                    sc = tl.load(pa_ptr + p_off, mask = live[:, None], other = 0.0).to(tl.float32)
                    sh = tl.load(pb_ptr + p_off, mask = live[:, None], other = 0.0).to(tl.float32)
                    a = libdevice.fma_rn(a, sc + 1.0, sh)
                    p_off += BLOCK_K
                a = a.to(tl.bfloat16)
            acc = tl.dot(a, tl.load(h_ptrs), acc, out_dtype = tl.float32)
            a_ptrs += BLOCK_K
            h_ptrs += BLOCK_K * G
        z = _rbf16(acc)
        # FP32_SCALE (torchao >= 0.18 Int8Tensor) keeps the reciprocal and the product in fp32.
        amax = tl.max(tl.where(sel, tl.max(tl.abs(z), axis = 1)[:, None], 0.0), axis = 0)
        if NATIVE:
            # As _int_mm_rows on CUDA: DIV is fp32(1 / 127), multiplied as ATen does for a scalar divisor.
            s = libdevice.mul_rn(tl.maximum(amax, EPS), DIV)
            inv = libdevice.div_rn(tl.full((ROWS_P2,), 1.0, tl.float32), s)
        else:
            s = _rbf16(tl.maximum(_rbf16(libdevice.div_rn(amax, DIV)), EPS))
            inv = libdevice.div_rn(tl.full((ROWS_P2,), 1.0, tl.float32), s)
            if not FP32_SCALE:
                inv = _rbf16(inv)
        inv_t = tl.max(tl.where(sel, inv[None, :], 0.0), axis = 1)
        p = z * inv_t[:, None]
        if not FP32_SCALE and not NATIVE:
            p = _rbf16(p)
        p = libdevice.rint(p)
        p = tl.minimum(tl.maximum(p, QMIN), QMAX)
        tl.store(q_ptr + rg[:, None] * G + offs_n[None, :], p.to(tl.int8), mask = live[:, None])
        srow = pid.to(tl.int64) * ROWS + j
        tl.store(s_ptr + srow, s.to(s_ptr.dtype.element_ty), mask = (j < ROWS) & (srow < M))

    @triton.jit
    def _h16_tile(
        x_ptr,
        v_ptr,
        gidx,
        live,
        h,
        h32,
        TM: tl.constexpr,  # 256-wide groups per tile
        SWIGLU: tl.constexpr,  # fuse swiglu before rotation
        TF32X3: tl.constexpr,  # tf32x3 dot for fp32 accuracy
    ):
        # X[a, b] = x[16 a + b]; Y = X . H16 on tensor cores (H16 entries +-1/4: exact products), Z = H16 . Y in fp32.
        offs = tl.arange(0, 256)
        ptrs = gidx[:, None] * 256 + offs[None, :]
        x = tl.load(x_ptr + ptrs, mask = live[:, None], other = 0.0)
        if SWIGLU:
            x = _swiglu_bf16(x, tl.load(v_ptr + ptrs, mask = live[:, None], other = 0.0))
        y = tl.dot(tl.reshape(x, (TM * 16, 16)), h, out_dtype = tl.float32)
        y = tl.reshape(tl.permute(tl.reshape(y, (TM, 16, 16)), (0, 2, 1)), (TM * 16, 16))
        if TF32X3:
            z = tl.dot(y, h32, input_precision = "tf32x3", out_dtype = tl.float32)
        else:
            z = tl.dot(y, h32, input_precision = "ieee", out_dtype = tl.float32)
        z = tl.reshape(tl.permute(tl.reshape(z, (TM, 16, 16)), (0, 2, 1)), (TM, 256))
        return _rbf16(z)

    @triton.jit
    def _h16_quant_store(
        z,
        inv_t,
        q_ptr,
        gidx,
        live,
        row,
        QMIN: tl.constexpr,  # int8 clamp min
        QMAX: tl.constexpr,  # int8 clamp max
        FP32_SCALE: tl.constexpr,  # scale kept in fp32 (torchao >= 0.18)
        TAIL: tl.constexpr,  # bytes left free after each row of codes (LoRA columns)
    ):
        offs = tl.arange(0, 256)
        p = z * inv_t[:, None]
        if not FP32_SCALE:
            p = _rbf16(p)
        p = libdevice.rint(p)
        p = tl.minimum(tl.maximum(p, QMIN), QMAX)
        q_ptrs = q_ptr + gidx[:, None] * 256 + offs[None, :]
        if TAIL > 0:
            q_ptrs = q_ptrs + tl.where(live, row, 0)[:, None] * TAIL
        tl.store(q_ptrs, p.to(tl.int8), mask = live[:, None])

    @triton.jit
    def _h16_amax_chunk(
        c,
        amax,
        x_ptr,
        v_ptr,
        row,
        gl,
        M,
        NG,
        h,
        h32,
        CG: tl.constexpr,  # groups per chunk
        ROWS: tl.constexpr,  # activation rows per program (from K)
        SWIGLU: tl.constexpr,  # fuse swiglu before rotation
        TF32X3: tl.constexpr,  # tf32x3 dot for fp32 accuracy
    ):
        live = row < M
        gidx = tl.where(live, row * NG + c * CG + gl, 0)
        z = _h16_tile(x_ptr, v_ptr, gidx, live, h, h32, ROWS * CG, SWIGLU, TF32X3)
        m = tl.where(live, tl.max(tl.abs(z), axis = 1), 0.0)
        return tl.maximum(amax, tl.max(tl.reshape(m, (ROWS, CG)), axis = 1))

    @triton.jit
    def _h16_quant_chunk(
        c,
        inv_t,
        x_ptr,
        v_ptr,
        q_ptr,
        row,
        gl,
        M,
        NG,
        h,
        h32,
        CG: tl.constexpr,  # groups per chunk
        ROWS: tl.constexpr,  # activation rows per program (from K)
        SWIGLU: tl.constexpr,  # fuse swiglu before rotation
        TF32X3: tl.constexpr,  # tf32x3 dot for fp32 accuracy
        QMIN: tl.constexpr,  # int8 clamp min
        QMAX: tl.constexpr,  # int8 clamp max
        FP32_SCALE: tl.constexpr,  # scale kept in fp32 (torchao >= 0.18)
        TAIL: tl.constexpr,
    ):
        live = row < M
        gidx = tl.where(live, row * NG + c * CG + gl, 0)
        z = _h16_tile(x_ptr, v_ptr, gidx, live, h, h32, ROWS * CG, SWIGLU, TF32X3)
        _h16_quant_store(z, inv_t, q_ptr, gidx, live, row, QMIN, QMAX, FP32_SCALE, TAIL)

    @triton.jit(do_not_specialize = ["M"])
    def rotq_h16(
        x_ptr,
        v_ptr,
        h_ptr,
        h32_ptr,
        q_ptr,
        s_ptr,
        M,
        NG,
        NCH: tl.constexpr,  # chunks per row
        CG: tl.constexpr,  # groups per chunk
        ROWS: tl.constexpr,  # activation rows per program (from K)
        ONE_PASS: tl.constexpr,  # whole row fits one chunk
        UNROLL: tl.constexpr,  # unroll the chunk loop
        SWIGLU: tl.constexpr,  # fuse swiglu before rotation
        TF32X3: tl.constexpr,  # tf32x3 dot for fp32 accuracy
        QMIN: tl.constexpr,  # int8 clamp min
        QMAX: tl.constexpr,  # int8 clamp max
        DIV: tl.constexpr,  # amax divisor (127)
        EPS: tl.constexpr,  # norm epsilon, per model
        FP32_SCALE: tl.constexpr,  # scale kept in fp32 (torchao >= 0.18)
        TAIL: tl.constexpr = 0,
    ):
        # ONE_PASS: rotate, amax, quantize from registers. Else an amax pass, then recompute + quant (row re-read from L2).
        TM: tl.constexpr = ROWS * CG
        pid = tl.program_id(0)
        t = tl.arange(0, TM)
        row = pid.to(tl.int64) * ROWS + t // CG
        gl = t % CG
        o16 = tl.arange(0, 16)
        h = tl.load(h_ptr + o16[:, None] * 16 + o16[None, :])
        h32 = tl.load(h32_ptr + o16[:, None] * 16 + o16[None, :])
        if ONE_PASS:
            live = row < M
            gidx = tl.where(live, row * NG + gl, 0)
            z = _h16_tile(x_ptr, v_ptr, gidx, live, h, h32, TM, SWIGLU, TF32X3)
            m = tl.where(live, tl.max(tl.abs(z), axis = 1), 0.0)
            amax = tl.max(tl.reshape(m, (ROWS, CG)), axis = 1)
        else:
            amax = tl.zeros((ROWS,), dtype = tl.float32)
            if UNROLL:
                for c in tl.static_range(NCH):
                    amax = _h16_amax_chunk(
                        c, amax, x_ptr, v_ptr, row, gl, M, NG, h, h32, CG, ROWS, SWIGLU, TF32X3
                    )
            else:
                for c in range(0, NCH):
                    amax = _h16_amax_chunk(
                        c, amax, x_ptr, v_ptr, row, gl, M, NG, h, h32, CG, ROWS, SWIGLU, TF32X3
                    )
        # s = bf16(max(bf16(amax / DIV), EPS)), q = clamp(rint(bf16(z * bf16(1 / s)))), as rotq_i8
        s = _rbf16(tl.maximum(_rbf16(libdevice.div_rn(amax, DIV)), EPS))
        inv = libdevice.div_rn(tl.full((ROWS,), 1.0, tl.float32), s)
        if not FP32_SCALE:
            inv = _rbf16(inv)
        inv_t = tl.reshape(tl.broadcast_to(inv[:, None], (ROWS, CG)), (TM,))
        if ONE_PASS:
            _h16_quant_store(z, inv_t, q_ptr, gidx, live, row, QMIN, QMAX, FP32_SCALE, TAIL)
        elif UNROLL:
            for c in tl.static_range(NCH):
                _h16_quant_chunk(
                    c,
                    inv_t,
                    x_ptr,
                    v_ptr,
                    q_ptr,
                    row,
                    gl,
                    M,
                    NG,
                    h,
                    h32,
                    CG,
                    ROWS,
                    SWIGLU,
                    TF32X3,
                    QMIN,
                    QMAX,
                    FP32_SCALE,
                    TAIL,
                )
        else:
            for c in range(0, NCH):
                _h16_quant_chunk(
                    c,
                    inv_t,
                    x_ptr,
                    v_ptr,
                    q_ptr,
                    row,
                    gl,
                    M,
                    NG,
                    h,
                    h32,
                    CG,
                    ROWS,
                    SWIGLU,
                    TF32X3,
                    QMIN,
                    QMAX,
                    FP32_SCALE,
                    TAIL,
                )
        srow = pid.to(tl.int64) * ROWS + tl.arange(0, ROWS)
        tl.store(s_ptr + srow, s.to(s_ptr.dtype.element_ty), mask = srow < M)

    @triton.jit
    def _h16x_load(
        g_ptr,
        v_ptr,
        a_ptr,
        row,
        grp,
        live,
        sg,
        sv,
        NA,
        SEQ,
        sab,
        sas,
        sah,
        CAT: tl.constexpr,  # groups below NA come from the attention prefix
        HD: tl.constexpr,  # prefix head width
        ACT: tl.constexpr,  # 0 SwiGLU, 1 SiTU-GLU, 2 GELU(tanh) of the gate alone (no value load)
    ):
        # bf16 [TM, 256] of the activation the producer would have written: silu(gate) * value, after the prefix
        offs = tl.arange(0, 256)
        if CAT:
            pre = live & (grp < NA)
            col = grp[:, None] * 256 + offs[None, :]
            b = row // SEQ
            s = row - b * SEQ
            a_off = b[:, None] * sab + s[:, None] * sas + (col // HD) * sah + (col % HD)
            xa = tl.load(a_ptr + a_off, mask = pre[:, None], other = 0.0)
            mlp = live & (grp >= NA)
            mcol = tl.where(mlp, grp - NA, 0)[:, None] * 256 + offs[None, :]
            g = tl.load(g_ptr + row[:, None] * sg + mcol, mask = mlp[:, None], other = 0.0)
            if ACT == 2:
                prod = _gelu_bf16(g)
            else:
                v = tl.load(v_ptr + row[:, None] * sv + mcol, mask = mlp[:, None], other = 0.0)
                if ACT == 1:
                    prod = _situ_bf16(g, v)
                else:
                    prod = _swiglu_bf16(g, v)
            x = tl.where(pre[:, None], xa, prod)
        else:
            col = grp[:, None] * 256 + offs[None, :]
            g = tl.load(g_ptr + row[:, None] * sg + col, mask = live[:, None], other = 0.0)
            if ACT == 2:
                x = _gelu_bf16(g)
            else:
                v = tl.load(v_ptr + row[:, None] * sv + col, mask = live[:, None], other = 0.0)
                if ACT == 1:
                    x = _situ_bf16(g, v)
                else:
                    x = _swiglu_bf16(g, v)
        return x

    @triton.jit
    def _h16x_rot(
        x,
        h,
        h32,
        TM: tl.constexpr,  # 256-wide groups per tile
        TF32X3: tl.constexpr,  # tf32x3 dot for fp32 accuracy
    ):
        # _h16_tile's rotation, op for op
        y = tl.dot(tl.reshape(x, (TM * 16, 16)), h, out_dtype = tl.float32)
        y = tl.reshape(tl.permute(tl.reshape(y, (TM, 16, 16)), (0, 2, 1)), (TM * 16, 16))
        if TF32X3:
            z = tl.dot(y, h32, input_precision = "tf32x3", out_dtype = tl.float32)
        else:
            z = tl.dot(y, h32, input_precision = "ieee", out_dtype = tl.float32)
        z = tl.reshape(tl.permute(tl.reshape(z, (TM, 16, 16)), (0, 2, 1)), (TM, 256))
        return _rbf16(z)

    @triton.jit
    def _h16x_chunk(
        c,
        g_ptr,
        v_ptr,
        a_ptr,
        row,
        gl,
        M,
        NG,
        sg,
        sv,
        NA,
        SEQ,
        sab,
        sas,
        sah,
        h,
        h32,
        CG: tl.constexpr,  # groups per chunk
        ROWS: tl.constexpr,  # activation rows per program
        CAT: tl.constexpr,
        HD: tl.constexpr,
        TF32X3: tl.constexpr,
        ACT: tl.constexpr,
    ):
        grp = c * CG + gl
        live = (row < M) & (grp < NG)  # padded one-pass tiles mask the groups past the row
        r = tl.where(live, row, 0)
        x = _h16x_load(
            g_ptr, v_ptr, a_ptr, r, grp, live, sg, sv, NA, SEQ, sab, sas, sah, CAT, HD, ACT
        )
        return _h16x_rot(x, h, h32, ROWS * CG, TF32X3)

    @triton.jit
    def _h16x_amax(
        c,
        amax,
        g_ptr,
        v_ptr,
        a_ptr,
        row,
        gl,
        M,
        NG,
        sg,
        sv,
        NA,
        SEQ,
        sab,
        sas,
        sah,
        h,
        h32,
        CG: tl.constexpr,
        ROWS: tl.constexpr,
        CAT: tl.constexpr,
        HD: tl.constexpr,
        TF32X3: tl.constexpr,
        ACT: tl.constexpr,
    ):
        z = _h16x_chunk(
            c,
            g_ptr,
            v_ptr,
            a_ptr,
            row,
            gl,
            M,
            NG,
            sg,
            sv,
            NA,
            SEQ,
            sab,
            sas,
            sah,
            h,
            h32,
            CG,
            ROWS,
            CAT,
            HD,
            TF32X3,
            ACT,
        )
        m = tl.where(row < M, tl.max(tl.abs(z), axis = 1), 0.0)
        return tl.maximum(amax, tl.max(tl.reshape(m, (ROWS, CG)), axis = 1))

    @triton.jit
    def _h16x_quant(
        c,
        inv_t,
        g_ptr,
        v_ptr,
        a_ptr,
        q_ptr,
        row,
        gl,
        M,
        NG,
        sg,
        sv,
        NA,
        SEQ,
        sab,
        sas,
        sah,
        h,
        h32,
        CG: tl.constexpr,
        ROWS: tl.constexpr,
        CAT: tl.constexpr,
        HD: tl.constexpr,
        TF32X3: tl.constexpr,
        QMIN: tl.constexpr,
        QMAX: tl.constexpr,
        FP32_SCALE: tl.constexpr,
        ACT: tl.constexpr,  # 0 SwiGLU, 1 SiTU-GLU
        TAIL: tl.constexpr,
    ):
        z = _h16x_chunk(
            c,
            g_ptr,
            v_ptr,
            a_ptr,
            row,
            gl,
            M,
            NG,
            sg,
            sv,
            NA,
            SEQ,
            sab,
            sas,
            sah,
            h,
            h32,
            CG,
            ROWS,
            CAT,
            HD,
            TF32X3,
            ACT,
        )
        live = (row < M) & (c * CG + gl < NG)
        gidx = tl.where(live, row * NG + c * CG + gl, 0)
        _h16_quant_store(z, inv_t, q_ptr, gidx, live, row, QMIN, QMAX, FP32_SCALE, TAIL)

    @triton.jit(do_not_specialize = ["M", "SEQ"])
    def rotq_h16x(
        g_ptr,
        v_ptr,
        a_ptr,
        h_ptr,
        h32_ptr,
        q_ptr,
        s_ptr,
        M,
        NG,
        sg,
        sv,
        NA,
        SEQ,
        sab,
        sas,
        sah,
        NCH: tl.constexpr,  # chunks per row
        CG: tl.constexpr,  # groups per chunk
        ROWS: tl.constexpr,  # activation rows per program
        ONE_PASS: tl.constexpr,  # whole row fits one chunk
        UNROLL: tl.constexpr,  # unroll the chunk loop
        CAT: tl.constexpr,  # attention prefix before the SwiGLU product (one row = [prefix | product])
        HD: tl.constexpr,  # prefix head width
        TF32X3: tl.constexpr,
        QMIN: tl.constexpr,
        QMAX: tl.constexpr,
        DIV: tl.constexpr,
        EPS: tl.constexpr,
        FP32_SCALE: tl.constexpr,
        ACT: tl.constexpr,  # 0 SwiGLU, 1 SiTU-GLU
        TAIL: tl.constexpr = 0,
    ):
        # rotq_h16 with the producer's loads in front: strided SwiGLU halves (and an attention prefix in any layout),
        # so the bf16 activation never reaches HBM. Same rotation, amax and rounding as rotq_h16.
        TM: tl.constexpr = ROWS * CG
        pid = tl.program_id(0)
        t = tl.arange(0, TM)
        row = pid.to(tl.int64) * ROWS + t // CG
        gl = t % CG
        o16 = tl.arange(0, 16)
        h = tl.load(h_ptr + o16[:, None] * 16 + o16[None, :])
        h32 = tl.load(h32_ptr + o16[:, None] * 16 + o16[None, :])
        if ONE_PASS:
            z = _h16x_chunk(
                0,
                g_ptr,
                v_ptr,
                a_ptr,
                row,
                gl,
                M,
                NG,
                sg,
                sv,
                NA,
                SEQ,
                sab,
                sas,
                sah,
                h,
                h32,
                CG,
                ROWS,
                CAT,
                HD,
                TF32X3,
                ACT,
            )
            m = tl.where(row < M, tl.max(tl.abs(z), axis = 1), 0.0)
            amax = tl.max(tl.reshape(m, (ROWS, CG)), axis = 1)
        else:
            amax = tl.zeros((ROWS,), dtype = tl.float32)
            if UNROLL:
                for c in tl.static_range(NCH):
                    amax = _h16x_amax(
                        c,
                        amax,
                        g_ptr,
                        v_ptr,
                        a_ptr,
                        row,
                        gl,
                        M,
                        NG,
                        sg,
                        sv,
                        NA,
                        SEQ,
                        sab,
                        sas,
                        sah,
                        h,
                        h32,
                        CG,
                        ROWS,
                        CAT,
                        HD,
                        TF32X3,
                        ACT,
                    )
            else:
                for c in range(0, NCH):
                    amax = _h16x_amax(
                        c,
                        amax,
                        g_ptr,
                        v_ptr,
                        a_ptr,
                        row,
                        gl,
                        M,
                        NG,
                        sg,
                        sv,
                        NA,
                        SEQ,
                        sab,
                        sas,
                        sah,
                        h,
                        h32,
                        CG,
                        ROWS,
                        CAT,
                        HD,
                        TF32X3,
                        ACT,
                    )
        s = _rbf16(tl.maximum(_rbf16(libdevice.div_rn(amax, DIV)), EPS))
        inv = libdevice.div_rn(tl.full((ROWS,), 1.0, tl.float32), s)
        if not FP32_SCALE:
            inv = _rbf16(inv)
        inv_t = tl.reshape(tl.broadcast_to(inv[:, None], (ROWS, CG)), (TM,))
        if ONE_PASS:
            live = (row < M) & (gl < NG)
            gidx = tl.where(live, row * NG + gl, 0)
            _h16_quant_store(z, inv_t, q_ptr, gidx, live, row, QMIN, QMAX, FP32_SCALE, TAIL)
        elif UNROLL:
            for c in tl.static_range(NCH):
                _h16x_quant(
                    c,
                    inv_t,
                    g_ptr,
                    v_ptr,
                    a_ptr,
                    q_ptr,
                    row,
                    gl,
                    M,
                    NG,
                    sg,
                    sv,
                    NA,
                    SEQ,
                    sab,
                    sas,
                    sah,
                    h,
                    h32,
                    CG,
                    ROWS,
                    CAT,
                    HD,
                    TF32X3,
                    QMIN,
                    QMAX,
                    FP32_SCALE,
                    ACT,
                    TAIL,
                )
        else:
            for c in range(0, NCH):
                _h16x_quant(
                    c,
                    inv_t,
                    g_ptr,
                    v_ptr,
                    a_ptr,
                    q_ptr,
                    row,
                    gl,
                    M,
                    NG,
                    sg,
                    sv,
                    NA,
                    SEQ,
                    sab,
                    sas,
                    sah,
                    h,
                    h32,
                    CG,
                    ROWS,
                    CAT,
                    HD,
                    TF32X3,
                    QMIN,
                    QMAX,
                    FP32_SCALE,
                    ACT,
                    TAIL,
                )
        srow = pid.to(tl.int64) * ROWS + tl.arange(0, ROWS)
        tl.store(s_ptr + srow, s.to(s_ptr.dtype.element_ty), mask = srow < M)

    return types.SimpleNamespace(
        rotq_i8 = rotq_i8,
        rotq_h16 = rotq_h16,
        rotq_h16x = rotq_h16x,
        gelu_bf16 = gelu_bf16,
        triton = triton,
    )


@lru_cache(maxsize = 1)
def _v2_act_scale_fp32() -> bool:
    """torchao 0.18+ ``Int8Tensor.from_hp`` returns an fp32 activation scale (and quantizes in fp32)."""
    try:
        import torch
        from torchao.quantization.granularity import PerRow
        from torchao.quantization.quantize_.workflows.int8.int8_tensor import Int8Tensor

        x = torch.ones(1, 16, dtype = torch.bfloat16)
        return Int8Tensor.from_hp(x, PerRow()).scale.dtype == torch.float32
    except Exception:  # noqa: BLE001 - unknown: the probe below still has to match bit for bit
        return False


def _rotq_scale_fp32(kind: str) -> bool:
    return kind == "v2" and _v2_act_scale_fp32()


def act_quant_v1(x2d: Any) -> tuple:
    """torchao 0.17's ``_int8_symm_per_token_reduced_range_quant`` minus the tensor-subclass wrapper."""
    import torch
    from torchao.quantization.quant_primitives import (
        MappingType,
        choose_qparams_affine,
        quantize_affine,
    )

    block = (1, x2d.shape[-1])
    scale, zero_point = choose_qparams_affine(
        x2d,
        MappingType.SYMMETRIC,
        block,
        torch.int8,
        -127,
        127,
        1e-5,
        torch.float32 if x2d.dtype == torch.float16 else None,
        None,
    )
    q = quantize_affine(x2d, block, scale, zero_point, torch.int8, -127, 127)
    return q, scale


def situ_reference(g2d: Any, v2d: Any) -> Any:
    """Fp32 math with one bf16 rounding, as Inductor compiles MOSS-Image's pointwise chain."""
    import torch

    g, v = g2d.float(), v2d.float()
    return ((4.0 * torch.tanh(g / 4.0) * torch.sigmoid(g)) * (25.0 * torch.tanh(v / 25.0))).to(
        torch.bfloat16
    )


def gelu_reference(g2d: Any) -> Any:
    import torch.nn.functional as F
    return F.gelu(g2d, approximate = "tanh")


def swiglu_reference(g2d: Any, v2d: Any) -> Any:
    import torch.nn.functional as F
    return F.silu(g2d) * v2d


def rotquant_reference(
    x2d: Any,
    group: int,
    kind: str,
    v2d: Any = None,
) -> tuple:
    """The stock path; with v2d given, x2d is the SwiGLU gate and v2d the value."""
    import torch
    from .diffusion_convrot import build_convrot_hadamard, rotate_convrot_activation

    if v2d is not None:
        x2d = swiglu_reference(x2d, v2d)
    xr = rotate_convrot_activation(
        x2d, build_convrot_hadamard(group, device = x2d.device, dtype = x2d.dtype), group
    )
    if kind == "v1":
        q, scale = act_quant_v1(xr)
    else:
        from torchao.quantization.granularity import PerRow
        from torchao.quantization.quantize_.workflows.int8.int8_tensor import Int8Tensor

        t = Int8Tensor.from_hp(xr, PerRow())
        q, scale = t.qdata, t.scale
    if _rotq_scale_fp32(kind):
        return q, scale.reshape(-1).to(torch.float32)
    return q, scale.reshape(-1).to(torch.bfloat16)


def _rotq_rows(k: int, group: int, cfg: tuple) -> int:
    """0 means this K does not fit one tile."""
    return cfg[0] // (k // group)


def _rotq_launch(
    x2d: Any,
    group: int,
    kind: str,
    cfg: tuple,
    prologue: int = 0,
    scale: Any = None,
    shift: Any = None,
    tokens: int = 1,
    norm_eps: float = 1e-6,
) -> tuple:
    """prologue 2 quantises RMSNorm(x), modulated if scale is given; shift must share scale's strides."""
    import torch
    from .diffusion_convrot import build_convrot_hadamard

    kern = _kernels()
    triton = kern.triton
    m, k = x2d.shape
    bm, bk, warps, stages = cfg
    rows = _rotq_rows(k, group, cfg)
    qmin, qmax, div, eps = _ROTQ_QPARAMS[kind]
    h = build_convrot_hadamard(group, device = x2d.device, dtype = torch.bfloat16)
    q = torch.empty((m, k), device = x2d.device, dtype = torch.int8)
    native = kind == "native"
    fp32_scale = native or _rotq_scale_fp32(kind)
    s = torch.empty((m,), device = x2d.device, dtype = torch.float32 if fp32_scale else torch.bfloat16)
    if m == 0:
        return q, s
    with torch.cuda.device(x2d.device):
        mod = prologue == 2 and scale is not None
        kern.rotq_i8[(triton.cdiv(m, rows),)](
            x2d,
            h,
            q,
            s,
            scale if mod else h,
            shift if mod else h,
            m,
            k // group,
            max(1, int(tokens)),
            (scale.stride(0) if scale.shape[0] > 1 else 0) if mod else 0,
            (scale.stride(1) if scale.shape[1] > 1 else 0) if mod else 0,
            G = group,
            BLOCK_M = bm,
            BLOCK_K = bk,
            ROWS = rows,
            ROWS_P2 = max(triton.next_power_of_2(rows), 2),
            QMIN = qmin,
            QMAX = qmax,
            DIV = div,
            EPS = eps,
            FP32_SCALE = fp32_scale,
            NATIVE = native,
            PRO = int(prologue),
            MOD = mod,
            NORM_EPS = float(norm_eps),
            num_warps = warps,
            num_stages = stages,
            enable_fp_fusion = False,
        )
    return q, s


def _h16_plan(ng: int, tile_rows: int = _H16_TILE_ROWS) -> tuple:
    """CG is the largest power of two dividing ng (at most tile_rows), so live rows have no masked lanes."""
    cg = 1
    while cg * 2 <= tile_rows and ng % (cg * 2) == 0:
        cg *= 2
    rows = max(1, tile_rows // cg)
    return cg, rows, ng // cg, cg == ng


def _h16_launch(
    x2d: Any,
    kind: str,
    v2d: Any = None,
    tile_rows: int = _H16_TILE_ROWS,
    warps: Optional[int] = None,
    tf32x3: Optional[bool] = None,
    tail: int = 0,
) -> tuple:
    """x2d must be contiguous bf16 [M, K], K a multiple of 256; v2d is the SwiGLU value half."""
    import torch
    from .diffusion_convrot import build_convrot_hadamard

    if _H16_DEVICE.get(x2d.device.index) == _SM100_ROTQ:
        from . import diffusion_int8_sm100 as sm100
        if sm100.rotq_supported(x2d, v2d):
            return sm100.rotq(x2d, kind, v2d)
        return rotquant_reference(x2d, 256, kind, v2d)

    kern = _kernels()
    m, k = x2d.shape
    ng = k // 256
    cg, rows, nch, one = _h16_plan(ng, tile_rows)
    if tf32x3 is None:
        tf32x3 = _H16_DEVICE.get(x2d.device.index) == "tf32x3"
    if warps is None:
        warps = _H16_WARPS if one else _H16_WARPS_TWO_PASS
    qmin, qmax, div, eps = _ROTQ_QPARAMS[kind]
    h = build_convrot_hadamard(16, device = x2d.device, dtype = torch.bfloat16)
    h32 = build_convrot_hadamard(16, device = x2d.device, dtype = torch.float32)
    fp32_scale = _rotq_scale_fp32(kind)
    q = torch.empty((m, k + tail), device = x2d.device, dtype = torch.int8)
    s = torch.empty((m,), device = x2d.device, dtype = torch.float32 if fp32_scale else torch.bfloat16)
    if m == 0:
        return q, s
    with torch.cuda.device(x2d.device):
        kern.rotq_h16[(kern.triton.cdiv(m, rows),)](
            x2d,
            x2d if v2d is None else v2d,
            h,
            h32,
            q,
            s,
            m,
            ng,
            nch,
            CG = cg,
            ROWS = rows,
            ONE_PASS = one,
            UNROLL = nch <= _H16_UNROLL_MAX,
            SWIGLU = v2d is not None,
            TF32X3 = bool(tf32x3),
            QMIN = qmin,
            QMAX = qmax,
            DIV = div,
            EPS = eps,
            FP32_SCALE = fp32_scale,
            TAIL = int(tail),
            num_warps = warps,
            num_stages = 1,
            enable_fp_fusion = False,
        )
    return q, s


# Warps and padded one-pass cap from a Colab sweep (A100: 557 vs 601 us two-pass at 4608 x 12288).
_H16X_WARPS = {(8, 0): (8, 4), (8, 9): (4, 4)}
_H16X_PAD_CAT = {(8, 0): 64}


@lru_cache(maxsize = 16)
def _device_cap(index: Any) -> Optional[tuple]:
    try:
        import torch
        return tuple(torch.cuda.get_device_capability(index))
    except Exception:  # noqa: BLE001
        return None


def _h16x_pad(cap: Optional[tuple], ng: int, cat: bool) -> bool:
    limit = _H16X_PAD_CAT.get(cap, 0) if cat else 0
    return 1 < ng <= limit and ng & (ng - 1) != 0


def _h16x_warps(cap: Optional[tuple], cat: bool, one: bool, tm: int) -> int:
    if one and tm > 16:
        return 16 if tm >= 64 else 8
    pair = _H16X_WARPS.get(cap)
    if pair is None:
        return _H16_WARPS if one else _H16_WARPS_TWO_PASS
    return pair[0] if cat else pair[1]


def _prefix_layout(prefix: Any) -> Optional[tuple]:
    """(B, S, A, sab, sas, sah, HD) of a [B, S, H, D] attention output or 2D [M, A] prefix, else None."""
    if prefix.stride(-1) != 1:
        return None
    if prefix.dim() == 4:
        b, s, heads, hd = prefix.shape
        if hd not in (64, 128, 256):
            return None
        return b, s, heads * hd, prefix.stride(0), prefix.stride(1), prefix.stride(2), hd
    if prefix.dim() == 2:
        return 1, prefix.shape[0], prefix.shape[1], 0, prefix.stride(0), 256, 256
    return None


def producer_layout_ok(prefix: Any, gate: Any, value: Any) -> bool:
    import torch

    if (
        gate.dim() != 2
        or gate.shape != value.shape
        or gate.dtype != torch.bfloat16
        or value.dtype != torch.bfloat16
        or not gate.is_cuda
        or gate.device != value.device
        or gate.stride(-1) != 1
        or value.stride(-1) != 1
        or gate.shape[1] % 256
        or gate.shape[1] < 256
    ):
        return False
    if prefix is None:
        return True
    if prefix.dtype != torch.bfloat16 or prefix.device != gate.device:
        return False
    lay = _prefix_layout(prefix)
    return (
        lay is not None and lay[0] * lay[1] == gate.shape[0] and lay[2] % 256 == 0 and lay[2] >= 256
    )


def producer_reference(
    prefix: Any,
    gate: Any,
    value: Any,
    act: int = 0,
) -> Any:
    """act 0 is SwiGLU, 1 is SiTU-GLU, 2 is GELU(tanh) of gate with value unused."""
    import torch

    if act == 2:
        prod = gelu_reference(gate)
    else:
        prod = situ_reference(gate, value) if act == 1 else swiglu_reference(gate, value)
    if prefix is None:
        return prod
    return torch.cat([prefix.reshape(gate.shape[0], -1), prod], dim = -1)


def _h16x_launch(
    prefix: Any,
    gate: Any,
    value: Any,
    kind: str,
    tile_rows: int = _H16_TILE_ROWS,
    tf32x3: Optional[bool] = None,
    warps: Optional[int] = None,
    pad: Optional[bool] = None,
    act: int = 0,
    tail: int = 0,
) -> tuple:
    """Needs producer_layout_ok; strides stay specialized, as multiple-of-16 hints keep the loads vectorized."""
    import torch
    from .diffusion_convrot import build_convrot_hadamard

    kern = _kernels()
    m, f = gate.shape
    if prefix is None:
        a, seq, sab, sas, sah, hd, cat = 0, max(m, 1), 0, 0, 0, 256, False
    else:
        _b, seq, a, sab, sas, sah, hd = _prefix_layout(prefix)
        cat = True
    k = a + f
    ng = k // 256
    cap = _device_cap(gate.device.index)
    if pad is None:
        pad = _h16x_pad(cap, ng, cat)
    if pad:
        # one pass: the whole row in one masked power-of-two tile, so nothing is loaded or rotated twice
        cg, rows, nch, one = 1 << (ng - 1).bit_length(), 1, 1, True
    else:
        cg, rows, nch, one = _h16_plan(ng, tile_rows)
    if warps is None:
        warps = _h16x_warps(cap, cat, one, cg * rows)
    if tf32x3 is None:
        tf32x3 = _H16_DEVICE.get(gate.device.index) == "tf32x3"
    qmin, qmax, div, eps = _ROTQ_QPARAMS[kind]
    h = build_convrot_hadamard(16, device = gate.device, dtype = torch.bfloat16)
    h32 = build_convrot_hadamard(16, device = gate.device, dtype = torch.float32)
    fp32_scale = _rotq_scale_fp32(kind)
    q = torch.empty((m, k + tail), device = gate.device, dtype = torch.int8)
    s = torch.empty((m,), device = gate.device, dtype = torch.float32 if fp32_scale else torch.bfloat16)
    if m == 0:
        return q, s
    with torch.cuda.device(gate.device):
        kern.rotq_h16x[(kern.triton.cdiv(m, rows),)](
            gate,
            value,
            gate if prefix is None else prefix,
            h,
            h32,
            q,
            s,
            m,
            ng,
            gate.stride(0),
            value.stride(0),
            a // 256,
            seq,
            sab,
            sas,
            sah,
            nch,
            CG = cg,
            ROWS = rows,
            ONE_PASS = one,
            UNROLL = nch <= _H16_UNROLL_MAX,
            CAT = cat,
            HD = hd,
            TF32X3 = bool(tf32x3),
            QMIN = qmin,
            QMAX = qmax,
            DIV = div,
            EPS = eps,
            FP32_SCALE = fp32_scale,
            ACT = int(act),
            TAIL = int(tail),
            num_warps = warps,
            num_stages = 1,
            enable_fp_fusion = False,
        )
    return q, s


def rotquant_supported(x2d: Any, group: int, cfg: Optional[tuple]) -> bool:
    import torch

    if (
        cfg is None
        or group not in _ROTQ_GROUPS
        or x2d.dim() != 2
        or x2d.dtype != torch.bfloat16
        or not x2d.is_cuda
    ):
        return False
    k = x2d.shape[1]
    return k % group == 0 and k >= group and _rotq_rows(k, group, cfg) >= 1


def rotq_tile_for(
    index: Any,
    k: int,
    group: int = 256,
) -> Optional[tuple]:
    cfg = _ROTQ_DEVICE.get(index)
    if cfg is None:
        return None
    for k_lo, k_hi, tile in _ROTQ_DEVICE_K.get(index, ()):
        if k_lo <= k <= k_hi and k % group == 0 and _rotq_rows(k, group, tile) >= 1:
            return tile
    return cfg


def _h16_ok(
    x2d: Any,
    group: int,
    v2d: Any = None,
) -> bool:
    import torch
    index = x2d.device.index
    return (
        bool(_H16_DEVICE.get(index))
        and (v2d is None or bool(_SWIGLU_DEVICE.get(index)))
        and group == 256
        and x2d.dim() == 2
        and x2d.dtype == torch.bfloat16
        and x2d.is_cuda
        and x2d.shape[1] % 256 == 0
        and x2d.shape[1] >= 256
    )


def _is_oom(exc: BaseException) -> bool:
    try:
        import torch
        named = tuple(
            t
            for t in (
                getattr(torch, "OutOfMemoryError", None),
                getattr(torch.cuda, "OutOfMemoryError", None),
            )
            if isinstance(t, type)
        )
        if named and isinstance(exc, named):
            return True
    except Exception:  # noqa: BLE001
        pass
    return "out of memory" in str(exc).lower()


def _rotq_run(
    x2d: Any,
    group: int,
    v2: bool,
    v2d: Any = None,
    tail: int = 0,
) -> tuple:
    """Only rotq_h16 leaves the tail bytes free."""
    _ROTQ_CALLS[0] += 1
    kind = "v2" if v2 else "v1"
    x2d = x2d if x2d.is_contiguous() else x2d.contiguous()
    if v2d is not None:
        v2d = v2d if v2d.is_contiguous() else v2d.contiguous()
        _SWIGLU_CALLS[0] += 1
    index = x2d.device.index
    if _h16_ok(x2d, group, v2d):
        try:
            _H16_CALLS[0] += 1
            return _h16_launch(x2d, kind, v2d, **({"tail": tail} if tail else {}))
        except Exception as exc:  # noqa: BLE001
            if _is_oom(exc):
                raise
            _H16_DEVICE[index] = False
    if v2d is not None:  # no dense SwiGLU kernel: the stock product, rotation and quant
        return rotquant_reference(x2d, group, kind, v2d)
    cfg = rotq_tile_for(index, x2d.shape[-1], group) if x2d.dim() == 2 else None
    if rotquant_supported(x2d, group, cfg):
        try:
            return _rotq_launch(x2d, group, kind, cfg)
        except Exception as exc:  # noqa: BLE001
            if _is_oom(exc):
                raise
            if cfg != _ROTQ_DEVICE.get(index) and _ROTQ_DEVICE_K.get(index):
                _ROTQ_DEVICE_K[index] = ()  # drop the per-K tiles, keep the probed default
                return _rotq_run(x2d, group, v2)
            _ROTQ_DEVICE[index] = None
    return rotquant_reference(x2d, group, kind, v2d)


def _fake_quant(x: Any, v2: bool) -> tuple:
    import torch
    return (
        x.new_empty((x.shape[0], x.shape[1]), dtype = torch.int8),
        x.new_empty(
            (x.shape[0],),
            dtype = torch.float32 if _rotq_scale_fp32("v2" if v2 else "v1") else torch.bfloat16,
        ),
    )


@lru_cache(maxsize = 1)
def _swiglu_op() -> Any:
    """Rotated, quantized ``silu(gate) * value`` as one op opaque to Inductor, or None."""
    try:
        import torch
    except Exception:  # noqa: BLE001
        return None
    ns = getattr(torch.ops, _OP_NAMESPACE, None)
    if ns is not None and hasattr(ns, _SWIGLU_OP_NAME):
        return getattr(ns, _SWIGLU_OP_NAME)
    custom_op = getattr(getattr(torch, "library", None), "custom_op", None)
    if custom_op is None:
        return None
    try:

        @custom_op(
            f"{_OP_NAMESPACE}::{_SWIGLU_OP_NAME}",
            mutates_args = (),
            schema = "(Tensor gate, Tensor value, int group, bool v2) -> (Tensor, Tensor)",
        )
        def _convrot_swiglu_act_quant_int8(gate, value, group, v2):
            return _rotq_run(gate, group, v2, value)

        @_convrot_swiglu_act_quant_int8.register_fake
        def _(gate, value, group, v2):
            return _fake_quant(gate, v2)
    except Exception:  # noqa: BLE001
        return None
    return getattr(getattr(torch.ops, _OP_NAMESPACE), _SWIGLU_OP_NAME)


def _producer_run(
    prefix: Any,
    gate: Any,
    value: Any,
    group: int,
    v2: bool,
    act: int = 0,
    tail: int = 0,
) -> tuple:
    kind = "v2" if v2 else "v1"
    index = gate.device.index
    verdicts = (_PRODUCER_DEVICE, _SITU_DEVICE, _GELU_DEVICE)[act]
    (_PRODUCER_CALLS, _SITU_CALLS, _GELU_CALLS)[act][0] += 1
    if group == 256 and verdicts.get(index) and producer_layout_ok(prefix, gate, value):
        try:
            extra = {"tail": tail} if tail else {}
            return _h16x_launch(prefix, gate, value, kind, act = act, **extra)
        except Exception as exc:  # noqa: BLE001
            if _is_oom(exc):
                raise
            verdicts[index] = False
    return rotquant_reference(
        producer_reference(prefix, gate, value, act).contiguous(), group, kind
    )


@lru_cache(maxsize = 1)
def _producer_op() -> Any:
    """Rotated, quantized ``cat([prefix, silu(gate) * value])`` as one op opaque to Inductor, or None."""
    try:
        import torch
    except Exception:  # noqa: BLE001
        return None
    ns = getattr(torch.ops, _OP_NAMESPACE, None)
    if ns is not None and hasattr(ns, _PRODUCER_OP_NAME):
        return getattr(ns, _PRODUCER_OP_NAME)
    custom_op = getattr(getattr(torch, "library", None), "custom_op", None)
    if custom_op is None:
        return None
    try:

        @custom_op(
            f"{_OP_NAMESPACE}::{_PRODUCER_OP_NAME}",
            mutates_args = (),
            schema = "(Tensor? prefix, Tensor gate, Tensor value, int group, bool v2) -> (Tensor, Tensor)",
        )
        def _convrot_producer_act_quant_int8(prefix, gate, value, group, v2):
            return _producer_run(prefix, gate, value, group, v2)

        @_convrot_producer_act_quant_int8.register_fake
        def _(prefix, gate, value, group, v2):
            k = gate.shape[1]
            if prefix is not None:
                k = k + (
                    prefix.shape[-2] * prefix.shape[-1] if prefix.dim() == 4 else prefix.shape[-1]
                )
            return (
                gate.new_empty((gate.shape[0], k), dtype = torch.int8),
                gate.new_empty(
                    (gate.shape[0],),
                    dtype = torch.float32
                    if _rotq_scale_fp32("v2" if v2 else "v1")
                    else torch.bfloat16,
                ),
            )
    except Exception:  # noqa: BLE001
        return None
    return getattr(getattr(torch.ops, _OP_NAMESPACE), _PRODUCER_OP_NAME)


@lru_cache(maxsize = 1)
def _situ_op() -> Any:
    """Rotated, quantized SiTU-GLU product as one op opaque to Inductor, or None."""
    try:
        import torch
    except Exception:  # noqa: BLE001
        return None
    ns = getattr(torch.ops, _OP_NAMESPACE, None)
    if ns is not None and hasattr(ns, _SITU_OP_NAME):
        return getattr(ns, _SITU_OP_NAME)
    custom_op = getattr(getattr(torch, "library", None), "custom_op", None)
    if custom_op is None:
        return None
    try:

        @custom_op(
            f"{_OP_NAMESPACE}::{_SITU_OP_NAME}",
            mutates_args = (),
            schema = "(Tensor gate, Tensor value, int group, bool v2) -> (Tensor, Tensor)",
        )
        def _convrot_situ_act_quant_int8(gate, value, group, v2):
            return _producer_run(None, gate, value, group, v2, 1)

        @_convrot_situ_act_quant_int8.register_fake
        def _(gate, value, group, v2):
            return (
                gate.new_empty(gate.shape, dtype = torch.int8),
                gate.new_empty(
                    (gate.shape[0],),
                    dtype = torch.float32
                    if _rotq_scale_fp32("v2" if v2 else "v1")
                    else torch.bfloat16,
                ),
            )
    except Exception:  # noqa: BLE001
        return None
    return getattr(getattr(torch.ops, _OP_NAMESPACE), _SITU_OP_NAME)


@lru_cache(maxsize = 1)
def _gelu_op() -> Any:
    """Rotated, quantized ``cat([prefix, gelu_tanh(gate)])`` as one op opaque to Inductor, or None."""
    try:
        import torch
    except Exception:  # noqa: BLE001
        return None
    ns = getattr(torch.ops, _OP_NAMESPACE, None)
    if ns is not None and hasattr(ns, _GELU_OP_NAME):
        return getattr(ns, _GELU_OP_NAME)
    custom_op = getattr(getattr(torch, "library", None), "custom_op", None)
    if custom_op is None:
        return None
    try:

        @custom_op(
            f"{_OP_NAMESPACE}::{_GELU_OP_NAME}",
            mutates_args = (),
            schema = "(Tensor? prefix, Tensor gate, int group, bool v2) -> (Tensor, Tensor)",
        )
        def _convrot_gelu_act_quant_int8(prefix, gate, group, v2):
            return _producer_run(prefix, gate, gate, group, v2, 2)

        @_convrot_gelu_act_quant_int8.register_fake
        def _fake_convrot_gelu_act_quant_int8(prefix, gate, group, v2):
            k = gate.shape[1]
            if prefix is not None:
                k = k + (
                    prefix.shape[-2] * prefix.shape[-1] if prefix.dim() == 4 else prefix.shape[-1]
                )
            return (
                gate.new_empty((gate.shape[0], k), dtype = torch.int8),
                gate.new_empty(
                    (gate.shape[0],),
                    dtype = torch.float32
                    if _rotq_scale_fp32("v2" if v2 else "v1")
                    else torch.bfloat16,
                ),
            )
    except Exception:  # noqa: BLE001
        return None
    return getattr(getattr(torch.ops, _OP_NAMESPACE), _GELU_OP_NAME)


@lru_cache(maxsize = 1)
def _rotq_op() -> Any:
    try:
        import torch
    except Exception:  # noqa: BLE001
        return None
    ns = getattr(torch.ops, _OP_NAMESPACE, None)
    if ns is not None and hasattr(ns, _ROTQ_OP_NAME):
        return getattr(ns, _ROTQ_OP_NAME)
    custom_op = getattr(getattr(torch, "library", None), "custom_op", None)
    if custom_op is None:
        return None
    try:

        @custom_op(
            f"{_OP_NAMESPACE}::{_ROTQ_OP_NAME}",
            mutates_args = (),
            schema = "(Tensor x, int group, bool v2) -> (Tensor, Tensor)",
        )
        def _convrot_act_quant_int8(x, group, v2):
            return _rotq_run(x, group, v2)

        @_convrot_act_quant_int8.register_fake
        def _(x, group, v2):
            return _fake_quant(x, v2)
    except Exception:  # noqa: BLE001
        return None
    return getattr(getattr(torch.ops, _OP_NAMESPACE), _ROTQ_OP_NAME)


def rotquant_device_config(index: int) -> Optional[tuple]:
    """None means the stock path; a pass needs bit-exact codes and scales and publishes the traced op handle."""
    global _ROTQ_HANDLE, _SWIGLU_HANDLE
    if index in _ROTQ_DEVICE:
        return _ROTQ_DEVICE[index]
    cfg = None
    rules: tuple = ()
    try:
        import torch
        if (
            torch.cuda.is_available()
            and not is_rocm_torch(torch)
            and _triton_ok()
            and _kernels() is not None
            and _rotq_op() is not None
        ):
            hit = _verdict_load(index)
            if hit is not None:
                return _adopt_verdict(index, hit)
            cap = torch.cuda.get_device_capability(index)
            want = rotquant_config(cap)
            for cand in (want, _ROTQ_FALLBACK) if want is not None else ():
                if _rotq_probe(index, cand):
                    cfg = cand
                    break
            if cfg is not None:
                ok: dict = {}
                for rule in rotq_k_tiles(cap):
                    if rule[2] not in ok:
                        ok[rule[2]] = rule[2] == cfg or _rotq_probe(index, rule[2])
                rules = tuple(rule for rule in rotq_k_tiles(cap) if ok[rule[2]])
    except Exception:  # noqa: BLE001
        cfg = None
    _ROTQ_DEVICE_K[index] = rules if cfg is not None else ()
    _ROTQ_DEVICE[index] = cfg
    h16 = sw = False
    if cfg is not None:
        try:
            h16 = _h16_probe(index) if rotquant_h16_enabled() else False
            if h16:
                _H16_DEVICE[index] = h16  # the SwiGLU probe launches in this mode
            if h16 and rotquant_swiglu_enabled() and _swiglu_op() is not None:
                sw = _swiglu_probe(index)
        except Exception:  # noqa: BLE001 - the dense kernel stays, no SwiGLU prologue
            h16 = sw = False
    elif _UNLISTED_DEVICE.get((index, unlisted_mode())):
        h16 = (
            _UNLISTED_PROBE.get(index) or False
        )  # no dense tile: keep the verdict unlisted_device_ok armed
    _H16_DEVICE[index] = h16
    _SWIGLU_DEVICE[index] = sw
    if cfg is not None:
        _ROTQ_HANDLE = _rotq_op()
        if sw:
            _SWIGLU_HANDLE = _swiglu_op()
        _verdict_store(
            index,
            {
                "cfg": list(cfg),
                "rules": [[lo, hi, list(t)] for lo, hi, t in rules],
                "h16": h16,
                "swiglu": bool(sw),
            },
        )
    return cfg


# Failed rotation probes are not persisted: a failure may be transient.
_VERDICT_FILE = "diffusion_convrot_probe.json"
_VERDICT_SOURCES = ("diffusion_convrot_quant.py", "diffusion_convrot.py", "diffusion_int8_fused.py")
_VERDICT_MAX = 32


@lru_cache(maxsize = 1)
def _verdict_sources() -> str:
    import hashlib
    from pathlib import Path

    h = hashlib.sha256()
    here = Path(__file__).resolve().parent
    for name in _VERDICT_SOURCES:
        try:
            h.update(name.encode())
            h.update((here / name).read_bytes())
        except OSError:
            h.update(b"<missing>")
    return h.hexdigest()


def _verdict_slot(index: int) -> Optional[tuple]:
    """(cache file, key, fingerprint), or None when the cache is off or the card is unidentifiable."""
    try:
        import hashlib
        import json

        from . import diffusion_probe_cache as pc

        if not pc.enabled():
            return None
        path = pc._cache_file()
        fp = pc.fingerprint(f"cuda:{index}")
        if path is None or fp is None:
            return None
        fp = dict(fp, convrot_source = _verdict_sources())
        key = hashlib.sha256(json.dumps(fp, sort_keys = True).encode()).hexdigest()[:32]
        return path.with_name(_VERDICT_FILE), key, fp
    except Exception:  # noqa: BLE001 - no cache: probe
        return None


def verdict_file_present() -> bool:
    try:
        from . import diffusion_probe_cache as pc
        path = pc._cache_file() if pc.enabled() else None
        return path is not None and path.with_name(_VERDICT_FILE).is_file()
    except Exception:  # noqa: BLE001
        return False


def _verdict_read(path: Any) -> dict:
    import json
    try:
        data = json.loads(path.read_text(encoding = "utf-8"))
    except Exception:  # noqa: BLE001 - absent / torn reads as empty
        return {}
    return data if isinstance(data, dict) else {}


def _verdict_entry(index: int) -> dict:
    slot = _verdict_slot(index)
    if slot is None:
        return {}
    path, key, fp = slot
    entry = _verdict_read(path).get(key)
    if not isinstance(entry, dict) or entry.get("fingerprint") != fp:
        return {}
    v = entry.get("verdicts")
    return v if isinstance(v, dict) else {}


def _verdict_load(index: int) -> Optional[dict]:
    v = _verdict_entry(index)
    if not isinstance(v.get("cfg"), list) or len(v["cfg"]) != 4:
        return None
    return v


def _unlisted_verdict(index: int) -> Optional[dict]:
    """Unlisted cards have no ``cfg``, so ``_verdict_load`` misses them."""
    v = _verdict_entry(index)
    return v if v.get("unlisted_h16") in ("ieee", "tf32x3") else None


def _unlisted_slower(index: int, stock_quant: Any) -> bool:
    return _verdict_entry(index).get("unlisted_slower") == ("quant" if stock_quant else "rotation")


def _unlisted_lost(index: int) -> bool:
    """A stored loss, against either stock side: the kernels are most likely not used, so none is built ahead."""
    return unlisted_mode() != "force" and bool(_verdict_entry(index).get("unlisted_slower"))


def _verdict_store(index: int, update: dict) -> None:
    slot = _verdict_slot(index)
    if slot is None:
        return
    path, key, fp = slot
    import json
    import time

    try:
        data = _verdict_read(path)
        entry = data.get(key) if isinstance(data.get(key), dict) else {}
        verdicts = dict(entry.get("verdicts") or {}) if entry.get("fingerprint") == fp else {}
        verdicts.update(update)
        data[key] = {"fingerprint": fp, "verdicts": verdicts, "t": time.time()}
        if len(data) > _VERDICT_MAX:
            for k in sorted(data, key = lambda k: (data[k] or {}).get("t", 0))[
                : len(data) - _VERDICT_MAX
            ]:
                data.pop(k, None)
        path.parent.mkdir(parents = True, exist_ok = True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(data, sort_keys = True), encoding = "utf-8")
        os.replace(tmp, path)
    except Exception:  # noqa: BLE001 - a cache write never fails a load
        pass


def _adopt_verdict(index: int, v: dict) -> Optional[tuple]:
    """The switches are part of the cache key, so the stored verdict already reflects them."""
    global _ROTQ_HANDLE, _SWIGLU_HANDLE
    cfg = tuple(int(x) for x in v["cfg"])
    rules = tuple(
        (int(lo), int(hi), tuple(int(x) for x in t)) for lo, hi, t in v.get("rules") or ()
    )
    h16 = v.get("h16") if v.get("h16") in ("ieee", "tf32x3") else False
    sw = bool(v.get("swiglu")) and bool(h16) and _swiglu_op() is not None
    _ROTQ_DEVICE_K[index] = rules
    _ROTQ_DEVICE[index] = cfg
    _H16_DEVICE[index] = h16
    _SWIGLU_DEVICE[index] = sw
    if isinstance(v.get("producer"), bool) and h16:
        _PRODUCER_DEVICE[index] = v["producer"]
    if isinstance(v.get("gelu"), bool) and h16:
        _GELU_DEVICE[index] = v["gelu"]
    _ROTQ_HANDLE = _rotq_op()
    if sw:
        _SWIGLU_HANDLE = _swiglu_op()
    return cfg


# (M, K): ragged M, one-group rows, 21 groups (ragged rows per tile), 56 / 128 groups (two rows / one row).
_ROTQ_PROBE_SHAPES = ((257, 256 * 3), (33, 256 * 21), (130, 256 * 56), (17, 256 * 128))
# Adds long rows (two-pass) and 16 / 4 groups (K 4096 / 1024: the one-pass branch).
_H16_PROBE_SHAPES = _ROTQ_PROBE_SHAPES + (
    (19, 256 * 48),
    (5, 256 * 160),
    (65, 256 * 16),
    (9, 256 * 4),
)
_SWIGLU_PROBE_SHAPES = ((257, 256 * 3), (130, 256 * 48), (33, 256 * 21), (65, 256 * 16))


def _rotq_probe(index: int, cfg: tuple) -> bool:
    import torch

    dev = torch.device("cuda", index)
    g = torch.Generator(device = "cpu").manual_seed(2)
    try:
        for m, k in _ROTQ_PROBE_SHAPES:
            if _rotq_rows(k, 256, cfg) < 1:
                continue
            x = torch.randn(m, k, generator = g) * (torch.rand(1, k, generator = g) * 4)
            x[:, :3] *= 60
            x[1] = 0
            x[2, 11] = 3e4
            x = x.to(torch.bfloat16).to(dev)
            for kind in ("v1", "v2"):
                q, s = _rotq_launch(x, 256, kind, cfg)
                rq, rs = rotquant_reference(x, 256, kind)
                if not (torch.equal(q, rq) and torch.equal(s, rs)):
                    return False
        from .diffusion_cuda_graph import synchronize_outside_capture

        synchronize_outside_capture(dev)
        return True
    except Exception:  # noqa: BLE001
        return False


def _probe_input(m: int, k: int, g: Any) -> Any:
    import torch

    x = torch.randn(m, k, generator = g) * (torch.rand(1, k, generator = g) * 4)
    x[:, :3] *= 60
    x[1] = 0
    x[2, 11] = 3e4
    return x.to(torch.bfloat16)


def codes_close(q: Any, s: Any, rq: Any, rs: Any) -> bool:
    """Codes may differ by at most two steps: v1's bf16 ``z / s`` has step 0.5 near 127."""
    import torch

    if q.shape != rq.shape or q.dtype != rq.dtype or s.shape != rs.shape or s.dtype != rs.dtype:
        return False
    if not (bool(torch.isfinite(s).all()) and bool(torch.isfinite(rs).all())):
        return False  # NaN compares false against every tolerance below
    dq = (q.to(torch.int16) - rq.to(torch.int16)).abs()
    if q.numel() and int(dq.max()) > 2:
        return False
    same = s == rs
    rows_off = int((~same).sum())
    if rows_off > max(1, s.numel() // 100):
        return False
    if rows_off:
        sf, rf = s.float(), rs.float()
        if bool(((sf - rf).abs() > rf.abs() * 2.0**-7)[~same].any()):
            return False
    off = int(dq[same].ne(0).sum())
    return off <= max(8, int(same.sum()) * q.shape[-1] // 10000)


def _h16_probe(index: int) -> Any:
    """Returns the second-stage mode that passed ("tf32x3" or "ieee"), or False."""
    import torch

    dev = torch.device("cuda", index)
    cap = tuple(torch.cuda.get_device_capability(index))
    modes = ("tf32x3", "ieee") if cap in _H16_TF32X3_ARCHS else ("ieee",)
    for mode in modes:
        g = torch.Generator(device = "cpu").manual_seed(3)
        try:
            ok = True
            for m, k in _H16_PROBE_SHAPES:
                x = _probe_input(m, k, g).to(dev)
                for kind in ("v1", "v2"):
                    q, s = _h16_launch(x, kind, tf32x3 = mode == "tf32x3")
                    rq, rs = rotquant_reference(x, 256, kind)
                    if not codes_close(q, s, rq, rs):
                        ok = False
                        break
                if not ok:
                    break
            from .diffusion_cuda_graph import synchronize_outside_capture

            synchronize_outside_capture(dev)
            if ok:
                return mode
        except Exception:  # noqa: BLE001
            continue
    return False


def _swiglu_probe(index: int) -> bool:
    import torch

    dev = torch.device("cuda", index)
    g = torch.Generator(device = "cpu").manual_seed(4)
    try:
        for m, k in _SWIGLU_PROBE_SHAPES:
            gate = (_probe_input(m, k, g).float() * 0.05).to(torch.bfloat16).to(dev)
            gate[0, :7] = torch.tensor([-90.0, -20.0, -1e-3, 0.0, 1e-3, 20.0, 90.0])
            value = _probe_input(m, k, g).to(dev)
            for kind in ("v1", "v2"):
                rq, rs = rotquant_reference(gate, 256, kind, value)
                q, s = _h16_launch(gate, kind, value)
                if not codes_close(q, s, rq, rs):
                    return False
        from .diffusion_cuda_graph import synchronize_outside_capture

        synchronize_outside_capture(dev)
        return True
    except Exception:  # noqa: BLE001
        return False


# (M, prefix (B, heads, head dim) or None, SwiGLU width)
_PRODUCER_PROBE_SHAPES = (
    (65, None, 256 * 4),
    (130, None, 256 * 36),
    (33, (1, 2, 128), 256 * 3),
    (2 * 41, (2, 24, 128), 256 * 36),
)


def _producer_probe_inputs(m: int, pre: Optional[tuple], f: int, g: Any, dev: Any) -> tuple:
    import torch

    both = torch.cat(
        [(_probe_input(m, f, g).float() * 0.05).to(torch.bfloat16), _probe_input(m, f, g)], dim = 1
    ).to(dev)
    gate, value = both[:, :f], both[:, f:]  # halves of one projection output: row stride 2F
    gate[0, :7] = torch.tensor([-90.0, -20.0, -1e-3, 0.0, 1e-3, 20.0, 90.0], device = dev)
    prefix = None
    if pre is not None:
        b, heads, hd = pre
        seq = m // b
        # [B, H, S, D] storage viewed as [B, S, H, D]: what SDPA hands back
        prefix = (
            _probe_input(b * heads * seq, hd, g).to(dev).view(b, heads, seq, hd).transpose(1, 2)
        )
    return prefix, gate, value


def _producer_probe(index: int) -> bool:
    import torch

    dev = torch.device("cuda", index)
    g = torch.Generator(device = "cpu").manual_seed(5)
    try:
        for m, pre, f in _PRODUCER_PROBE_SHAPES:
            prefix, gate, value = _producer_probe_inputs(m, pre, f, g, dev)
            if not producer_layout_ok(prefix, gate, value):
                return False
            ref = producer_reference(prefix, gate, value).contiguous()
            for kind in ("v1", "v2"):
                rq, rs = rotquant_reference(ref, 256, kind)
                q, s = _h16x_launch(prefix, gate, value, kind)
                if not codes_close(q, s, rq, rs):
                    return False
        from .diffusion_cuda_graph import synchronize_outside_capture

        synchronize_outside_capture(dev)
        return True
    except Exception as exc:  # noqa: BLE001
        if _is_oom(exc):
            raise
        return False


def _arm_producer(index: int) -> bool:
    """Call per load, outside any trace, after ``rotq_h16`` is armed; probes once per device."""
    global _PRODUCER_HANDLE
    if (
        not rotquant_producer_enabled()
        or not _H16_DEVICE.get(index)
        or _H16_DEVICE.get(index) == _SM100_ROTQ
    ):
        _PRODUCER_VERDICT_OFF.add(index)
        return False
    _PRODUCER_VERDICT_OFF.discard(index)
    if index not in _PRODUCER_DEVICE:
        ok = False
        try:
            ok = _producer_op() is not None and _producer_probe(index)
        except Exception as exc:  # noqa: BLE001
            if _is_oom(exc):
                return False  # not a verdict: not cached, so the next call probes again
            ok = False
        _PRODUCER_DEVICE[index] = ok
        if ok and (_ROTQ_DEVICE.get(index) is not None or _unlisted_verdict(index)):
            _verdict_store(index, {"producer": True})
    if _PRODUCER_DEVICE[index]:
        _PRODUCER_HANDLE = _producer_op()
    return bool(_PRODUCER_DEVICE[index])


# Triton compiles release the GIL, so a thread pool warms the probe kernels; warm outputs are discarded.
PROBE_PREWARM_ENV = "UNSLOTH_DIFFUSION_PROBE_PREWARM"
PROBE_PREWARM_UNLISTED_ENV = "UNSLOTH_DIFFUSION_PROBE_PREWARM_UNLISTED"
_PREWARM_MAX_WORKERS = 8
PREWARM_COUNTS: dict = {}


def probe_prewarm_enabled() -> bool:
    return _env_mode(PROBE_PREWARM_ENV) != "off"


def rotq_probes_pending(index: int) -> bool:
    return (
        index not in _ROTQ_DEVICE
        and _verdict_load(index) is None
        and _unlisted_verdict(index) is None
        and not _unlisted_lost(index)
    )


def producer_probe_pending(index: int) -> bool:
    if index in _PRODUCER_DEVICE:
        return False
    stored = _verdict_load(index) or _unlisted_verdict(index)
    if not stored and _unlisted_lost(index):
        return False
    return not (isinstance(stored, dict) and isinstance(stored.get("producer"), bool))


def _warm_input(
    m: int,
    k: int,
    dev: Any,
    seed: int = 0,
) -> Any:
    """Uses its own seeded generator: the warm-up must not advance the global RNG that user renders draw from."""
    import torch

    g = torch.Generator(device = dev)
    g.manual_seed(seed)
    return (
        torch.randn(m, k, device = dev, dtype = torch.float32, generator = g).mul_(0.5).to(torch.bfloat16)
    )


def _warm_rotq(dev: Any, m: int, k: int, kind: str, cfg: tuple) -> None:
    _rotq_launch(_warm_input(m, k, dev), 256, kind, cfg)


def _warm_h16(dev: Any, m: int, k: int, kind: str, tf32x3: bool, swiglu: bool) -> None:
    x = _warm_input(m, k, dev)
    _h16_launch(x, kind, _warm_input(m, k, dev, seed = 1) if swiglu else None, tf32x3 = tf32x3)


def _warm_producer(dev: Any, m: int, pre: Optional[tuple], f: int, kind: str, tf32x3: bool) -> None:
    import torch
    prefix, gate, value = _producer_probe_inputs(
        m, pre, f, torch.Generator(device = "cpu").manual_seed(5), dev
    )
    _h16x_launch(prefix, gate, value, kind, tf32x3 = tf32x3)


def _warm_gelu(dev: Any, m: int, pre: Optional[tuple], f: int, kind: str, tf32x3: bool) -> None:
    import torch
    prefix, gate, _value = _producer_probe_inputs(
        m, pre, f, torch.Generator(device = "cpu").manual_seed(8), dev
    )
    _h16x_launch(prefix, gate, gate, kind, tf32x3 = tf32x3, act = 2)


def _warm_gelu_exhaustive(dev: Any) -> None:
    k = _kernels()
    x = _warm_input(1, 1024, dev).reshape(-1)
    k.gelu_bf16[(1,)](x, x.clone(), x.numel(), BLOCK = 1024, num_warps = 4, enable_fp_fusion = False)


def _unlisted_warm_wanted(cap: tuple) -> bool:
    """sm_100 is excluded because sm100_arm serves it; sm_103 takes the unlisted route."""
    if _env_mode(PROBE_PREWARM_UNLISTED_ENV) == "off":
        return False
    from .diffusion_int8_sm100 import arch_ok as sm100_arch

    if sm100_arch(cap):
        return False
    return rotquant_config(cap) is None and unlisted_wanted(cap)


def probe_warm_jobs(
    index: int,
    *,
    rotq: bool = True,
    producer: bool = False,
    gelu: bool = False,
) -> list:
    """The launches must match the cold probes' shapes, kinds and layouts."""
    from functools import partial

    import torch

    if not (
        torch.cuda.is_available()
        and not is_rocm_torch(torch)
        and _triton_ok()
        and _kernels() is not None
    ):
        return []
    cap = tuple(torch.cuda.get_device_capability(index))
    dev = torch.device("cuda", index)
    tf32x3 = cap in _H16_TF32X3_ARCHS  # "tf32x3" is tried first there, else "ieee" only
    kinds = ("v1", "v2")
    jobs: list = []
    want = rotquant_config(cap)
    unlisted = want is None and _unlisted_warm_wanted(cap)
    if rotq and want is not None and _rotq_op() is not None:
        cfgs: list = []
        for cfg in (want, _ROTQ_FALLBACK, *(rule[2] for rule in rotq_k_tiles(cap))):
            if cfg not in cfgs:
                cfgs.append(cfg)
        for cfg in cfgs:
            for m, k in _ROTQ_PROBE_SHAPES:
                if _rotq_rows(k, 256, cfg) >= 1:
                    jobs += [partial(_warm_rotq, dev, m, k, kind, cfg) for kind in kinds]
    if (
        rotq
        and (want is not None or unlisted)
        and _rotq_op() is not None
        and rotquant_h16_enabled()
    ):
        for m, k in _H16_PROBE_SHAPES:
            jobs += [partial(_warm_h16, dev, m, k, kind, tf32x3, False) for kind in kinds]
        if rotquant_swiglu_enabled() and _swiglu_op() is not None:
            for m, k in _SWIGLU_PROBE_SHAPES:
                jobs += [partial(_warm_h16, dev, m, k, kind, tf32x3, True) for kind in kinds]
    if (
        producer
        and (want is not None or unlisted)
        and rotquant_h16_enabled()
        and rotquant_producer_enabled()
        and _producer_op() is not None
    ):
        for m, pre, f in _PRODUCER_PROBE_SHAPES:
            jobs += [partial(_warm_producer, dev, m, pre, f, kind, tf32x3) for kind in kinds]
    if (
        gelu
        and want is not None
        and rotquant_h16_enabled()
        and rotquant_producer_enabled()
        and gelu_arch_ok(cap)
        and _gelu_op() is not None
    ):
        jobs.append(partial(_warm_gelu_exhaustive, dev))
        for m, pre, f in _GELU_PROBE_SHAPES:
            jobs += [partial(_warm_gelu, dev, m, pre, f, kind, tf32x3) for kind in kinds]
    return jobs


def prewarm_probe_kernels(
    index: int,
    *,
    rotq: bool = True,
    producer: bool = False,
    extra: tuple = (),
    logger: Any = None,
    gelu: bool = False,
) -> int:
    """Runs the warm-up launches on a thread pool and returns how many ran; never raises."""
    if not probe_prewarm_enabled():
        return 0
    try:
        import time
        from concurrent.futures import ThreadPoolExecutor

        import torch

        if torch.cuda.is_current_stream_capturing() or _thread_compiling():
            return 0
        more = {"gelu": True} if gelu else {}
        jobs = list(extra) + probe_warm_jobs(index, rotq = rotq, producer = producer, **more)
        if not jobs:
            return 0
        # Even one job runs here: it compiles beside the load rather than on the load thread.
        workers = max(1, min(_PREWARM_MAX_WORKERS, os.cpu_count() or 1, len(jobs)))
        t0 = time.perf_counter()

        def run(job: Any) -> bool:
            try:
                with torch.cuda.device(index):
                    job()
                return True
            except Exception:  # noqa: BLE001 - the serial probe decides; a warm launch only fills the cache
                return False

        with ThreadPoolExecutor(
            max_workers = workers, thread_name_prefix = "unsloth-probe-prewarm"
        ) as pool:
            ran = sum(pool.map(run, jobs))
        from .diffusion_cuda_graph import synchronize_outside_capture

        synchronize_outside_capture(torch.device("cuda", index))
        PREWARM_COUNTS[index] = PREWARM_COUNTS.get(index, 0) + ran
        if logger is not None:
            logger.info(
                "diffusion.int8_gemm: compiled %d of %d probe kernels on cuda:%d in %.1f s on %d threads ahead of "
                "the probes (%s=0 turns this off)",
                ran,
                len(jobs),
                index,
                time.perf_counter() - t0,
                workers,
                PROBE_PREWARM_ENV,
            )
        return ran
    except Exception as exc:  # noqa: BLE001 - a cache warm-up never fails a load
        if logger is not None:
            logger.info(
                "diffusion.int8_gemm: probe prewarm skipped (%s: %s)", type(exc).__name__, exc
            )
        return 0


_SITU_PROBE_SHAPES = ((65, 256 * 4), (130, 256 * 32))
# Cards where fused SiTU-GLU was faster; others need UNSLOTH_DIFFUSION_MOSS_SITU_FUSED=1 and a passing probe.
_SITU_ARCHS = ((8, 9), (12, 0))
SITU_FUSED_ENV = "UNSLOTH_DIFFUSION_MOSS_SITU_FUSED"


def situ_arch_ok(cap: Optional[tuple]) -> bool:
    """The SiTU-GLU producer serves this compute capability by default (or the switch forces it)."""
    if _env_mode(SITU_FUSED_ENV) == "force":
        return True
    return cap is not None and tuple(cap) in _SITU_ARCHS


def _situ_probe(index: int) -> bool:
    import torch

    dev = torch.device("cuda", index)
    g = torch.Generator(device = "cpu").manual_seed(7)
    try:
        for m, f in _SITU_PROBE_SHAPES:
            _prefix, gate, value = _producer_probe_inputs(m, None, f, g, dev)
            # SiTU saturates: values well past its caps (|v| >> 25, |g| >> 4) on top of the probe's spikes
            value[1, :5] = torch.tensor([-400.0, -60.0, 0.0, 60.0, 400.0], device = dev)
            if not producer_layout_ok(None, gate, value):
                return False
            ref = producer_reference(None, gate, value, 1).contiguous()
            for kind in ("v1", "v2"):
                rq, rs = rotquant_reference(ref, 256, kind)
                q, s = _h16x_launch(None, gate, value, kind, act = 1)
                if not codes_close(q, s, rq, rs):
                    return False
        from .diffusion_cuda_graph import synchronize_outside_capture

        synchronize_outside_capture(dev)
        return True
    except Exception:  # noqa: BLE001
        return False


def _arm_situ(index: int) -> bool:
    """Call per load, outside any trace, after ``rotq_h16`` is armed; probes once per device."""
    global _SITU_HANDLE
    if (
        not rotquant_producer_enabled()
        or not _H16_DEVICE.get(index)
        or _H16_DEVICE.get(index) == _SM100_ROTQ
        or not situ_arch_ok(_device_cap(index))
    ):
        _SITU_OFF.add(index)
        return False
    _SITU_OFF.discard(index)
    if index not in _SITU_DEVICE:
        ok = False
        try:
            ok = _situ_op() is not None and _situ_probe(index)
        except Exception:  # noqa: BLE001 - the stock SiTU and act quant stay
            ok = False
        _SITU_DEVICE[index] = ok
    if _SITU_DEVICE[index]:
        _SITU_HANDLE = _situ_op()
    return bool(_SITU_DEVICE[index])


def situ_armed(index: Any) -> bool:
    return _SITU_HANDLE is not None and index not in _SITU_OFF and bool(_SITU_DEVICE.get(index))


def convrot_situ_act_quant(gate: Any, value: Any, group: int, v2: bool) -> Optional[tuple]:
    """None when not covered: the caller keeps the stock SiTU, rotation and quant. Safe in a traced forward."""
    if group != 256 or not situ_armed(gate.device.index):
        return None
    if not producer_layout_ok(None, gate, value):
        return None
    return _SITU_HANDLE(gate, value, group, v2)


def situ_call_count() -> int:
    return _SITU_CALLS[0]


# (M, prefix (B, heads, head dim) or None, GELU width)
_GELU_PROBE_SHAPES = (
    (65, None, 256 * 4),
    (130, None, 256 * 48),
    (33, (1, 2, 128), 256 * 3),
    (2 * 41, (2, 24, 128), 256 * 48),
)
# Cards measured with the fused GELU; others keep the stock path unless UNSLOTH_DIFFUSION_FLUX1_GELU_FUSED=1.
_GELU_ARCHS = ((8, 9), (12, 0))
# Fewest rows that use the fused kernel: (with the attention prefix, without it); None = never.
_GELU_MIN_ROWS = {(8, 9): (1024, 1024), (12, 0): (2048, None)}
_GELU_MIN_ROWS_DEFAULT = (2048, 2048)
_GELU_DEVICE_MIN_ROWS: dict = {}  # device index -> min rows, set when armed
GELU_FUSED_ENV = "UNSLOTH_DIFFUSION_FLUX1_GELU_FUSED"
# GELU's non-monotonic tail (min near -0.75), saturation and tiny / zero inputs
_GELU_TAIL = (-90.0, -20.0, -5.0, -3.0, -1.5, -0.75, -0.5, -1e-3, 0.0, 1e-3, 0.5, 3.0, 20.0, 90.0)


def gelu_arch_ok(cap: Optional[tuple]) -> bool:
    """The GELU producer serves this compute capability by default (or the switch forces it)."""
    mode = _env_mode(GELU_FUSED_ENV)
    if mode == "off":
        return False
    if mode == "force":
        return True
    return cap is not None and tuple(cap) in _GELU_ARCHS


def gelu_probe_pending(index: int) -> bool:
    if index in _GELU_DEVICE:
        return False
    stored = _verdict_load(index)
    return not (isinstance(stored, dict) and isinstance(stored.get("gelu"), bool))


def gelu_matches_reference(dev: Any) -> bool:
    """Checks every finite bf16 input bit for bit, signed zeros included."""
    import torch

    x = torch.arange(-(2**15), 2**15, dtype = torch.int32).to(torch.int16).view(torch.bfloat16)
    x = x[torch.isfinite(x)].to(dev)
    out = torch.empty_like(x)
    k = _kernels()
    with torch.cuda.device(dev):
        k.gelu_bf16[(k.triton.cdiv(x.numel(), 1024),)](
            x, out, x.numel(), BLOCK = 1024, num_warps = 4, enable_fp_fusion = False
        )
    return bool(torch.equal(out.view(torch.int16), gelu_reference(x).view(torch.int16)))


def _gelu_probe(index: int) -> bool:
    import torch

    dev = torch.device("cuda", index)
    g = torch.Generator(device = "cpu").manual_seed(8)
    try:
        if not gelu_matches_reference(dev):
            return False
        for m, pre, f in _GELU_PROBE_SHAPES:
            prefix, gate, _value = _producer_probe_inputs(m, pre, f, g, dev)
            gate[1, : len(_GELU_TAIL)] = torch.tensor(_GELU_TAIL, device = dev)
            if not producer_layout_ok(prefix, gate, gate):
                return False
            ref = producer_reference(prefix, gate, gate, 2).contiguous()
            for kind in ("v1", "v2"):
                rq, rs = rotquant_reference(ref, 256, kind)
                q, s = _h16x_launch(prefix, gate, gate, kind, act = 2)
                if not codes_close(q, s, rq, rs):
                    return False
        from .diffusion_cuda_graph import synchronize_outside_capture

        synchronize_outside_capture(dev)
        return True
    except Exception:  # noqa: BLE001
        return False


def _arm_gelu(index: int, logger: Any = None) -> bool:
    """Call per load, outside any trace, after ``rotq_h16`` is armed; probes once per device."""
    global _GELU_HANDLE
    if (
        not rotquant_producer_enabled()
        or not _H16_DEVICE.get(index)
        or _H16_DEVICE.get(index) == _SM100_ROTQ
        or not gelu_arch_ok(_device_cap(index))
    ):
        _GELU_OFF.add(index)
        return False
    _GELU_OFF.discard(index)
    if index not in _GELU_DEVICE:
        stored = _verdict_load(index)
        if (
            isinstance(stored, dict)
            and isinstance(stored.get("gelu"), bool)
            and _gelu_op() is not None
        ):
            _GELU_DEVICE[index] = stored["gelu"]
        else:
            ok, why = False, "codes or GELU bits differ, or a probe launch failed"
            try:
                if _gelu_op() is None:
                    why = "custom op unavailable"
                else:
                    ok = _gelu_probe(index)
            except Exception as exc:  # noqa: BLE001 - the stock GELU, concat and act quant stay
                ok, why = False, f"{type(exc).__name__}: {exc}"
            _GELU_DEVICE[index] = ok
            if not ok and logger is not None:
                logger.info(
                    "diffusion.convrot_quant: the FLUX.1 GELU producer failed its probe on cuda:%d (%s); FLUX.1 keeps "
                    "the compiled GELU + concat + rotq_h16",
                    index,
                    why,
                )
            if _ROTQ_DEVICE.get(index) is not None:
                _verdict_store(index, {"gelu": ok})
    if _GELU_DEVICE[index]:
        _GELU_DEVICE_MIN_ROWS[index] = _GELU_MIN_ROWS.get(
            _device_cap(index), _GELU_MIN_ROWS_DEFAULT
        )
        _GELU_HANDLE = _gelu_op()
    return bool(_GELU_DEVICE[index])


def gelu_armed(index: Any) -> bool:
    return _GELU_HANDLE is not None and index not in _GELU_OFF and bool(_GELU_DEVICE.get(index))


def convrot_gelu_act_quant(
    prefix: Any,
    gate: Any,
    group: int,
    v2: bool,
    columns: Any = None,
) -> Optional[tuple]:
    """None when not covered: the caller keeps the stock GELU, concat, rotation and quant. Safe when traced."""
    if group != 256 or not gelu_armed(gate.device.index):
        return None
    # An int index: Dynamo 2.10 / 2.11 cannot index a tuple with a bool.
    rows = _GELU_DEVICE_MIN_ROWS.get(gate.device.index, _GELU_MIN_ROWS_DEFAULT)[
        1 if prefix is None else 0
    ]
    if rows is None or gate.shape[0] < rows:
        return None
    if not producer_layout_ok(prefix, gate, gate):
        return None
    if columns is not None:
        return _lora_columns.quant(2, gate, None, prefix, group, v2, columns)
    return _GELU_HANDLE(prefix, gate, group, v2)


def gelu_call_count() -> int:
    return _GELU_CALLS[0]


def producer_armed(index: Any) -> bool:
    return (
        _PRODUCER_HANDLE is not None
        and index not in _PRODUCER_VERDICT_OFF
        and bool(_PRODUCER_DEVICE.get(index))
    )


def convrot_producer_act_quant(
    prefix: Any,
    gate: Any,
    value: Any,
    group: int,
    v2: bool,
    columns: Any = None,
) -> Optional[tuple]:
    """None when not covered: the caller keeps the stock producer, rotation and quant. Safe when traced."""
    if group != 256 or _PRODUCER_HANDLE is None or not producer_armed(gate.device.index):
        return None
    if not producer_layout_ok(prefix, gate, value):
        return None
    if columns is not None:
        return _lora_columns.quant(0, gate, value, prefix, group, v2, columns)
    return _PRODUCER_HANDLE(prefix, gate, value, group, v2)


def producer_call_count() -> int:
    return _PRODUCER_CALLS[0]


def rotquant_call_count() -> int:
    return _ROTQ_CALLS[0]


def h16_call_count() -> int:
    return _H16_CALLS[0]


def swiglu_call_count() -> int:
    return _SWIGLU_CALLS[0]


def convrot_act_quant(
    x2d: Any,
    group: int,
    v2: bool,
    exact: bool = False,
    columns: Any = None,
) -> Optional[tuple]:
    """None: the caller rotates and quantizes itself. ``exact`` (ignored in traces) is bit-identical to stock."""
    import torch

    if _ROTQ_HANDLE is None or x2d.dim() != 2 or x2d.dtype != torch.bfloat16 or not x2d.is_cuda:
        return None
    if exact and not _thread_compiling():
        cfg = rotq_tile_for(x2d.device.index, x2d.shape[-1], group)
        if not rotquant_supported(x2d, group, cfg):
            return None
        _ROTQ_CALLS[0] += 1
        try:
            return _rotq_launch(
                x2d if x2d.is_contiguous() else x2d.contiguous(), group, "v2" if v2 else "v1", cfg
            )
        except Exception as exc:  # noqa: BLE001
            if _is_oom(exc):
                raise
            from torch._subclasses.fake_tensor import is_fake

            if is_fake(x2d):
                return None
            index = x2d.device.index
            if cfg != _ROTQ_DEVICE.get(index) and _ROTQ_DEVICE_K.get(index):
                _ROTQ_DEVICE_K[index] = ()
            else:
                _ROTQ_DEVICE[index] = None
            return None
    if not (
        _h16_ok(x2d, group)
        or rotquant_supported(x2d, group, rotq_tile_for(x2d.device.index, x2d.shape[-1], group))
    ):
        return None
    if columns is not None:
        return _lora_columns.quant(-1, x2d, None, None, group, v2, columns)
    return _ROTQ_HANDLE(x2d, group, v2)


def convrot_swiglu_act_quant(
    g2d: Any,
    v2d: Any,
    group: int,
    v2: bool,
    columns: Any = None,
) -> Optional[tuple]:
    """None when not covered: the caller keeps the stock product, rotation and quant. Safe when traced."""
    import torch

    if (
        _SWIGLU_HANDLE is None
        or g2d.dim() != 2
        or g2d.shape != v2d.shape
        or g2d.dtype != torch.bfloat16
        or v2d.dtype != torch.bfloat16
        or not g2d.is_cuda
        or g2d.device != v2d.device
        or not _SWIGLU_DEVICE.get(g2d.device.index)
    ):
        return None
    if not _h16_ok(g2d, group, v2d):
        return None
    if columns is not None:
        return _lora_columns.quant(-2, g2d, v2d, None, group, v2, columns)
    return _SWIGLU_HANDLE(g2d, v2d, group, v2)


# rotq_h16 must pass its probe and, unless ``..._UNLISTED=1``, be no slower than stock in graph replays.
INT8_ROTQUANT_UNLISTED_ENV = "UNSLOTH_DIFFUSION_INT8_ROTQUANT_UNLISTED"
_UNLISTED_DEVICE: dict = {}
_UNLISTED_TIMING: dict = {}
_UNLISTED_PROBE: dict = {}  # index -> _h16_probe result (mode independent)
_UNLISTED_SWIGLU: dict = {}  # index -> _swiglu_probe result on an unlisted card
_UNLISTED_LATENCY_SHAPES = ((2048, 4096), (1024, 12288))


def unlisted_mode() -> str:
    if rotquant_mode() == "off" or not rotquant_h16_enabled():
        return "off"
    return _env_mode(INT8_ROTQUANT_UNLISTED_ENV)


def unlisted_wanted(capability: Optional[tuple], mode: Optional[str] = None) -> bool:
    mode = unlisted_mode() if mode is None else mode
    if mode == "off" or capability is None:
        return False
    cap = (int(capability[0]), int(capability[1]))
    return cap >= (8, 0) and rotquant_config(cap) is None


def _unlisted_latency(
    index: int,
    tf32x3: bool,
    stock_quant: Any = None,
) -> dict:
    """Best replay time in us per arm; without ``stock_quant``, stock is the GEMM alone (a lower bound)."""
    import torch
    from .diffusion_convrot import build_convrot_hadamard, rotate_convrot_activation
    from .diffusion_cuda_graph import _capturing, card_graph, synchronize_outside_capture

    dev = torch.device("cuda", index)
    # Up to torch 2.11 a default-generator draw raises while another thread records a CUDA graph.
    gen = torch.Generator().manual_seed(0)
    xs = [
        torch.randn(m, k, generator = gen).to(dev, torch.bfloat16)
        for m, k in _UNLISTED_LATENCY_SHAPES
    ]
    h = build_convrot_hadamard(256, device = dev, dtype = torch.bfloat16)

    def stock(x):
        r = rotate_convrot_activation(x, h, 256)
        return r if stock_quant is None else stock_quant(r)

    fns = {"h16": lambda x: _h16_launch(x, "v2", tf32x3 = tf32x3), "stock": stock}
    reps = 2
    graphs = {}
    with torch.cuda.device(dev):
        side = torch.cuda.Stream(dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):
            for fn in fns.values():
                for x in xs:
                    fn(x)  # compile / autotune outside the capture
        torch.cuda.current_stream(dev).wait_stream(side)
        synchronize_outside_capture(dev)
        for name, fn in fns.items():
            graph = torch.cuda.CUDAGraph()
            # Serialised with Studio's captures and recorded thread_local on this card's own capture stream.
            with _capturing(index), card_graph(graph, index):
                for _ in range(reps):
                    for x in xs:
                        fn(x)
            graphs[name] = graph
        for graph in graphs.values():
            graph.replay()
        synchronize_outside_capture(dev)
        start, end = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
        best = {name: float("inf") for name in graphs}
        for _ in range(7):
            for name, graph in graphs.items():
                start.record()
                graph.replay()
                end.record()
                end.synchronize()
                best[name] = min(best[name], start.elapsed_time(end) * 1000.0 / reps)
        del graphs
    return best


_SM100_ROTQ = "sm100"


def sm100_arm(index: int) -> bool:
    global _ROTQ_HANDLE, _SWIGLU_HANDLE
    if rotquant_mode() == "off" or not rotquant_h16_enabled():
        return False
    from . import diffusion_int8_sm100 as sm100

    plain, sw = sm100.rotq_ok(index)
    if not plain or _rotq_op() is None:
        sm100_disarm(index)
        return False
    _H16_DEVICE[index] = _SM100_ROTQ
    _ROTQ_HANDLE = _rotq_op()
    sw = bool(sw) and rotquant_swiglu_enabled() and _swiglu_op() is not None
    _SWIGLU_DEVICE[index] = sw
    if sw:
        _SWIGLU_HANDLE = _swiglu_op()
    return True


def sm100_disarm(index: int) -> None:
    if _H16_DEVICE.get(index) == _SM100_ROTQ:
        _H16_DEVICE.pop(index, None)
        _SWIGLU_DEVICE.pop(index, None)


def unlisted_device_ok(index: int, stock_quant: Any = None) -> bool:
    """Call outside any trace or capture; keyed by mode so switching ``..._UNLISTED`` needs no restart."""
    global _ROTQ_HANDLE, _SWIGLU_HANDLE
    mode = unlisted_mode()
    if mode == "off":  # read per load: the switches act without a restart
        return False
    key = (index, mode)
    fresh = False
    if key not in _UNLISTED_DEVICE:
        ok = False
        try:
            import torch
            if (
                torch.cuda.is_available()
                and not is_rocm_torch(torch)
                and _triton_ok()
                and unlisted_wanted(torch.cuda.get_device_capability(index), mode)
                and _kernels() is not None
                and _rotq_op() is not None
            ):
                hit = _unlisted_verdict(index)
                slower = hit is None and mode != "force" and _unlisted_slower(index, stock_quant)
                if hit is not None:
                    _UNLISTED_PROBE[index] = hit["unlisted_h16"]
                    if hit.get("swiglu") is True:
                        _UNLISTED_SWIGLU[index] = True
                    if hit.get("producer") is True:
                        _PRODUCER_DEVICE[index] = True
                elif index not in _UNLISTED_PROBE and not slower:
                    _UNLISTED_PROBE[index] = _h16_probe(index)
                h16 = _UNLISTED_PROBE.get(index)
                if hit is not None:
                    ok = True
                elif h16 and not slower:
                    ok = fresh = True
                    if mode != "force":
                        timing = _unlisted_latency(index, h16 == "tf32x3", stock_quant)
                        _UNLISTED_TIMING[index] = {k: round(v, 2) for k, v in timing.items()}
                        ok = fresh = timing["h16"] <= timing["stock"]
                        if not ok and all(0 < v < float("inf") for v in timing.values()):
                            # kept like a win: the two sides draw different pictures from one seed
                            _verdict_store(
                                index, {"unlisted_slower": "quant" if stock_quant else "rotation"}
                            )
        except Exception:  # noqa: BLE001 - main's path stays
            ok = fresh = False
        _UNLISTED_DEVICE[key] = ok
    ok = _UNLISTED_DEVICE[key]
    h16 = _UNLISTED_PROBE.get(index)
    if ok:
        _H16_DEVICE[index] = h16
        _ROTQ_HANDLE = _rotq_op()
        sw = False
        if rotquant_swiglu_enabled() and _swiglu_op() is not None:
            if index not in _UNLISTED_SWIGLU:
                try:
                    _UNLISTED_SWIGLU[index] = bool(_swiglu_probe(index))
                except Exception:  # noqa: BLE001 - no prologue
                    _UNLISTED_SWIGLU[index] = False
            sw = _UNLISTED_SWIGLU[index]
        _SWIGLU_DEVICE[index] = sw
        if sw:
            _SWIGLU_HANDLE = _swiglu_op()
        if fresh:
            _verdict_store(index, {"unlisted_h16": h16, **({"swiglu": True} if sw else {})})
    elif h16:  # probed unlisted card the latency check now rejects: drop a verdict a forced load left behind
        _H16_DEVICE.pop(index, None)
        _SWIGLU_DEVICE.pop(index, None)
    return ok
