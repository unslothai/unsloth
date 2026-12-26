# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved. See /studio/LICENSE.AGPL-3.0

"""Faster MiniMax-H3 video VAE encode/decode: Triton GroupNorm/SiLU/pad, RMSNorm/rope/SwiGLU fusions
and tile batching around Diffusers' own matmuls/convs; UNSLOTH_H3_VAE_FAST=0 disables all;
int8_decoder runs on the default / max tiers (UNSLOTH_H3_VAE_INT8=0 keeps it float, =1 adds it to eager);
CUDA or ROCm + Triton; ROCm and MPS also take the exact single-frame encoder lowering, else stock. HIP has no
round-to-nearest multiply / add intrinsics, so there the two rounding kernels use plain multiply / add launched with
enable_fp_fusion=False (no fma contraction: the same rounding), and the INT8 decoder stays off (no libdevice.rint)."""

from __future__ import annotations

import os
import sys
import types
from contextlib import nullcontext
from functools import lru_cache
from typing import Any, Optional
from .rocm_bf16 import is_rocm_torch
from .diffusion_compiling import is_compiling as _thread_compiling

H3_VAE_FAST_ENV = "UNSLOTH_H3_VAE_FAST"
H3_IMAGE_VAE_FUSED_ENV = "UNSLOTH_H3_IMAGE_VAE_FUSED"
H3_VAE_INT8_ENV = "UNSLOTH_H3_VAE_INT8"
H3_VAE_TILE_BATCH_ENV = "UNSLOTH_H3_VAE_TILE_BATCH"
H3_VAE_INT8_FUSED_ENV = "UNSLOTH_H3_VAE_INT8_FUSED"
H3_VAE_INT8_SWIGLU_ENV = "UNSLOTH_H3_VAE_INT8_SWIGLU"
# The decoder's late bias and INT8 attention: "0" off, "1" on for any card with the fused decoder, unset = on for the
# measured cards below.
H3_VAE_LATE_BIAS_ENV = "UNSLOTH_H3_VAE_LATE_BIAS"
H3_VAE_INT8_ATTENTION_ENV = "UNSLOTH_H3_VAE_INT8_ATTENTION"
# "0": a host-resident (offloaded / streamed) decoder is quantized on the host at load, not on the CUDA card.
H3_VAE_INT8_QUANT_CARD_ENV = "UNSLOTH_H3_VAE_INT8_QUANT_ON_CARD"
_QUANT_CARD_SLACK_BYTES = 1 << 30
# "0": batched tile decode keeps every tile for diffusers' _stitch_tiles (only with the canvas off: by default the
# tiles are composited into one canvas, diffusion_vae_canvas).
H3_VAE_STREAM_STITCH_ENV = "UNSLOTH_H3_VAE_STREAM_STITCH"
# sha256[:16] of the mirrored AutoencoderKLMiniMaxH3._stitch_tiles source (0.42.1).
_STITCH_TILES_SHA = frozenset({"ae481626afa30528"})
FP16_ACCUM_DISABLE_ENV = "UNSLOTH_DISABLE_FP16_ACCUM"

LEVER_FUSED_ENCODER = "fused_encoder"
LEVER_FP16_ENCODER = "fp16_encoder"
LEVER_FUSED_DECODER = "fused_decoder"
LEVER_TILE_BATCH = "tile_batch"
# composited-canvas stitch inside the batched tile loop (diffusion_vae_canvas)
LEVER_CANVAS = "canvas"
LEVER_INT8_DECODER = "int8_decoder"
LEVER_FP16_ACCUM = "fp16_accum"
# Strix Halo on Linux only (measured there, one tile = 1797 tokens): hipBLASLt multiplies one tile faster than several,
# and writes its output twice to add a bias, so the fused kernel that reads the output adds it instead. On Windows the
# decoder weights stay unpadded and the three together are slower (a clip decodes in 88 s, not 77 s).
_ONE_TILE_ARCHS = frozenset({"gfx1151"})
LEVER_LATE_BIAS = "late_bias"
_LATE_BIAS_ARCHS = frozenset({"gfx1151"})
# INT8 attention (diffusion_int8_attention) in every decoder block, on the tiers that allow the INT8 decoder.
LEVER_INT8_ATTENTION = "int8_attention"
_INT8_ATTENTION_ARCHS = frozenset({"gfx1151"})
# skipped on ROCm: no libdevice.rint; single-frame encoder instead; fp16 accum unmeasured on hipBLAS(Lt)
_HIP_SKIPPED_LEVERS = frozenset(
    {LEVER_INT8_DECODER, LEVER_FUSED_ENCODER, LEVER_FP16_ENCODER, LEVER_FP16_ACCUM}
)
# ROCm: T = 1 causal Conv3d runs as Conv2d of its last tap (other taps see only zero pad; exact, not bitwise).
LEVER_ROCM_SINGLE_FRAME_ENCODER = "rocm_single_frame_encoder"
H3_ROCM_SINGLE_FRAME_ENV = "UNSLOTH_H3_ROCM_SINGLE_FRAME_ENCODER"
# ROCm: a Conv3d over several frames of a reference video runs as Conv2d (_stacked_conv3d).
LEVER_ROCM_STACKED_ENCODER = "rocm_stacked_encoder"
H3_ROCM_STACKED_ENV = "UNSLOTH_H3_ROCM_STACKED_ENCODER"
# Stacked input of one Conv2d call.
_ROCM_STACK_BYTES = 512 * 2**20
# Apple Silicon: the same lowering on MPS, where a T = 1 Conv3d pays for its two zero-pad taps.
LEVER_MPS_SINGLE_FRAME_ENCODER = "mps_single_frame_encoder"
H3_MPS_SINGLE_FRAME_ENV = "UNSLOTH_H3_MPS_SINGLE_FRAME_ENCODER"
H3_VAE_LEVER_CALLS_ATTR = "_unsloth_h3_vae_lever_calls"
LEVER_ROCM_WEIGHT_PITCH = "rocm_weight_pitch"
H3_VAE_ROCM_PITCH_ENV = "UNSLOTH_H3_VAE_ROCM_PITCH"


_TILE_BATCH_MAX = 4
_TILE_BATCH_BYTES_PER_TILE = 256 * 2**20
H3_VAE_INT8_ROT_GROUP = 256
# int8 error in early blocks propagates through the rest, so the first half stays float.
H3_VAE_INT8_FLOAT_BLOCKS = 18
# Triton 3.2 silently computes wrong GroupNorm statistics for a channels-last input.
H3_VAE_MIN_TRITON = (3, 3)

_SPEED_OFF = "off"
_SPEED_EAGER = "eager"
_SPEED_MAX = "max"
_TRUE = ("1", "true", "yes", "on")
_FALSE = ("0", "false", "no", "off")


def _env(name: str) -> str:
    return os.environ.get(name, "").strip().lower()


def h3_vae_fast_disabled() -> bool:
    return _env(H3_VAE_FAST_ENV) in _FALSE


def h3_image_vae_fused_disabled() -> bool:
    return h3_vae_fast_disabled() or _env(H3_IMAGE_VAE_FUSED_ENV) in _FALSE


def plan_h3_vae_levers(
    speed_mode: Optional[str],
    *,
    workflow: Optional[str] = None,
    consumer_gpu: bool = False,
) -> tuple[str, ...]:
    """Which levers a load should engage. Pure: no torch, no device probe."""
    mode = str(speed_mode or "").strip().lower()
    if h3_vae_fast_disabled() or mode == _SPEED_OFF:
        return ()
    levers: list[str] = []
    if workflow != "t2va":
        levers.append(LEVER_FUSED_ENCODER)
        if mode != _SPEED_EAGER:
            levers.append(LEVER_FP16_ENCODER)
    levers += [LEVER_FUSED_DECODER, LEVER_TILE_BATCH]
    int8 = _env(H3_VAE_INT8_ENV)
    if int8 in _TRUE or (int8 not in _FALSE and mode != _SPEED_EAGER):
        levers.append(LEVER_INT8_DECODER)
    if mode == _SPEED_MAX and consumer_gpu and _env(FP16_ACCUM_DISABLE_ENV) not in _TRUE:
        levers.append(LEVER_FP16_ACCUM)
    return tuple(levers)


@lru_cache(maxsize = 1)
def _kernels() -> Optional[types.SimpleNamespace]:
    """Compile-on-first-use Triton kernels, or None when Triton is unavailable."""
    try:
        import triton
        import triton.language as tl
        from triton.language.extra import libdevice
    except Exception:  # noqa: BLE001 - no Triton means the stock path
        return None
    # Triton <= 3.2 resolves string annotations against module globals, not this function's locals
    globals().update(triton = triton, tl = tl, libdevice = libdevice)
    if _hip():
        # the launches pass enable_fp_fusion=False, so a plain multiply / add rounds like eager

        @triton.jit
        def _mul_rn(a, b):
            return a * b

        @triton.jit
        def _add_rn(a, b):
            return a + b
    else:

        @triton.jit
        def _mul_rn(a, b):
            return libdevice.mul_rn(a, b)

        @triton.jit
        def _add_rn(a, b):
            return libdevice.add_rn(a, b)

    globals().update(_mul_rn = _mul_rn, _add_rn = _add_rn)

    @triton.jit(do_not_specialize = ["T", "HW", "W", "n_chunks"])
    def _gn_partials(
        x_ptr,
        bias_ptr,
        pn_ptr,
        pmean_ptr,
        pm2_ptr,
        T,
        HW,
        W,
        n_chunks,
        sb,
        sc,
        st,
        sh,
        sw,
        C: tl.constexpr,  # channels
        G: tl.constexpr,  # groupnorm groups
        CPG: tl.constexpr,  # channels per group
        BLOCK_P: tl.constexpr,  # pixels per program
        HAS_BIAS: tl.constexpr,  # bias present
    ):
        chunk = tl.program_id(0)
        bt = tl.program_id(1)
        t = bt % T
        b = bt // T
        p = chunk * BLOCK_P + tl.arange(0, BLOCK_P)
        pmask = p < HW
        hh = p // W
        ww = p - hh * W
        c = tl.arange(0, C)
        off = (
            b.to(tl.int64) * sb
            + t.to(tl.int64) * st
            + hh.to(tl.int64)[:, None] * sh
            + ww.to(tl.int64)[:, None] * sw
            + c.to(tl.int64)[None, :] * sc
        )
        v = tl.load(x_ptr + off, mask = pmask[:, None], other = 0.0).to(tl.float32)
        if HAS_BIAS:
            v = v + tl.load(bias_ptr + c).to(tl.float32)[None, :]
            v = tl.where(pmask[:, None], v, 0.0)
        n_pix = tl.sum(pmask.to(tl.float32), axis = 0)
        v3 = tl.reshape(v, (BLOCK_P, G, CPG))
        mean = tl.sum(tl.sum(v3, axis = 2), axis = 0) / (n_pix * CPG)
        d = tl.where(pmask[:, None, None], v3 - mean[None, :, None], 0.0)
        m2 = tl.sum(tl.sum(d * d, axis = 2), axis = 0)
        slot = bt.to(tl.int64) * n_chunks + chunk
        g = tl.arange(0, G)
        tl.store(pmean_ptr + slot * G + g, mean)
        tl.store(pm2_ptr + slot * G + g, m2)
        tl.store(pn_ptr + slot, n_pix * CPG)

    @triton.jit(do_not_specialize = ["n_chunks"])
    def _gn_combine(
        pn_ptr,
        pmean_ptr,
        pm2_ptr,
        mean_ptr,
        rstd_ptr,
        n_chunks,
        G,
        eps,
        BLOCK: tl.constexpr,  # block size
    ):
        row = tl.program_id(0)
        g = row % G
        bt = (row // G).to(tl.int64)
        zero = tl.sum(tl.zeros([BLOCK], dtype = tl.float32), axis = 0)
        acc_n = zero
        acc_s = zero
        for k0 in range(0, n_chunks, BLOCK):
            k = k0 + tl.arange(0, BLOCK)
            km = k < n_chunks
            n = tl.load(pn_ptr + bt * n_chunks + k, mask = km, other = 0.0)
            mu = tl.load(pmean_ptr + (bt * n_chunks + k) * G + g, mask = km, other = 0.0)
            acc_n += tl.sum(n, axis = 0)
            acc_s += tl.sum(n * mu, axis = 0)
        mean = acc_s / acc_n
        acc_m2 = zero
        for k0 in range(0, n_chunks, BLOCK):
            k = k0 + tl.arange(0, BLOCK)
            km = k < n_chunks
            n = tl.load(pn_ptr + bt * n_chunks + k, mask = km, other = 0.0)
            mu = tl.load(pmean_ptr + (bt * n_chunks + k) * G + g, mask = km, other = 0.0)
            m2 = tl.load(pm2_ptr + (bt * n_chunks + k) * G + g, mask = km, other = 0.0)
            dm = mu - mean
            acc_m2 += tl.sum(m2 + n * dm * dm, axis = 0)
        tl.store(mean_ptr + row, mean)
        tl.store(rstd_ptr + row, 1.0 / tl.sqrt(acc_m2 / acc_n + eps))

    @triton.jit(do_not_specialize = ["T", "H", "W", "To", "Ho", "Wo"])
    def _gn_silu_pad(
        x_ptr,
        out_ptr,
        mean_ptr,
        rstd_ptr,
        w_ptr,
        b_ptr,
        ib_ptr,
        C,
        T,
        H,
        W,
        To,
        Ho,
        Wo,
        G,
        front,
        pad_t,
        pad_l,
        sb,
        sc,
        st,
        sh,
        sw,
        CPG: tl.constexpr,  # channels per group
        HAS_NORM: tl.constexpr,  # apply groupnorm
        HAS_IN_BIAS: tl.constexpr,  # input bias present
        BLOCK_W: tl.constexpr,  # width pixels per program
        BLOCK_C: tl.constexpr,  # channels per program
    ):
        pid_row = tl.program_id(0)
        pid_w = tl.program_id(1)
        pid_c = tl.program_id(2)
        h_o = pid_row % Ho
        bt = pid_row // Ho
        t_o = bt % To
        b = bt // To
        t_i = t_o - front
        t_ok = t_i >= 0
        t_c = tl.maximum(t_i, 0)
        r = h_o - pad_t
        r = tl.where(r < 0, -r, r)
        r = tl.where(r >= H, 2 * (H - 1) - r, r)
        in_base = x_ptr + (b.to(tl.int64) * sb + t_c.to(tl.int64) * st + r.to(tl.int64) * sh)
        out_base = out_ptr + (((b.to(tl.int64) * To + t_o) * Ho + h_o) * Wo) * C
        wo = pid_w * BLOCK_W + tl.arange(0, BLOCK_W)
        wmask = wo < Wo
        q = wo - pad_l
        q = tl.where(q < 0, -q, q)
        q = tl.where(q >= W, 2 * (W - 1) - q, q)
        c = pid_c * BLOCK_C + tl.arange(0, BLOCK_C)
        cmask = c < C
        m = wmask[:, None] & cmask[None, :]
        # int64: an NCDHW channel stride x 127 passes 2^31 on a large untiled encode
        in_off = q.to(tl.int64)[:, None] * sw + c.to(tl.int64)[None, :] * sc
        v = tl.load(in_base + in_off, mask = m & t_ok, other = 0.0).to(tl.float32)
        if HAS_IN_BIAS:
            v = v + tl.load(ib_ptr + c, mask = cmask, other = 0.0).to(tl.float32)[None, :]
        if HAS_NORM:
            gidx = (b * T + t_c) * G + c // CPG
            mu = tl.load(mean_ptr + gidx, mask = cmask, other = 0.0)
            rs = tl.load(rstd_ptr + gidx, mask = cmask, other = 0.0)
            gw = tl.load(w_ptr + c, mask = cmask, other = 0.0).to(tl.float32)
            gb = tl.load(b_ptr + c, mask = cmask, other = 0.0).to(tl.float32)
            a = rs * gw
            v = v * a[None, :] + (gb - mu * a)[None, :]
            v = v / (1.0 + tl.exp(-v))
        v = tl.where(t_ok, v, 0.0)
        tl.store(out_base + (wo[:, None] * C + c[None, :]), v.to(out_ptr.dtype.element_ty), mask = m)

    @triton.jit(do_not_specialize = ["P", "T", "H", "W"])
    def _add_residual(
        o_ptr,
        ob_ptr,
        r_ptr,
        rb_ptr,
        P,
        T,
        H,
        W,
        sb,
        sc,
        st,
        sh,
        sw,
        C: tl.constexpr,  # channels
        HAS_OB: tl.constexpr,  # output bias present
        HAS_RB: tl.constexpr,  # residual bias present
        R_SAME: tl.constexpr,  # residual same layout (channels_last)
        BLOCK_P: tl.constexpr,  # pixels per program
    ):
        p = tl.program_id(0) * BLOCK_P + tl.arange(0, BLOCK_P)
        pmask = p < P
        c = tl.arange(0, C)
        base = tl.program_id(0).to(tl.int64) * BLOCK_P * C
        local = (tl.arange(0, BLOCK_P) * C)[:, None] + c[None, :]
        m = pmask[:, None]
        o = tl.load(o_ptr + base + local, mask = m, other = 0.0).to(tl.float32)
        if HAS_OB:
            o = o + tl.load(ob_ptr + c).to(tl.float32)[None, :]
        if R_SAME:
            r = tl.load(r_ptr + base + local, mask = m, other = 0.0).to(tl.float32)
        else:
            w = p % W
            rest = p // W
            h = rest % H
            rest = rest // H
            t = rest % T
            b = rest // T
            poff = (
                b.to(tl.int64) * sb
                + t.to(tl.int64) * st
                + h.to(tl.int64) * sh
                + w.to(tl.int64) * sw
            )
            r = tl.load(
                r_ptr + poff[:, None] + (c.to(tl.int64) * sc)[None, :], mask = m, other = 0.0
            ).to(tl.float32)
        if HAS_RB:
            r = r + tl.load(rb_ptr + c).to(tl.float32)[None, :]
        tl.store(o_ptr + base + local, (o + r).to(o_ptr.dtype.element_ty), mask = m)

    @triton.jit
    def _add_rmsnorm(
        h_ptr,
        o_ptr,
        s_ptr,
        w_ptr,
        n_ptr,
        N,
        eps,
        b_ptr,
        HAS_RES: tl.constexpr,
        HAS_B: tl.constexpr,  # the bias of the Linear that made o
        BLOCK_N: tl.constexpr,  # HAS_RES residual add present, BLOCK_N block size along the row
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        h = tl.load(h_ptr + row * N + cols, mask = mask, other = 0.0).to(tl.float32)
        if HAS_RES:
            o = tl.load(o_ptr + row * N + cols, mask = mask, other = 0.0).to(tl.float32)
            if HAS_B:
                o = o + tl.load(b_ptr + cols, mask = mask, other = 0.0).to(tl.float32)
            s = tl.load(s_ptr + cols, mask = mask, other = 0.0).to(tl.float32)
            # the reference's separate multiply and add, each rounded (no fma contraction)
            h = _add_rn(h, _mul_rn(o, s))
            tl.store(h_ptr + row * N + cols, h.to(h_ptr.dtype.element_ty), mask = mask)
        ms = tl.sum(h * h, axis = 0) / N
        w = tl.load(w_ptr + cols, mask = mask, other = 0.0).to(tl.float32)
        y = h * (1.0 / tl.sqrt(ms + eps)) * w
        tl.store(n_ptr + row * N + cols, y.to(n_ptr.dtype.element_ty), mask = mask)

    @triton.jit(do_not_specialize = ["n_head_rows"])
    def _qk_norm_rope(
        x_ptr,
        cos_ptr,
        sin_ptr,
        n_head_rows,
        heads,
        cs_stride,
        eps,
        b_ptr,
        HAS_B: tl.constexpr,  # the bias of the Linear that made x
        HEAD_D: tl.constexpr,  # hd
        ROT: tl.constexpr,  # rotary dim
        BLOCK: tl.constexpr,  # block size
    ):
        hr = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        rmask = hr < n_head_rows
        d = tl.arange(0, HEAD_D)
        half = ROT // 2
        partner = tl.where(d < half, d + half, tl.where(d < ROT, d - half, d))
        base = hr[:, None] * HEAD_D
        x = tl.load(x_ptr + base + d[None, :], mask = rmask[:, None], other = 0.0).to(tl.float32)
        xp = tl.load(x_ptr + base + partner[None, :], mask = rmask[:, None], other = 0.0).to(tl.float32)
        if HAS_B:
            b_base = (hr % heads)[:, None] * HEAD_D
            x = x + tl.load(b_ptr + b_base + d[None, :]).to(tl.float32)
            xp = xp + tl.load(b_ptr + b_base + partner[None, :]).to(tl.float32)
        rstd = 1.0 / tl.sqrt(tl.sum(x * x, axis = 1) / HEAD_D + eps)
        dt = x_ptr.dtype.element_ty
        xn = (x * rstd[:, None]).to(dt).to(tl.float32)
        xpn = (xp * rstd[:, None]).to(dt).to(tl.float32)
        rot = d < ROT
        token = hr // heads
        cs_off = token[:, None] * cs_stride + tl.where(rot, d, 0)[None, :]
        cs_m = rmask[:, None] & rot[None, :]
        cos = tl.load(cos_ptr + cs_off, mask = cs_m, other = 1.0).to(tl.float32)
        sin = tl.load(sin_ptr + cs_off, mask = cs_m, other = 0.0).to(tl.float32)
        # mul_rn / add_rn: without them the compiler contracts into one fma and skips eager's rounding.
        xps = tl.where((d < half)[None, :], -xpn, xpn)
        a = _mul_rn(xn, cos).to(dt).to(tl.float32)
        bb = _mul_rn(xps, sin).to(dt).to(tl.float32)
        y = tl.where(rot[None, :], _add_rn(a, bb), xn)
        tl.store(x_ptr + base + d[None, :], y.to(dt), mask = rmask[:, None])

    @triton.jit
    def _swiglu(
        x_ptr,
        out_ptr,
        N,
        b_ptr,
        HAS_B: tl.constexpr,  # the bias of the Linear that made x
        BLOCK_N: tl.constexpr,  # block size along the row
    ):
        row = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1)
        cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = cols < N
        hid = tl.load(x_ptr + row * 2 * N + cols, mask = mask, other = 0.0).to(tl.float32)
        gate = tl.load(x_ptr + row * 2 * N + N + cols, mask = mask, other = 0.0).to(tl.float32)
        if HAS_B:
            hid = hid + tl.load(b_ptr + cols, mask = mask, other = 0.0).to(tl.float32)
            gate = gate + tl.load(b_ptr + N + cols, mask = mask, other = 0.0).to(tl.float32)
        dt = out_ptr.dtype.element_ty
        act = (gate / (1.0 + tl.exp(-gate))).to(dt).to(tl.float32)
        tl.store(out_ptr + row * N + cols, (hid * act).to(dt), mask = mask)

    @triton.jit
    def _quant_rows(x_ptr, q_ptr, s_ptr, N, BLOCK_N: tl.constexpr):  # block size along the row
        # IEEE division + half-to-even rounding: the same codes as the torch path.
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_N)
        mask = cols < N
        x = tl.load(x_ptr + row * N + cols, mask = mask, other = 0.0).to(tl.float32)
        amax = tl.maximum(tl.max(tl.abs(x), axis = 0), 1e-12)
        s = amax / 127.0
        q = libdevice.rint(libdevice.div_rn(x, s))
        q = tl.minimum(tl.maximum(q, -127.0), 127.0)
        tl.store(q_ptr + row * N + cols, q.to(tl.int8), mask = mask)
        tl.store(s_ptr + row, s)

    @triton.jit
    def _dequant_epilogue(
        acc_ptr,
        xs_ptr,
        ws_ptr,
        bias_ptr,
        out_ptr,
        N,
        HAS_BIAS: tl.constexpr,
        BLOCK_N: tl.constexpr,  # HAS_BIAS bias present, BLOCK_N block size along the row
    ):
        row = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1)
        cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = cols < N
        acc = tl.load(acc_ptr + row * N + cols, mask = mask, other = 0).to(tl.float32)
        xs = tl.load(xs_ptr + row)
        ws = tl.load(ws_ptr + cols, mask = mask, other = 0.0)
        y = acc * xs * ws
        if HAS_BIAS:
            y = y + tl.load(bias_ptr + cols, mask = mask, other = 0.0).to(tl.float32)
        tl.store(out_ptr + row * N + cols, y.to(out_ptr.dtype.element_ty), mask = mask)

    return types.SimpleNamespace(
        gn_partials = _gn_partials,
        gn_combine = _gn_combine,
        gn_silu_pad = _gn_silu_pad,
        add_residual = _add_residual,
        add_rmsnorm = _add_rmsnorm,
        qk_norm_rope = _qk_norm_rope,
        swiglu = _swiglu,
        quant_rows = _quant_rows,
        dequant_epilogue = _dequant_epilogue,
    )


@lru_cache(maxsize = 1)
def _hip() -> bool:
    try:
        import torch
    except Exception:  # noqa: BLE001
        return False
    return is_rocm_torch(torch)


def _on_rocm() -> bool:
    """Uncached ROCm check for the lever plan (``_hip`` is cached for the kernels)."""
    try:
        import torch
    except Exception:  # noqa: BLE001
        return False
    return bool(is_rocm_torch(torch))


def _rocm_arch(index: Optional[int] = None) -> str:
    """gfx arch of a ROCm card (the current one by default), "" elsewhere. Never raises."""
    try:
        import torch

        if not is_rocm_torch(torch) or not torch.cuda.is_available():
            return ""
        from .rocm_bf16 import _device_gfx_arch

        return _device_gfx_arch(torch, index)
    except Exception:  # noqa: BLE001
        return ""


def _measured_card(archs: frozenset, index: Optional[int] = None) -> bool:
    return sys.platform == "linux" and _rocm_arch(index) in archs


def _no_fp_fusion() -> dict:
    """Launch options for kernels whose rounding must match eager: HIP relies on the compiler not contracting."""
    return {"enable_fp_fusion": False} if _hip() else {}


def _next_pow2(n: int) -> int:
    return 1 << max(0, int(n) - 1).bit_length()


def _is_oom(exc: BaseException) -> bool:
    try:
        import torch
        if isinstance(exc, torch.cuda.OutOfMemoryError):
            return True
    except Exception:  # noqa: BLE001
        pass
    from .diffusion_rocm_triton_conv3d import _hip_oom

    # Triton's HIP launcher raises a plain RuntimeError, sometimes only "hipErrorOutOfMemory"
    return _hip_oom(exc) or "out of memory" in str(exc).lower()


def _consume_launch_error() -> None:
    from .host_pinning import consume_cuda_error
    consume_cuda_error()


def _reset_unloaded_kernels() -> None:
    try:
        from .diffusion_rocm_triton_conv3d import reset_unloaded_kernels
        k = _kernels()
        if k is not None:
            reset_unloaded_kernels(vars(k).values())
    except Exception:  # noqa: BLE001
        pass


def _guarded(fast: Any, stock: Any, label: str) -> Any:
    """Runs ``fast`` until it raises something ``stock`` does not, then logs once and runs ``stock``."""

    def forward(self, *args, **kwargs):
        if getattr(self, "_unsloth_fast_failed", False):
            return stock(self, *args, **kwargs)
        try:
            return fast(self, *args, **kwargs)
        except Exception as exc:  # noqa: BLE001
            # a failed HIP launch leaves its error pending: the caller's retry or the stock launch would raise it
            _consume_launch_error()
            if _is_oom(exc):
                _reset_unloaded_kernels()
                raise
            # the stock path rejects this input too: caller's error, keep the fast path
            out = stock(self, *args, **kwargs)
            self._unsloth_fast_failed = True
            log = getattr(self, "_unsloth_logger", None)
            if log is not None:
                log.warning(
                    "video.h3_vae_fast: the fused %s failed, using the stock path: %s", label, exc
                )
            return out

    return forward


# Activations travel as (tensor, pending_bias): the next fused pass adds the conv bias.


def _bias_view(bias: Any) -> Any:
    return bias.view(1, -1, 1, 1, 1)


def norm_silu_pad_reference(
    x: Any,
    norm: Any,
    pad: tuple,
    front: int,
    in_bias: Any = None,
) -> Any:
    """Unfused reference of the kernel, for tests and hosts without Triton."""
    import torch
    import torch.nn.functional as F

    if norm is not None:
        b, c, t, h, w = x.shape
        y = x.float() if in_bias is None else x.float() + _bias_view(in_bias).float()
        y = y.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
        y = F.group_norm(y, norm.num_groups, norm.weight.float(), norm.bias.float(), norm.eps)
        x = F.silu(y).view(b, t, c, h, w).permute(0, 2, 1, 3, 4).to(x.dtype)
    elif in_bias is not None:
        x = (x.float() + _bias_view(in_bias).float()).to(x.dtype)
    return _pad_reference(x, pad, front).contiguous(memory_format = torch.channels_last_3d)


def _pad_reference(x: Any, pad: tuple, front: int) -> Any:
    """Reflect ``(left, right, top, bottom)`` spatially, then ``front`` causal zero frames."""
    import torch.nn.functional as F

    if any(pad):
        x = F.pad(x, (*pad, 0, 0), mode = "reflect")
    return F.pad(x, (0, 0, 0, 0, front, 0)) if front else x


def _fusable(x: Any, pad: tuple, norm: Any) -> bool:
    c = x.shape[1]
    return (
        _kernels() is not None
        and x.is_cuda
        and max(pad[0], pad[1]) < x.shape[-1]
        and max(pad[2], pad[3]) < x.shape[-2]
        and (norm is None or (c & (c - 1) == 0 and c % int(norm.num_groups) == 0 and c <= 1024))
    )


def norm_silu_pad(
    x: Any,
    norm: Any,
    pad: tuple,
    front: int,
    in_bias: Any = None,
) -> Any:
    """Fused pending-bias add + per-frame GroupNorm + SiLU + reflect/causal pad, channels-last out."""
    import torch

    if not _fusable(x, pad, norm):
        return norm_silu_pad_reference(x, norm, pad, front, in_bias)
    k = _kernels()
    left, right, top, bottom = pad
    b, c, t, h, w = x.shape
    to, ho, wo = t + front, h + top + bottom, w + left + right
    out = torch.empty((b, to, ho, wo, c), dtype = x.dtype, device = x.device).permute(0, 4, 1, 2, 3)
    sb, sc, st, sh, sw = x.stride()
    ib = in_bias if in_bias is not None else x
    if norm is not None:
        g = int(norm.num_groups)
        cpg = c // g
        hw = h * w
        budget = 4096 if sw == 1 and x.element_size() == 4 else 8192
        block_p = max(1, min(128, budget // c))
        n_chunks = (hw + block_p - 1) // block_p
        rows = b * t
        pmean, pm2 = torch.empty((2, rows * n_chunks * g), dtype = torch.float32, device = x.device)
        pn = torch.empty(rows * n_chunks, dtype = torch.float32, device = x.device)
        # chunks on grid axis 0: axis 1 stops at 65535, and a large untiled frame has more chunks than that
        k.gn_partials[(n_chunks, rows)](
            x,
            ib,
            pn,
            pmean,
            pm2,
            t,
            hw,
            w,
            n_chunks,
            sb,
            sc,
            st,
            sh,
            sw,
            C = c,
            G = g,
            CPG = cpg,
            BLOCK_P = block_p,
            HAS_BIAS = in_bias is not None,
            num_warps = 4,
        )
        mean = torch.empty(rows * g, dtype = torch.float32, device = x.device)
        rstd = torch.empty(rows * g, dtype = torch.float32, device = x.device)
        k.gn_combine[(rows * g,)](
            pn, pmean, pm2, mean, rstd, n_chunks, g, float(norm.eps), BLOCK = 1024, num_warps = 4
        )
        weight, bias = norm.weight, norm.bias
    else:
        # unused without a norm; constant, so the pad-only kernel compiles once for every channel count
        g, cpg = 1, 1
        mean = rstd = weight = bias = x
    block_c = min(128, _next_pow2(c))
    block_w = max(16, 4096 // block_c)
    grid = (b * to * ho, (wo + block_w - 1) // block_w, (c + block_c - 1) // block_c)
    k.gn_silu_pad[grid](
        x,
        out,
        mean,
        rstd,
        weight,
        bias,
        ib,
        c,
        t,
        h,
        w,
        to,
        ho,
        wo,
        g,
        front,
        top,
        left,
        sb,
        sc,
        st,
        sh,
        sw,
        CPG = cpg,
        HAS_NORM = norm is not None,
        HAS_IN_BIAS = in_bias is not None,
        BLOCK_W = block_w,
        BLOCK_C = block_c,
        num_warps = 4,
    )
    return out


def add_residual(out: Any, out_bias: Any, res: Any, res_bias: Any) -> Any:
    """``out + out_bias + res + res_bias`` written into ``out`` (the conv's own fresh output)."""
    import torch

    k = _kernels()
    c = out.shape[1]
    if (
        k is None
        or not out.is_cuda
        or not out.is_contiguous(memory_format = torch.channels_last_3d)
        or res.shape != out.shape
        or c & (c - 1)
        or c > 1024
    ):
        if out_bias is not None:
            out.add_(_bias_view(out_bias).to(out.dtype))
        if res_bias is not None:
            res = res + _bias_view(res_bias).to(res.dtype)
        return out.add_(res)
    b, _, t, h, w = out.shape
    pixels = b * t * h * w
    block_p = max(1, 4096 // c)
    k.add_residual[((pixels + block_p - 1) // block_p,)](
        out,
        out_bias if out_bias is not None else out,
        res,
        res_bias if res_bias is not None else res,
        pixels,
        t,
        h,
        w,
        *res.stride(),
        C = c,
        HAS_OB = out_bias is not None,
        HAS_RB = res_bias is not None,
        R_SAME = res.is_contiguous(memory_format = torch.channels_last_3d),
        BLOCK_P = block_p,
        num_warps = 4,
    )
    return out


def _last_tap(weight: Any) -> Any:
    """A conv weight's last temporal tap. Not cached: must follow offload hooks' ``.to()``."""
    import torch
    return weight[:, :, -1:].contiguous(memory_format = torch.channels_last_3d)


def _causal_conv(
    conv: Any,
    x: Any,
    x_bias: Any = None,
    *,
    norm: Any = None,
    spatial_pad: Optional[tuple] = None,
) -> tuple:
    """``conv(pad(silu(norm(x + x_bias))))`` WITHOUT the conv's bias, which is returned as the output's pending bias."""
    import torch.nn.functional as F

    kt = conv.kernel_size[0]
    sp = int(getattr(conv, "spatial_padding", 0) or 0)
    front = int(getattr(conv, "temporal_padding", 0) or 0)
    pad = (sp, sp, sp, sp) if spatial_pad is None else tuple(spatial_pad)
    weight = conv.weight
    bias = conv.bias
    if x.shape[2] == 1 and kt > 1 and front == kt - 1:
        front = 0
        weight = _last_tap(weight)
    if norm is not None or front or any(pad):
        if x.shape[1] % 8 == 0 or norm is not None:
            x = norm_silu_pad(x, norm, pad, front, in_bias = x_bias)
        else:
            # conv_in's 3 channels: cuDNN would convert channels-last back
            if x_bias is not None:
                x = x + _bias_view(x_bias).to(x.dtype)
            x = _pad_reference(x, pad, front)
    elif x_bias is not None:
        # a 1x1x1 conv without padding is linear in its input, so the pending bias folds through the weight exactly
        folded = weight.reshape(weight.shape[0], -1).float() @ x_bias.float()
        bias = folded if bias is None else bias.float() + folded
    out = F.conv3d(x, weight, None, stride = conv.stride)
    return out, bias


def _fast_encoder_forward(self: Any, hidden_states: Any) -> Any:
    """``MiniMaxH3VideoEncoder3d.forward`` over the fused passes. Same modules, same order."""
    import torch

    # Triton launches on the current device, which on a multi-GPU host need not be the tensor's
    with torch.cuda.device(hidden_states.device) if hidden_states.is_cuda else nullcontext():
        return _fast_encoder_body(self, hidden_states)


def _fast_encoder_body(self: Any, hidden_states: Any) -> Any:
    dtype = getattr(self, "_unsloth_compute_dtype", None) or hidden_states.dtype
    out_dtype = getattr(self, "_unsloth_out_dtype", None) or hidden_states.dtype
    h, hb = _causal_conv(self.conv_in, hidden_states.to(dtype))
    for down_block in self.down_blocks:
        for resnet in down_block.resnets:
            x, xb = h, hb
            h, hb = _causal_conv(resnet.conv1, x, xb, norm = resnet.norm1)
            h, hb = _causal_conv(resnet.conv2, h, hb, norm = resnet.norm2)
            if resnet.conv_shortcut is None:
                r, rb = x, xb
            else:
                r, rb = _causal_conv(resnet.conv_shortcut, x, xb)
            h, hb = add_residual(h, hb, r, rb), None
            del x, r
        if down_block.downsamplers is not None:
            for ds in down_block.downsamplers:
                pad = (0, 1, 0, 1) if ds.spatial_stride == 2 else None
                h, hb = _causal_conv(ds.conv, h, hb, spatial_pad = pad)
    h, hb = _causal_conv(self.conv_out, h, hb, norm = self.norm_out)
    h = h.float()
    if hb is not None:
        h = h + _bias_view(hb).float()
    return h.to(out_dtype).contiguous()


def _install_encoder(vae: Any, *, fp16: bool) -> bool:
    import torch

    encoder = getattr(vae, "encoder", None)
    if encoder is None or not hasattr(encoder, "down_blocks"):
        return False
    # the kernel pads by reflection, which is what the released config uses; any other mode keeps the stock path
    modes = {getattr(m, "spatial_padding_mode", "reflect") for m in encoder.modules()}
    if modes - {"reflect"}:
        return False
    convs = [m for m in encoder.modules() if isinstance(m, torch.nn.Conv3d)]
    stock_dtype = encoder.conv_in.weight.dtype
    with torch.no_grad():
        # build every tensor before assigning: a mid-way OOM must leave the stock encoder intact
        new = []
        for module in convs:
            w = module.weight.data.to(torch.float16) if fp16 else module.weight.data
            if module is not encoder.conv_in:
                w = w.contiguous(memory_format = torch.channels_last_3d)
            bias = module.bias
            b = None if bias is None else (bias.data.to(torch.float16) if fp16 else bias.data)
            new.append((module, w, b))
        for module, w, b in new:
            module.weight.data = w
            if b is not None:
                module.bias.data = b
    encoder._unsloth_compute_dtype = torch.float16 if fp16 else None
    # quant_conv stays in the stock dtype: hand back what the stock encoder would
    encoder._unsloth_out_dtype = stock_dtype if fp16 else None
    encoder._unsloth_stock_forward = encoder.forward
    encoder.forward = types.MethodType(
        _guarded(_fast_encoder_forward, _stock_encoder_forward, "encoder"), encoder
    )
    return True


def _stock_encoder_forward(self: Any, hidden_states: Any) -> Any:
    """Diffusers' encoder forward, under float16 autocast when the weights were cast."""
    import torch

    if getattr(self, "_unsloth_compute_dtype", None) is not torch.float16:
        return self._unsloth_stock_forward(hidden_states)
    out_dtype = getattr(self, "_unsloth_out_dtype", None) or hidden_states.dtype
    if hidden_states.is_cuda:
        with torch.autocast("cuda", dtype = torch.float16):
            return self._unsloth_stock_forward(hidden_states).to(out_dtype)
    return self._unsloth_stock_forward(hidden_states.to(torch.float16)).to(out_dtype)


def _add_rmsnorm(
    h: Any,
    o: Any,
    scale: Any,
    norm: Any,
    out_dtype: Any,
    bias: Any = None,
) -> Any:
    """``h += (o + bias) * scale`` (skipped when ``o`` is None), then ``rmsnorm(h) * norm.weight`` in ``out_dtype``."""
    import torch

    k = _kernels()
    n_cols = h.shape[-1]
    eps = norm.eps if norm.eps is not None else torch.finfo(torch.float32).eps
    if k is None or not h.is_cuda:
        if o is not None:
            h.add_((o if bias is None else o + bias) * scale)
        return torch.nn.functional.rms_norm(h.float(), (n_cols,), norm.weight.float(), eps).to(
            out_dtype
        )
    h2 = h.view(-1, n_cols)
    normed = torch.empty(h2.shape, dtype = out_dtype, device = h.device)
    k.add_rmsnorm[(h2.shape[0],)](
        h2,
        o if o is not None else h2,
        scale if scale is not None else norm.weight,
        norm.weight,
        normed,
        n_cols,
        float(eps),
        bias if bias is not None else norm.weight,
        HAS_RES = o is not None,
        HAS_B = bias is not None,
        BLOCK_N = _next_pow2(n_cols),
        num_warps = 8,
        **_no_fp_fusion(),
    )
    return normed.view(*h.shape[:-1], n_cols)


def qk_norm_rope_reference(x: Any, cos: Any, sin: Any, heads: int, eps: float) -> Any:
    """The reference processor's per-head float32 RMSNorm then partial split-half rope in ``x.dtype``."""
    import torch

    shape = x.shape
    q = x.reshape(-1, heads, shape[-1] // heads)
    q = torch.nn.functional.rms_norm(q.float(), (q.shape[-1],), None, eps).to(x.dtype)
    rot = cos.shape[-1]
    c = cos.reshape(-1, 1, rot).to(x.dtype)
    s = sin.reshape(-1, 1, rot).to(x.dtype)
    q_rot, q_pass = q[..., :rot], q[..., rot:]
    first, second = q_rot.chunk(2, dim = -1)
    rotated = torch.cat([-second, first], dim = -1)
    return torch.cat([q_rot * c + rotated * s, q_pass], dim = -1).reshape(shape)


def _qk_norm_rope_(
    x: Any,
    cos: Any,
    sin: Any,
    heads: int,
    eps: float,
    bias: Any = None,
) -> None:
    k = _kernels()
    if k is None or not x.is_cuda or not x.is_contiguous():
        if bias is not None:
            x.add_(bias)
        x.copy_(qk_norm_rope_reference(x, cos, sin, heads, eps))
        return
    head_d = x.shape[-1] // heads
    n = x.numel() // head_d
    block = 32
    k.qk_norm_rope[((n + block - 1) // block,)](
        x,
        cos,
        sin,
        n,
        heads,
        cos.stride(-2),
        float(eps),
        bias if bias is not None else x,
        HAS_B = bias is not None,
        HEAD_D = head_d,
        ROT = cos.shape[-1],
        BLOCK = block,
        num_warps = 4,
        **_no_fp_fusion(),
    )


def _swiglu(x: Any, bias: Any = None) -> Any:
    import torch

    k = _kernels()
    n = x.shape[-1] // 2
    if k is None or not x.is_cuda:
        hidden, gate = (x if bias is None else x + bias).chunk(2, dim = -1)
        return hidden * torch.nn.functional.silu(gate)
    rows = x.numel() // x.shape[-1]
    out = torch.empty((*x.shape[:-1], n), dtype = x.dtype, device = x.device)
    block_n = 2048
    k.swiglu[(rows, (n + block_n - 1) // block_n)](
        x,
        out,
        n,
        bias if bias is not None else x,
        HAS_B = bias is not None,
        BLOCK_N = block_n,
        num_warps = 4,
    )
    return out


def _residual_dtype(hidden_states: Any, blocks: Any) -> Any:
    """Stock ``h + out * scale`` promotes to float32 ``scale1`` / ``scale2`` under diffusers' mixed load."""
    import torch

    dtype = hidden_states.dtype
    for name in ("scale1", "scale2"):
        scale = getattr(blocks[0], name, None)
        if isinstance(scale, torch.Tensor):
            dtype = torch.promote_types(dtype, scale.dtype)
    return dtype


def _project(linear: Any, x: Any, late_bias: bool) -> tuple:
    """``(output, bias still to add)``. A Linear that is hooked, wrapped or INT8 adds its own bias."""
    import torch

    if (
        not late_bias
        or type(linear) is not torch.nn.Linear
        or linear.bias is None
        or "forward" in linear.__dict__
        or linear._forward_hooks
        or linear._forward_pre_hooks
    ):
        return linear(x), None
    return torch.nn.functional.linear(x, linear.weight), linear.bias


def _fast_block_stack(decoder: Any, hidden_states: Any, cos: Any, sin: Any, gemm_dtype: Any) -> Any:
    """The transformer blocks; the kernels store normed activations in ``gemm_dtype``."""
    import torch.nn.functional as F

    blocks = decoder.transformer_blocks
    batch, seq, dim = hidden_states.shape
    h = hidden_states.to(_residual_dtype(hidden_states, blocks)).contiguous()
    normed = _add_rmsnorm(h, None, None, blocks[0].norm1, gemm_dtype)
    cos2 = cos.reshape(-1, cos.shape[-1])
    sin2 = sin.reshape(-1, sin.shape[-1])
    late_bias = getattr(decoder, "_unsloth_late_bias", False)
    int8_attention = None
    if getattr(decoder, "_unsloth_int8_attention", False):
        from .diffusion_int8_attention import int8_attention_impl as int8_attention
    for i, block in enumerate(blocks):
        attn = block.attn
        query, q_bias = _project(attn.to_q, normed, late_bias)
        key, k_bias = _project(attn.to_k, normed, late_bias)
        value, bias = _project(attn.to_v, normed, late_bias)
        del normed
        _qk_norm_rope_(query, cos2, sin2, attn.heads, attn.norm_q.eps, q_bias)
        _qk_norm_rope_(key, cos2, sin2, attn.heads, attn.norm_k.eps, k_bias)
        if bias is not None:
            value.add_(bias)
        query, key, value = (t.view(batch, seq, attn.heads, -1) for t in (query, key, value))
        if int8_attention is not None:
            out = int8_attention(query, key, value)
        else:
            query, key, value = (t.permute(0, 2, 1, 3) for t in (query, key, value))
            out = F.scaled_dot_product_attention(query, key, value).permute(0, 2, 1, 3)
        del query, key, value
        out, bias = _project(attn.to_out[0], out.flatten(2, 3), late_bias)
        normed = _add_rmsnorm(h, out, block.scale1, block.norm2, gemm_dtype, bias)
        del out
        ff = block.ff.net
        proj, proj_bias = _project(ff[0].proj, normed, late_bias)
        del normed
        out = (
            _fused_swiglu_int8_linear(ff[2], proj, gemm_dtype)
            if proj_bias is None and _fused_swiglu_device_ok(proj)
            else None
        )
        bias = None
        if out is None:
            activated = _swiglu(proj) if proj_bias is None else _swiglu(proj, proj_bias)
            del proj
            out, bias = _project(ff[2], activated, late_bias)
            del activated
        else:
            del proj
        if i + 1 < len(blocks):
            normed = _add_rmsnorm(h, out, block.scale2, blocks[i + 1].norm1, gemm_dtype, bias)
        else:
            # not addcmul: stock rounds the product separately
            h.add_((out if bias is None else out + bias) * block.scale2)
        del out
    return h


def _weight_dtype(module: Any, default: Any) -> Any:
    """``default`` for an int8 Linear (weight dropped) or a missing weight."""
    weight = getattr(module, "weight", None)
    dtype = getattr(weight, "dtype", None)
    return dtype if dtype is not None and dtype.is_floating_point else default


def _fast_decoder_forward(self: Any, hidden_states: Any) -> Any:
    """``MiniMaxH3VideoViTDecoder3d.forward`` with the block stack over the fused kernels."""
    import torch
    with torch.cuda.device(hidden_states.device) if hidden_states.is_cuda else nullcontext():
        return _fast_decoder_body(self, hidden_states)


def _fast_decoder_body(self: Any, hidden_states: Any) -> Any:
    import torch

    batch_size, num_channels, num_frames, height, width = hidden_states.shape
    hidden_states = hidden_states.permute(0, 2, 3, 4, 1).reshape(
        batch_size, num_frames * height * width, num_channels
    )
    hidden_states = self.proj_in(hidden_states)
    num_patches = hidden_states.shape[1]
    register_tokens = self.register_tokens.expand(batch_size, -1, -1).to(hidden_states.dtype)
    cls_token = torch.zeros_like(hidden_states[:, :1, :])
    hidden_states = torch.cat([hidden_states, register_tokens, cls_token], dim = 1)
    grids = [
        2.0 * (torch.arange(0.5, size, dtype = torch.float32, device = hidden_states.device) / size)
        - 1.0
        for size in (num_frames, height, width)
    ]
    position_ids = torch.stack(torch.meshgrid(*grids, indexing = "ij"), dim = -1).flatten(0, 2)
    position_ids = position_ids.unsqueeze(0).expand(batch_size, -1, -1)
    suffix_ids = position_ids.new_zeros((batch_size, self.num_register_tokens + 1, 3))
    position_ids = torch.cat([position_ids, suffix_ids], dim = 1)
    cos, sin = self.rope(position_ids)
    # the reference casts the tables to the query dtype, which is the GEMM (autocast) dtype
    q_dtype = (
        torch.get_autocast_dtype("cuda")
        if torch.is_autocast_enabled("cuda")
        else _weight_dtype(self.transformer_blocks[0].attn.to_q, hidden_states.dtype)
    )
    cos = cos.to(q_dtype).contiguous()
    sin = sin.to(q_dtype).contiguous()
    hidden_states = _fast_block_stack(self, hidden_states, cos, sin, q_dtype)
    # stock casts float32-pinned norm_out to proj_out's dtype
    hidden_states = self.norm_out(hidden_states).to(
        _weight_dtype(self.proj_out, hidden_states.dtype)
    )
    hidden_states = self.proj_out(hidden_states)
    hidden_states = hidden_states[:, :num_patches, :]
    p, pt = self.patch_size, self.patch_size_t
    hidden_states = hidden_states.view(
        batch_size, num_frames, height, width, self.out_channels, pt, p, p
    )
    hidden_states = hidden_states.permute(0, 4, 1, 5, 2, 6, 3, 7).contiguous()
    return hidden_states.reshape(
        batch_size, self.out_channels, num_frames * pt, height * p, width * p
    )


def _decoder_fusable(decoder: Any) -> bool:
    try:
        blocks = decoder.transformer_blocks
        attn = blocks[0].attn
        return (
            hasattr(attn, "to_q")
            and hasattr(attn, "to_k")
            and hasattr(attn, "to_v")
            and hasattr(blocks[0].ff, "net")
            and hasattr(blocks[0].ff.net[0], "proj")
            and hasattr(decoder, "rope")
            and hasattr(decoder, "register_tokens")
            and attn.dim_head & (attn.dim_head - 1) == 0
        )
    except Exception:  # noqa: BLE001
        return False


def _install_decoder(vae: Any) -> bool:
    decoder = getattr(vae, "decoder", None)
    if decoder is None or not _decoder_fusable(decoder):
        return False
    decoder._unsloth_stock_forward = decoder.forward
    decoder.forward = types.MethodType(
        _guarded(_fast_decoder_forward, lambda self, x: self._unsloth_stock_forward(x), "decoder"),
        decoder,
    )
    return True


def _fast_decoder_2d_forward(self: Any, hidden_states: Any) -> Any:
    """``MiniMaxH3ImageViTDecoder2d.forward`` with the block stack over the fused kernels."""
    import torch

    if torch.is_grad_enabled() or not hidden_states.is_cuda or hidden_states.dim() != 4:
        return self._unsloth_stock_forward(hidden_states)
    with torch.cuda.device(hidden_states.device):
        return _fast_decoder_2d_body(self, hidden_states)


def _fast_decoder_2d_body(self: Any, hidden_states: Any) -> Any:
    import torch

    batch_size, num_channels, height, width = hidden_states.shape
    hidden_states = hidden_states.permute(0, 2, 3, 1).reshape(
        batch_size, height * width, num_channels
    )
    hidden_states = self.proj_in(hidden_states)
    num_patches = hidden_states.shape[1]
    register_tokens = self.register_tokens.expand(batch_size, -1, -1).to(hidden_states.dtype)
    cls_token = torch.zeros_like(hidden_states[:, :1, :])
    hidden_states = torch.cat([hidden_states, register_tokens, cls_token], dim = 1)
    grids = [
        2.0 * (torch.arange(0.5, size, dtype = torch.float32, device = hidden_states.device) / size)
        - 1.0
        for size in (height, width)
    ]
    position_ids = torch.stack(torch.meshgrid(*grids, indexing = "ij"), dim = -1).flatten(0, 1)
    position_ids = position_ids.unsqueeze(0).expand(batch_size, -1, -1)
    suffix_ids = position_ids.new_zeros((batch_size, self.num_register_tokens + 1, 2))
    position_ids = torch.cat([position_ids, suffix_ids], dim = 1)
    cos, sin = self.rope(position_ids)
    q_dtype = (
        torch.get_autocast_dtype("cuda")
        if torch.is_autocast_enabled("cuda")
        else _weight_dtype(self.transformer_blocks[0].attn.to_q, hidden_states.dtype)
    )
    cos = cos.to(q_dtype).contiguous()
    sin = sin.to(q_dtype).contiguous()
    hidden_states = _fast_block_stack(self, hidden_states, cos, sin, q_dtype)
    hidden_states = self.norm_out(hidden_states).to(
        _weight_dtype(self.proj_out, hidden_states.dtype)
    )
    hidden_states = self.proj_out(hidden_states)
    hidden_states = hidden_states[:, :num_patches, :]
    p = self.patch_size
    hidden_states = hidden_states.view(batch_size, height, width, self.out_channels, p, p)
    hidden_states = hidden_states.permute(0, 3, 1, 4, 2, 5).contiguous()
    return hidden_states.reshape(batch_size, self.out_channels, height * p, width * p)


def _install_decoder_2d(vae: Any) -> bool:
    decoder = getattr(vae, "decoder", None)
    if (
        decoder is None
        or hasattr(decoder, "patch_size_t")
        or not hasattr(decoder, "patch_size")
        or not _decoder_fusable(decoder)
    ):
        return False
    if "_unsloth_stock_forward" in decoder.__dict__:
        return True
    decoder._unsloth_stock_forward = decoder.forward
    decoder.forward = types.MethodType(
        _guarded(
            _fast_decoder_2d_forward, lambda self, x: self._unsloth_stock_forward(x), "decoder"
        ),
        decoder,
    )
    return True


def install_h3_image_fast_decoder(
    vae: Any,
    device: Any = None,
    *,
    speed: bool = True,
    logger: Any = None,
) -> tuple[str, ...]:
    """Reuse the fused ViT decoder block stack (add+RMSNorm, QK-norm+RoPE, SwiGLU) on ``AutoencoderKLMiniMaxH3Image``."""
    if (
        vae is None
        or not speed
        or h3_image_vae_fused_disabled()
        or type(vae).__name__ != "AutoencoderKLMiniMaxH3Image"
    ):
        return ()
    if device is not None:
        try:
            import torch
            if torch.device(device).type != "cuda":
                return ()
        except Exception:  # noqa: BLE001
            return ()
    if not cuda_fast_path_available():
        return ()
    decoder = getattr(vae, "decoder", None)
    if decoder is not None:
        try:
            decoder._unsloth_logger = logger
        except Exception:  # noqa: BLE001
            pass
    if not _install_decoder_2d(vae):
        return ()
    lever = f"h3_vae_{LEVER_FUSED_DECODER}"
    if logger is not None:
        logger.info("video.h3_vae_fast: engaged %s on %s", LEVER_FUSED_DECODER, type(vae).__name__)
    return (lever,)


def _tile_batch_size(z: Any) -> int:
    import torch

    env = _env(H3_VAE_TILE_BATCH_ENV)
    if env.isdigit() and int(env) > 0:
        return int(env)
    if z.is_cuda and _measured_card(_ONE_TILE_ARCHS, z.device.index):
        return 1
    try:
        from .diffusion_memory import user_budget_reserve_bytes
        from .rocm_card_room import mem_get_info

        free, total = mem_get_info(z.device)
        free = max(0, int(free) - user_budget_reserve_bytes(z.device, total))
    except Exception:  # noqa: BLE001
        return 1
    return int(
        max(1, min(_TILE_BATCH_MAX, free // (_TILE_BATCH_BYTES_PER_TILE * max(1, z.shape[0]))))
    )


def _batched_decode_clip(self: Any, z: Any) -> Any:
    """``_decode_clip`` with several tiles per decoder call (``_split_tiles`` makes them equal-sized)."""
    import torch

    if not self.use_tiling:
        return self.decoder(self.post_quant_conv(z))
    height = z.shape[-2] * self.spatial_compression_ratio
    width = z.shape[-1] * self.spatial_compression_ratio
    y_indices, y_lengths, y_overlaps = self._split_tiles(
        height, self.tile_sample_min_height, self.tile_sample_min_overlap_height
    )
    x_indices, x_lengths, x_overlaps = self._split_tiles(
        width, self.tile_sample_min_width, self.tile_sample_min_overlap_width
    )
    ratio = self.spatial_compression_ratio
    tiles = [
        z[
            ...,
            i_pos // ratio : i_pos // ratio + i_len // ratio,
            j_pos // ratio : j_pos // ratio + j_len // ratio,
        ]
        for i_pos, i_len in zip(y_indices, y_lengths)
        for j_pos, j_len in zip(x_indices, x_lengths)
    ]
    per = z.shape[0]
    batch = 1 if self.__dict__.get("_unsloth_one_tile") else _tile_batch_size(z)
    cols = len(x_indices)
    stitch = None
    canvas = None
    plan = _canvas_plan(self, z)
    if plan is None and _stream_stitch(self) and all(o > 0 for o in (*y_overlaps, *x_overlaps)):
        stitch = _TileStitcher(self, len(y_indices), cols, y_overlaps, x_overlaps)
    decoded: list = []
    start = 0
    while start < len(tiles):
        group = tiles[start : start + batch]
        try:
            out = self.decoder(
                self.post_quant_conv(torch.cat(group) if len(group) > 1 else group[0])
            )
        except Exception as exc:  # noqa: BLE001
            # batching is what raised the peak, so an OOM with several tiles retries them one at a time
            if len(group) == 1 or not _is_oom(exc):
                raise
            torch.cuda.empty_cache()
            batch = 1
            continue
        parts = out.split(per) if len(group) > 1 else [out]
        del out
        if plan is not None:
            from .diffusion_vae_canvas import Canvas
            if canvas is None:
                (ys, yl, _), (xs, xl, _), _ = plan
                canvas = Canvas(parts[0], ys[-1] + yl[-1], xs[-1] + xl[-1], plan[0], plan[1])
            for k in range(len(parts)):
                i, j = divmod(start + k, cols)
                canvas.add(i, j, parts[k])
        elif stitch is None:
            decoded.extend(parts)
        else:
            for k in range(len(parts)):
                stitch.add(start + k, parts[k])
        del parts  # a live view pins its whole decoder batch
        start += len(group)
    if canvas is not None:
        return canvas.out
    if stitch is not None:
        return stitch.result()
    rows = [decoded[r * cols : (r + 1) * cols] for r in range(len(y_indices))]
    return self._stitch_tiles(rows, y_overlaps, x_overlaps)


def _canvas_plan(vae: Any, z: Any) -> Optional[tuple]:
    """The composited-canvas layout (``diffusion_vae_canvas``) for this clip, or None to keep the stock stitch."""

    from .diffusion_vae_canvas import canvas_enabled, layout, stock_tiling

    if not canvas_enabled():
        return None
    known = _CANVAS_KNOWN.get(type(vae))
    if known is None:
        # inspect.getsource is untraceable; _install_tile_batch fills the verdict eagerly, so this is a fallback.
        if _thread_compiling():
            return None
        known = _CANVAS_KNOWN[type(vae)] = stock_tiling(vae)
    if not known or any(
        n in getattr(vae, "__dict__", {}) for n in ("_blend", "_stitch_tiles", "_split_tiles")
    ):
        return None
    return layout(vae, z)


_CANVAS_KNOWN: dict = {}


def _stream_stitch(vae: Any) -> bool:
    if _env(H3_VAE_STREAM_STITCH_ENV) in _FALSE:
        return False
    cls = type(vae)
    known = _STITCH_KNOWN.get(cls)
    if known is None:
        # inspect.getsource is untraceable; _install_tile_batch fills the verdict eagerly, so this is a fallback.
        if _thread_compiling():
            return False
        import hashlib
        import inspect

        try:
            sha = hashlib.sha256(inspect.getsource(cls._stitch_tiles).encode()).hexdigest()[:16]
        except Exception:  # noqa: BLE001
            sha = None
        known = _STITCH_KNOWN[cls] = sha in _STITCH_TILES_SHA
    return known and "_stitch_tiles" not in getattr(vae, "__dict__", {})


_STITCH_KNOWN: dict = {}


class _TileStitcher:
    """With the canvas off (``UNSLOTH_DIFFUSION_VAE_CANVAS=0``), ``_stitch_tiles`` one tile at a time: keeps only the ORIGINAL neighbour strips the stock blend reads (copies,
    so each decoder batch is freed), fills one row buffer at a time and joins the rows at the end; bit-identical."""

    __slots__ = (
        "vae",
        "rows",
        "cols",
        "y_overlaps",
        "x_overlaps",
        "below",
        "left",
        "done",
        "row",
        "x0",
    )

    def __init__(self, vae: Any, rows: int, cols: int, y_overlaps: list, x_overlaps: list) -> None:
        self.vae, self.rows, self.cols = vae, rows, cols
        self.y_overlaps, self.x_overlaps = y_overlaps, x_overlaps
        self.below: list = [None] * cols
        self.left = None
        self.done: list = []
        self.row = None
        self.x0 = 0

    def add(self, index: int, tile: Any) -> None:
        import torch

        i, j = divmod(index, self.cols)
        out = tile
        if i > 0:
            out = self.vae._blend(self.below[j], out, self.y_overlaps[i - 1], dim = -2)
        if j > 0:
            out = self.vae._blend(self.left, out, self.x_overlaps[j - 1], dim = -1)
        if i < self.rows - 1:
            ov = self.y_overlaps[i]
            self.below[j] = tile[..., -min(tile.shape[-2], ov) :, :].clone()
            out = out[..., :-ov, :]
        else:
            self.below[j] = None
        if j < self.cols - 1:
            ov = self.x_overlaps[j]
            self.left = tile[..., :, -min(tile.shape[-1], ov) :].clone()
            out = out[..., :, :-ov]
        else:
            self.left = None
        if j == 0:
            width = sum(
                tile.shape[-1] - self.x_overlaps[c] if c < self.cols - 1 else tile.shape[-1]
                for c in range(self.cols)
            )
            self.row = torch.empty((*out.shape[:-1], width), dtype = out.dtype, device = out.device)
            self.x0 = 0
        self.row[..., self.x0 : self.x0 + out.shape[-1]].copy_(out)
        self.x0 += out.shape[-1]
        if j == self.cols - 1:
            self.done.append(self.row)
            self.row = None

    def result(self) -> Any:
        import torch
        rows, self.done = self.done, []
        return rows[0] if len(rows) == 1 else torch.cat(rows, dim = -2)


def _install_tile_batch(vae: Any) -> bool:
    if not all(
        hasattr(vae, n)
        for n in ("_decode_clip", "_split_tiles", "_stitch_tiles", "post_quant_conv")
    ):
        return False
    vae._decode_clip = types.MethodType(_batched_decode_clip, vae)
    _stream_stitch(vae)
    from .diffusion_vae_canvas import stock_tiling

    _CANVAS_KNOWN.setdefault(type(vae), stock_tiling(vae))
    return True


def _install_canvas(vae: Any) -> bool:
    """The canvas alone (Mac, CPU, no Triton): one tile per decoder call."""
    from .diffusion_vae_canvas import canvas_enabled, stock_tiling

    if not (canvas_enabled() and stock_tiling(vae) and _install_tile_batch(vae)):
        return False
    vae._unsloth_one_tile = True
    return True


_FUSED_DEVICES: dict = {}


def _fused_int8_ready(index: Optional[int]) -> bool:
    """Probe once per card, never inside a forward."""
    if index is None or _env(H3_VAE_INT8_FUSED_ENV) in _FALSE:
        return False
    if index not in _FUSED_DEVICES:
        ok = False
        try:
            from . import diffusion_int8_gemm as gemm
            from .diffusion_convrot_quant import rotquant_device_config
            ok = (
                gemm.int8_gemm_mode() != "off"
                and gemm._op() is not None
                and gemm.device_config(index) is not None
                and rotquant_device_config(index) is not None
            )
        except Exception:  # noqa: BLE001 - the unfused path stays
            ok = False
        _FUSED_DEVICES[index] = ok
    ready = bool(_FUSED_DEVICES[index])
    if ready and _env(H3_VAE_INT8_SWIGLU_ENV) not in _FALSE:
        try:
            from .diffusion_convrot_quant import _arm_producer
            _arm_producer(index)
        except Exception:  # noqa: BLE001 - the separate _swiglu + int8 path stays
            pass
    return ready


def _fused_int8_linear(
    linear: Any, x2: Any, wq: Any, ws: Any, out_dtype: Any, group: int
) -> Optional[Any]:
    """ConvRot rotation + int8 act quant, then int8 GEMM with fused dequant. None when unsupported."""
    import torch

    bias = linear.bias
    if (
        _env(H3_VAE_INT8_FUSED_ENV) in _FALSE
        or out_dtype != torch.bfloat16
        or x2.dtype != torch.bfloat16
        or not _FUSED_DEVICES.get(x2.device.index)
        or (bias is not None and bias.dtype != torch.bfloat16)
        or x2.shape[1] % 64
        or wq.shape[0] % 16
    ):
        return None
    from . import diffusion_int8_gemm as gemm
    from .diffusion_convrot_quant import convrot_act_quant

    q = convrot_act_quant(x2, group, True)
    op = gemm._op()
    if q is None or op is None:
        return None
    xq, xs = q
    return op(xq, wq, xs.reshape(-1), ws, bias)


def _fused_swiglu_device_ok(proj: Any) -> bool:
    return bool(proj.is_cuda)


def _fused_swiglu_int8_linear(linear: Any, proj: Any, out_dtype: Any) -> Optional[Any]:
    """Fused ``ff[2](_swiglu(proj))`` on the int8 path; returns None when ineligible."""
    import torch

    if (
        _env(H3_VAE_INT8_FUSED_ENV) in _FALSE
        or _env(H3_VAE_INT8_SWIGLU_ENV) in _FALSE
        or out_dtype != torch.bfloat16
        or proj.dtype != torch.bfloat16
        or not _FUSED_DEVICES.get(proj.device.index)
    ):
        return None
    pair = getattr(linear, "_unsloth_int8", None)
    rot = getattr(linear, "_unsloth_rot", None)
    if pair is None or rot is None or rot.shape[0] != 256:
        return None
    wq, ws = pair
    bias = linear.bias
    width = proj.shape[-1]
    half = width // 2
    if (
        width != 2 * half
        or half != getattr(linear, "in_features", half)
        or half < 256
        or half % 256
        or wq.shape[0] % 16
        or wq.device != proj.device
        or ws.device != proj.device
        or (bias is not None and (bias.dtype != torch.bfloat16 or bias.device != proj.device))
    ):
        return None
    rows = proj.numel() // width
    if rows < 17:
        return None
    p2 = proj.reshape(rows, width)
    if p2.stride(-1) != 1:
        p2 = p2.contiguous()
    # Same split as _swiglu: first half is value, second half is gate.
    value = p2[:, :half]
    gate = p2[:, half:]
    from . import diffusion_int8_gemm as gemm
    from .diffusion_convrot_quant import convrot_producer_act_quant

    op = gemm._op()
    if op is None:
        return None
    q = convrot_producer_act_quant(None, gate, value, 256, True)
    if q is None:
        return None
    xq, xs = q
    return op(xq, wq, xs.reshape(-1), ws, bias).view(*proj.shape[:-1], -1)


def _int8_linear(linear: Any, x: Any) -> Any:
    """W8A8: per-token int8 activations, per-output-channel int8 weights, int32 accumulate via ``torch._int_mm``."""
    import torch

    if x.is_cuda and x.device.index is not None and x.device.index != torch.cuda.current_device():
        with torch.cuda.device(x.device):
            return _int8_linear(linear, x)
    k = _kernels()
    wq, ws = linear._unsloth_int8
    out_dtype = torch.get_autocast_dtype("cuda") if torch.is_autocast_enabled("cuda") else x.dtype
    rot = getattr(linear, "_unsloth_rot", None)
    if (
        rot is not None
        and x.is_cuda
        and x.shape[-1] >= rot.shape[0]
        and x.numel() >= 17 * x.shape[-1]
    ):
        x2 = x.reshape(-1, x.shape[-1])
        out = _fused_int8_linear(
            linear, x2 if x2.is_contiguous() else x2.contiguous(), wq, ws, out_dtype, rot.shape[0]
        )
        if out is not None:
            return out.view(*x.shape[:-1], out.shape[-1])
    if rot is not None:
        # ConvRot: weight stored as W @ H.T, so x @ H keeps the product while spreading outlier channels
        g = rot.shape[0]
        x = (x.reshape(-1, x.shape[-1] // g, g).to(out_dtype) @ rot.to(out_dtype)).reshape(x.shape)
    x2 = x.reshape(-1, x.shape[-1])
    if not x2.is_contiguous():
        x2 = x2.contiguous()
    rows, n_in = x2.shape
    if rows <= 16:
        w = (wq.float() * ws[:, None]).to(out_dtype)
        return torch.nn.functional.linear(x2.to(out_dtype), w, linear.bias).view(*x.shape[:-1], -1)
    if k is None or not x.is_cuda:
        xf = x2.float()
        xs = xf.abs().amax(dim = 1).clamp(min = 1e-12) / 127.0
        xq = (xf / xs[:, None]).round().clamp(-127, 127).to(torch.int8)
        acc = torch._int_mm(xq, wq.t()).float() * xs[:, None] * ws[None, :]
        if linear.bias is not None:
            acc = acc + linear.bias.float()
        return acc.to(out_dtype).view(*x.shape[:-1], -1)
    xq = torch.empty((rows, n_in), dtype = torch.int8, device = x.device)
    xs = torch.empty(rows, dtype = torch.float32, device = x.device)
    k.quant_rows[(rows,)](x2, xq, xs, n_in, BLOCK_N = _next_pow2(n_in), num_warps = 8)
    acc = torch._int_mm(xq, wq.t())
    n_out = acc.shape[1]
    out = torch.empty((rows, n_out), dtype = out_dtype, device = x.device)
    block_n = 1024
    bias = linear.bias
    k.dequant_epilogue[(rows, (n_out + block_n - 1) // block_n)](
        acc,
        xs,
        ws,
        bias if bias is not None else ws,
        out,
        n_out,
        HAS_BIAS = bias is not None,
        BLOCK_N = block_n,
        num_warps = 4,
    )
    return out.view(*x.shape[:-1], n_out)


def _quantize_int8_weight(w: Any, hadamard: Any) -> tuple:
    """Per-output-channel int8 of the float32 ``w``, ConvRot-rotated first when ``hadamard`` is given."""
    import torch

    if hadamard is not None:
        group = hadamard.shape[0]
        w = (w.reshape(w.shape[0], -1, group) @ hadamard.T).reshape(w.shape)
    scale = w.abs().amax(dim = 1).clamp(min = 1e-12) / 127.0
    wq = (w / scale[:, None]).round_().clamp_(-127, 127).to(torch.int8)
    return wq, scale.to(torch.float32).view(torch.int32)


def _host_quant_card(weights: list) -> Optional[Any]:
    """The CUDA card that quantizes a decoder kept in system RAM (an offloaded or streamed load), or None for the CPU:
    about 0.5 GB of card memory for a few seconds. Never raises."""
    try:
        if _env(H3_VAE_INT8_QUANT_CARD_ENV) in _FALSE or not weights:
            return None
        import torch

        # fp16 / bf16 times the +-2^-k Hadamard stays exact under TF32 (process-wide, another load may set it); fp32
        # weights would not
        if any(
            w.device.type != "cpu" or w.dtype not in (torch.float16, torch.bfloat16)
            for w in weights
        ):
            return None

        if not torch.cuda.is_available() or _on_rocm():
            return None
        index = torch.cuda.current_device()
        free, total = torch.cuda.mem_get_info(index)
        try:
            from .diffusion_memory import user_budget_reserve_bytes
            free -= int(user_budget_reserve_bytes(index, total) or 0)
        except Exception:  # noqa: BLE001 - no user cap readable: the slack below still applies
            pass
        need = max(int(w.numel()) for w in weights) * 16 + _QUANT_CARD_SLACK_BYTES
        return torch.device("cuda", index) if free >= need else None
    except Exception:  # noqa: BLE001
        return None


def _release_card_scratch() -> None:
    """Return the cached blocks, so later free-memory reads see them."""
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:  # noqa: BLE001
        pass


def _stage_int8(linears: list, group: int, card: Any) -> list:
    """``(linear, codes, scales, rotated)`` per Linear, on the weight's own device; ``card`` only computes, one weight
    at a time."""
    import torch

    from .diffusion_convrot import build_convrot_hadamard

    staged = []
    # build_convrot_hadamard caches per device for the process: a copy leaves nothing on the card
    on_card = (
        None
        if card is None
        else build_convrot_hadamard(group, device = "cpu", dtype = torch.float32).to(card)
    )
    for linear in linears:
        src = linear.weight.data
        w = (src if card is None else src.to(card)).float()
        rotate = linear.in_features % group == 0
        hadamard = on_card if rotate else None
        if rotate and card is None:
            hadamard = build_convrot_hadamard(group, device = w.device, dtype = torch.float32)
        wq, ws = _quantize_int8_weight(w, hadamard)
        del w
        if card is not None:
            wq, ws = wq.to(src.device), ws.to(src.device)
        staged.append((linear, wq, ws, rotate))
    return staged


def _install_int8_decoder(vae: Any, *, keep_blocks: Optional[tuple] = None) -> int:
    """Quantize decoder block Linears to ConvRot W8A8, leaving ``keep_blocks`` float. Every weight is quantized
    before any module is touched, so a failure leaves the decoder fully float. Returns the bytes freed."""
    import torch

    decoder = getattr(vae, "decoder", None)
    if decoder is None:
        return 0
    from .diffusion_convrot import build_convrot_hadamard

    group = H3_VAE_INT8_ROT_GROUP
    hadamard = rot16 = None
    with torch.no_grad():
        if keep_blocks is None:
            keep_blocks = tuple(range(H3_VAE_INT8_FLOAT_BLOCKS))
        linears = [
            linear
            for index, block in enumerate(decoder.transformer_blocks)
            if index not in keep_blocks
            for linear in block.modules()
            if isinstance(linear, torch.nn.Linear)
            and getattr(linear, "_unsloth_int8", None) is None
            and not (linear.in_features % 8 or linear.out_features % 8)
        ]
        rotating = next((l for l in linears if l.in_features % group == 0), None)
        if rotating is not None:
            # on the weights' device, which the offload hooks move with the codes
            hadamard = build_convrot_hadamard(
                group, device = rotating.weight.device, dtype = torch.float32
            )
            # exact in float16: the entries are +-2^-k
            rot16 = hadamard.to(torch.float16)
        staged = None
        card = _host_quant_card([l.weight for l in linears])
        if card is not None:
            try:
                staged = _stage_int8(linears, group, card)
            except Exception:  # noqa: BLE001 - e.g. out of memory on the card
                staged = None
            finally:
                _release_card_scratch()
        if staged is None:
            staged = _stage_int8(linears, group, None)
        cls = _int8_linear_class()
    if hadamard is not None:
        try:
            if torch.cuda.is_available():
                # weights' card, plus the current one for host-offloaded weights
                if hadamard.is_cuda:
                    _fused_int8_ready(hadamard.device.index)
                _fused_int8_ready(torch.cuda.current_device())
        except Exception:  # noqa: BLE001 - the unfused path stays
            pass
    freed = 0
    for linear, wq, ws, rotate in staged:
        if rotate:
            linear.register_buffer("_unsloth_rot", rot16, persistent = False)
        freed += linear.weight.numel() * linear.weight.element_size() - wq.numel()
        linear.register_buffer("_unsloth_wq", wq)
        linear.register_buffer("_unsloth_ws", ws)
        del linear.weight
        linear.weight = None
        linear.__class__ = cls
    return freed


@lru_cache(maxsize = 1)
def _int8_linear_class():
    import torch
    class H3Int8Linear(torch.nn.Linear):
        """int8 Linear; fp32 scales stored as int32 so an offload hook's ``.to(dtype)`` cannot round them."""

        @property
        def _unsloth_int8(self):
            return self._unsloth_wq, self._unsloth_ws.view(torch.float32)

        def forward(self, x):
            return _int8_linear(self, x)

    return H3Int8Linear


def _switched_on(env: str, archs: frozenset) -> bool:
    value = _env(env)
    return value in _TRUE or (value not in _FALSE and _measured_card(archs))


def _install_late_bias(vae: Any) -> bool:
    if not _switched_on(H3_VAE_LATE_BIAS_ENV, _LATE_BIAS_ARCHS):
        return False
    vae.decoder._unsloth_late_bias = True
    return True


def _install_int8_attention(vae: Any) -> bool:
    """INT8 attention in every decoder block, once the kernel passed its accuracy check on this card."""
    import torch

    from . import diffusion_int8_attention as int8_attention

    if (
        not _switched_on(H3_VAE_INT8_ATTENTION_ENV, _INT8_ATTENTION_ARCHS)
        or int8_attention.mode() == "off"
    ):
        return False
    attn = vae.decoder.transformer_blocks[0].attn
    dtype = _weight_dtype(attn.to_q, None)
    if dtype not in (torch.float16, torch.bfloat16):
        return False
    card = torch.device("cuda", torch.cuda.current_device())
    if not int8_attention.verdict(card, dtype, attn.heads, attn.dim_head, timed = False).get("ok"):
        return False
    vae.decoder._unsloth_int8_attention = True
    return True


def _install_decode_scope(vae: Any, *, fp16_accum: bool) -> bool:
    """Hold ``allow_fp16_accumulation`` ON only when planned, else OFF, for the decode, via the shared owner."""
    import torch

    from .diffusion_speed import fp16_accumulation_scope

    if not hasattr(torch.backends.cuda.matmul, "allow_fp16_accumulation"):
        return False
    stock = vae.decode

    def decode(self, *args, **kwargs):
        with fp16_accumulation_scope(bool(fp16_accum)):
            return stock(*args, **kwargs)

    vae.decode = types.MethodType(decode, vae)
    return True


# Skipping the search measured <= 1.4% slower here; a T4 / L4 still gain 17-19% / 2-8% from it, so they keep it.
_AUDIO_VAE_NO_SEARCH_CAPABILITIES = frozenset({(8, 0), (10, 0), (12, 0)})


def _audio_vae_search_gains_nothing() -> bool:
    try:
        import torch
        return tuple(torch.cuda.get_device_capability()) in _AUDIO_VAE_NO_SEARCH_CAPABILITIES
    except Exception:  # noqa: BLE001
        return False


def install_audio_vae_without_cudnn_benchmark(audio_vae: Any) -> bool:
    """Hold ``cudnn.benchmark`` off for the audio VAE (host seconds + huge workspaces per new shape). Idempotent."""
    if audio_vae is None or getattr(audio_vae, "_unsloth_no_cudnn_benchmark", False):
        return False
    if not _audio_vae_search_gains_nothing():
        return False

    from .diffusion_speed import cudnn_benchmark_scope

    def _held_off(stock: Any) -> Any:
        def call(self, *args, **kwargs):
            with cudnn_benchmark_scope(False):
                return stock(*args, **kwargs)

        return call

    wrapped = False
    for name in ("decode", "encode"):
        stock = getattr(audio_vae, name, None)
        if callable(stock):
            setattr(audio_vae, name, types.MethodType(_held_off(stock), audio_vae))
            wrapped = True
    if wrapped:
        audio_vae._unsloth_no_cudnn_benchmark = True
    return wrapped


@lru_cache(maxsize = 4)
def _triton_version_ok(version: Optional[str] = None) -> bool:
    if version is None:
        try:
            import triton
            version = str(triton.__version__)
        except Exception:  # noqa: BLE001
            return False
    import re

    match = re.match(r"(\d+)\.(\d+)", version)
    return bool(match) and (int(match.group(1)), int(match.group(2))) >= H3_VAE_MIN_TRITON


@lru_cache(maxsize = 1)
def _triton_jit_toolchain_ok() -> bool:
    """Windows: Triton needs the MSVC CRT headers. Elsewhere, or if the probe fails, True."""
    if sys.platform != "win32":
        return True
    try:
        from .._msvc_env import crt_headers_reachable
        return bool(crt_headers_reachable())
    except Exception:  # noqa: BLE001
        return True


def h3_vae_lever_calls(vae: Any) -> dict[str, int]:
    return dict(getattr(vae, H3_VAE_LEVER_CALLS_ATTR, None) or {})


# Install checks only the host: a CPU operand on an MPS host must stay stock.
_SINGLE_FRAME_DEVICE_TYPES = {LEVER_MPS_SINGLE_FRAME_ENCODER: "mps"}


def _single_frame_conv_forward(
    conv: Any,
    calls: Optional[dict] = None,
    lever: str = LEVER_ROCM_SINGLE_FRAME_ENCODER,
) -> Any:
    """``conv.forward`` with T = 1 calls lowered to a Conv2d over the last temporal tap."""
    import torch.nn.functional as F

    stock = conv.forward
    conv._unsloth_rocm_single_frame_calls = 0

    def forward(hidden_states: Any) -> Any:
        kt = conv.kernel_size[0]
        if (
            hidden_states.dim() == 5
            and hidden_states.shape[2] == 1
            and kt > 1
            and int(getattr(conv, "temporal_padding", 0) or 0) == kt - 1
            and tuple(conv.padding) == (0, 0, 0)
            and conv.dilation[0] == 1
            and hidden_states.device.type
            == _SINGLE_FRAME_DEVICE_TYPES.get(lever, hidden_states.device.type)
        ):
            x = hidden_states[:, :, 0]
            pad = int(getattr(conv, "spatial_padding", 0) or 0)
            if pad > 0:
                x = F.pad(x, (pad, pad, pad, pad), mode = conv.spatial_padding_mode)
            out = F.conv2d(
                x,
                conv.weight[:, :, -1],
                conv.bias,
                stride = tuple(conv.stride[1:]),
                padding = 0,
                dilation = tuple(conv.dilation[1:]),
                groups = conv.groups,
            )
            # eager only: a counter bump under compile would recompile every call.
            if not _thread_compiling():
                conv._unsloth_rocm_single_frame_calls += 1
                if calls is not None:
                    calls[lever] = calls.get(lever, 0) + 1
            return out.unsqueeze(2)
        return stock(hidden_states)

    return forward


def _single_frame_lever() -> Optional[str]:
    """The single-frame lever this host takes (ROCm or MPS), None elsewhere or when its kill switch is set."""
    try:
        import torch
    except Exception:  # noqa: BLE001
        return None
    if torch.cuda.is_available():
        if is_rocm_torch(torch) and _env(H3_ROCM_SINGLE_FRAME_ENV) not in _FALSE:
            return LEVER_ROCM_SINGLE_FRAME_ENCODER
        return None
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available() and _env(H3_MPS_SINGLE_FRAME_ENV) not in _FALSE:
        return LEVER_MPS_SINGLE_FRAME_ENCODER
    return None


def _install_rocm_single_frame_encoder(vae: Any) -> int:
    return _install_single_frame_encoder(vae)[1]


def _stacked_conv3d(conv: Any, x: Any, stack_bytes: int) -> Any:
    """The causal ``conv`` over ``x`` as Conv2d, the ``kt`` input frames of each output frame laid side by side as
    channels: MIOpen's float32 Conv3d unfolds the whole input first. Not float16: its latents are 1000 times less exact."""
    import torch
    import torch.nn.functional as F

    B, C, T, H, W = x.shape
    kt, kh, kw = conv.kernel_size
    st = conv.stride[0]
    front, pad = int(conv.temporal_padding), int(conv.spatial_padding)
    frames = (T + front - kt) // st + 1
    weight = conv.weight.transpose(1, 2).reshape(-1, kt * C, kh, kw)
    chunk = B * kt * C * (H + 2 * pad) * (W + 2 * pad) * x.element_size()
    chunk = max(1, stack_bytes // chunk)
    out = None
    for t0 in range(0, frames, chunk):
        n = min(chunk, frames - t0)
        stack = x.new_zeros((B, n, kt, C, H, W))
        for k in range(kt):
            # output frame j reads input frame j * st + k - front; those before the clip stay zero
            j = max(t0, -((k - front) // st))
            if j < t0 + n:
                first = j * st + k - front
                last = (t0 + n - 1) * st + k - front
                stack[:, j - t0 :, k] = x[:, :, first : last + 1 : st].transpose(1, 2)
        stack = stack.view(B * n, kt * C, H, W)
        if pad:
            stack = F.pad(stack, (pad,) * 4, mode = conv.spatial_padding_mode)
        y = F.conv2d(stack, weight, conv.bias, stride = conv.stride[1:])
        del stack
        if out is None:
            out = y.new_empty((B, y.shape[1], frames, *y.shape[2:]))
        out[:, :, t0 : t0 + n] = y.view(B, n, *y.shape[1:]).transpose(1, 2)
        del y
    return out


def _stacked_conv_forward(conv: Any, calls: dict) -> Any:
    """``conv.forward`` with T > 1 calls run by :func:`_stacked_conv3d`; one frame keeps the path it had."""
    import torch

    before = conv.forward

    def forward(hidden_states: Any) -> Any:
        if (
            hidden_states.dim() != 5
            or hidden_states.shape[2] <= 1
            or hidden_states.dtype != conv.weight.dtype
            or tuple(conv.padding) != (0, 0, 0)
            or tuple(conv.dilation) != (1, 1, 1)
            or conv.groups != 1
            or hidden_states.shape[2] + conv.temporal_padding < conv.kernel_size[0]
            or _thread_compiling()
            or (
                torch.is_grad_enabled()
                and (hidden_states.requires_grad or conv.weight.requires_grad)
            )
        ):
            return before(hidden_states)
        out = _stacked_conv3d(conv, hidden_states, _ROCM_STACK_BYTES)
        calls[LEVER_ROCM_STACKED_ENCODER] = calls.get(LEVER_ROCM_STACKED_ENCODER, 0) + 1
        return out

    return forward


def _install_rocm_stacked_encoder(vae: Any) -> int:
    encoder = getattr(vae, "encoder", None)
    if type(vae).__name__ != "AutoencoderKLMiniMaxH3" or _env(H3_ROCM_STACKED_ENV) in _FALSE:
        return 0
    if not hasattr(encoder, "down_blocks"):
        return 0
    calls = getattr(vae, H3_VAE_LEVER_CALLS_ATTR, None)
    if not isinstance(calls, dict):
        calls = {}
    calls.setdefault(LEVER_ROCM_STACKED_ENCODER, 0)
    setattr(vae, H3_VAE_LEVER_CALLS_ATTR, calls)
    convs = [m for m in encoder.modules() if type(m).__name__ == "MiniMaxH3VideoCausalConv3d"]
    for conv in convs:
        conv.forward = _stacked_conv_forward(conv, calls)
    return len(convs)


def _rocm_pitch_decoder(vae: Any) -> Any:
    """ViT decoder only: the Image VAE's ROCm tile graphs could capture contiguous weights.
    Windows is opt-in: HIP stages ~4 GiB of host pages."""
    pitch_env = _env(H3_VAE_ROCM_PITCH_ENV)
    if pitch_env in _FALSE or not _on_rocm():
        return None
    if sys.platform == "win32" and pitch_env not in _TRUE:
        return None
    if type(vae).__name__ != "AutoencoderKLMiniMaxH3":
        return None
    decoder = getattr(vae, "decoder", None)
    if decoder is None or not hasattr(decoder, "transformer_blocks"):
        return None
    return decoder


def place_rocm_decoder_pitch(
    vae: Any,
    device: Any,
    *,
    speed_mode: Optional[str],
    workflow: Optional[str] = None,
    logger: Any = None,
) -> int:
    """Call before ``.to(device)``, which keeps them; re-storing on the card left old blocks reserved on gfx1151."""
    try:
        decoder = _rocm_pitch_decoder(vae)
        if decoder is None or not plan_h3_vae_levers(speed_mode, workflow = workflow):
            return 0
        from . import diffusion_rocm_weight_pitch as rocm_weight_pitch

        if rocm_weight_pitch._env() in _FALSE:
            return 0
        return rocm_weight_pitch.pad_weights(
            decoder, logger, family = "minimax-h3 vae", device = device
        )
    except Exception as exc:  # noqa: BLE001 - optimisation only
        if logger is not None:
            logger.warning("video.h3_vae_fast: decoder weight pitch not placed: %s", exc)
        return 0


def _install_rocm_decoder_pitch(vae: Any, logger: Any = None) -> bool:
    """Reports whether ``place_rocm_decoder_pitch`` left padded decoder Linears; re-stores nothing."""
    decoder = _rocm_pitch_decoder(vae)
    if decoder is None:
        return False
    import torch

    return any(
        type(m) is torch.nn.Linear
        and m.weight is not None
        and m.weight.dim() == 2
        and m.weight.stride(0) > m.weight.shape[1]
        for m in decoder.modules()
    )


def _install_single_frame_encoder(vae: Any) -> tuple:
    """``(lever, wrapped conv count)``; ``(None, 0)`` when no single-frame lever applies."""
    lever = _single_frame_lever()
    if lever is None:
        return None, 0
    if type(vae).__name__ != "AutoencoderKLMiniMaxH3":
        return None, 0
    encoder = getattr(vae, "encoder", None)
    if encoder is None:
        return None, 0
    calls = getattr(vae, H3_VAE_LEVER_CALLS_ATTR, None)
    if not isinstance(calls, dict):
        calls = {}
    n = 0
    for module in encoder.modules():
        if type(module).__name__ != "MiniMaxH3VideoCausalConv3d" or "forward" in module.__dict__:
            continue
        module.forward = _single_frame_conv_forward(module, calls, lever)
        n += 1
    if n > 0:
        calls.setdefault(lever, 0)
        setattr(vae, H3_VAE_LEVER_CALLS_ATTR, calls)
    return lever, n


def cuda_fast_path_available(vae: Any = None) -> bool:
    try:
        import torch
    except Exception:  # noqa: BLE001
        return False
    if not torch.cuda.is_available():
        return False
    if vae is not None:
        try:
            if type(vae).__name__ != "AutoencoderKLMiniMaxH3":
                return False
        except Exception:  # noqa: BLE001
            return False
    return _triton_version_ok() and _kernels() is not None and _triton_jit_toolchain_ok()


def reserve_h3_fast_decoder(
    vae: Any,
    *,
    speed_mode: Optional[str],
    workflow: Optional[str] = None,
) -> bool:
    """Mark ``vae`` before apply_speed_optims when the fused decoder will engage, so its block compile is skipped."""
    try:
        engages = (
            vae is not None
            and LEVER_FUSED_DECODER in plan_h3_vae_levers(speed_mode, workflow = workflow)
            and _decoder_fusable(getattr(vae, "decoder", None))
            and cuda_fast_path_available(vae)
        )
        if engages:
            vae._unsloth_decode_blocks_bypassed = True
        return bool(engages)
    except Exception:  # noqa: BLE001 - optimisation only
        return False


def apply_h3_vae_speedups(
    vae: Any,
    *,
    speed_mode: Optional[str],
    workflow: Optional[str] = None,
    consumer_gpu: Optional[bool] = None,
    logger: Any = None,
) -> tuple[str, ...]:
    """Engage the planned levers; never raises (a failing lever keeps stock). Returns engaged lever names."""
    if vae is None:
        return ()
    done = getattr(vae, "_unsloth_h3_vae_levers", None)
    if done is not None:
        return tuple(done)
    if consumer_gpu is None:
        try:
            from .diffusion_transformer_quant import _is_consumer_gpu
            consumer_gpu = bool(_is_consumer_gpu())
        except Exception:  # noqa: BLE001
            consumer_gpu = False
    planned = plan_h3_vae_levers(speed_mode, workflow = workflow, consumer_gpu = consumer_gpu)
    engaged: list[str] = []
    on_rocm = _on_rocm()
    allows_int8 = LEVER_INT8_DECODER in planned
    if planned and on_rocm:
        encodes_references = LEVER_FUSED_ENCODER in planned
        planned = tuple(l for l in planned if l not in _HIP_SKIPPED_LEVERS)
        try:
            lever, wrapped = _install_single_frame_encoder(vae)
            if wrapped > 0:
                engaged.append(lever)
        except Exception as exc:  # noqa: BLE001 - optimisation only
            if logger is not None:
                logger.warning(
                    "video.h3_vae_fast: single_frame_encoder failed, keeping the stock path: %s",
                    exc,
                )
        try:
            if encodes_references and _install_rocm_stacked_encoder(vae):
                engaged.append(LEVER_ROCM_STACKED_ENCODER)
        except Exception as exc:  # noqa: BLE001 - optimisation only
            if logger is not None:
                logger.warning(
                    "video.h3_vae_fast: stacked encoder failed, keeping the stock path: %s", exc
                )
        try:
            if _install_rocm_decoder_pitch(vae, logger):
                engaged.append(LEVER_ROCM_WEIGHT_PITCH)
        except Exception as exc:  # noqa: BLE001 - optimisation only
            if logger is not None:
                logger.warning("video.h3_vae_fast: decoder weight pitch not reported: %s", exc)
    if not planned or not cuda_fast_path_available(vae):
        # not bitwise, so off when the plan is empty (speed_mode="off")
        try:
            if planned and not on_rocm:
                lever, wrapped = _install_single_frame_encoder(vae)
                if wrapped > 0:
                    engaged.append(lever)
        except Exception as exc:  # noqa: BLE001 - optimisation only
            if logger is not None:
                logger.warning(
                    "video.h3_vae_fast: single_frame_encoder failed, keeping the stock path: %s",
                    exc,
                )
        try:
            if planned and _install_canvas(vae):
                engaged.append(LEVER_CANVAS)
        except Exception as exc:  # noqa: BLE001
            if logger is not None:
                logger.warning(
                    "video.h3_vae_fast: canvas failed, keeping the stock stitch: %s", exc
                )
        try:
            vae._unsloth_h3_vae_levers = tuple(engaged)
        except Exception:  # noqa: BLE001
            pass
        if engaged and logger is not None:
            logger.info("video.h3_vae_fast: engaged %s", ", ".join(engaged))
        return tuple(engaged)

    def _try(name: str, fn) -> None:
        try:
            if fn():
                engaged.append(name)
        except Exception as exc:  # noqa: BLE001 - optimisation only
            if logger is not None:
                logger.warning(
                    "video.h3_vae_fast: %s failed, keeping the stock path: %s", name, exc
                )

    for holder in (vae, getattr(vae, "encoder", None), getattr(vae, "decoder", None)):
        if holder is not None:
            try:
                holder._unsloth_logger = logger
            except Exception:  # noqa: BLE001
                pass
    if LEVER_FUSED_ENCODER in planned:
        _try(LEVER_FUSED_ENCODER, lambda: _install_encoder(vae, fp16 = LEVER_FP16_ENCODER in planned))
        if LEVER_FUSED_ENCODER in engaged and LEVER_FP16_ENCODER in planned:
            engaged.append(LEVER_FP16_ENCODER)
    if LEVER_INT8_DECODER in planned:
        _try(LEVER_INT8_DECODER, lambda: _install_int8_decoder(vae) > 0)
    if LEVER_FUSED_DECODER in planned:
        _try(LEVER_FUSED_DECODER, lambda: _install_decoder(vae))
        if LEVER_FUSED_DECODER in engaged:
            _try(LEVER_LATE_BIAS, lambda: _install_late_bias(vae))
            if allows_int8:
                _try(LEVER_INT8_ATTENTION, lambda: _install_int8_attention(vae))
    if LEVER_TILE_BATCH in planned:
        _try(LEVER_TILE_BATCH, lambda: _install_tile_batch(vae))
        from .diffusion_vae_canvas import canvas_enabled
        if LEVER_TILE_BATCH in engaged and canvas_enabled() and _CANVAS_KNOWN.get(type(vae)):
            engaged.append(LEVER_CANVAS)
    fp16_accum = LEVER_FP16_ACCUM in planned
    # always installed: also holds the flag OFF when float16 accumulation is not planned
    try:
        if _install_decode_scope(vae, fp16_accum = fp16_accum) and fp16_accum:
            engaged.append(LEVER_FP16_ACCUM)
    except Exception as exc:  # noqa: BLE001 - optimisation only
        if logger is not None:
            logger.warning(
                "video.h3_vae_fast: decode_scope failed, keeping the stock decode: %s", exc
            )
    vae._unsloth_h3_vae_levers = tuple(engaged)
    if logger is not None:
        logger.info("video.h3_vae_fast: engaged %s", ", ".join(engaged) or "nothing")
    return tuple(engaged)


def settle_h3_vae_fallback(state: Any, pipe: Any) -> None:
    """Drop fused levers the runtime fell back from out of ``state.speed_optims``. Never raises."""
    try:
        vae = getattr(pipe, "vae", None)
        failed = [
            f"h3_vae_{lever}"
            for lever, part in ((LEVER_FUSED_ENCODER, "encoder"), (LEVER_FUSED_DECODER, "decoder"))
            if getattr(getattr(vae, part, None), "_unsloth_fast_failed", False)
        ]
        if getattr(vae, "__dict__", {}).get("_unsloth_h3_sol_vae_failed"):
            failed.append("h3_sol_vae")
        optims = tuple(getattr(state, "speed_optims", None) or ())
        updated = tuple(o for o in optims if o not in failed)
        if updated != optims:
            # the load states are frozen dataclasses
            object.__setattr__(state, "speed_optims", updated)
    except Exception:  # noqa: BLE001 - a status fix-up must never fail a render
        pass


# ── uint8 sink decode ──

# "0" keeps the full-clip decode: the clip is concatenated, denormalised and turned into uint8 after the decode.
H3_VAE_U8_SINK_ENV = "UNSLOTH_H3_VAE_U8_SINK"
# sha256[:16] of AutoencoderKLMiniMaxH3._decode (diffusers 0.42.1), the chunk / overlap loop h3_sink_decode copies.
_DECODE_LOOP_SHA = frozenset({"5998c354e65ab25d"})
_DECODE_LOOP_KNOWN: dict = {}


def h3_vae_u8_sink_enabled() -> bool:
    return _env(H3_VAE_U8_SINK_ENV) not in _FALSE


def h3_sink_decode_ok(vae: Any) -> bool:
    """True when ``vae._decode`` is the stock 0.42.1 loop with nothing layered over it on the instance (a Sol decoder,
    an OOM ladder or a test double keeps the full-clip decode)."""
    if vae is None or "_decode" in getattr(vae, "__dict__", {}):
        return False
    cls = type(vae)
    known = _DECODE_LOOP_KNOWN.get(cls)
    if known is None:
        import hashlib
        import inspect

        try:
            sha = hashlib.sha256(inspect.getsource(cls._decode).encode()).hexdigest()[:16]
        except Exception:  # noqa: BLE001
            sha = None
        known = _DECODE_LOOP_KNOWN[cls] = sha in _DECODE_LOOP_SHA
    return known and not getattr(vae, "use_slicing", False)


def _sink_layout(vae: Any, latent_frames: int) -> tuple:
    """(pad_tokens, num_chunks, frames): the 0.42.1 loop's padding and chunk count, and the frame count it returns
    when every clip of ``n`` latent frames decodes to ``n * temporal_compression_ratio`` frames."""
    tcs = int(vae.tokens_chunk_size)
    drop = int(vae.config.token_drop)
    ratio = int(vae.temporal_compression_ratio)
    chunk_frames = tcs * ratio
    pre = int(vae.frame_pre_padding)
    num_tokens = latent_frames + drop
    pad_tokens = (-num_tokens) % tcs
    num_chunks = (num_tokens + pad_tokens) // tcs - int(drop > 0)
    padded = latent_frames + pad_tokens
    frames, overlap = 0, None
    for i in range(num_chunks):
        start = i * tcs
        clip = max(0, min(padded, start + tcs + int(vae.token_overlap)) - start) * ratio
        for j in range(int(drop > 0) + 1):
            length = max(0, max(0, min(clip, (j + 1) * chunk_frames) - j * chunk_frames) - pre)
            if j == 0:
                # _blend returns as many frames as its second argument
                frames += length
            else:
                overlap = length
    if overlap is not None:
        frames += overlap
    return pad_tokens, num_chunks, frames - _pad_frames(vae, latent_frames, pad_tokens)


def _pad_frames(vae: Any, latent_frames: int, pad_tokens: int) -> int:
    if pad_tokens <= 0:
        return 0
    tcs = int(vae.tokens_chunk_size)
    ratio = int(vae.temporal_compression_ratio)
    intra_tail = int(vae.config.clip_length) % ratio
    return sum(
        intra_tail if intra_tail and (latent_frames + k) % tcs == 0 else ratio
        for k in range(pad_tokens)
    )


def h3_sink_frames(vae: Any, latent_frames: int) -> int:
    """Frames ``AutoencoderKLMiniMaxH3._decode`` returns for ``latent_frames`` latent frames."""
    return _sink_layout(vae, int(latent_frames))[2]


def h3_sink_decode(vae: Any, z: Any, sink: Any) -> Any:
    """``AutoencoderKLMiniMaxH3._decode`` (diffusers 0.42.1) that hands each finished chunk to ``sink.put(chunk,
    offset)`` instead of keeping it: only the cross-fade overlap (a copy, so its clip is freed) stays on the device.
    ``sink.begin(frames, clip)`` sees the first clip; it returns False to decline, and then this is the stock loop.
    Returns a (1, C, frames, H, 0) placeholder once ``sink.finish()`` ran, else the full clip."""
    import torch

    tokens_chunk_size = vae.tokens_chunk_size
    token_drop = vae.config.token_drop
    temporal_ratio = vae.temporal_compression_ratio
    chunk_num_frames = tokens_chunk_size * temporal_ratio
    latent_frames = int(z.shape[2])
    pad_tokens, num_chunks, total = _sink_layout(vae, latent_frames)
    if pad_tokens > 0:
        z = torch.cat([z, z[:, :, -1:].repeat(1, 1, pad_tokens, 1, 1)], dim = 2)

    collected: Optional[list] = None
    written = 0
    placeholder = None

    def put(chunk: Any) -> None:
        nonlocal written
        if collected is not None:
            collected.append(chunk)
            return
        # the frames past ``total`` are the ones the stock loop cuts off at the end
        keep = min(int(chunk.shape[2]), total - written)
        if keep > 0:
            sink.put(chunk[:, :, :keep], written)
            written += keep

    overlap = None
    for i in range(num_chunks):
        start = i * tokens_chunk_size
        latents = z[:, :, start : start + tokens_chunk_size + vae.token_overlap]
        clip = vae._decode_clip(latents)
        if i == 0:
            # the frame count above assumes every latent frame decodes to temporal_ratio frames
            exact = int(clip.shape[2]) == int(latents.shape[2]) * temporal_ratio
            if exact and sink.begin(total, clip):
                placeholder = clip.new_empty(
                    (clip.shape[0], clip.shape[1], total, clip.shape[3], 0)
                )
            else:
                collected = []
        elif collected is None and int(clip.shape[2]) != int(latents.shape[2]) * temporal_ratio:
            raise RuntimeError("MiniMax-H3 uint8 sink: a clip decoded to an unexpected frame count")
        for j in range(int(token_drop > 0) + 1):
            frame_start = j * chunk_num_frames
            chunk = clip[:, :, frame_start : frame_start + chunk_num_frames]
            chunk = chunk[:, :, vae.frame_pre_padding :]
            if j == 0:
                if overlap is not None:
                    chunk = vae._blend(overlap, chunk, vae.frame_overlap, dim = -3)
                    overlap = None
                put(chunk)
            else:
                # a copy, so the clip it slices is freed before the next clip decodes
                overlap = chunk if collected is not None else chunk.clone()
        del clip, chunk
    if overlap is not None:
        put(overlap)
        overlap = None
    if collected is not None:
        dec = torch.cat(collected, dim = 2)
        if pad_tokens > 0:
            dec = dec[:, :, : -_pad_frames(vae, latent_frames, pad_tokens)]
        return dec
    if written != total:
        raise RuntimeError(f"MiniMax-H3 uint8 sink: {written} frames decoded, {total} expected")
    sink.finish()
    return placeholder
