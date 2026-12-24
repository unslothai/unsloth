# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Triton steps for the 4-bit AdamW state (unsloth/optimizers/adamw_4bit.py).

Byte j of a 128-element block holds element j in its low nibble and element j + 64 in its high nibble.
v codes: sqrt(v) / N on 16 geometric levels, N = min(block max, column max) of sqrt(v). The column max applies
to 2-D weights whose rows are whole blocks; it keeps ordinary columns that share a block with an outlier column
from rounding up to its scale.

One plan.launch covers the 4-bit weights of one device, dtype, step, betas and eps: up to three launches
(column max, update, column copy)."""

import torch
import triton
import triton.language as tl

from ..rocm_build import is_rocm_torch
from .adam8bit_blockwise import _run, bump_versions
from .triton_launch import tag_compile_cache

__all__ = [
    "adamw_32bit_sr_step",
    "MultiTensorPlan4bit",
    "MultiTensorPlan32bit",
    "MAX_GROUPS",
    "BLOCK",
]

BLOCK = 128
MAX_GROUPS = 4
_NB = 4  # blocks per program: 4 beats 2, 8, 16 on A100, L4, RTX PRO 6000 (8: +13% A100 step time)
_E32 = 1024
_CB = 1024
_RG = 16
_CM_ITER = 2


def _triton_flushes_sqrt():
    """CUDA Triton before 3.6 lowers sqrt_rn to sqrt.rn.ftz.f32, which flushes a subnormal input to 0."""
    try:
        major, minor = (int(x) for x in triton.__version__.split(".")[:2])
    except Exception:
        return True
    return (major, minor) < (3, 6)


# _sqrt_rn's subnormal rescale: ROCm (sqrt of a subnormal is NaN) and CUDA Triton < 3.6 (flushed to 0, so a
# block of ~1e-20 gradients got v_scale 0). CUDA Triton >= 3.6 is exact on subnormals (same bits without it).
_SUBNORMAL_FIX = is_rocm_torch(torch) or _triton_flushes_sqrt()
_TL_DTYPE = {torch.float32: tl.float32, torch.float16: tl.float16, torch.bfloat16: tl.bfloat16}
_P, _G, _MC, _MS, _VC, _VS, _VCOL = range(7)


@triton.jit
def _sqrt_rn(
    x,
    SUBNORMAL_FIX: tl.constexpr = True,  # scale float32 subnormals by 2**64 around the sqrt (see _SUBNORMAL_FIX)
):
    # ROCm Triton 3.6 (gfx1151) returns NaN for the sqrt of a float32 subnormal (v after a ~1e-20 gradient) and
    # CUDA Triton < 3.6 flushes it to 0; scaling by 2**64 before the one sqrt is exact, so the result matches a
    # correct sqrt bit for bit.
    if SUBNORMAL_FIX:
        tiny = x < 1.1754943508222875e-38
        x = tl.where(tiny, x * 18446744073709551616.0, x)
    y = tl.sqrt_rn(x)
    if SUBNORMAL_FIX:
        y = tl.where(tiny, y * 2.3283064365386963e-10, y)
    return y


@triton.jit
def _hash(idx, seed):
    # Must match _hash in optimizers/adamw_4bit.py: the torch path draws the same bits.
    x = idx.to(tl.uint32) ^ (seed.to(tl.uint32) * 0x9E3779B9)
    x ^= x >> 16
    x *= 0x7FEB352D
    x ^= x >> 15
    x *= 0x846CA68B
    x ^= x >> 16
    return x


@triton.jit
def _round_store(
    p_ptr,
    offs,
    x,
    mask,
    seed,
    IS_BF16: tl.constexpr,  # stochastic rounding to bf16
):
    _round_store_at(p_ptr, offs, offs, x, mask, seed, IS_BF16)


@triton.jit
def _round_store_at(
    p_ptr,
    offs,
    idx,  # the elements' rounding index: offs plus the range's offset in its weight
    x,
    mask,
    seed,
    IS_BF16: tl.constexpr,  # stochastic rounding to bf16
):
    if IS_BF16:
        # stochastic rounding: add 16 random bits below the bfloat16 mantissa, then truncate
        r = (_hash(idx, seed) & 0xFFFF).to(tl.int32)
        bits = (x.to(tl.int32, bitcast = True) + r) & -65536
        tl.store(p_ptr + offs, bits.to(tl.float32, bitcast = True).to(tl.bfloat16), mask = mask)
    else:
        tl.store(p_ptr + offs, x.to(p_ptr.dtype.element_ty), mask = mask)


@triton.jit
def _nf4_code(
    r,
    rmax,
    tab_ptr,
    BSEARCH: tl.constexpr,  # binary search over the midpoints, else a linear count
):
    """Count of k in 0..14 with r > rmax * mid[k]. Sorted bounds (rmax >= 0 or nan, mids rise) make the search exact."""
    if BSEARCH:
        c = (r > rmax * tl.load(tab_ptr + 23)).to(tl.int32) * 8
        c += (r > rmax * tl.load(tab_ptr + 19 + c)).to(tl.int32) * 4
        c += (r > rmax * tl.load(tab_ptr + 17 + c)).to(tl.int32) * 2
        c += (r > rmax * tl.load(tab_ptr + 16 + c)).to(tl.int32)
    else:
        c = tl.zeros(r.shape, dtype = tl.int32)
        for k in tl.static_range(15):
            c += (r > rmax * tl.load(tab_ptr + 16 + k)).to(tl.int32)
    return c


@triton.jit
def _weight(PTRS, T, t, DTYPE: tl.constexpr):  # DTYPE: the weight and gradient dtype
    p_ptr = tl.load(PTRS + t).to(tl.pointer_type(DTYPE))
    g_ptr = tl.load(PTRS + T + t).to(tl.pointer_type(DTYPE))
    mc_ptr = tl.load(PTRS + 2 * T + t).to(tl.pointer_type(tl.uint8))
    ms_ptr = tl.load(PTRS + 3 * T + t).to(tl.pointer_type(tl.float32))
    vc_ptr = tl.load(PTRS + 4 * T + t).to(tl.pointer_type(tl.uint8))
    vs_ptr = tl.load(PTRS + 5 * T + t).to(tl.pointer_type(tl.float32))
    col_ptr = tl.load(PTRS + 6 * T + t).to(tl.pointer_type(tl.float32))
    return p_ptr, g_ptr, mc_ptr, ms_ptr, vc_ptr, vs_ptr, col_ptr


@triton.jit
def _new_sqrt_v(
    g_ptr,
    vc_ptr,
    vs_ptr,
    col_ptr,
    tab_ptr,
    blk,
    bmask,
    cols,
    b2,
    omb2,
    FASTCOL: tl.constexpr,  # cols is a multiple of 128: one modulo per block for the column index
    SUBNORMAL_FIX: tl.constexpr,  # ROCm, CUDA Triton < 3.6: scale float32 subnormals by 2**64 around the sqrt
):
    """Old (sq0, sq1) and new (s0, s1) sqrt(v) for the NB blocks of one weight."""
    j = tl.arange(0, 64).to(tl.int64)
    mask = bmask[:, None]
    off0 = blk[:, None] * 128 + j[None, :]
    off1 = off0 + 64
    cv = tl.load(vc_ptr + blk[:, None] * 64 + j[None, :], mask = mask, other = 0).to(tl.int32)
    n_old = tl.load(vs_ptr + blk, mask = bmask, other = 0.0)[:, None]
    colmask = mask & (cols > 0)
    if FASTCOL:
        # cols is a multiple of 128 and j < 64, so one modulo per block equals off0 % cols
        c0 = ((blk % tl.maximum(cols // 128, 1)) * 128)[:, None] + j[None, :]
    else:
        c0 = off0 % tl.maximum(cols, 1)
    n0 = tl.minimum(n_old, tl.load(col_ptr + c0, mask = colmask, other = float("inf")))
    n1 = tl.minimum(n_old, tl.load(col_ptr + c0 + 64, mask = colmask, other = float("inf")))
    sq0 = tl.load(tab_ptr + 32 + (cv & 15)) * n0
    sq1 = tl.load(tab_ptr + 32 + (cv >> 4)) * n1
    g0 = tl.load(g_ptr + off0, mask = mask, other = 0.0).to(tl.float32)
    g1 = tl.load(g_ptr + off1, mask = mask, other = 0.0).to(tl.float32)
    s0 = _sqrt_rn(b2 * (sq0 * sq0) + omb2 * (g0 * g0), SUBNORMAL_FIX)
    s1 = _sqrt_rn(b2 * (sq1 * sq1) + omb2 * (g1 * g1), SUBNORMAL_FIX)
    return sq0, sq1, g0, g1, s0, s1, c0


@triton.jit(do_not_specialize = ["T"])
def _colmax_kernel(
    PTRS, COLS, SCR_OFF, ROWS, TILE_T, TILE_J, SCR, tab_ptr, T, b2, omb2,
    DTYPE: tl.constexpr, RG: tl.constexpr,  # weight dtype; rows per tile step
    ITER: tl.constexpr = 1,  # tile steps per program (RG * ITER rows)
    FASTCOL: tl.constexpr = True,  # cols is a multiple of 128: one modulo per block for the column index
    SUBNORMAL_FIX: tl.constexpr = True,  # ROCm, CUDA Triton < 3.6: scale float32 subnormals by 2**64 around the sqrt
):  # fmt: skip
    """Column max of the new sqrt(v) into SCR (zeroed before). One atomic per column per program."""
    b = tl.program_id(0)
    t = tl.load(TILE_T + b)
    cols = tl.load(COLS + t)
    rows = tl.load(ROWS + t)
    jt = tl.load(TILE_J + b).to(tl.int64)
    col_blocks = cols // 128
    r0 = (jt // col_blocks) * (RG * ITER)
    cb = jt % col_blocks
    # tuple unpacking, not subscripts: Triton 3.2 rejects a constexpr index into a returned tuple
    _p, g_ptr, _mc, _ms, vc_ptr, vs_ptr, col_ptr = _weight(PTRS, T, t, DTYPE)
    # Combine tile maxima with nan-ignoring max (an int max of the bits gives nan): ITER tiles = one RG*ITER-row tile.
    for i in tl.static_range(ITER):
        r = r0 + i * RG + tl.arange(0, RG).to(tl.int64)
        blk = r * col_blocks + cb
        _sq0, _sq1, _g0, _g1, s0, s1, _c0 = _new_sqrt_v(
            g_ptr,
            vc_ptr,
            vs_ptr,
            col_ptr,
            tab_ptr,
            blk,
            r < rows,
            cols,
            b2,
            omb2,
            FASTCOL,
            SUBNORMAL_FIX,
        )
        if i == 0:
            x0, x1 = tl.max(s0, axis = 0), tl.max(s1, axis = 0)
        else:
            x0 = tl.maximum(x0, tl.max(s0, axis = 0))
            x1 = tl.maximum(x1, tl.max(s1, axis = 0))
    scr = SCR + tl.load(SCR_OFF + t) + cb * 128 + tl.arange(0, 64).to(tl.int64)
    tl.atomic_max(scr, x0)
    tl.atomic_max(scr + 64, x1)


@triton.jit(do_not_specialize = ["T", "seed"])
def _adamw4bit_kernel(
    PTRS,  # int64 [7, T]: weight, gradient, m codes, m scales, v codes, v block maxima, v column maxima
    NBLOCKS,
    COLS,  # int64 [T]: columns for the column maxima; 0 = block maxima only
    SCR_OFF,
    GROUP_OF,
    IDX,  # int32 [T]: the weight's position in the optimizer's step (random bits: seed + 2 * IDX)
    BLOCK_T,
    BLOCK_J,
    SCR,
    tab_ptr,  # float32 [64]: NF4 [16], NF4 midpoints [15] + pad, v levels [16] + pad
    T,
    b1, b2, omb1, omb2,  # omb = 1 - beta, rounded once from float64 as torch's scalars are
    eps, inv_sqrt_bc2,
    SS0, SS1, SS2, SS3,
    WF0, WF1, WF2, WF3,
    seed,
    DTYPE: tl.constexpr,  # the weight and gradient dtype
    NB: tl.constexpr,  # 128-value blocks per program
    FASTCOL: tl.constexpr = True,  # cols is a multiple of 128: one modulo per block for the column index
    BSEARCH: tl.constexpr = True,  # binary search for the NF4 / v codes, else a linear count
    SUBNORMAL_FIX: tl.constexpr = True,  # ROCm, CUDA Triton < 3.6: scale float32 subnormals by 2**64 around the sqrt
):  # fmt: skip
    b = tl.program_id(0)
    t = tl.load(BLOCK_T + b)
    cols = tl.load(COLS + t)
    grp = tl.load(GROUP_OF + t)
    step_size = tl.where(grp == 0, SS0, tl.where(grp == 1, SS1, tl.where(grp == 2, SS2, SS3)))
    wd_factor = tl.where(grp == 0, WF0, tl.where(grp == 1, WF1, tl.where(grp == 2, WF2, WF3)))
    p_ptr, g_ptr, mc_ptr, ms_ptr, vc_ptr, vs_ptr, col_ptr = _weight(PTRS, T, t, DTYPE)
    blk = tl.load(BLOCK_J + b).to(tl.int64) * NB + tl.arange(0, NB).to(tl.int64)
    bmask = blk < tl.load(NBLOCKS + t)
    mask = bmask[:, None]
    j = tl.arange(0, 64).to(tl.int64)
    off0 = blk[:, None] * 128 + j[None, :]
    off1 = off0 + 64
    coff = blk[:, None] * 64 + j[None, :]

    sq0, sq1, g0, g1, s0, s1, c0 = _new_sqrt_v(
        g_ptr, vc_ptr, vs_ptr, col_ptr, tab_ptr, blk, bmask, cols, b2, omb2, FASTCOL, SUBNORMAL_FIX
    )
    cm = tl.load(mc_ptr + coff, mask = mask, other = 0).to(tl.int32)
    ms = tl.load(ms_ptr + blk, mask = bmask, other = 0.0)[:, None]
    m0 = b1 * (tl.load(tab_ptr + (cm & 15)) * ms * (sq0 + eps)) + omb1 * g0
    m1 = b1 * (tl.load(tab_ptr + (cm >> 4)) * ms * (sq1 + eps)) + omb1 * g1

    p0 = tl.load(p_ptr + off0, mask = mask, other = 0.0).to(tl.float32)
    p1 = tl.load(p_ptr + off1, mask = mask, other = 0.0).to(tl.float32)
    p0 = p0 * wd_factor - step_size * tl.div_rn(m0, s0 * inv_sqrt_bc2 + eps)
    p1 = p1 * wd_factor - step_size * tl.div_rn(m1, s1 * inv_sqrt_bc2 + eps)
    seed_t = seed + 2 * tl.load(IDX + t)
    _round_store(p_ptr, off0, p0, mask, seed_t + 1, DTYPE == tl.bfloat16)
    _round_store(p_ptr, off1, p1, mask, seed_t + 1, DTYPE == tl.bfloat16)

    vsn = tl.maximum(tl.max(s0, axis = 1), tl.max(s1, axis = 1))
    scr = SCR + tl.load(SCR_OFF + t)
    colmask = mask & (cols > 0)
    n0 = tl.minimum(vsn[:, None], tl.load(scr + c0, mask = colmask, other = float("inf")))
    n1 = tl.minimum(vsn[:, None], tl.load(scr + c0 + 64, mask = colmask, other = float("inf")))
    q0 = _sr_code(s0, n0, tab_ptr, off0, seed_t, BSEARCH)
    q1 = _sr_code(s1, n1, tab_ptr, off1, seed_t, BSEARCH)
    tl.store(vc_ptr + coff, (q0 | (q1 << 4)).to(tl.uint8), mask = mask)
    tl.store(vs_ptr + blk, vsn, mask = bmask)

    # all-zero block keeps scale 0
    r0 = tl.div_rn(m0, tl.load(tab_ptr + 32 + q0) * n0 + eps)
    r1 = tl.div_rn(m1, tl.load(tab_ptr + 32 + q1) * n1 + eps)
    msn = tl.maximum(tl.max(tl.abs(r0), axis = 1), tl.max(tl.abs(r1), axis = 1))
    q0 = _nf4_code(r0, msn[:, None], tab_ptr, BSEARCH)
    q1 = _nf4_code(r1, msn[:, None], tab_ptr, BSEARCH)
    tl.store(mc_ptr + coff, (q0 | (q1 << 4)).to(tl.uint8), mask = mask)
    tl.store(ms_ptr + blk, msn, mask = bmask)


@triton.jit
def _sr_code(
    s,
    n,
    tab_ptr,
    offs,
    seed,
    BSEARCH: tl.constexpr,  # binary search over the v levels, else a linear count
):
    """Stochastic code of s / n on the v levels, unbiased in sqrt(v).
    n == 0 (all-zero block): code 0, which dequantizes to 0."""
    if BSEARCH:
        k = (s >= n * tl.load(tab_ptr + 40)).to(tl.int32) * 8
        k += (s >= n * tl.load(tab_ptr + 36 + k)).to(tl.int32) * 4
        k += (s >= n * tl.load(tab_ptr + 34 + k)).to(tl.int32) * 2
        k += (s >= n * tl.load(tab_ptr + 33 + k)).to(tl.int32)
    else:
        k = tl.zeros(s.shape, dtype = tl.int32)
        for c in tl.static_range(1, 16):
            k += (s >= n * tl.load(tab_ptr + 32 + c)).to(tl.int32)
    k = tl.where(n > 0, k, 0)
    lo = n * tl.load(tab_ptr + 32 + k)
    hi = n * tl.load(tab_ptr + 32 + tl.minimum(k + 1, 15))
    u = (_hash(offs, seed) >> 8).to(tl.float32) * (1.0 / 16777216.0)
    return k + ((hi > lo) & (u * (hi - lo) < s - lo)).to(tl.int32)


@triton.jit
def _colcopy_kernel(
    PTRS,
    COLS,
    SCR_OFF,
    COL_T,
    COL_J,
    SCR,
    T,
    CB: tl.constexpr,  # columns per program
):
    """Copy the new column maxima into each weight's state; zero SCR for the next step."""
    b = tl.program_id(0)
    t = tl.load(COL_T + b)
    cols = tl.load(COLS + t)
    c = tl.load(COL_J + b).to(tl.int64) * CB + tl.arange(0, CB).to(tl.int64)
    mask = c < cols
    scr = SCR + tl.load(SCR_OFF + t)
    col_ptr = tl.load(PTRS + 6 * T + t).to(tl.pointer_type(tl.float32))
    tl.store(col_ptr + c, tl.load(scr + c, mask = mask, other = 0.0), mask = mask)
    tl.store(scr + c, tl.zeros([CB], tl.float32), mask = mask)


@triton.jit(do_not_specialize = ["n", "seed"])
def _adamw32_sr_kernel(
    p_ptr, g_ptr, m_ptr, v_ptr, n, b1, b2, omb1, omb2, eps, wd_factor, step_size, inv_sqrt_bc2, seed, base,
    IS_BF16: tl.constexpr, E: tl.constexpr,  # stochastic rounding to bf16; elements per program
):  # fmt: skip
    offs = tl.program_id(0).to(tl.int64) * E + tl.arange(0, E).to(tl.int64)
    mask = offs < n
    g = tl.load(g_ptr + offs, mask = mask, other = 0.0).to(tl.float32)
    m = b1 * tl.load(m_ptr + offs, mask = mask, other = 0.0) + omb1 * g
    v = b2 * tl.load(v_ptr + offs, mask = mask, other = 0.0) + omb2 * (g * g)
    tl.store(m_ptr + offs, m, mask = mask)
    tl.store(v_ptr + offs, v, mask = mask)
    p = tl.load(p_ptr + offs, mask = mask, other = 0.0).to(tl.float32)
    p = p * wd_factor - step_size * tl.div_rn(m, _sqrt_rn(v) * inv_sqrt_bc2 + eps)
    _round_store_at(p_ptr, offs, offs + base, p, mask, seed, IS_BF16)


@triton.jit(do_not_specialize = ["T"])
def _adamw32_sr_multi_kernel(
    PTRS,
    NUMELS,
    GROUP_OF,
    SEEDS,
    BLOCK_T,
    BLOCK_J,
    T,
    b1, b2, omb1, omb2, eps, inv_sqrt_bc2,
    SS0, SS1, SS2, SS3,
    WF0, WF1, WF2, WF3,
    DTYPE: tl.constexpr,  # the weight and gradient dtype
    E: tl.constexpr,  # elements per program
    SUBNORMAL_FIX: tl.constexpr = True,  # ROCm, CUDA Triton < 3.6: scale float32 subnormals by 2**64 around the sqrt
):  # fmt: skip
    b = tl.program_id(0)
    t = tl.load(BLOCK_T + b)
    n = tl.load(NUMELS + t)
    grp = tl.load(GROUP_OF + t)
    step_size = tl.where(grp == 0, SS0, tl.where(grp == 1, SS1, tl.where(grp == 2, SS2, SS3)))
    wd_factor = tl.where(grp == 0, WF0, tl.where(grp == 1, WF1, tl.where(grp == 2, WF2, WF3)))
    p_ptr = tl.load(PTRS + t).to(tl.pointer_type(DTYPE))
    g_ptr = tl.load(PTRS + T + t).to(tl.pointer_type(DTYPE))
    m_ptr = tl.load(PTRS + 2 * T + t).to(tl.pointer_type(tl.float32))
    v_ptr = tl.load(PTRS + 3 * T + t).to(tl.pointer_type(tl.float32))
    offs = tl.load(BLOCK_J + b).to(tl.int64) * E + tl.arange(0, E).to(tl.int64)
    mask = offs < n
    g = tl.load(g_ptr + offs, mask = mask, other = 0.0).to(tl.float32)
    m = b1 * tl.load(m_ptr + offs, mask = mask, other = 0.0) + omb1 * g
    v = b2 * tl.load(v_ptr + offs, mask = mask, other = 0.0) + omb2 * (g * g)
    tl.store(m_ptr + offs, m, mask = mask)
    tl.store(v_ptr + offs, v, mask = mask)
    p = tl.load(p_ptr + offs, mask = mask, other = 0.0).to(tl.float32)
    p = p * wd_factor - step_size * tl.div_rn(m, _sqrt_rn(v, SUBNORMAL_FIX) * inv_sqrt_bc2 + eps)
    _round_store_at(p_ptr, offs, offs, p, mask, tl.load(SEEDS + t), DTYPE == tl.bfloat16)


tag_compile_cache(__file__)


def adamw_32bit_sr_step(
    p,
    g,
    m,
    v,
    b1,
    b2,
    eps,
    wd_factor,
    step_size,
    inv_sqrt_bc2,
    seed,
    base = 0,
):
    n = p.numel()
    with torch.cuda.device(p.device):
        _run(
            _adamw32_sr_kernel,
            (-(n // -_E32),),
            (p, g, m, v, n, b1, b2, 1.0 - b1, 1.0 - b2, eps, wd_factor, step_size, inv_sqrt_bc2, seed, base),
            IS_BF16 = p.dtype == torch.bfloat16,
            E = _E32,
            num_warps = 4,
        )  # fmt: skip
    bump_versions((p,))


class StepAppliedError(RuntimeError):
    """A launch failed after the weights were updated: raised as is, never replayed on the torch path."""


def _prepare(kernel, grid, args, constexprs):
    """Compile and load kernel before any launch: what can fail before a launch is submitted fails here."""
    compiled = kernel.warmup(*args, grid = grid, **constexprs, enable_fp_fusion = True)
    init = getattr(compiled, "_init_handles", None)
    if init is not None:
        init()


def _chunk_table(counts, device):
    counts = torch.tensor(counts, dtype = torch.int64)
    total = int(counts.sum())
    starts = torch.cumsum(counts, 0) - counts
    ids = torch.repeat_interleave(torch.arange(len(counts), dtype = torch.int64), counts)
    j = torch.arange(total, dtype = torch.int64) - torch.repeat_interleave(starts, counts)
    return total, ids.to(torch.int32).to(device), j.to(torch.int32).to(device)


class MultiTensorPlan4bit:
    """Pointer tables for one step over 4-bit weights of one dtype and device. Reuse needs the same tensors:
    the caller keys plans by every pointer and size."""

    def __init__(self, params, states, slots, indices):
        device = params[0].device
        self.device, self.dtype, self.T = device, params[0].dtype, len(params)
        keys = ("m_codes", "m_scale", "v_codes", "v_scale")
        rows = [[p.data_ptr() for p in params], [0] * self.T]
        rows += [[st[k].data_ptr() for st in states] for k in keys]
        rows += [
            [st["v_col"].data_ptr() if "v_col" in st else st["v_scale"].data_ptr() for st in states]
        ]
        cols = [st["v_col"].numel() if "v_col" in st else 0 for st in states]
        offs = [0] * self.T
        for i in range(1, self.T):
            offs[i] = offs[i - 1] + cols[i - 1]
        self.grad_ptrs = None
        self.compiled = False
        self.has_cols = any(cols)
        with torch.cuda.device(device):
            self.ptrs = torch.tensor(rows, dtype = torch.int64).to(device)
            self.nblocks = torch.tensor([p.numel() // BLOCK for p in params], dtype = torch.int64).to(
                device
            )
            self.cols = torch.tensor(cols, dtype = torch.int64).to(device)
            self.scr_off = torch.tensor(offs, dtype = torch.int64).to(device)
            self.group_of = torch.tensor(slots, dtype = torch.int32).to(device)
            self.idx = torch.tensor(indices, dtype = torch.int32).to(device)
            self.scr = torch.zeros(max(1, sum(cols)), dtype = torch.float32, device = device)
            self.programs, self.block_t, self.block_j = _chunk_table(
                [-(p.numel() // BLOCK // -_NB) for p in params], device
            )
            self.col_programs, self.col_t, self.col_j = _chunk_table(
                [-(c // -_CB) for c in cols], device
            )
            rows = [p.numel() // c if c else 0 for p, c in zip(params, cols)]
            self.rows = torch.tensor(rows, dtype = torch.int64).to(device)
            self.tile_programs, self.tile_t, self.tile_j = _chunk_table(
                [-(r // -(_RG * _CM_ITER)) * (c // BLOCK) for r, c in zip(rows, cols)], device
            )

    def set_grads(self, grads):
        ptrs = [g.data_ptr() for g in grads]
        if ptrs != self.grad_ptrs:
            # pageable host -> device copy, stream ordered; no device sync
            self.ptrs[1].copy_(torch.tensor(ptrs, dtype = torch.int64), non_blocking = True)
            self.grad_ptrs = ptrs

    def launch(self, table, b1, b2, eps, inv_sqrt_bc2, step_sizes, wd_factors, seed):
        if self.programs == 0:
            return
        dtype = _TL_DTYPE[self.dtype]
        calls = [
            (_adamw4bit_kernel, (self.programs,),
             (self.ptrs, self.nblocks, self.cols, self.scr_off, self.group_of, self.idx, self.block_t, self.block_j,
              self.scr, table, self.T, b1, b2, 1.0 - b1, 1.0 - b2, eps, inv_sqrt_bc2,
              *[float(x) for x in step_sizes], *[float(x) for x in wd_factors], seed),
             dict(DTYPE = dtype, NB = _NB, SUBNORMAL_FIX = _SUBNORMAL_FIX, num_warps = 4)),
        ]  # fmt: skip
        if self.has_cols:
            calls.insert(0, (_colmax_kernel, (self.tile_programs,),
                (self.ptrs, self.cols, self.scr_off, self.rows, self.tile_t, self.tile_j, self.scr, table, self.T,
                 b2, 1.0 - b2),
                dict(DTYPE = dtype, RG = _RG, ITER = _CM_ITER, SUBNORMAL_FIX = _SUBNORMAL_FIX, num_warps = 4)))  # fmt: skip
            calls.append((_colcopy_kernel, (self.col_programs,),
                (self.ptrs, self.cols, self.scr_off, self.col_t, self.col_j, self.scr, self.T),
                dict(CB = _CB, num_warps = 4)))  # fmt: skip
        with torch.cuda.device(self.device):
            if not self.compiled:
                # Compile every kernel before any launch: the caller replays a failed step on the torch path.
                for kernel, grid, args, constexprs in calls:
                    _prepare(kernel, grid, args, constexprs)
                self.compiled = True
            wrote = False
            try:
                for kernel, grid, args, constexprs in calls:
                    # Set before the call: Triton's launch exit hook can raise after the kernel was submitted.
                    wrote = wrote or kernel is _adamw4bit_kernel
                    _run(kernel, grid, args, **constexprs)
            except Exception as error:
                if wrote:
                    # The weights and state are already updated: a replay on the torch path would step them twice.
                    raise StepAppliedError(
                        f"Unsloth: AdamW4bit failed after its update kernel ran ({type(error).__name__}: {error})"
                    ) from error
                raise


class MultiTensorPlan32bit:
    """One launch over float32-state weights of one dtype and device; reuse needs the same tensors (pointers, sizes)."""

    def __init__(self, params, states, slots):
        device = params[0].device
        self.device, self.dtype, self.T = device, params[0].dtype, len(params)
        self.grad_ptrs = None
        self.compiled = False
        rows = [[p.data_ptr() for p in params], [0] * self.T]
        rows += [[st[k].data_ptr() for st in states] for k in ("exp_avg", "exp_avg_sq")]
        with torch.cuda.device(device):
            self.ptrs = torch.tensor(rows, dtype = torch.int64).to(device)
            self.numels = torch.tensor([p.numel() for p in params], dtype = torch.int64).to(device)
            self.group_of = torch.tensor(slots, dtype = torch.int32).to(device)
            self.seeds = torch.zeros(self.T, dtype = torch.int64, device = device)
            self.programs, self.block_t, self.block_j = _chunk_table(
                [-(p.numel() // -_E32) for p in params], device
            )

    def set_grads(self, grads):
        ptrs = [g.data_ptr() for g in grads]
        if ptrs != self.grad_ptrs:
            self.ptrs[1].copy_(torch.tensor(ptrs, dtype = torch.int64), non_blocking = True)
            self.grad_ptrs = ptrs

    def launch(self, b1, b2, eps, inv_sqrt_bc2, step_sizes, wd_factors, seeds):
        if self.programs == 0:
            return
        self.seeds.copy_(torch.tensor(seeds, dtype = torch.int64), non_blocking = True)
        args = (self.ptrs, self.numels, self.group_of, self.seeds, self.block_t, self.block_j, self.T,
                b1, b2, 1.0 - b1, 1.0 - b2, eps, inv_sqrt_bc2,
                *[float(x) for x in step_sizes], *[float(x) for x in wd_factors])  # fmt: skip
        constexprs = dict(
            DTYPE = _TL_DTYPE[self.dtype], E = _E32, SUBNORMAL_FIX = _SUBNORMAL_FIX, num_warps = 4
        )
        grid = (self.programs,)
        with torch.cuda.device(self.device):
            if not self.compiled:
                # Compile before any launch: the caller replays a failed step weight by weight.
                _prepare(_adamw32_sr_multi_kernel, grid, args, constexprs)
                self.compiled = True
            try:
                _run(_adamw32_sr_multi_kernel, grid, args, **constexprs)
            except Exception as error:
                # Compiled and loaded above: the launch may already be submitted (an exit hook raising after it).
                raise StepAppliedError(
                    f"Unsloth: AdamW4bit failed in its float32-state launch ({type(error).__name__}: {error})"
                ) from error
