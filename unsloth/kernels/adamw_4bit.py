# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Triton steps for Unsloth's 4-bit AdamW state (unsloth/optimizers/adamw_4bit.py).

State per weight, in blocks of 128 elements (byte j of a block holds element j in its low nibble and
element j + 64 in its high nibble):
  * second moment: sqrt(v) / N on a geometric 16 level map (table levels), N = min(block max of sqrt(v),
    column max of sqrt(v)) for 2-D weights whose rows are whole blocks, else the block max. The column
    max keeps elements of ordinary columns sharing a block with an outlier column (inputs with massive
    activations) from being rounded up to the outlier's scale. Codes are rounded stochastically between
    the two neighbouring levels (unbiased in sqrt(v)), so the moving average still moves when one step
    changes v by less than a level.
  * first moment: m / (sqrt(v_hat) + eps), the update direction, on the NF4 map with a block absmax.
Random bits come from a counter hash of (seed, element index), the same function in torch, so the torch
path in unsloth/optimizers/adamw_4bit.py matches up to float contraction. bfloat16 weights are rounded
stochastically with it too.

One step per (device, dtype) group of weights is three launches over pointer / chunk tables (the scheme of
unsloth/kernels/adam8bit_blockwise.py MultiTensorPlan): new column maxima (atomic max into a scratch row),
the update, and the copy of the column maxima into each weight's state."""

import torch
import triton
import triton.language as tl

from .adam8bit_blockwise import _run  # cached CompiledKernel launch (skips argument binding)
from .triton_launch import tag_compile_cache

__all__ = ["adamw_32bit_sr_step", "MultiTensorPlan4bit", "MAX_GROUPS", "BLOCK"]

BLOCK = 128
MAX_GROUPS = 4  # param groups one launch can serve
_NB = 8  # 128-element blocks per program (16 used up to 254 registers on sm89)
_E32 = 1024  # elements per program, 32-bit state kernel
_CB = 1024  # columns per program, column copy kernel
_RG = 32  # rows per program, column max kernel
_TL_DTYPE = {torch.float32: tl.float32, torch.float16: tl.float16, torch.bfloat16: tl.bfloat16}
_P, _G, _MC, _MS, _VC, _VS, _VCOL = range(7)  # PTRS rows


@triton.jit
def _hash(idx, seed):
    # lowbias32 of (index ^ seed * golden): 32 random bits per element, same as optimizers/adamw_4bit.py _hash
    x = idx.to(tl.uint32) ^ (seed.to(tl.uint32) * 0x9E3779B9)
    x ^= x >> 16
    x *= 0x7FEB352D
    x ^= x >> 15
    x *= 0x846CA68B
    x ^= x >> 16
    return x


@triton.jit
def _round_store(p_ptr, offs, x, mask, seed, IS_BF16: tl.constexpr):
    if IS_BF16:
        # stochastic rounding: add 16 random bits below the bfloat16 mantissa, then truncate
        r = (_hash(offs, seed) & 0xFFFF).to(tl.int32)
        bits = (x.to(tl.int32, bitcast = True) + r) & -65536
        tl.store(p_ptr + offs, bits.to(tl.float32, bitcast = True).to(tl.bfloat16), mask = mask)
    else:
        tl.store(p_ptr + offs, x.to(p_ptr.dtype.element_ty), mask = mask)


@triton.jit
def _nf4_code(r, rmax, tab_ptr):
    """NF4 code of r / rmax, by comparing r with rmax * midpoint (no division)."""
    c = tl.zeros(r.shape, dtype = tl.int32)
    for k in tl.static_range(15):
        c += (r > rmax * tl.load(tab_ptr + 16 + k)).to(tl.int32)
    return c


@triton.jit
def _weight(PTRS, T, t, DTYPE: tl.constexpr):
    p_ptr = tl.load(PTRS + t).to(tl.pointer_type(DTYPE))
    g_ptr = tl.load(PTRS + T + t).to(tl.pointer_type(DTYPE))
    mc_ptr = tl.load(PTRS + 2 * T + t).to(tl.pointer_type(tl.uint8))
    ms_ptr = tl.load(PTRS + 3 * T + t).to(tl.pointer_type(tl.float32))
    vc_ptr = tl.load(PTRS + 4 * T + t).to(tl.pointer_type(tl.uint8))
    vs_ptr = tl.load(PTRS + 5 * T + t).to(tl.pointer_type(tl.float32))
    col_ptr = tl.load(PTRS + 6 * T + t).to(tl.pointer_type(tl.float32))
    return p_ptr, g_ptr, mc_ptr, ms_ptr, vc_ptr, vs_ptr, col_ptr


@triton.jit
def _new_sqrt_v(g_ptr, vc_ptr, vs_ptr, col_ptr, tab_ptr, blk, bmask, cols, b2, omb2):
    """Dequantized sqrt(v) (old) and sqrt(v) after this step's gradient, for NB blocks of one weight."""
    j = tl.arange(0, 64).to(tl.int64)
    mask = bmask[:, None]
    off0 = blk[:, None] * 128 + j[None, :]
    off1 = off0 + 64
    cv = tl.load(vc_ptr + blk[:, None] * 64 + j[None, :], mask = mask, other = 0).to(tl.int32)
    n_old = tl.load(vs_ptr + blk, mask = bmask, other = 0.0)[:, None]
    colmask = mask & (cols > 0)
    c0 = off0 % tl.maximum(cols, 1)
    n0 = tl.minimum(n_old, tl.load(col_ptr + c0, mask = colmask, other = float("inf")))
    n1 = tl.minimum(n_old, tl.load(col_ptr + c0 + 64, mask = colmask, other = float("inf")))
    sq0 = tl.load(tab_ptr + 32 + (cv & 15)) * n0
    sq1 = tl.load(tab_ptr + 32 + (cv >> 4)) * n1
    g0 = tl.load(g_ptr + off0, mask = mask, other = 0.0).to(tl.float32)
    g1 = tl.load(g_ptr + off1, mask = mask, other = 0.0).to(tl.float32)
    s0 = tl.sqrt_rn(b2 * (sq0 * sq0) + omb2 * (g0 * g0))
    s1 = tl.sqrt_rn(b2 * (sq1 * sq1) + omb2 * (g1 * g1))
    return sq0, sq1, g0, g1, s0, s1, c0


@triton.jit(do_not_specialize = ["T"])
def _colmax_kernel(
    PTRS, COLS, SCR_OFF, ROWS, TILE_T, TILE_J, SCR, tab_ptr, T, b2, omb2,
    DTYPE: tl.constexpr, RG: tl.constexpr,
):  # fmt: skip
    """Pass 1: column max of the new sqrt(v) into SCR (zeroed before), for weights with COLS > 0. A program
    takes RG rows x 128 columns and reduces over its rows first: one atomic per column per program."""
    b = tl.program_id(0)
    t = tl.load(TILE_T + b)
    cols = tl.load(COLS + t)
    rows = tl.load(ROWS + t)
    jt = tl.load(TILE_J + b).to(tl.int64)
    col_blocks = cols // 128
    r0 = (jt // col_blocks) * RG
    cb = jt % col_blocks
    _, g_ptr, _, _, vc_ptr, vs_ptr, col_ptr = _weight(PTRS, T, t, DTYPE)
    r = r0 + tl.arange(0, RG).to(tl.int64)
    blk = r * col_blocks + cb  # the 128-element block of row r holding these columns
    _, _, _, _, s0, s1, c0 = _new_sqrt_v(
        g_ptr, vc_ptr, vs_ptr, col_ptr, tab_ptr, blk, r < rows, cols, b2, omb2
    )
    scr = SCR + tl.load(SCR_OFF + t) + cb * 128 + tl.arange(0, 64).to(tl.int64)
    tl.atomic_max(scr, tl.max(s0, axis = 0))
    tl.atomic_max(scr + 64, tl.max(s1, axis = 0))


@triton.jit(do_not_specialize = ["T", "seed"])
def _adamw4bit_kernel(
    PTRS,  # int64 [7, T]: weight, gradient, m codes, m scales, v codes, v block maxima, v column maxima
    NBLOCKS,  # int64 [T]: 128-element blocks of each weight
    COLS,  # int64 [T]: columns (multiple of 128) for the column maxima, 0 = block maxima only
    SCR_OFF,  # int64 [T]: offset of the weight's new column maxima in SCR
    GROUP_OF,  # int32 [T]: param group slot (0..3) of each weight
    IDX,  # int32 [T]: the weight's position in the optimizer's step (random bits: seed + 2 * IDX)
    BLOCK_T,  # int32 [programs]: weight of each program
    BLOCK_J,  # int32 [programs]: chunk (NB blocks) of that weight
    SCR,  # float32: new column maxima from _colmax_kernel
    tab_ptr,  # float32 [64]: NF4 [16], NF4 midpoints [15] + pad, v levels [16] + pad
    T,
    b1, b2, omb1, omb2,  # omb = 1 - beta, rounded once from float64 as torch's scalars are
    eps, inv_sqrt_bc2,
    SS0, SS1, SS2, SS3,  # per group slot: lr / (1 - beta1 ** step)
    WF0, WF1, WF2, WF3,  # per group slot: 1 - lr * weight_decay
    seed,
    DTYPE: tl.constexpr,
    NB: tl.constexpr,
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
        g_ptr, vc_ptr, vs_ptr, col_ptr, tab_ptr, blk, bmask, cols, b2, omb2
    )
    cm = tl.load(mc_ptr + coff, mask = mask, other = 0).to(tl.int32)
    ms = tl.load(ms_ptr + blk, mask = bmask, other = 0.0)[:, None]
    m0 = b1 * (tl.load(tab_ptr + (cm & 15)) * ms * (sq0 + eps)) + omb1 * g0
    m1 = b1 * (tl.load(tab_ptr + (cm >> 4)) * ms * (sq1 + eps)) + omb1 * g1

    # AdamW (torch.optim.AdamW's update) in float32
    p0 = tl.load(p_ptr + off0, mask = mask, other = 0.0).to(tl.float32)
    p1 = tl.load(p_ptr + off1, mask = mask, other = 0.0).to(tl.float32)
    p0 = p0 * wd_factor - step_size * tl.div_rn(m0, s0 * inv_sqrt_bc2 + eps)
    p1 = p1 * wd_factor - step_size * tl.div_rn(m1, s1 * inv_sqrt_bc2 + eps)
    seed_t = seed + 2 * tl.load(IDX + t)
    _round_store(p_ptr, off0, p0, mask, seed_t + 1, DTYPE == tl.bfloat16)
    _round_store(p_ptr, off1, p1, mask, seed_t + 1, DTYPE == tl.bfloat16)

    # requantize v against N = min(block max, column max), rounding stochastically between levels
    vsn = tl.maximum(tl.max(s0, axis = 1), tl.max(s1, axis = 1))
    scr = SCR + tl.load(SCR_OFF + t)
    colmask = mask & (cols > 0)
    n0 = tl.minimum(vsn[:, None], tl.load(scr + c0, mask = colmask, other = float("inf")))
    n1 = tl.minimum(vsn[:, None], tl.load(scr + c0 + 64, mask = colmask, other = float("inf")))
    q0 = _sr_code(s0, n0, tab_ptr, off0, seed_t)
    q1 = _sr_code(s1, n1, tab_ptr, off1, seed_t)
    tl.store(vc_ptr + coff, (q0 | (q1 << 4)).to(tl.uint8), mask = mask)
    tl.store(vs_ptr + blk, vsn, mask = bmask)

    # requantize m / (sqrt(v_hat) + eps) on NF4 with a block absmax (an all-zero block keeps scale 0).
    r0 = tl.div_rn(m0, tl.load(tab_ptr + 32 + q0) * n0 + eps)
    r1 = tl.div_rn(m1, tl.load(tab_ptr + 32 + q1) * n1 + eps)
    msn = tl.maximum(tl.max(tl.abs(r0), axis = 1), tl.max(tl.abs(r1), axis = 1))
    q0 = _nf4_code(r0, msn[:, None], tab_ptr)
    q1 = _nf4_code(r1, msn[:, None], tab_ptr)
    tl.store(mc_ptr + coff, (q0 | (q1 << 4)).to(tl.uint8), mask = mask)
    tl.store(ms_ptr + blk, msn, mask = bmask)


@triton.jit
def _sr_code(s, n, tab_ptr, offs, seed):
    """Code of s / n (in [0, 1]) on the v levels, by comparing s with n * level (no division): the level
    below or the one above, up with probability of the distance (unbiased in sqrt(v)); below the lowest
    level: the lowest level. n == 0 (all-zero block): code 0, which dequantizes to 0."""
    k = tl.zeros(s.shape, dtype = tl.int32)
    for c in tl.static_range(1, 16):
        k += (s >= n * tl.load(tab_ptr + 32 + c)).to(tl.int32)
    k = tl.where(n > 0, k, 0)
    lo = n * tl.load(tab_ptr + 32 + k)
    hi = n * tl.load(tab_ptr + 32 + tl.minimum(k + 1, 15))
    u = (_hash(offs, seed) >> 8).to(tl.float32) * (1.0 / 16777216.0)
    return k + ((hi > lo) & (u * (hi - lo) < s - lo)).to(tl.int32)


@triton.jit
def _colcopy_kernel(PTRS, COLS, SCR_OFF, COL_T, COL_J, SCR, T, CB: tl.constexpr):
    """Pass 3: the new column maxima into each weight's state; SCR back to zero for the next step."""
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
    p_ptr, g_ptr, m_ptr, v_ptr, n, b1, b2, omb1, omb2, eps, wd_factor, step_size, inv_sqrt_bc2, seed,
    IS_BF16: tl.constexpr, E: tl.constexpr,
):  # fmt: skip
    """Weights too small for 4-bit state: float32 moments, same update and rounding."""
    offs = tl.program_id(0).to(tl.int64) * E + tl.arange(0, E).to(tl.int64)
    mask = offs < n
    g = tl.load(g_ptr + offs, mask = mask, other = 0.0).to(tl.float32)
    m = b1 * tl.load(m_ptr + offs, mask = mask, other = 0.0) + omb1 * g
    v = b2 * tl.load(v_ptr + offs, mask = mask, other = 0.0) + omb2 * (g * g)
    tl.store(m_ptr + offs, m, mask = mask)
    tl.store(v_ptr + offs, v, mask = mask)
    p = tl.load(p_ptr + offs, mask = mask, other = 0.0).to(tl.float32)
    p = p * wd_factor - step_size * tl.div_rn(m, tl.sqrt_rn(v) * inv_sqrt_bc2 + eps)
    _round_store(p_ptr, offs, p, mask, seed, IS_BF16)


tag_compile_cache(__file__)


def adamw_32bit_sr_step(p, g, m, v, b1, b2, eps, wd_factor, step_size, inv_sqrt_bc2, seed):
    n = p.numel()
    with torch.cuda.device(p.device):
        _run(
            _adamw32_sr_kernel,
            (-(n // -_E32),),
            (p, g, m, v, n, b1, b2, 1.0 - b1, 1.0 - b2, eps, wd_factor, step_size, inv_sqrt_bc2, seed),
            IS_BF16 = p.dtype == torch.bfloat16,
            E = _E32,
            num_warps = 4,
        )  # fmt: skip


def _chunk_table(counts, device):
    counts = torch.tensor(counts, dtype = torch.int64)
    total = int(counts.sum())
    starts = torch.cumsum(counts, 0) - counts
    ids = torch.repeat_interleave(torch.arange(len(counts), dtype = torch.int64), counts)
    j = torch.arange(total, dtype = torch.int64) - torch.repeat_interleave(starts, counts)
    return total, ids.to(torch.int32).to(device), j.to(torch.int32).to(device)


class MultiTensorPlan4bit:
    """Device tables for one step over 4-bit weights of one dtype on one device. Holds pointers only: the
    caller keys plans by every pointer and size, so a plan is reused only for the same tensors. The
    gradient row is refreshed when a gradient moved."""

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
                [-(r // -_RG) * (c // BLOCK) for r, c in zip(rows, cols)], device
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
        with torch.cuda.device(self.device):
            if self.has_cols:
                _run(
                    _colmax_kernel,
                    (self.tile_programs,),
                    (self.ptrs, self.cols, self.scr_off, self.rows, self.tile_t, self.tile_j, self.scr, table, self.T,
                     b2, 1.0 - b2),
                    DTYPE = dtype,
                    RG = _RG,
                    num_warps = 4,
                )  # fmt: skip
            _run(
                _adamw4bit_kernel,
                (self.programs,),
                (self.ptrs, self.nblocks, self.cols, self.scr_off, self.group_of, self.idx, self.block_t, self.block_j,
                 self.scr, table, self.T, b1, b2, 1.0 - b1, 1.0 - b2, eps, inv_sqrt_bc2,
                 *[float(x) for x in step_sizes], *[float(x) for x in wd_factors], seed),
                DTYPE = dtype,
                NB = _NB,
                num_warps = 4,
            )  # fmt: skip
            if self.has_cols:
                _run(
                    _colcopy_kernel,
                    (self.col_programs,),
                    (self.ptrs, self.cols, self.scr_off, self.col_t, self.col_j, self.scr, self.T),
                    CB = _CB,
                    num_warps = 4,
                )  # fmt: skip
