# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

# Flash attention for head_dim > 256 (Gemma-4 global layers), where FA2 and SDPA's
# flash / cuDNN backends stop. Tiling follows axolotl's flash_attn_d512.py (Apache-2.0,
# https://github.com/axolotl-ai-cloud/axolotl); this one reads GQA kv heads in place and
# takes any mask whose allowed keys per row are one interval [lo, hi], lo and hi
# non-decreasing down the rows (causal, packed, right padding, sliding window).
# UNSLOTH_HD512_ATTENTION=0 leaves SDPA untouched; ROCm (gfx906 only) needs UNSLOTH_HD512_ATTENTION=1.

import inspect
import os
import sys

import torch
import triton
import triton.language as tl

try:
    from .triton_launch import launch_eager
except ImportError:  # this file loaded on its own

    def launch_eager(kernel, grid, args, n_tensors, constexprs, device, **options):
        kernel[grid](*args, **constexprs, **options)


try:
    from triton.tools.tensor_descriptor import TensorDescriptor
except ImportError:  # Triton < 3.4
    TensorDescriptor = None

__all__ = [
    "large_head_attention",
    "patch_large_head_attention",
    "intervals_from_mask",
    "LARGE_HEAD_ENGAGED",
]

# calls: kernel ran; fallback: a qualifying call went back to SDPA after an error.
LARGE_HEAD_ENGAGED = {"calls": 0, "fallback": 0}
# Set to True on a 4D mask by unsloth/models/_block_compile.py (eager scan before the compiled
# block) when the mask is exactly causal with no padding; compiled graphs cannot scan a mask.
PLAIN_CAUSAL_ATTR = "_unsloth_plain_causal"
_SUPPORTED_HEAD_DIMS = (512,)
_INT32_MAX = 2**31 - 1
# By gcnArchName: HIP reports the gfx major as the capability (gfx906 -> 9), which the sm80 rule admits.
_ROCM_ARCHS = ("gfx906",)


def _rocm_arch_allowed(device):
    try:
        arch = torch.cuda.get_device_properties(device).gcnArchName
    except Exception:
        return False
    return str(arch).split(":", 1)[0].strip().lower() in _ROCM_ARCHS


def _rocm_allowlisted_device():
    if not _is_rocm_torch(torch):
        return False
    try:
        return any(_rocm_arch_allowed(i) for i in range(torch.cuda.device_count()))
    except Exception:
        return False


def _is_rocm_torch(torch):
    # Inlined, not imported: tests load this file standalone. The +rocm version tag backs up a build that leaves
    # torch.version.hip unset (the AMD SDK gfx1151 wheels checked so far set it).
    if getattr(torch.version, "hip", None):
        return True
    # Never str() a TorchVersion (torch.__version__): Dynamo cannot trace its C str() under fullgraph. A plain str
    # there (set by a caller or test) wins, else the plain-str torch.version.__version__.
    version = getattr(torch, "__version__", None)
    if type(version) is not str:
        version = getattr(getattr(torch, "version", None), "__version__", None)
    if type(version) is not str:
        version = str(version or "")
    return "rocm" in version.lower()


def _fwd_configs():
    configs = [
        triton.Config({"BLOCK_M": bm, "BLOCK_N": bn}, num_warps = w, num_stages = s)
        for bm, bn, w, s in (
            (32, 32, 4, 1),
            (32, 32, 4, 2),
            (32, 16, 4, 1),
            (16, 16, 4, 1),
        )
    ]
    if _rocm_allowlisted_device():
        configs.append(
            triton.Config(
                {"BLOCK_M": 64, "BLOCK_N": 16, "waves_per_eu": 1}, num_warps = 4, num_stages = 2
            )
        )
    return configs


def _bwd_configs():
    configs = [
        triton.Config({"BLOCK_M": bm, "BLOCK_N": bn}, num_warps = w, num_stages = 1)
        for bm, bn, w in (
            (16, 32, 4),
            (16, 32, 8),
            (32, 32, 8),
            (16, 16, 4),
        )
    ]
    if _rocm_allowlisted_device():
        configs.append(triton.Config({"BLOCK_M": 64, "BLOCK_N": 32}, num_warps = 4, num_stages = 1))
    return configs


def _autotune_cache_kwargs():
    if os.environ.get("UNSLOTH_LH_AUTOTUNE_CACHE", "1") == "0":
        return {}
    try:
        if "cache_results" in inspect.signature(triton.autotune).parameters:
            return {"cache_results": True}
    except (TypeError, ValueError):
        pass
    return {}


_AUTOTUNE_CACHE_KWARGS = _autotune_cache_kwargs()


def _autotune_cache_switch(tuner):
    # Triton >= 3.4 ORs cache_results with its global switch (TRITON_CACHE_AUTOTUNING, which vLLM
    # sets); UNSLOTH_LH_AUTOTUNE_CACHE=0 must still keep these kernels off the disk cache.
    if os.environ.get("UNSLOTH_LH_AUTOTUNE_CACHE", "1") == "0" and hasattr(tuner, "cache_results"):
        tuner.cache_results = False
    return tuner


@_autotune_cache_switch
@triton.autotune(configs = _fwd_configs(), key = ["HEAD_DIM", "G"], **_AUTOTUNE_CACHE_KWARGS)
@triton.jit(do_not_specialize = ["S"])
def _lh_fwd(
    Q,
    K,
    V,
    O,
    LSE,
    LO,
    HI,
    qk_scale,
    sqb,
    sqh,
    sqm,
    skb,
    skh,
    skn,
    svb,
    svh,
    svn,
    sob,
    soh,
    som,
    H,
    G,
    S,
    HEAD_DIM: tl.constexpr,  # hd
    BLOCK_M: tl.constexpr,  # query rows per program
    BLOCK_N: tl.constexpr,  # key rows per step
):
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)
    off_b = (off_bh // H).to(tl.int64)
    off_h = (off_bh % H).to(tl.int64)
    off_hk = off_h // G
    Q += off_b * sqb + off_h * sqh
    K += off_b * skb + off_hk * skh
    V += off_b * svb + off_hk * svh
    O += off_b * sob + off_h * soh
    LO += off_b * S
    HI += off_b * S

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    row_ok = offs_m < S
    lo = tl.load(LO + offs_m, mask = row_ok, other = S)
    hi = tl.load(HI + offs_m, mask = row_ok, other = -1)
    # lo / hi are non-decreasing, so the block's key range is [lo[first], hi[last]].
    n_start = (tl.load(LO + start_m * BLOCK_M) // BLOCK_N) * BLOCK_N
    n_end = tl.load(HI + tl.minimum(start_m * BLOCK_M + BLOCK_M, S) - 1) + 1

    q = tl.load(Q + offs_m[:, None] * sqm + offs_d[None, :], mask = row_ok[:, None], other = 0.0)
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    for start_n in range(n_start, n_end, BLOCK_N):
        cur = start_n + offs_n
        col_ok = cur < S
        k = tl.load(K + cur[None, :] * skn + offs_d[:, None], mask = col_ok[None, :], other = 0.0)
        s = tl.dot(q, k) * qk_scale
        keep = (cur[None, :] >= lo[:, None]) & (cur[None, :] <= hi[:, None])
        s = tl.where(keep, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        # A row with no allowed key yet keeps m = -inf; exp2(-inf - -inf) would be NaN.
        m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp2(s - m_use[:, None])
        alpha = tl.exp2(m_i - m_use)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + cur[:, None] * svn + offs_d[None, :], mask = col_ok[:, None], other = 0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        m_i = m_new
    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    acc = acc / l_safe[:, None]
    tl.store(
        O + offs_m[:, None] * som + offs_d[None, :],
        acc.to(O.dtype.element_ty),
        mask = row_ok[:, None],
    )
    tl.store(LSE + off_bh.to(tl.int64) * S + offs_m, m_i + tl.log2(l_safe), mask = row_ok)


@triton.jit(do_not_specialize = ["S"])
def _lh_bwd_pre(
    O,
    DO,
    DELTA,
    sob,
    soh,
    som,
    sdob,
    sdoh,
    sdom,
    H,
    S,
    HEAD_DIM: tl.constexpr,  # hd
    BLOCK_M: tl.constexpr,  # query rows per program
):
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)
    off_b = (off_bh // H).to(tl.int64)
    off_h = (off_bh % H).to(tl.int64)
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    row_ok = offs_m < S
    o = tl.load(
        O + off_b * sob + off_h * soh + offs_m[:, None] * som + offs_d[None, :],
        mask = row_ok[:, None],
        other = 0.0,
    )
    do = tl.load(
        DO + off_b * sdob + off_h * sdoh + offs_m[:, None] * sdom + offs_d[None, :],
        mask = row_ok[:, None],
        other = 0.0,
    )
    delta = tl.sum(o.to(tl.float32) * do.to(tl.float32), 1)
    tl.store(DELTA + off_bh.to(tl.int64) * S + offs_m, delta, mask = row_ok)


@_autotune_cache_switch
@triton.autotune(configs = _bwd_configs(), key = ["HEAD_DIM", "G"], **_AUTOTUNE_CACHE_KWARGS)
@triton.jit(do_not_specialize = ["S"])
def _lh_bwd_dq(
    Q,
    K,
    V,
    DO,
    DQ,
    LSE,
    DELTA,
    LO,
    HI,
    qk_scale,
    sm_scale,
    sqb,
    sqh,
    sqm,
    skb,
    skh,
    skn,
    svb,
    svh,
    svn,
    sdob,
    sdoh,
    sdom,
    sdqb,
    sdqh,
    sdqm,
    H,
    G,
    S,
    HEAD_DIM: tl.constexpr,  # hd
    BLOCK_M: tl.constexpr,  # query rows per program
    BLOCK_N: tl.constexpr,  # key rows per step
):
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)
    off_b = (off_bh // H).to(tl.int64)
    off_h = (off_bh % H).to(tl.int64)
    off_hk = off_h // G
    Q += off_b * sqb + off_h * sqh
    K += off_b * skb + off_hk * skh
    V += off_b * svb + off_hk * svh
    DO += off_b * sdob + off_h * sdoh
    DQ += off_b * sdqb + off_h * sdqh
    LO += off_b * S
    HI += off_b * S

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    row_ok = offs_m < S
    lo = tl.load(LO + offs_m, mask = row_ok, other = S)
    hi = tl.load(HI + offs_m, mask = row_ok, other = -1)
    n_start = (tl.load(LO + start_m * BLOCK_M) // BLOCK_N) * BLOCK_N
    n_end = tl.load(HI + tl.minimum(start_m * BLOCK_M + BLOCK_M, S) - 1) + 1

    q = tl.load(Q + offs_m[:, None] * sqm + offs_d[None, :], mask = row_ok[:, None], other = 0.0)
    do = tl.load(DO + offs_m[:, None] * sdom + offs_d[None, :], mask = row_ok[:, None], other = 0.0)
    lse = tl.load(LSE + off_bh.to(tl.int64) * S + offs_m, mask = row_ok, other = 0.0)
    delta = tl.load(DELTA + off_bh.to(tl.int64) * S + offs_m, mask = row_ok, other = 0.0)
    dq = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    for start_n in range(n_start, n_end, BLOCK_N):
        cur = start_n + offs_n
        col_ok = cur < S
        k = tl.load(K + cur[:, None] * skn + offs_d[None, :], mask = col_ok[:, None], other = 0.0)
        v = tl.load(V + cur[:, None] * svn + offs_d[None, :], mask = col_ok[:, None], other = 0.0)
        s = tl.dot(q, tl.trans(k)) * qk_scale
        keep = (cur[None, :] >= lo[:, None]) & (cur[None, :] <= hi[:, None])
        p = tl.where(keep, tl.exp2(s - lse[:, None]), 0.0)
        dp = tl.dot(do, tl.trans(v))
        ds = p * (dp - delta[:, None])
        dq += tl.dot(ds.to(k.dtype), k)
    dq = dq * sm_scale
    tl.store(
        DQ + offs_m[:, None] * sdqm + offs_d[None, :],
        dq.to(DQ.dtype.element_ty),
        mask = row_ok[:, None],
    )


@_autotune_cache_switch
@triton.autotune(configs = _bwd_configs(), key = ["HEAD_DIM", "G"], **_AUTOTUNE_CACHE_KWARGS)
@triton.jit(do_not_specialize = ["S"])
def _lh_bwd_dkdv(
    Q,
    K,
    V,
    DO,
    DK,
    DV,
    LSE,
    DELTA,
    LO,
    HI,
    QLO,
    QHI,
    qk_scale,
    sm_scale,
    sqb,
    sqh,
    sqm,
    skb,
    skh,
    skn,
    svb,
    svh,
    svn,
    sdob,
    sdoh,
    sdom,
    sdkb,
    sdkh,
    sdkn,
    sdvb,
    sdvh,
    sdvn,
    sds,
    HKV,
    G,
    S,
    NSPLIT,
    HEAD_DIM: tl.constexpr,  # hd
    BLOCK_M: tl.constexpr,  # query rows per step
    BLOCK_N: tl.constexpr,  # key rows per program
    DO_DK: tl.constexpr,  # compute and store dK
    DO_DV: tl.constexpr,  # compute and store dV
):
    # One program owns a kv block of one kv head and loops over its query heads (all G, or G / NSPLIT
    # of them into an fp32 partial summed afterwards when B * HKV * kv blocks would leave SMs idle,
    # e.g. Gemma-4 global layers: one kv head), so GQA needs no atomics and no repeated K / V.
    start_n = tl.program_id(0)
    off_split = tl.program_id(1) % NSPLIT
    off_bkh = tl.program_id(1) // NSPLIT
    off_b = (off_bkh // HKV).to(tl.int64)
    off_hk = (off_bkh % HKV).to(tl.int64)
    H = HKV * G
    GS = G // NSPLIT
    K += off_b * skb + off_hk * skh
    V += off_b * svb + off_hk * svh
    DK += off_b * sdkb + off_hk * sdkh + off_split.to(tl.int64) * sds
    DV += off_b * sdvb + off_hk * sdvh + off_split.to(tl.int64) * sds
    LO += off_b * S
    HI += off_b * S
    QLO += off_b * S
    QHI += off_b * S

    offs_n = start_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    col_ok = offs_n < S
    k = tl.load(K + offs_n[:, None] * skn + offs_d[None, :], mask = col_ok[:, None], other = 0.0)
    if DO_DK:
        v = tl.load(V + offs_n[:, None] * svn + offs_d[None, :], mask = col_ok[:, None], other = 0.0)
    # Query rows attending any key of this block: [QLO[first key], QHI[last key]].
    m_start = tl.load(QLO + start_n * BLOCK_N)
    m_end = tl.load(QHI + tl.minimum(start_n * BLOCK_N + BLOCK_N, S) - 1) + 1
    dk = tl.zeros([BLOCK_N, HEAD_DIM], tl.float32)
    dv = tl.zeros([BLOCK_N, HEAD_DIM], tl.float32)
    for g in range(GS):
        off_h = off_hk * G + off_split * GS + g
        Qh = Q + off_b * sqb + off_h * sqh
        DOh = DO + off_b * sdob + off_h * sdoh
        row_base = (off_b * H + off_h) * S
        for start_m in range(m_start, m_end, BLOCK_M):
            cur_m = start_m + offs_m
            row_ok = cur_m < S
            q = tl.load(
                Qh + cur_m[:, None] * sqm + offs_d[None, :], mask = row_ok[:, None], other = 0.0
            )
            do = tl.load(
                DOh + cur_m[:, None] * sdom + offs_d[None, :], mask = row_ok[:, None], other = 0.0
            )
            lse = tl.load(LSE + row_base + cur_m, mask = row_ok, other = 0.0)
            lo = tl.load(LO + cur_m, mask = row_ok, other = S)
            hi = tl.load(HI + cur_m, mask = row_ok, other = -1)
            s = tl.dot(q, tl.trans(k)) * qk_scale
            keep = (offs_n[None, :] >= lo[:, None]) & (offs_n[None, :] <= hi[:, None])
            p = tl.where(keep, tl.exp2(s - lse[:, None]), 0.0)
            if DO_DV:
                dv += tl.dot(tl.trans(p.to(do.dtype)), do)
            if DO_DK:
                delta = tl.load(DELTA + row_base + cur_m, mask = row_ok, other = 0.0)
                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - delta[:, None])
                dk += tl.dot(tl.trans(ds.to(q.dtype)), q)
    if DO_DK:
        dk = dk * sm_scale
        tl.store(
            DK + offs_n[:, None] * sdkn + offs_d[None, :],
            dk.to(DK.dtype.element_ty),
            mask = col_ok[:, None],
        )
    if DO_DV:
        tl.store(
            DV + offs_n[:, None] * sdvn + offs_d[None, :],
            dv.to(DV.dtype.element_ty),
            mask = col_ok[:, None],
        )


# TMA variants (sm12x; tensor descriptors, Triton >= 3.4): the same math with every Q / K / V / dO tile
# loaded by TMA in two head_dim halves (a TMA box dimension is at most 256 elements), so each [*, 512]
# product is two chained dots and each accumulator is two halves.
@triton.jit
def _tma_tile(
    desc,
    b,
    h,
    row0,
    col0,
    ROWS: tl.constexpr,  # rows of the tile
    HALF: tl.constexpr,  # columns of the tile: half of head_dim
):
    return desc.load([b, h, row0, col0]).reshape(ROWS, HALF)


@triton.jit(do_not_specialize = ["S"])
def _lh_fwd_tma(
    desc_q,
    desc_k,
    desc_v,
    O,
    LSE,
    LO,
    HI,
    qk_scale,
    sob,
    soh,
    som,
    H,
    G,
    S,
    HEAD_DIM: tl.constexpr,  # hd
    BLOCK_M: tl.constexpr,  # query rows per program
    BLOCK_N: tl.constexpr,  # key rows per step
):
    HALF: tl.constexpr = HEAD_DIM // 2
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)
    off_b = off_bh // H
    off_h = off_bh % H
    off_hk = off_h // G
    O += off_b.to(tl.int64) * sob + off_h.to(tl.int64) * soh
    LO += off_b.to(tl.int64) * S
    HI += off_b.to(tl.int64) * S
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HALF)
    row_ok = offs_m < S
    lo = tl.load(LO + offs_m, mask = row_ok, other = S)
    hi = tl.load(HI + offs_m, mask = row_ok, other = -1)
    n_start = (tl.load(LO + start_m * BLOCK_M) // BLOCK_N) * BLOCK_N
    n_end = tl.load(HI + tl.minimum(start_m * BLOCK_M + BLOCK_M, S) - 1) + 1
    q0 = _tma_tile(desc_q, off_b, off_h, start_m * BLOCK_M, 0, BLOCK_M, HALF)
    q1 = _tma_tile(desc_q, off_b, off_h, start_m * BLOCK_M, HALF, BLOCK_M, HALF)
    m_i = tl.full([BLOCK_M], float("-inf"), tl.float32)
    l_i = tl.zeros([BLOCK_M], tl.float32)
    acc0 = tl.zeros([BLOCK_M, HALF], tl.float32)
    acc1 = tl.zeros([BLOCK_M, HALF], tl.float32)
    for start_n in range(n_start, n_end, BLOCK_N):
        cur = start_n + offs_n
        k0 = _tma_tile(desc_k, off_b, off_hk, start_n, 0, BLOCK_N, HALF)
        k1 = _tma_tile(desc_k, off_b, off_hk, start_n, HALF, BLOCK_N, HALF)
        s = tl.dot(q1, tl.trans(k1), tl.dot(q0, tl.trans(k0))) * qk_scale
        keep = (cur[None, :] >= lo[:, None]) & (cur[None, :] <= hi[:, None])
        s = tl.where(keep, s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        m_use = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp2(s - m_use[:, None])
        alpha = tl.exp2(m_i - m_use)
        l_i = l_i * alpha + tl.sum(p, 1)
        v0 = _tma_tile(desc_v, off_b, off_hk, start_n, 0, BLOCK_N, HALF)
        v1 = _tma_tile(desc_v, off_b, off_hk, start_n, HALF, BLOCK_N, HALF)
        p = p.to(v0.dtype)
        acc0 = tl.dot(p, v0, acc0 * alpha[:, None])
        acc1 = tl.dot(p, v1, acc1 * alpha[:, None])
        m_i = m_new
    l_safe = tl.where(l_i == 0.0, 1.0, l_i)
    out = O + offs_m[:, None] * som + offs_d[None, :]
    tl.store(out, (acc0 / l_safe[:, None]).to(O.dtype.element_ty), mask = row_ok[:, None])
    tl.store(out + HALF, (acc1 / l_safe[:, None]).to(O.dtype.element_ty), mask = row_ok[:, None])
    tl.store(LSE + off_bh.to(tl.int64) * S + offs_m, m_i + tl.log2(l_safe), mask = row_ok)


@triton.jit(do_not_specialize = ["S"])
def _lh_bwd_dq_tma(
    desc_q,
    desc_k,
    desc_v,
    desc_do,
    DQ,
    LSE,
    DELTA,
    LO,
    HI,
    qk_scale,
    sm_scale,
    sdqb,
    sdqh,
    sdqm,
    H,
    G,
    S,
    HEAD_DIM: tl.constexpr,  # hd
    BLOCK_M: tl.constexpr,  # query rows per program
    BLOCK_N: tl.constexpr,  # key rows per step
):
    HALF: tl.constexpr = HEAD_DIM // 2
    start_m = tl.program_id(0)
    off_bh = tl.program_id(1)
    off_b = off_bh // H
    off_h = off_bh % H
    off_hk = off_h // G
    DQ += off_b.to(tl.int64) * sdqb + off_h.to(tl.int64) * sdqh
    LO += off_b.to(tl.int64) * S
    HI += off_b.to(tl.int64) * S
    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HALF)
    row_ok = offs_m < S
    lo = tl.load(LO + offs_m, mask = row_ok, other = S)
    hi = tl.load(HI + offs_m, mask = row_ok, other = -1)
    n_start = (tl.load(LO + start_m * BLOCK_M) // BLOCK_N) * BLOCK_N
    n_end = tl.load(HI + tl.minimum(start_m * BLOCK_M + BLOCK_M, S) - 1) + 1
    m0 = start_m * BLOCK_M
    q0 = _tma_tile(desc_q, off_b, off_h, m0, 0, BLOCK_M, HALF)
    q1 = _tma_tile(desc_q, off_b, off_h, m0, HALF, BLOCK_M, HALF)
    do0 = _tma_tile(desc_do, off_b, off_h, m0, 0, BLOCK_M, HALF)
    do1 = _tma_tile(desc_do, off_b, off_h, m0, HALF, BLOCK_M, HALF)
    lse = tl.load(LSE + off_bh.to(tl.int64) * S + offs_m, mask = row_ok, other = 0.0)
    delta = tl.load(DELTA + off_bh.to(tl.int64) * S + offs_m, mask = row_ok, other = 0.0)
    dq0 = tl.zeros([BLOCK_M, HALF], tl.float32)
    dq1 = tl.zeros([BLOCK_M, HALF], tl.float32)
    for start_n in range(n_start, n_end, BLOCK_N):
        cur = start_n + offs_n
        k0 = _tma_tile(desc_k, off_b, off_hk, start_n, 0, BLOCK_N, HALF)
        k1 = _tma_tile(desc_k, off_b, off_hk, start_n, HALF, BLOCK_N, HALF)
        v0 = _tma_tile(desc_v, off_b, off_hk, start_n, 0, BLOCK_N, HALF)
        v1 = _tma_tile(desc_v, off_b, off_hk, start_n, HALF, BLOCK_N, HALF)
        s = tl.dot(q1, tl.trans(k1), tl.dot(q0, tl.trans(k0))) * qk_scale
        keep = (cur[None, :] >= lo[:, None]) & (cur[None, :] <= hi[:, None])
        p = tl.where(keep, tl.exp2(s - lse[:, None]), 0.0)
        dp = tl.dot(do1, tl.trans(v1), tl.dot(do0, tl.trans(v0)))
        ds = (p * (dp - delta[:, None])).to(k0.dtype)
        dq0 = tl.dot(ds, k0, dq0)
        dq1 = tl.dot(ds, k1, dq1)
    out = DQ + offs_m[:, None] * sdqm + offs_d[None, :]
    tl.store(out, (dq0 * sm_scale).to(DQ.dtype.element_ty), mask = row_ok[:, None])
    tl.store(out + HALF, (dq1 * sm_scale).to(DQ.dtype.element_ty), mask = row_ok[:, None])


@triton.jit(do_not_specialize = ["S"])
def _lh_bwd_dkdv_tma(
    desc_q,
    desc_k,
    desc_v,
    desc_do,
    DK,
    DV,
    LSE,
    DELTA,
    LO,
    HI,
    QLO,
    QHI,
    qk_scale,
    sm_scale,
    sdkb,
    sdkh,
    sdkn,
    sdvb,
    sdvh,
    sdvn,
    sds,
    HKV,
    G,
    S,
    NSPLIT,
    HEAD_DIM: tl.constexpr,  # hd
    BLOCK_M: tl.constexpr,  # query rows per step
    BLOCK_N: tl.constexpr,  # key rows per program
    DO_DK: tl.constexpr,  # compute and store dK
    DO_DV: tl.constexpr,  # compute and store dV
):
    tl.static_assert(DO_DK != DO_DV)  # one of dK / dV per pass
    HALF: tl.constexpr = HEAD_DIM // 2
    start_n = tl.program_id(0)
    off_split = tl.program_id(1) % NSPLIT
    off_bkh = tl.program_id(1) // NSPLIT
    off_b = off_bkh // HKV
    off_hk = off_bkh % HKV
    H = HKV * G
    GS = G // NSPLIT
    DK += off_b.to(tl.int64) * sdkb + off_hk.to(tl.int64) * sdkh + off_split.to(tl.int64) * sds
    DV += off_b.to(tl.int64) * sdvb + off_hk.to(tl.int64) * sdvh + off_split.to(tl.int64) * sds
    LO += off_b.to(tl.int64) * S
    HI += off_b.to(tl.int64) * S
    QLO += off_b.to(tl.int64) * S
    QHI += off_b.to(tl.int64) * S
    n0 = start_n * BLOCK_N
    offs_n = n0 + tl.arange(0, BLOCK_N)
    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HALF)
    col_ok = offs_n < S
    k0 = _tma_tile(desc_k, off_b, off_hk, n0, 0, BLOCK_N, HALF)
    k1 = _tma_tile(desc_k, off_b, off_hk, n0, HALF, BLOCK_N, HALF)
    if DO_DK:
        v0 = _tma_tile(desc_v, off_b, off_hk, n0, 0, BLOCK_N, HALF)
        v1 = _tma_tile(desc_v, off_b, off_hk, n0, HALF, BLOCK_N, HALF)
    m_start = tl.load(QLO + n0)
    m_end = tl.load(QHI + tl.minimum(n0 + BLOCK_N, S) - 1) + 1
    acc0 = tl.zeros([BLOCK_N, HALF], tl.float32)
    acc1 = tl.zeros([BLOCK_N, HALF], tl.float32)
    for g in range(GS):
        off_h = off_hk * G + off_split * GS + g
        row_base = (off_b.to(tl.int64) * H + off_h) * S
        for start_m in range(m_start, m_end, BLOCK_M):
            cur_m = start_m + offs_m
            row_ok = cur_m < S
            q0 = _tma_tile(desc_q, off_b, off_h, start_m, 0, BLOCK_M, HALF)
            q1 = _tma_tile(desc_q, off_b, off_h, start_m, HALF, BLOCK_M, HALF)
            do0 = _tma_tile(desc_do, off_b, off_h, start_m, 0, BLOCK_M, HALF)
            do1 = _tma_tile(desc_do, off_b, off_h, start_m, HALF, BLOCK_M, HALF)
            lse = tl.load(LSE + row_base + cur_m, mask = row_ok, other = 0.0)
            lo = tl.load(LO + cur_m, mask = row_ok, other = S)
            hi = tl.load(HI + cur_m, mask = row_ok, other = -1)
            s = tl.dot(q1, tl.trans(k1), tl.dot(q0, tl.trans(k0))) * qk_scale
            keep = (offs_n[None, :] >= lo[:, None]) & (offs_n[None, :] <= hi[:, None])
            p = tl.where(keep, tl.exp2(s - lse[:, None]), 0.0)
            if DO_DV:
                pt = tl.trans(p.to(do0.dtype))
                acc0 = tl.dot(pt, do0, acc0)
                acc1 = tl.dot(pt, do1, acc1)
            if DO_DK:
                delta = tl.load(DELTA + row_base + cur_m, mask = row_ok, other = 0.0)
                dp = tl.dot(do1, tl.trans(v1), tl.dot(do0, tl.trans(v0)))
                dst = tl.trans((p * (dp - delta[:, None])).to(q0.dtype))
                acc0 = tl.dot(dst, q0, acc0)
                acc1 = tl.dot(dst, q1, acc1)
    if DO_DK:
        out = DK + offs_n[:, None] * sdkn + offs_d[None, :]
        tl.store(out, (acc0 * sm_scale).to(DK.dtype.element_ty), mask = col_ok[:, None])
        tl.store(out + HALF, (acc1 * sm_scale).to(DK.dtype.element_ty), mask = col_ok[:, None])
    else:
        out = DV + offs_n[:, None] * sdvn + offs_d[None, :]
        tl.store(out, acc0.to(DV.dtype.element_ty), mask = col_ok[:, None])
        tl.store(out + HALF, acc1.to(DV.dtype.element_ty), mask = col_ok[:, None])


def _bench_in_place(kernel_call, quantiles = None):
    # Triton's default benchmarker allocates a 256 MB L2 flush buffer per autotune, enough to OOM a
    # model that fits. Each config here only rewrites the call's own outputs, so time it in place.
    kernel_call()
    start, end = torch.cuda.Event(enable_timing = True), torch.cuda.Event(enable_timing = True)
    start.record()
    kernel_call()
    end.record()
    end.synchronize()
    reps = max(1, min(25, int(10.0 / max(start.elapsed_time(end), 1e-3))))
    start.record()
    for _ in range(reps):
        kernel_call()
    end.record()
    end.synchronize()
    ms = start.elapsed_time(end) / reps
    return [ms] * len(quantiles) if quantiles else ms


# Triton 3.2's autotune() does not forward do_bench; the attribute works on every version.
for _kernel in (_lh_fwd, _lh_bwd_dq, _lh_bwd_dkdv):
    _kernel._do_bench = _bench_in_place
    _kernel.do_bench = _bench_in_place
del _kernel


_LOG2E = 1.4426950408889634

# Fixed (BLOCK_M, BLOCK_N, num_warps, num_stages) per head_dim and GPU class, timed on Colab at Gemma-4
# shapes (plans/impl_kh.md): 512 = global layers (16 q / 1 kv head, S 1K-8K), 256 = zoo's sliding band
# (16 q / 8 kv heads, window 1024, S 2K-8K). dk / dv: dK and dV in two passes, one fp32 accumulator each;
# dkdv: one pass for both. Other GPUs / head dims keep the autotuned configs and the fused pass.
_TILES = {
    512: {
        "sm80": {"fwd": (32, 32, 4, 3), "dq": (32, 32, 4, 2), "dk": (16, 64, 8, 2), "dv": (32, 64, 8, 2)},
        "sm8x_101k": {"fwd": (32, 32, 4, 2), "dq": (16, 32, 4, 2), "dkdv": (16, 32, 8, 1)},
        "sm12x": {
            "fwd": (32, 16, 4, 3), "dq": (32, 16, 4, 2), "dk": (16, 32, 4, 2), "dv": (16, 64, 8, 2),
            "tma": {"fwd": (32, 32, 4, 2), "dq": (32, 64, 8, 1), "dk": (32, 64, 8, 2), "dv": (16, 64, 8, 3)},
        },
    },
    256: {
        "sm80": {"fwd": (64, 32, 4, 2), "dq": (64, 64, 4, 2), "dkdv": (64, 64, 8, 1)},
        "sm12x": {"fwd": (32, 32, 4, 3), "dq": (32, 32, 4, 3), "dkdv": (16, 64, 8, 3)},
    },
    # Radeon 8060S at Qwen3 / Llama shapes, 800 and 2048 tokens (rocm_attention.py). dense: the backward reads
    # copies with each head's rows side by side, not the model's [B, S, H, D] views.
    128: {"rdna": {"dense": True, "fwd": (64, 64, 4, 1), "dq": (32, 32, 4, 1), "dkdv": (64, 32, 4, 1)}},
    64: {"rdna": {"dense": True, "fwd": (64, 32, 4, 2), "dq": (64, 32, 4, 1), "dkdv": (64, 32, 4, 1)}},
}  # fmt: skip
_TILE_CLASS = {}


def _tiles(device, head_dim = 512):
    """The fixed tile table for this GPU and head_dim, or None (autotune, fused dK / dV pass)."""
    if head_dim not in _TILES or os.environ.get("UNSLOTH_LH_TILES", "1") == "0":
        return None
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _TILE_CLASS:
        props = torch.cuda.get_device_properties(index)
        smem = getattr(props, "shared_memory_per_block_optin", 0)
        name = None
        if _is_rocm_torch(torch):
            # HIP reports the gfx major here: 12 is an RX 9000 card, not sm12x.
            name = "rdna" if props.major in (10, 11, 12) else None
        elif props.major == 8:
            name = "sm80" if smem >= 160 * 1024 else ("sm8x_101k" if smem >= 99 * 1024 else None)
        elif props.major == 12 and smem >= 99 * 1024:
            name = "sm12x"
        _TILE_CLASS[index] = name
    return _TILES[head_dim].get(_TILE_CLASS[index])


def _dense_backward(q):
    if not _is_rocm_torch(torch) or q.device.type != "cuda":
        return False
    tiles = _tiles(q.device, int(q.shape[-1]))
    return tiles is not None and tiles.get("dense", False)


def _launch(kernel, grid, tile, *args, **kwargs):
    """A fixed tile launches the jit function directly (one compiled variant); a tile this GPU cannot
    fit drops the whole table for the device, so later calls autotune as before."""
    if tile is not None:
        bm, bn, w, st = tile
        try:
            fusion = kwargs.pop("enable_fp_fusion")
            launch_eager(
                kernel.fn,
                grid(bm, bn),
                args,
                0,
                dict(kwargs, BLOCK_M = bm, BLOCK_N = bn),
                args[0].device,
                num_warps = w,
                num_stages = st,
                enable_fp_fusion = fusion,
            )
            return
        except triton.runtime.errors.OutOfResources:
            kwargs["enable_fp_fusion"] = fusion
            index = args[0].device.index
            _TILE_CLASS[index if index is not None else torch.cuda.current_device()] = None
    return kernel[lambda meta: grid(meta["BLOCK_M"], meta["BLOCK_N"])](*args, **kwargs)


_TMA_BROKEN = set()


def _tma_tiles(tiles, device, *tensors):
    """The TMA tile table when this GPU's table has one and every operand can back a descriptor."""
    tma = tiles and tiles.get("tma")
    if tma is None or TensorDescriptor is None or os.environ.get("UNSLOTH_LH_TMA", "1") == "0":
        return None
    if device.index in _TMA_BROKEN:
        return None
    for t in tensors:
        if (
            t.data_ptr() % 16
            or t.stride(-1) != 1
            or any(x * t.element_size() % 16 for x in t.stride()[:-1])
        ):
            return None
    return tma


def _desc(t, rows):
    return TensorDescriptor.from_tensor(t, [1, 1, rows, t.shape[-1] // 2])


def _tma_failed(device, exc):
    # Out of memory and compile-time tracing errors are not this path's to swallow.
    if isinstance(exc, torch.cuda.OutOfMemoryError) or type(exc).__module__.startswith(
        "torch._dynamo"
    ):
        raise exc
    _TMA_BROKEN.add(device.index)
    _warn_once(
        f"Unsloth: head_dim 512 attention TMA path failed ({exc}); using the pointer kernels."
    )


def _fwd_impl(q, k, v, lo, hi, scale):
    B, H, S, D = q.shape
    HKV = k.shape[1]
    # (B, S, H, D) storage so the caller's transpose(1, 2).contiguous() is free.
    o = torch.empty((B, S, H, D), device = q.device, dtype = q.dtype).transpose(1, 2)
    lse = torch.empty((B, H, S), device = q.device, dtype = torch.float32)
    tiles = _tiles(q.device, D)
    tma = _tma_tiles(tiles, q.device, q, k, v)
    if tma is not None:
        bm, bn, w, st = tma["fwd"]
        try:
            with torch.cuda.device(q.device):
                _lh_fwd_tma[(triton.cdiv(S, bm), B * H)](
                    _desc(q, bm),
                    _desc(k, bn),
                    _desc(v, bn),
                    o,
                    lse,
                    lo,
                    hi,
                    scale * _LOG2E,
                    o.stride(0),
                    o.stride(1),
                    o.stride(2),
                    H,
                    H // HKV,
                    S,
                    HEAD_DIM = D,
                    BLOCK_M = bm,
                    BLOCK_N = bn,
                    num_warps = w,
                    num_stages = st,
                    enable_fp_fusion = True,
                )
            return o, lse
        except Exception as exc:
            _tma_failed(q.device, exc)
    with torch.cuda.device(q.device):
        _launch(
            _lh_fwd,
            lambda bm, bn: (triton.cdiv(S, bm), B * H),
            tiles and tiles["fwd"],
            q,
            k,
            v,
            o,
            lse,
            lo,
            hi,
            scale * _LOG2E,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            o.stride(0),
            o.stride(1),
            o.stride(2),
            H,
            H // HKV,
            S,
            HEAD_DIM = D,
            enable_fp_fusion = True,
        )
    return o, lse


_SM_COUNT = {}


def _dkdv_splits(
    device,
    bkh,
    S,
    G,
    block_n = 32,
):
    """Query-head groups the dK / dV pass splits into, so that kv blocks x kv heads x splits fill the
    GPU about twice over (1 = no split: one kv head over a short sequence ran on 64 programs)."""
    if os.environ.get("UNSLOTH_LH_DKDV_SPLIT", "1") == "0" or G == 1:
        return 1
    index = device.index if device.index is not None else torch.cuda.current_device()
    sms = _SM_COUNT.get(index)
    if sms is None:
        sms = _SM_COUNT[index] = torch.cuda.get_device_properties(index).multi_processor_count
    programs = triton.cdiv(S, block_n) * bkh
    split = 1
    while split * 2 <= G and G % (split * 2) == 0 and programs * split < 2 * sms:
        split *= 2
    return split


def _bwd_impl(do, q, k, v, o, lse, lo, hi, scale):
    B, H, S, D = q.shape
    HKV = k.shape[1]
    G = H // HKV
    if do.stride(-1) != 1 or _row_span(do) > _INT32_MAX:
        do = do.contiguous()
    tiles = _tiles(q.device, D)
    if tiles is not None and tiles.get("dense"):
        q, k, v, do = q.contiguous(), k.contiguous(), v.contiguous(), do.contiguous()
    dq = torch.empty_like(q)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    if tiles is None or os.environ.get("UNSLOTH_LH_SPLIT_DKDV", "1") == "0":
        passes = [(None, True, True)]
    elif "dkdv" in tiles:
        passes = [(tiles["dkdv"], True, True)]
    else:
        passes = [(tiles["dk"], True, False), (tiles["dv"], False, True)]
    delta = torch.empty((B, H, S), device = q.device, dtype = torch.float32)
    positions = (
        torch.arange(S, device = q.device, dtype = torch.int32).expand(lo.shape[0], S).contiguous()
    )
    # First query row whose interval ends at or after key j, last row starting at or before j.
    qlo = torch.searchsorted(hi, positions, out_int32 = True)
    qhi = torch.searchsorted(lo, positions, right = True, out_int32 = True) - 1
    with torch.cuda.device(q.device):
        launch_eager(
            _lh_bwd_pre,
            (triton.cdiv(S, 16), B * H),
            (
                o,
                do,
                delta,
                o.stride(0),
                o.stride(1),
                o.stride(2),
                do.stride(0),
                do.stride(1),
                do.stride(2),
                H,
                S,
            ),
            3,
            dict(HEAD_DIM = D, BLOCK_M = 16),
            q.device,
            num_warps = 4,
            enable_fp_fusion = True,
        )
        tma = _tma_tiles(tiles, q.device, q, k, v, do) if len(passes) == 2 else None
        if tma is not None:
            try:
                _bwd_tma(tma, do, q, k, v, dq, dk, dv, lse, delta, lo, hi, qlo, qhi, scale)
                return dq, dk, dv
            except Exception as exc:
                _tma_failed(q.device, exc)
        partial = None
        for tile, do_dk, do_dv in passes:
            nsplit = _dkdv_splits(q.device, B * HKV, S, G, tile[1] if tile else 32)
            if nsplit > 1:
                # One fp32 partial buffer, reused by the dV pass after dK is summed out of it.
                shape = (nsplit, B, HKV, S, D)
                if partial is None or partial.shape != shape:
                    partial = torch.empty(shape, device = q.device, dtype = torch.float32)
                dk_out = dv_out = partial
                if do_dk and do_dv:
                    dv_out = torch.empty_like(partial)
            else:
                dk_out, dv_out = dk, dv
            _launch(
                _lh_bwd_dkdv,
                lambda bm, bn, nsplit = nsplit: (triton.cdiv(S, bn), B * HKV * nsplit),
                tile,
                q,
                k,
                v,
                do,
                dk_out,
                dv_out,
                lse,
                delta,
                lo,
                hi,
                qlo,
                qhi,
                scale * _LOG2E,
                scale,
                q.stride(0),
                q.stride(1),
                q.stride(2),
                k.stride(0),
                k.stride(1),
                k.stride(2),
                v.stride(0),
                v.stride(1),
                v.stride(2),
                do.stride(0),
                do.stride(1),
                do.stride(2),
                dk_out.stride(-4),
                dk_out.stride(-3),
                dk_out.stride(-2),
                dv_out.stride(-4),
                dv_out.stride(-3),
                dv_out.stride(-2),
                dk_out.stride(0) if nsplit > 1 else 0,
                HKV,
                G,
                S,
                nsplit,
                HEAD_DIM = D,
                DO_DK = do_dk,
                DO_DV = do_dv,
                enable_fp_fusion = True,
            )
            if nsplit > 1:
                if do_dk:
                    dk.copy_(dk_out.sum(0))
                if do_dv:
                    dv.copy_(dv_out.sum(0))
        _launch(
            _lh_bwd_dq,
            lambda bm, bn: (triton.cdiv(S, bm), B * H),
            tiles and tiles["dq"],
            q,
            k,
            v,
            do,
            dq,
            lse,
            delta,
            lo,
            hi,
            scale * _LOG2E,
            scale,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            do.stride(0),
            do.stride(1),
            do.stride(2),
            dq.stride(0),
            dq.stride(1),
            dq.stride(2),
            H,
            G,
            S,
            HEAD_DIM = D,
            enable_fp_fusion = True,
        )
    return dq, dk, dv


def _bwd_tma(tma, do, q, k, v, dq, dk, dv, lse, delta, lo, hi, qlo, qhi, scale):
    B, H, S, D = q.shape
    HKV = k.shape[1]
    G = H // HKV
    partial = None
    for key, do_dk in (("dk", True), ("dv", False)):
        bm, bn, w, st = tma[key]
        nsplit = _dkdv_splits(q.device, B * HKV, S, G, bn)
        out = dk if do_dk else dv
        if nsplit > 1:
            if partial is None or partial.shape[0] < nsplit:
                partial = torch.empty((nsplit, B, HKV, S, D), device = q.device, dtype = torch.float32)
            target = partial[:nsplit]
        else:
            target = out
        _lh_bwd_dkdv_tma[(triton.cdiv(S, bn), B * HKV * nsplit)](
            _desc(q, bm),
            _desc(k, bn),
            _desc(v, bn),
            _desc(do, bm),
            target,
            target,
            lse,
            delta,
            lo,
            hi,
            qlo,
            qhi,
            scale * _LOG2E,
            scale,
            target.stride(-4),
            target.stride(-3),
            target.stride(-2),
            target.stride(-4),
            target.stride(-3),
            target.stride(-2),
            target.stride(0) if nsplit > 1 else 0,
            HKV,
            G,
            S,
            nsplit,
            HEAD_DIM = D,
            BLOCK_M = bm,
            BLOCK_N = bn,
            DO_DK = do_dk,
            DO_DV = not do_dk,
            num_warps = w,
            num_stages = st,
            enable_fp_fusion = True,
        )
        if nsplit > 1:
            out.copy_(target.sum(0))
    bm, bn, w, st = tma["dq"]
    _lh_bwd_dq_tma[(triton.cdiv(S, bm), B * H)](
        _desc(q, bm),
        _desc(k, bn),
        _desc(v, bn),
        _desc(do, bm),
        dq,
        lse,
        delta,
        lo,
        hi,
        scale * _LOG2E,
        scale,
        dq.stride(0),
        dq.stride(1),
        dq.stride(2),
        H,
        G,
        S,
        HEAD_DIM = D,
        BLOCK_M = bm,
        BLOCK_N = bn,
        num_warps = w,
        num_stages = st,
        enable_fp_fusion = True,
    )


# Opaque custom ops keep torch.compile from tracing into Triton (no graph break, no re-emission with
# fp fusion); the plain autograd.Function is the fallback without torch.library.custom_op.
_HAS_CUSTOM_OP = (
    hasattr(torch, "library")
    and hasattr(torch.library, "custom_op")
    and hasattr(torch.library, "register_autograd")
)

if _HAS_CUSTOM_OP:

    @torch.library.custom_op("unsloth::large_head_attention_fwd", mutates_args = ())
    def _fwd_op(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        lo: torch.Tensor,
        hi: torch.Tensor,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return _fwd_impl(q, k, v, lo, hi, scale)

    @_fwd_op.register_fake
    def _fwd_op_fake(q, k, v, lo, hi, scale):
        B, H, S, D = q.shape
        o = q.new_empty((B, S, H, D)).transpose(1, 2)
        return o, q.new_empty((B, H, S), dtype = torch.float32)

    @torch.library.custom_op("unsloth::large_head_attention_bwd", mutates_args = ())
    def _bwd_op(
        do: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        o: torch.Tensor,
        lse: torch.Tensor,
        lo: torch.Tensor,
        hi: torch.Tensor,
        scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return _bwd_impl(do, q, k, v, o, lse, lo, hi, scale)

    @_bwd_op.register_fake
    def _bwd_op_fake(do, q, k, v, o, lse, lo, hi, scale):
        if _dense_backward(q):  # the layout _bwd_impl returns
            return tuple(
                torch.empty_like(x, memory_format = torch.contiguous_format) for x in (q, k, v)
            )
        return torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)

    def _setup_context(ctx, inputs, output):
        q, k, v, lo, hi, scale = inputs
        o, lse = output
        ctx.save_for_backward(q, k, v, o, lse, lo, hi)
        ctx.scale = scale

    def _backward(ctx, do, dlse):
        q, k, v, o, lse, lo, hi = ctx.saved_tensors
        dq, dk, dv = _bwd_op(do, q, k, v, o, lse, lo, hi, ctx.scale)
        return dq, dk, dv, None, None, None

    torch.library.register_autograd(
        "unsloth::large_head_attention_fwd",
        _backward,
        setup_context = _setup_context,
    )

    def _attention(q, k, v, lo, hi, scale):
        return _fwd_op(q, k, v, lo, hi, scale)[0]

else:

    class _LargeHeadAttention(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v, lo, hi, scale):
            o, lse = _fwd_impl(q, k, v, lo, hi, scale)
            ctx.save_for_backward(q, k, v, o, lse, lo, hi)
            ctx.scale = scale
            return o

        @staticmethod
        def backward(ctx, do):
            q, k, v, o, lse, lo, hi = ctx.saved_tensors
            dq, dk, dv = _bwd_impl(do, q, k, v, o, lse, lo, hi, ctx.scale)
            return dq, dk, dv, None, None, None

    def _attention(q, k, v, lo, hi, scale):
        return _LargeHeadAttention.apply(q, k, v, lo, hi, scale)


def _dense_intervals(B, S, causal, device):
    hi = (
        torch.arange(S, device = device, dtype = torch.int32)
        if causal
        else torch.full((S,), S - 1, device = device, dtype = torch.int32)
    )
    lo = torch.zeros((B, S), device = device, dtype = torch.int32)
    return lo, hi.expand(B, S).contiguous()


def intervals_from_mask(
    mask,
    B,
    S,
    _rows = 1024,
):
    """Returns (lo, hi) int32 [B, S] (query i attends lo[i]..hi[i]) or None unless each mask row
    (bool, or additive float with 0 = keep) is one non-empty contiguous key range with
    non-decreasing ends; one host sync, cached on the mask, but inference tensors are rescanned
    each call."""
    if not torch.is_tensor(mask) or mask.dim() != 4 or mask.shape[1] != 1:
        return None
    if mask.shape[-2] != S or mask.shape[-1] != S or mask.shape[0] not in (1, B):
        return None
    if not (mask.dtype == torch.bool or mask.is_floating_point()):
        return None
    use_cache = not mask.is_inference()
    key = (B, S, mask._version) if use_cache else None
    cached = getattr(mask, "_unsloth_large_head_intervals", None) if use_cache else None
    if cached is not None and cached[0] == key:
        return cached[1]
    Bm = mask.shape[0]
    idx = torch.arange(S, device = mask.device, dtype = torch.int32)
    lo = torch.empty((Bm, S), device = mask.device, dtype = torch.int32)
    hi = torch.empty_like(lo)
    ok = torch.ones((), device = mask.device, dtype = torch.bool)
    # Row chunks keep the int32 temporaries at Bm * _rows * S elements.
    for r0 in range(0, S, _rows):
        m = mask[:, 0, r0 : r0 + _rows]
        if m.dtype == torch.bool:
            allowed = m
        else:
            allowed = m == 0
            # Additive masks must only hold 0 or a value that zeroes the softmax weight.
            ok = ok & ((allowed | (m <= torch.finfo(m.dtype).min / 2)).all())
        lo_c = torch.where(allowed, idx, S).amin(-1)
        hi_c = torch.where(allowed, idx, -1).amax(-1)
        cnt = allowed.sum(-1, dtype = torch.int32)
        ok = ok & (cnt > 0).all() & (cnt == hi_c - lo_c + 1).all()
        lo[:, r0 : r0 + _rows] = lo_c
        hi[:, r0 : r0 + _rows] = hi_c
    ok = ok & (lo[:, 1:] >= lo[:, :-1]).all() & (hi[:, 1:] >= hi[:, :-1]).all()
    result = None
    if bool(ok.item()):
        result = (lo.expand(B, S).contiguous(), hi.expand(B, S).contiguous())
    if use_cache:
        try:
            mask._unsloth_large_head_intervals = (key, result)
        except Exception:
            pass
    return result


def large_head_attention(
    q,
    k,
    v,
    lo,
    hi,
    scale = None,
):
    """Attention over q [B, Hq, S, D], k / v [B, Hkv, S, D] where query i attends keys
    lo[i]..hi[i] (int32 [B, S]). Returns [B, S, Hq, D] contiguous."""
    if scale is None:
        scale = q.shape[-1] ** -0.5
    q, k, v = [x if x.stride(-1) == 1 else x.contiguous() for x in (q, k, v)]
    out = _attention(
        q, k, v, lo.to(torch.int32).contiguous(), hi.to(torch.int32).contiguous(), float(scale)
    )
    return out.transpose(1, 2)


# Read once, like a cache, but dynamo reads (and guards on) this list instead of tracing through an
# lru_cache wrapper, which warns and re-reads the environment, so compiled code agrees with eager.
_ENABLED = [None]


def _enabled():
    if _ENABLED[0] is None:
        _ENABLED[0] = os.environ.get("UNSLOTH_HD512_ATTENTION", "1") != "0"
    return _ENABLED[0]


_ROCM_OPT_IN = [None]


def _rocm_opted_in():
    # gfx906 has no matrix cores: slower than SDPA, it only saves memory, so ROCm needs an explicit "1".
    if _ROCM_OPT_IN[0] is None:
        _ROCM_OPT_IN[0] = os.environ.get("UNSLOTH_HD512_ATTENTION", "") == "1"
    return _ROCM_OPT_IN[0]


_enabled.cache_clear = lambda: (_ENABLED.__setitem__(0, None), _ROCM_OPT_IN.__setitem__(0, None))


def _row_span(x):
    """Largest int32 element offset for a [B, H, S, D] operand (row and column offsets must stay
    below 2^31; batch and head offsets are int64); a strided view can reach past it, but a
    non-unit last stride is copied contiguous first, so numel bounds it."""
    if x.stride(-1) != 1:
        return x.numel()
    return (x.shape[-2] - 1) * x.stride(-2) + (x.shape[-1] - 1)


def _shapes_qualify(query, key, value):
    if query.dim() != 4 or key.dim() != 4 or value.dim() != 4:
        return False
    B, H, S, D = query.shape
    if D not in _SUPPORTED_HEAD_DIMS or key.shape[-1] != D or value.shape[-1] != D:
        return False
    if key.shape[0] != B or value.shape[0] != B or key.shape[2] != S or value.shape[2] != S:
        return False
    HKV = key.shape[1]
    if value.shape[1] != HKV or HKV == 0 or H % HKV != 0 or S < 2:
        return False
    if not (query.is_cuda and key.device == query.device and value.device == query.device):
        return False
    if query.dtype not in (torch.float16, torch.bfloat16):
        return False
    if key.dtype != query.dtype or value.dtype != query.dtype:
        return False
    if max(query.numel(), key.numel(), value.numel()) > _INT32_MAX:
        return False
    return max(_row_span(query), _row_span(key), _row_span(value)) <= _INT32_MAX


_SELF_CHECK = {}


def _measured_faster_on(device):
    # Timed faster than SDPA on sm80+ only. Pre-Ampere (T4) also lacks the shared memory for the
    # larger tiles and has no bf16, so it keeps SDPA without compiling or autotuning anything.
    if _is_rocm_torch(torch):
        return _rocm_opted_in() and _rocm_arch_allowed(device)
    try:
        return torch.cuda.get_device_capability(device)[0] >= 8
    except Exception:
        return False


def _self_check(
    device,
    dtype,
    head_dim = 512,
):
    """One small fwd + bwd against SDPA math per (device, dtype[, head_dim]) before first use."""
    key = (str(device), dtype) if head_dim == 512 else (str(device), dtype, head_dim)
    if key in _SELF_CHECK:
        return _SELF_CHECK[key]
    passed = False
    if not _measured_faster_on(device):
        _SELF_CHECK[key] = passed
        return passed
    try:
        # A local generator: torch.manual_seed would reseed every CUDA device's RNG.
        gen = torch.Generator(device = device)
        gen.manual_seed(0)
        # Inference tensors cannot record autograd, even under enable_grad. A first call inside a
        # non-reentrant checkpoint (DDP / FSDP2, Gemma-4 E-series) would pack the check's tensors
        # into the layer's checkpoint and recompute the layer mid-forward (CheckpointError).
        hooks = torch.autograd.graph.saved_tensors_hooks(lambda t: t.detach(), lambda t: t)
        with torch.inference_mode(False), torch.enable_grad(), hooks:
            q, k, v, g = [
                torch.randn(shape, device = device, dtype = dtype, generator = gen)
                for shape in (
                    (1, 4, 80, head_dim),
                    (1, 2, 80, head_dim),
                    (1, 2, 80, head_dim),
                    (1, 80, 4, head_dim),
                )
            ]
            q, k, v = [x.requires_grad_() for x in (q, k, v)]
            lo, hi = _dense_intervals(1, 80, True, device)
            out = large_head_attention(q, k, v, lo, hi, head_dim**-0.5)
            grads = torch.autograd.grad(out, (q, k, v), g)
            qf, kf, vf = [x.detach().float().requires_grad_() for x in (q, k, v)]
            ref = torch.nn.functional.scaled_dot_product_attention(
                qf,
                kf.repeat_interleave(2, 1),
                vf.repeat_interleave(2, 1),
                is_causal = True,
            ).transpose(1, 2)
            ref_grads = torch.autograd.grad(ref, (qf, kf, vf), g.float())
        # Compared detached: autograd ops on `out` here would also be saved into that checkpoint.
        out, ref = out.detach(), ref.detach()
        passed = all(
            torch.isfinite(a).all().item()
            and ((a.float() - b).abs().max() <= 0.05 * b.abs().max() + 0.02).item()
            for a, b in zip((out, *grads), (ref, *ref_grads))
        )
    except torch.cuda.OutOfMemoryError:
        # Transient: SDPA serves this call; caching it would keep SDPA for the whole run.
        return False
    except Exception as exc:
        _warn_once(
            f"Unsloth: head_dim 512 attention kernel failed its self check ({exc}); using SDPA."
        )
        passed = False
    _SELF_CHECK[key] = passed
    return passed


_WARNED = set()


def _warn_once(message):
    if message in _WARNED:
        return
    _WARNED.add(message)
    try:
        from transformers.utils import logging as hf_logging
        hf_logging.get_logger("unsloth").warning(message)
    except Exception:
        print(message)


def _autocast_dtype_differs(query):
    # SDPA follows autocast; the kernel computes in the input dtype.
    try:
        enabled = torch.is_autocast_enabled(query.device.type)
        dtype = torch.get_autocast_dtype(query.device.type) if enabled else None
    except (AttributeError, TypeError):
        enabled = torch.is_autocast_enabled()
        dtype = torch.get_autocast_gpu_dtype() if enabled else None
    return enabled and dtype != query.dtype


def _math_sdpa_requested():
    """A disabled memory efficient backend or a math-first sdpa_kernel priority asks for SDPA itself."""
    cuda = torch.backends.cuda
    if not cuda.mem_efficient_sdp_enabled():
        return True
    order = list(getattr(torch._C, "_get_sdp_priority_order", list)())
    from torch.nn.attention import SDPBackend

    math, efficient = int(SDPBackend.MATH), int(SDPBackend.EFFICIENT_ATTENTION)
    return math in order and efficient in order and order.index(math) < order.index(efficient)


if hasattr(torch.compiler, "assume_constant_result"):
    _math_sdpa_requested = torch.compiler.assume_constant_result(_math_sdpa_requested)


def _is_capturing(device):
    try:
        with torch.cuda.device(device):
            return torch.cuda.is_current_stream_capturing()
    except Exception:
        return False


def _make_router(original):
    def _sdpa_large_head(
        module,
        query,
        key,
        value,
        attention_mask,
        dropout = 0.0,
        scaling = None,
        is_causal = None,
        **kwargs,
    ):
        if (
            _enabled()
            and torch.is_tensor(query)
            and query.dim() == 4
            and query.shape[-1] > 256
            and not dropout
            # The kernel only reads the mask's structure, so a trainable mask would get no grad.
            and not (torch.is_tensor(attention_mask) and attention_mask.requires_grad)
            # transformers 4.x pairs is_causal with a mask (SDPA applies both); intervals carry only the mask.
            and not (
                attention_mask is not None and is_causal is not None and is_causal is not False
            )
            and kwargs.get("position_bias", None) is None
            and kwargs.get("softcap", None) is None
            and not kwargs.get("output_attentions", False)
            and _shapes_qualify(query, key, value)
            and not _autocast_dtype_differs(query)
            and not _math_sdpa_requested()
        ):
            B, S = query.shape[0], query.shape[2]
            intervals = None
            compiling = torch.compiler.is_compiling()
            # A host sync (mask scan, first self check) is illegal while a CUDA graph is captured,
            # and a captured graph would replay one mask's verdict for whatever the buffer holds
            # later. So capture only reads cached self checks and sends masked calls to SDPA.
            capturing = not compiling and _is_capturing(query.device)
            if attention_mask is None:
                causal = is_causal if is_causal is not None else getattr(module, "is_causal", True)
                intervals = _dense_intervals(B, S, bool(causal), query.device)
            elif (
                compiling
                and getattr(attention_mask, PLAIN_CAUSAL_ATTR, None) is True
                and attention_mask.shape[-2] == S
                and attention_mask.shape[-1] == S
            ):
                # Block compile scanned this mask eagerly (no padding, plain causal), so the
                # graph needs no host sync; the masked SDPA it replaces repeats the kv heads.
                intervals = _dense_intervals(B, S, True, query.device)
            elif (
                compiling and getattr(attention_mask, "_unsloth_block_intervals", None) is not None
            ):
                lo, hi = attention_mask._unsloth_block_intervals
                if lo.shape == (B, S) and hi.shape == (B, S):
                    intervals = lo, hi
            elif (
                not compiling
                and not capturing
                and _SELF_CHECK.get((str(query.device), query.dtype), True)
            ):
                # Reading a mask's structure needs a host sync; compiled graphs keep SDPA. Inference
                # masks cannot cache the verdict, so they are rescanned per layer: one sync each, only
                # at prefill (decode never qualifies), cheaper than SDPA's repeated KV heads and mask.
                try:
                    intervals = intervals_from_mask(attention_mask, B, S)
                except torch.cuda.OutOfMemoryError:
                    # The mask scan allocates row chunks; near capacity, SDPA below decides as before.
                    LARGE_HEAD_ENGAGED["fallback"] += 1
            if compiling or capturing:
                checked = _SELF_CHECK.get((str(query.device), query.dtype), False)
            elif intervals is not None:
                checked = _self_check(query.device, query.dtype)
            if intervals is not None and checked:
                scale = scaling if scaling is not None else query.shape[-1] ** -0.5
                if compiling:
                    return large_head_attention(
                        query, key, value, *intervals, scale
                    ).contiguous(), None
                try:
                    out = large_head_attention(query, key, value, *intervals, scale).contiguous()
                    LARGE_HEAD_ENGAGED["calls"] += 1
                    return out, None
                except torch.cuda.OutOfMemoryError:
                    LARGE_HEAD_ENGAGED["fallback"] += 1
                except Exception as exc:
                    # Non-reentrant checkpointing ends a recompute by raising through the forward, and a
                    # CheckpointError is a forward / recompute mismatch: neither is a kernel failure.
                    if type(exc).__name__ in ("_StopRecomputationError", "CheckpointError"):
                        raise
                    LARGE_HEAD_ENGAGED["fallback"] += 1
                    _SELF_CHECK[(str(query.device), query.dtype)] = False
                    _warn_once(
                        f"Unsloth: head_dim 512 attention kernel failed ({exc}); using SDPA."
                    )
        return original(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout = dropout,
            scaling = scaling,
            is_causal = is_causal,
            **kwargs,
        )

    # Keep the wrapped router's sentinels (unsloth_zoo's gemma-4 sliding router checks its own), so a
    # second model load does not wrap this router again and recurse between the two.
    for name, value in vars(original).items() if hasattr(original, "__dict__") else ():
        if name.startswith(("_unsloth_", "__unsloth_")):
            setattr(_sdpa_large_head, name, value)
    _sdpa_large_head._unsloth_large_head = True
    _sdpa_large_head._unsloth_original = original
    return _sdpa_large_head


_PATCHED = [False]


def patch_large_head_attention(model = None):
    """Routes transformers' sdpa attention through the large head kernel when a call qualifies, else
    the previous sdpa; with a model, installs only if a module has head_dim > 256."""
    if not _enabled() or not torch.cuda.is_available():
        return False
    if _is_rocm_torch(torch) and not (_rocm_opted_in() and _rocm_allowlisted_device()):
        return False
    if model is not None:
        head_dims = (getattr(m, "head_dim", 0) for m in model.modules())
        if not any(isinstance(d, int) and d in _SUPPORTED_HEAD_DIMS for d in head_dims):
            return False
        # Forced float32 (zoo's Gemma-4 patch) runs attention in float32 on raw SDPA, never through
        # this router: installing would only self check and autotune fp16 at load for nothing.
        if getattr(model, "_unsloth_forced_float32", False) is True:
            return False
        # Compiled graphs only read the cached verdict, so check before any tracing.
        try:
            targets = set()
            for p in model.parameters():
                if not p.is_cuda:
                    continue
                # bnb 4-bit weights are packed into uint8 or a float quant storage dtype that can
                # differ from the compute dtype, which is on the quant state.
                quant_state = getattr(p, "quant_state", None)
                dtype = getattr(quant_state, "dtype", None) if quant_state is not None else p.dtype
                if dtype in (torch.float16, torch.bfloat16):
                    targets.add((p.device, dtype))
        except Exception:
            targets = set()
        passed = [_self_check(device, dtype) for device, dtype in targets]
        if passed and not any(passed):
            return False
    try:
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
        current = ALL_ATTENTION_FUNCTIONS["sdpa"]
    except Exception:
        return False
    if _PATCHED[0] or getattr(current, "_unsloth_large_head", False):
        return True
    # unsloth/utils/hf_packed_attention.py sends packed rows (packed_seq_lengths) past head dim 256 to
    # SDPA's efficient kernel over cu_seqlens. Sit beneath it whichever is installed first, so a packed
    # call takes the same route as when a packed trainer is built after the model load.
    packed = sys.modules.get("unsloth.utils.hf_packed_attention")
    packed_orig = getattr(packed, "_ORIG_SDPA", None)
    if isinstance(packed_orig, list) and packed_orig and packed_orig[0] is not None:
        packed_orig[0] = _make_router(packed_orig[0])
    else:
        # Direct assignment: register() does not update the global mapping layers read.
        ALL_ATTENTION_FUNCTIONS["sdpa"] = _make_router(current)
    _PATCHED[0] = True
    return True
