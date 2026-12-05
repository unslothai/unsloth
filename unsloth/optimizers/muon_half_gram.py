# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Symmetric ("half") Gram for Muon's Newton-Schulz: X X^T and b A + c A A computed on the upper triangle of output
tiles only and mirrored, so about half the multiply-adds of the cuBLAS bmm / baddbmm path. Used by optimizers/muon.py
only where it measured faster (see muon._HALF_GRAM_MIN_ROWS); error vs an fp64 oracle matches cuBLAS."""

import torch
import triton
import triton.language as tl

__all__ = ["sym_gram", "newton_schulz_sym"]

_CONFIGS = [
    triton.Config({"BM": bm, "BK": bk}, num_warps = w, num_stages = s)
    for bm, bk, w, s in (
        (128, 64, 8, 3),
        (128, 32, 4, 4),
        (64, 64, 4, 4),
        (128, 64, 4, 4),
        (64, 32, 4, 5),
    )
]


@triton.autotune(_CONFIGS, key = ["M", "K"])
@triton.jit
def _syrk(
    X,
    Y,
    C,
    PAIRS,
    M,
    K,
    sxb,
    sxm,
    sxk,
    syb,
    sym,
    syn,
    scb,
    scm,
    scn,
    alpha,
    beta,
    EPI: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    t = tl.program_id(0)
    b = tl.program_id(1)
    i = tl.load(PAIRS + 2 * t)
    j = tl.load(PAIRS + 2 * t + 1)
    if (i + 1) * BM > M + BM - 1 or (j + 1) * BM > M + BM - 1:
        return
    rm = i * BM + tl.arange(0, BM)
    rn = j * BM + tl.arange(0, BM)
    rk = tl.arange(0, BK)
    xb = X + b.to(tl.int64) * sxb
    acc = tl.zeros((BM, BM), dtype = tl.float32)
    for k0 in range(0, tl.cdiv(K, BK)):
        kk = k0 * BK + rk
        a = tl.load(
            xb + rm[:, None] * sxm + kk[None, :] * sxk,
            mask = (rm[:, None] < M) & (kk[None, :] < K),
            other = 0.0,
        )
        c = tl.load(
            xb + rn[:, None] * sxm + kk[None, :] * sxk,
            mask = (rn[:, None] < M) & (kk[None, :] < K),
            other = 0.0,
        )
        acc = tl.dot(a, tl.trans(c), acc)
    if EPI:
        yb = Y + b.to(tl.int64) * syb
        y = tl.load(
            yb + rm[:, None] * sym + rn[None, :] * syn,
            mask = (rm[:, None] < M) & (rn[None, :] < M),
            other = 0.0,
        )
        acc = alpha * acc + beta * y.to(tl.float32)
    out = acc.to(C.dtype.element_ty)
    cb = C + b.to(tl.int64) * scb
    mask = (rm[:, None] < M) & (rn[None, :] < M)
    tl.store(cb + rm[:, None] * scm + rn[None, :] * scn, out, mask = mask)
    if i != j:
        tl.store(cb + rn[None, :] * scm + rm[:, None] * scn, out, mask = mask)


def sym_gram(
    X,
    Y = None,
    alpha = 1.0,
    beta = 0.0,
):
    """X: (B, M, K) -> X @ X^T (B, M, M); with Y: alpha * X X^T + beta * Y."""
    Bn, M, K = X.shape
    C = torch.empty((Bn, M, M), dtype = X.dtype, device = X.device)

    def grid(meta):
        t = triton.cdiv(M, meta["BM"])
        return (t * (t + 1) // 2, Bn)

    Yt = Y if Y is not None else C
    _syrk[grid](
        X,
        Yt,
        C,
        _pairs_for(M, X.device),
        M,
        K,
        X.stride(0),
        X.stride(1),
        X.stride(2),
        Yt.stride(0),
        Yt.stride(1),
        Yt.stride(2),
        C.stride(0),
        C.stride(1),
        C.stride(2),
        alpha,
        beta,
        EPI = Y is not None,
    )
    return C


_PF = {}


def _pairs_for(M, device):
    # one table valid for every BM in CONFIGS: enumerate with the largest tile count (BM=64) in an order where the
    # first t(t+1)/2 entries are exactly the pairs for any coarser tiling (i <= j < t sorted by j then i).
    key = (M, str(device))
    if key not in _PF:
        T = triton.cdiv(M, 64)
        p = []
        for j in range(T):
            for i in range(j + 1):
                p.append((i, j))
        _PF[key] = torch.tensor(p, dtype = torch.int32, device = device).flatten()
    return _PF[key]


def newton_schulz_sym(Y, ns_coefficients, ns_steps):
    """Newton-Schulz on a normalized wide stack Y (B, m, n), m <= n, bfloat16: same iteration as the cuBLAS path."""
    a, b, c = ns_coefficients
    Y = Y.contiguous()
    for _ in range(ns_steps):
        A = sym_gram(Y)
        B = sym_gram(A, A, alpha = c, beta = b)
        del A
        Y = torch.baddbmm(Y, B, Y, beta = a)
        del B
    return Y
