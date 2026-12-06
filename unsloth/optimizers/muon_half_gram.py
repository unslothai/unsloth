# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Symmetric Gram for Muon's Newton-Schulz: X X^T and b A + c A A on upper-triangle tiles, mirrored (about half the
multiply-adds of cuBLAS). Callers gate it via muon._use_half_gram."""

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


# Tuned per (rows, columns, batch, epilogue): a choice for one Gram is never reused for another.
@triton.autotune(_CONFIGS, key = ["M", "K", "NB", "EPI"])
@triton.jit
def _syrk(
    X,
    Y,
    C,
    PAIRS,
    M,
    K,
    NB,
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
    EPI: tl.constexpr,  # compile-time: adds beta * Y to alpha * X X^T when True
    BM: tl.constexpr,  # output tile side (autotuned), also the row block of X
    BK: tl.constexpr,  # reduction block along the columns of X (autotuned)
):
    t = tl.program_id(0)
    b = tl.program_id(1)
    i = tl.load(PAIRS + 2 * t)
    j = tl.load(PAIRS + 2 * t + 1)
    # 64-bit offsets: rows x stride can pass 2**31 on large matrices.
    rm = (i * BM + tl.arange(0, BM)).to(tl.int64)
    rn = (j * BM + tl.arange(0, BM)).to(tl.int64)
    rk = tl.arange(0, BK).to(tl.int64)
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


_PAIRS = {}


def _pairs_for(M, device):
    """Upper-triangle tile pairs (i <= j), ordered by j then i over 64-row tiles: the first t (t + 1) / 2 entries
    are exactly the pairs of any coarser tiling with t tiles, so one table serves every BM in _CONFIGS."""
    key = (M, str(device))
    table = _PAIRS.get(key)
    if table is None:
        tiles = triton.cdiv(M, 64)
        pairs = [(i, j) for j in range(tiles) for i in range(j + 1)]
        table = _PAIRS[key] = torch.tensor(pairs, dtype = torch.int32, device = device).flatten()
    return table


def sym_gram(
    X,
    Y = None,
    alpha = 1.0,
    beta = 0.0,
):
    """X: (B, M, K) CUDA -> X @ X^T (B, M, M); with Y (B, M, M): alpha * X X^T + beta * Y. Launched on X's device."""
    nb, M, K = X.shape
    with torch.cuda.device(X.device):
        C = torch.empty((nb, M, M), dtype = X.dtype, device = X.device)
        Yt = Y if Y is not None else C

        def grid(meta):
            tiles = triton.cdiv(M, meta["BM"])
            return (tiles * (tiles + 1) // 2, nb)

        _syrk[grid](
            X,
            Yt,
            C,
            _pairs_for(M, X.device),
            M,
            K,
            nb,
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
            enable_fp_fusion = True,
        )
    return C


def _drop_tuner_args():
    # A cold autotune that raises keeps its tensor arguments (the stack and its Gram) on the autotuner.
    if getattr(_syrk, "nargs", None) is not None:
        _syrk.nargs = None


def newton_schulz_sym(box, ns_coefficients, ns_steps):
    """Takes the stack out of box (caller keeps no copy). Y is unchanged until the end of the first iteration,
    where both specializations (Gram, Gram with epilogue) compile and tune; a failure there puts it back."""
    a, b, c = ns_coefficients
    X = box.pop()
    try:
        Y = X.contiguous()  # a tall (transposed) input is copied here: out of memory hands X back
    except BaseException:
        box.append(X)
        raise
    del X
    if ns_steps <= 0:
        return Y
    try:
        A = sym_gram(Y)
        B = sym_gram(A, A, alpha = c, beta = b)
    except BaseException:
        _drop_tuner_args()
        box.append(Y)
        raise
    del A
    for step in range(ns_steps):
        if step:
            A = sym_gram(Y)
            B = sym_gram(A, A, alpha = c, beta = b)
            del A
        Y = torch.baddbmm(Y, B, Y, beta = a)
        del B
    return Y
