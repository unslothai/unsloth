# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Symmetric Gram for Muon's Newton-Schulz: X X^T and b A + c A A on upper-triangle tiles, mirrored (about half the
multiply-adds of cuBLAS). Callers gate it via muon._use_half_gram."""

import math

import torch
import triton
import triton.language as tl

__all__ = ["sym_gram", "newton_schulz_sym", "gram_newton_schulz_sym", "GramPartial"]


class GramPartial(RuntimeError):
    """A Gram-space block failed after the first one (out of memory, most likely): the iterate after steps_done
    steps was handed back in the box, so the caller finishes the rest on the direct path."""

    def __init__(self, message, steps_done, oom):
        super().__init__(message)
        self.steps_done = steps_done
        self.oom = oom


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
    W,
    Y,
    C,
    S,
    PAIRS,
    M,
    K,
    NB,
    sxb,
    sxm,
    sxk,
    swb,
    swm,
    swk,
    syb,
    sym,
    syn,
    scb,
    scm,
    scn,
    alpha,
    beta,
    EPI: tl.constexpr,  # compile-time: alpha * X W^T + beta * Y when True, else alpha * X W^T
    SYM: tl.constexpr,  # compile-time: symmetrize diagonal tiles (X W^T with W != X is symmetric only exactly)
    HAS_S: tl.constexpr,  # compile-time: times a per-matrix float32 scale S[b] as well (Gram-space kappa)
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
    wb = W + b.to(tl.int64) * swb
    acc = tl.zeros((BM, BM), dtype = tl.float32)
    for k0 in range(0, tl.cdiv(K, BK)):
        kk = k0 * BK + rk
        a = tl.load(
            xb + rm[:, None] * sxm + kk[None, :] * sxk,
            mask = (rm[:, None] < M) & (kk[None, :] < K),
            other = 0.0,
        )
        c = tl.load(
            wb + rn[:, None] * swm + kk[None, :] * swk,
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
    else:
        acc = alpha * acc
    if HAS_S:
        acc = acc * tl.load(S + b)
    if SYM:
        # Off-diagonal tiles are mirrored; a diagonal tile of a rounded B R product is not symmetric, and the
        # Gram recurrence (P R P) amplifies that asymmetry.
        acc = tl.where(i == j, 0.5 * (acc + tl.trans(acc)), acc)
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
    W = None,
    scale = None,
):
    """X: (B, M, K) CUDA -> alpha * X @ X^T (B, M, M); with Y (B, M, M): alpha * X X^T + beta * Y. Launched on X's device.
    W (B, M, K): X @ W^T instead of X @ X^T, only for a symmetric product (X and W^T commuting symmetric matrices).
    scale (B,) float32: every matrix of the result times its own factor too (only without Y)."""
    nb, M, K = X.shape
    if W is None:
        W = X
    with torch.cuda.device(X.device):
        C = torch.empty((nb, M, M), dtype = X.dtype, device = X.device)
        Yt = Y if Y is not None else C

        def grid(meta):
            tiles = triton.cdiv(M, meta["BM"])
            return (tiles * (tiles + 1) // 2, nb)

        _syrk[grid](
            X,
            W,
            Yt,
            C,
            scale if scale is not None else C,
            _pairs_for(M, X.device),
            M,
            K,
            nb,
            X.stride(0),
            X.stride(1),
            X.stride(2),
            W.stride(0),
            W.stride(1),
            W.stride(2),
            Yt.stride(0),
            Yt.stride(1),
            Yt.stride(2),
            C.stride(0),
            C.stride(1),
            C.stride(2),
            alpha,
            beta,
            EPI = Y is not None,
            SYM = W is not X,
            HAS_S = scale is not None,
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


# The float16 stack is held times this power of two (exact), so entries far below the largest stay out of float16's
# subnormal range; the m x n products stay below ~50x of it (Q's gain over a block times the stack's spectral norm).
_GRAM_SCALE = 512.0
# A matrix of the stack with a norm far below 1 (a near-zero momentum: its norm was under Muon's eps, so normalizing
# clamped) would sit in float16's subnormals or flush to zero. Each matrix is scaled by its own power of two kappa
# (exact) to norm ~1 in float16, each R = Y Y^T is scaled back by 1 / kappa^2 in the Gram kernel's epilogue (its float16 rounding then drops only
# the cross terms such a matrix's iteration does not see: the iteration is linear there), and the result by
# 1 / kappa. Normalized matrices (norm within a factor 1.41 of 1) get kappa = 1 exactly: unchanged.
# Below norm 1 the iteration grows a matrix by up to |a| per step until its singular values saturate near 1, so kappa
# is capped to keep the scaled iterate's spectral norm (which bounds every entry) under _GRAM_SCALE * _KAPPA_HEADROOM:
# a single-entry 1e-3 matrix lifted to norm 1 would otherwise reach 512 * 487 in float16 and overflow.
# Entries below ~6e-11 of a matrix's norm flush to zero in float16 (bounded loss); per-row scaling breaks Gram symmetry.
_KAPPA_LOG2_MAX = 100
_KAPPA_HEADROOM = 64.0
_KAPPA_SATURATION = 1.25  # bound on the iterate's spectral norm once a singular value has saturated


def _unscale(Y, kappa, dtype):
    """Y.to(dtype) * (1 / _GRAM_SCALE) / kappa in one pass, bit for bit. The scale is a float32 tensor, so the product
    is formed in float32 (exact: a power of two, far from float32's limits) and rounded once to dtype. A Python float
    scale would keep the multiply in float16, where results below 2^-14 lose bits to subnormals."""
    scale = ((1.0 / _GRAM_SCALE) / kappa).to(torch.float32)
    if scale.dim() == 0:
        scale = scale.reshape(1)  # a 0-dim tensor would not promote the float16 operand
    return torch.mul(Y, scale, out = torch.empty(Y.shape, dtype = dtype, device = Y.device))


def _kappa(X, growth = 1.0):
    """(B, 1, 1) float32 powers of two, 1 for a normalized matrix, up to 2^_KAPPA_LOG2_MAX for a near-zero one.
    growth: the iteration's gain on a tiny singular value (|a| ** steps)."""
    dims = (-2, -1)
    acc = torch.float64 if X.dtype == torch.float64 else torch.float32
    norm = torch.linalg.vector_norm(X, dim = dims, keepdim = True, dtype = acc)
    if acc == torch.float32:
        # Squares of entries below ~1e-19 flush to zero in float32. With the largest entry under 2^-50 take the upper
        # bound amax * sqrt(m n) instead: kappa can only come out smaller (no overflow), and a read-only pass is cheaper
        # than a rescaled copy.
        amax = torch.linalg.vector_norm(X, ord = float("inf"), dim = dims, keepdim = True, dtype = acc)
        norm = torch.where(amax >= 2.0**-50, norm, amax * math.sqrt(X.size(-2) * X.size(-1)))
    norm = norm.clamp(min = 2.0**-_KAPPA_LOG2_MAX)
    peak = torch.clamp(norm * growth, max = _KAPPA_SATURATION)
    log2 = torch.minimum(
        torch.round(-torch.log2(norm)), torch.floor(torch.log2(_KAPPA_HEADROOM / peak))
    )
    return torch.exp2(log2.clamp(min = 0, max = _KAPPA_LOG2_MAX)).float()


# The m x m matrices (R, B, T, Q) are held times this power of two, so their small cross terms stay out of float16's
# subnormal range; the largest (Q, gain <= ~41 over even a 3-step block) stays below 41 * 256 ~ 10.5k.
_GRAM_SQ_SCALE = 256.0


def gram_newton_schulz_sym(
    box,
    ns_coefficients,
    blocks,
    inner = torch.float16,
):
    """Gram-space Newton-Schulz: with R = Y Y^T every step's polynomial P = a I + b R + c R^2 acts on the left, so a
    block of k steps runs on m x m matrices (Q <- P Q, R <- P R P: symmetric and commuting, so every product takes
    the half-Gram tiles) and touches the m x n stack only twice (R = Y Y^T, then Y <- Q Y). Takes the stack (B, m, n),
    m <= n, out of box and returns it in its dtype. `inner` float16: 3 more mantissa bits than bfloat16 keep R's
    roundoff from growing ~a^2 per step; each block restarts from the new Y. The input stays intact until both kernel
    specializations compiled and tuned (first Gram and first epilogue); a failure there hands it back, as does any
    failure (out of memory, a later specialization failing to compile) anywhere in the first block. A failure in a
    later block hands back the iterate of the blocks done and raises GramPartial: each block restarts from Y, so the
    direct iteration can finish the remaining steps."""
    a, b, c = ns_coefficients
    X = box.pop()
    dtype = X.dtype
    try:
        # Row-major like newton_schulz_sym: a tall (transposed) input would otherwise tune and compile the first
        # Gram on a column-major layout and the later blocks on another, after the input is gone.
        # Scaled before the cast: X's small entries reach float16 intact.
        Y = torch.empty(X.shape, dtype = inner, device = X.device)
        kappa = _kappa(X, max(abs(a), 1.0) ** sum(blocks))
        torch.mul(X, kappa * _GRAM_SCALE, out = Y)
        inv_kappa2 = ((1.0 / kappa) ** 2).reshape(-1).contiguous()
    except BaseException:
        box.append(X)
        raise
    if not blocks:
        del Y
        return X
    try:
        R = sym_gram(Y, alpha = _GRAM_SQ_SCALE / _GRAM_SCALE**2, scale = inv_kappa2)
        B = sym_gram(R, R, alpha = c / _GRAM_SQ_SCALE, beta = b)
    except BaseException:
        _drop_tuner_args()
        box.append(X)
        raise
    del X
    T = Q = None
    first = True
    done = 0
    try:
        for index, steps in enumerate(blocks):
            for step in range(steps):
                if index or step:
                    if step == 0:
                        R = sym_gram(Y, alpha = _GRAM_SQ_SCALE / _GRAM_SCALE**2, scale = inv_kappa2)
                    B = sym_gram(R, R, alpha = c / _GRAM_SQ_SCALE, beta = b)
                if step + 1 < steps:
                    T = sym_gram(B, R, alpha = 1 / _GRAM_SQ_SCALE, beta = a, W = R)  # P R = a R + B R
                    R = None  # one square buffer fewer at the peak
                    R = sym_gram(B, T, alpha = 1 / _GRAM_SQ_SCALE, beta = a, W = T)  # P R P
                    T = None
                if Q is None:
                    Q = B
                    Q.diagonal(dim1 = -2, dim2 = -1).add_(a * _GRAM_SQ_SCALE)
                else:
                    Q = sym_gram(B, Q, alpha = 1 / _GRAM_SQ_SCALE, beta = a, W = Q)  # P Q = a Q + B Q
                B = None
            R = None
            # beta = 0 ignores the input; alpha unscales Q in the float32 epilogue, before the float16 store.
            Y = torch.baddbmm(Y, Q, Y, beta = 0, alpha = 1 / _GRAM_SQ_SCALE)
            Q = None
            first = False
            done += steps
    except Exception as exc:
        # Out of memory, or a later specialization (the two-operand product) failing to compile or launch.
        failure = (isinstance(exc, torch.cuda.OutOfMemoryError), repr(exc))
    else:
        return _unscale(Y, kappa, dtype)
    # Out of the handler, so its traceback no longer holds the failed products' operands. In the first block Y is still
    # the input: hand it back (exact from the scaled float16 copy down to ~1e-7 of the normalized stack) so
    # the caller falls back to the direct iteration.
    # A later block: Y is the iterate after `done` steps (a block replaces Y only when it completes).
    R = B = T = Q = None
    _drop_tuner_args()
    box.append(Y.to(dtype).mul_((1.0 / _GRAM_SCALE) / kappa))
    del Y
    oom, message = failure
    if not first:
        raise GramPartial(message, done, oom)
    raise torch.cuda.OutOfMemoryError(message) if oom else RuntimeError(message)
