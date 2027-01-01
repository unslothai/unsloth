# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

import math

import torch
import triton
import triton.language as tl

try:
    from ..out_of_memory import is_out_of_memory
except ImportError:  # loaded by its path, without the package

    def is_out_of_memory(error):
        return isinstance(error, torch.cuda.OutOfMemoryError)


__all__ = ["sym_gram", "newton_schulz_sym", "gram_newton_schulz_sym", "GramPartial"]


class GramPartial(RuntimeError):
    """A Gram-space block after the first failed; box holds the iterate after steps_done steps."""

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
    # 64-bit offsets: rows x stride can pass 2**31.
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
        # A rounded B R diagonal tile is not symmetric, and P R P amplifies that.
        acc = tl.where(i == j, 0.5 * (acc + tl.trans(acc)), acc)
    out = acc.to(C.dtype.element_ty)
    cb = C + b.to(tl.int64) * scb
    mask = (rm[:, None] < M) & (rn[None, :] < M)
    tl.store(cb + rm[:, None] * scm + rn[None, :] * scn, out, mask = mask)
    if i != j:
        tl.store(cb + rn[None, :] * scm + rm[:, None] * scn, out, mask = mask)


_PAIRS = {}


def _pairs_for(M, device):
    """Ordered by j then i, so one table serves every BM."""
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
    """W: X @ W^T, only for a symmetric product. scale (B,): per-matrix factor, only without Y."""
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
    # A cold autotune that raises keeps its tensor arguments.
    if getattr(_syrk, "nargs", None) is not None:
        _syrk.nargs = None


def newton_schulz_sym(box, ns_coefficients, ns_steps):
    """Takes the stack out of box: keep no copy. A first-iteration failure puts it back."""
    a, b, c = ns_coefficients
    X = box.pop()
    try:
        Y = X.contiguous()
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


# Keeps small float16 entries from being subnormal.
_GRAM_SCALE = 512.0
# Headroom caps the scaled iterate's norm so float16 cannot overflow.
_KAPPA_LOG2_MAX = 100
_KAPPA_HEADROOM = 64.0
_KAPPA_SATURATION = 1.25  # spectral norm bound once a singular value saturates


def _unscale(Y, kappa, dtype):
    scale = ((1.0 / _GRAM_SCALE) / kappa).to(torch.float32)
    if scale.dim() == 0:
        scale = scale.reshape(1)  # 0-dim would not promote the float16 operand
    return torch.mul(Y, scale, out = torch.empty(Y.shape, dtype = dtype, device = Y.device))


def _kappa(X, growth = 1.0):
    """growth: the iteration's gain on a tiny singular value."""
    dims = (-2, -1)
    acc = torch.float64 if X.dtype == torch.float64 else torch.float32
    norm = torch.linalg.vector_norm(X, dim = dims, keepdim = True, dtype = acc)
    if acc == torch.float32:
        # Squares of tiny entries flush to zero in float32.
        amax = torch.linalg.vector_norm(X, ord = float("inf"), dim = dims, keepdim = True, dtype = acc)
        norm = torch.where(amax >= 2.0**-50, norm, amax * math.sqrt(X.size(-2) * X.size(-1)))
    norm = norm.clamp(min = 2.0**-_KAPPA_LOG2_MAX)
    peak = torch.clamp(norm * growth, max = _KAPPA_SATURATION)
    log2 = torch.minimum(
        torch.round(-torch.log2(norm)), torch.floor(torch.log2(_KAPPA_HEADROOM / peak))
    )
    return torch.exp2(log2.clamp(min = 0, max = _KAPPA_LOG2_MAX)).float()


_GRAM_SQ_SCALE = 256.0


def gram_newton_schulz_sym(
    box,
    ns_coefficients,
    blocks,
    inner = torch.float16,
):
    """Per step, P = a I + b R + c R^2: Q <- P Q, R <- P R P; per block, Y <- Q Y. Needs m <= n."""
    a, b, c = ns_coefficients
    X = box.pop()
    dtype = X.dtype
    try:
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
                    R = None
                    R = sym_gram(B, T, alpha = 1 / _GRAM_SQ_SCALE, beta = a, W = T)  # P R P
                    T = None
                if Q is None:
                    Q = B
                    Q.diagonal(dim1 = -2, dim2 = -1).add_(a * _GRAM_SQ_SCALE)
                else:
                    Q = sym_gram(B, Q, alpha = 1 / _GRAM_SQ_SCALE, beta = a, W = Q)  # P Q = a Q + B Q
                B = None
            R = None
            # alpha unscales Q in float32, before the float16 store.
            Y = torch.baddbmm(Y, Q, Y, beta = 0, alpha = 1 / _GRAM_SQ_SCALE)
            Q = None
            first = False
            done += steps
    except Exception as exc:
        failure = (is_out_of_memory(exc), repr(exc))
    else:
        return _unscale(Y, kappa, dtype)
    # Outside the handler: its traceback would hold the operands.
    R = B = T = Q = None
    _drop_tuner_args()
    box.append(Y.to(dtype).mul_((1.0 / _GRAM_SCALE) / kappa))
    del Y
    oom, message = failure
    if not first:
        raise GramPartial(message, done, oom)
    raise torch.cuda.OutOfMemoryError(message) if oom else RuntimeError(message)
