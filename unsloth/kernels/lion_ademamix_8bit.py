# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Triton Lion and AdEMAMix steps for Unsloth's bitsandbytes stand-in (unsloth/bnb_shim), bit-identical
to bitsandbytes' CUDA kernels on NVIDIA: blockwise 8-bit state (kOptimizerStatic8bit1StateBlockwise
for Lion, kOptimizerStatic8bit2StateBlockwise for AdEMAMix) and 32-bit state (kOptimizer32bit1State,
kOptimizer32bit2State), float32 / bfloat16 / float16 weights.

The fast-math PTX helpers, the code search and the launcher are the 8-bit Adam ones
(adam8bit_blockwise.py); the op order and where nvcc contracted a * b + c into fma follow the SASS
of bitsandbytes 0.50.2 per kernel (the same for the three weight dtypes unless noted).

Lion (one state m, p rounded to the weight dtype after each line):
    p  = p * (1 - lr * weight_decay)                     (only when weight_decay > 0)
    u  = sign(beta1 * m + (1 - beta1) * g)               (sign(NaN) = 0)
    p  = p - lr * u
    m  = beta2 * m + (1 - beta2) * g
8-bit: lr * u is rounded to the weight dtype first and nothing is skipped for a non-finite gradient;
32-bit: the scaled gradient is rounded to the weight dtype first (bitsandbytes stores it back), and
for float32 weights with weight decay the first two lines are one fma below sm_100 (_fused_decay).

AdEMAMix (fast and slow first moments m1 / m2 stacked in state1, nu in state2):
    m1 = beta1 * m1 + (1 - beta1) * g
    m2 = beta3 * m2 + (1 - beta3) * g
    nu = beta2 * nu + (1 - beta2) * g * g
    p  = p - lr * (m1 / (1 - beta1**t) + alpha * m2) / (sqrt(nu) / sqrt(1 - beta2**t) + eps)
    p  = p * (1 - lr * weight_decay)                     (only when weight_decay > 0)
8-bit AdEMAMix skips elements with a non-finite gradient as 8-bit Adam does. m2's codes follow
m1's in state1 ([2, *shape]) and its per-block absmax follows m1's in absmax1 ([2, blocks]).
bitsandbytes reads and writes m2's absmax at absmax1[(n + 256 * b) // 256], which is absmax1[1, b]
only when n is a multiple of 256; otherwise every m2 absmax lands one slot early, so the last m1
block and the first m2 block share one slot (thread blocks race on it; with a single block m1 and
m2 share one scale). These kernels keep absmax1[1, b]: the same bits as bitsandbytes when
n % 256 == 0, a well-defined state for other sizes.

Scalars are Python numbers (bitsandbytes' contract); no CUDA graph capture variant."""

import torch
import triton
import triton.language as tl

from .adam8bit_blockwise import (
    _EXACT,
    _ROWS,
    _S2_PRODUCT_FMA,
    Adam8bitUnsupported,
    Adam8bitUsageError,
    BLOCKSIZE,
    _add,
    _div,
    _fma,
    _mul,
    _pow,
    _quantize,
    _run,
    _sqrt,
)
from .triton_launch import tag_compile_cache

__all__ = [
    "lion_8bit_blockwise_step",
    "lion_32bit_step",
    "ademamix_8bit_blockwise_step",
    "ademamix_32bit_step",
    "compiled_safe_lion_8bit_step",
    "compiled_safe_lion_32bit_step",
    "compiled_safe_ademamix_8bit_step",
    "compiled_safe_ademamix_32bit_step",
]

_ELEMS_32 = 1024  # elements per program, 32-bit state


@triton.jit
def _rcp(x, EXACT: tl.constexpr):  # EXACT: bnb-exact PTX rounding
    # fast-math x / c with c uniform: nvcc hoists rcp.approx(c) and multiplies
    if EXACT:
        return tl.inline_asm_elementwise(
            "rcp.approx.ftz.f32 $0, $1;", "=r,r", [x], dtype = tl.float32, is_pure = True, pack = 1
        )
    else:
        return 1.0 / x


@triton.jit
def _absmax(s):
    # fmaxf(-FLT_MAX, |s|) per element, then a max over the block: NaN never wins
    return tl.max(tl.where(s == s, tl.abs(s), -3.4028234663852886e38), axis = 1)


@triton.jit
def _signed_codes(Q1, s, new, EXACT: tl.constexpr):
    q = _quantize(Q1, _div(s, new[:, None], EXACT), True, EXACT)
    # Keep the moment's sign (bitsandbytes nudges the code one step towards it).
    code_neg = tl.load(Q1 + q).to(tl.int32, bitcast = True) < 0
    s_neg = s.to(tl.int32, bitcast = True) < 0
    q = tl.where(code_neg != s_neg, tl.where(s > 0.0, q + 1, q - 1), q)
    return (q & 255).to(tl.uint8)


@triton.jit
def _sign(u):
    # (0 < u) - (u < 0) as float: NaN gives 0
    return (u > 0.0).to(tl.float32) - (u < 0.0).to(tl.float32)


# n only bounds masks: one compiled variant per (weight dtype, weight decay on / off).
@triton.jit(do_not_specialize = ["N", "N_BLOCKS"])
def _lion8bit_blockwise_kernel(
    P,
    G,
    S1,
    Q1,
    A1,
    N,
    N_BLOCKS,
    LR,
    BETA1,
    BETA2,
    WEIGHT_DECAY,
    GNORM_SCALE,
    HAS_DECAY: tl.constexpr,  # weight_decay > 0: bitsandbytes skips the decay multiply at 0
    ROWS: tl.constexpr,  # 256-element blocks per program
    BLOCK: tl.constexpr,  # 256: one absmax per block
    EXACT: tl.constexpr,  # PTX fast-math ops (NVIDIA) vs IEEE (ROCm, interpreter): per process
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    offs = rows[:, None] * BLOCK + tl.arange(0, BLOCK)[None, :]
    valid = offs < N
    row_valid = rows < N_BLOCKS
    one = tl.full((ROWS, 1), 1.0, tl.float32)
    lr = LR + tl.zeros((ROWS, 1), tl.float32)
    beta1 = BETA1 + tl.zeros((ROWS, 1), tl.float32)
    beta2 = BETA2 + tl.zeros((ROWS, 1), tl.float32)
    # Padding as bitsandbytes' block loads: gradient and weight 0, code 128.
    g = tl.load(G + offs, valid, 0.0).to(tl.float32)
    c1 = tl.load(S1 + offs, valid, 128).to(tl.int32)
    p_in = tl.load(P + offs, valid, 0.0)
    g = _mul(g, GNORM_SCALE + tl.zeros(g.shape, tl.float32), EXACT)
    a1 = tl.load(A1 + rows, row_valid, 0.0)[:, None]
    s1 = _mul(tl.load(Q1 + c1), a1, EXACT)
    p = p_in
    if HAS_DECAY:
        decay = _fma(-lr, WEIGHT_DECAY + tl.zeros((ROWS, 1), tl.float32), one, EXACT)
        p = _mul(decay, p.to(tl.float32), EXACT).to(p_in.dtype)
    u = _sign(_fma(_add(one, -beta1, EXACT), g, _mul(s1, beta1, EXACT), EXACT))
    upd = _mul(u, lr, EXACT).to(p_in.dtype)  # bitsandbytes keeps lr * sign in the gradient buffer
    s1 = _fma(_add(one, -beta2, EXACT), g, _mul(s1, beta2, EXACT), EXACT)
    new1 = _absmax(s1)
    tl.store(A1 + rows, new1, row_valid)
    p = _add(p.to(tl.float32), -upd.to(tl.float32), EXACT).to(p_in.dtype)
    tl.store(P + offs, p, valid)
    tl.store(S1 + offs, _signed_codes(Q1, s1, new1, EXACT), valid)


@triton.jit(do_not_specialize = ["N"])
def _lion32bit_kernel(
    P,
    G,
    S1,
    N,
    LR,
    BETA1,
    BETA2,
    WEIGHT_DECAY,
    GNORM_SCALE,
    HAS_DECAY: tl.constexpr,
    FUSED_DECAY: tl.constexpr,  # float32 weights: p * decay - lr * sign as one fma (see _fused_decay)
    BLOCK: tl.constexpr,  # elements per program
    EXACT: tl.constexpr,  # bnb-exact PTX rounding
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = offs < N
    one = tl.full((BLOCK,), 1.0, tl.float32)
    lr = LR + tl.zeros((BLOCK,), tl.float32)
    beta1 = BETA1 + tl.zeros((BLOCK,), tl.float32)
    beta2 = BETA2 + tl.zeros((BLOCK,), tl.float32)
    g_in = tl.load(G + offs, valid, 0.0)
    # bitsandbytes stores gnorm_scale * g back into the gradient's dtype
    g = _mul(g_in.to(tl.float32), GNORM_SCALE + tl.zeros((BLOCK,), tl.float32), EXACT)
    g = g.to(g_in.dtype).to(tl.float32)
    s1 = tl.load(S1 + offs, valid, 0.0)
    p_in = tl.load(P + offs, valid, 0.0)
    u = _sign(_fma(s1, beta1, _mul(_add(one, -beta1, EXACT), g, EXACT), EXACT))
    upd = _mul(u, lr, EXACT)
    p = p_in
    if HAS_DECAY:
        decay = _fma(-lr, WEIGHT_DECAY + tl.zeros((BLOCK,), tl.float32), one, EXACT)
        if FUSED_DECAY:
            p = _fma(decay, p.to(tl.float32), -upd, EXACT).to(p_in.dtype)
        else:
            p = _mul(decay, p.to(tl.float32), EXACT).to(p_in.dtype)
            p = _add(p.to(tl.float32), -upd, EXACT).to(p_in.dtype)
    else:
        p = _add(p.to(tl.float32), -upd, EXACT).to(p_in.dtype)
    s1 = _fma(s1, beta2, _mul(_add(one, -beta2, EXACT), g, EXACT), EXACT)
    tl.store(P + offs, p, valid)
    tl.store(S1 + offs, s1, valid)


@triton.jit
def _ademamix_scalars(STEP, BETA1, BETA2, shape, EXACT: tl.constexpr):
    one = tl.full(shape, 1.0, tl.float32)
    step = STEP.to(tl.float32) + tl.zeros(shape, tl.float32)
    beta1 = BETA1 + tl.zeros(shape, tl.float32)
    beta2 = BETA2 + tl.zeros(shape, tl.float32)
    correction1 = _add(one, -_pow(beta1, step, EXACT), EXACT)
    correction2 = _sqrt(_add(one, -_pow(beta2, step, EXACT), EXACT), EXACT)
    return _rcp(correction1, EXACT), _rcp(correction2, EXACT)


@triton.jit
def _ademamix_p(p_in, s1, s2, s3, rc1, rc2, lr, ALPHA, EPS, decay, HAS_DECAY: tl.constexpr,
                EXACT: tl.constexpr):  # fmt: skip
    # p - lr * (m1 / c1 + alpha * m2) / (sqrt(nu) / c2 + eps), then the decay; dtype roundings
    num = _fma(s3, ALPHA + tl.zeros(s3.shape, tl.float32), _mul(s1, rc1, EXACT), EXACT)
    den = _fma(_sqrt(s2, EXACT), rc2, EPS + tl.zeros(s2.shape, tl.float32), EXACT)
    p = _fma(-_div(num, den, EXACT), lr, p_in.to(tl.float32), EXACT).to(p_in.dtype)
    if HAS_DECAY:
        p = _mul(decay, p.to(tl.float32), EXACT).to(p_in.dtype)
    return p


@triton.jit(do_not_specialize = ["N", "N_BLOCKS", "STEP"])
def _ademamix8bit_blockwise_kernel(
    P,
    G,
    S1,  # uint8 [2, N]: m1 codes, then m2 codes
    S2,
    Q1,
    Q2,
    A1,  # float32 [2, N_BLOCKS]: m1 absmax, then m2 absmax
    A2,
    N,
    N_BLOCKS,
    STEP,
    LR,
    BETA1,
    BETA2,
    BETA3,
    ALPHA,
    EPS,
    WEIGHT_DECAY,
    GNORM_SCALE,
    HAS_DECAY: tl.constexpr,
    S2_PRODUCT_FMA: tl.constexpr,  # where nvcc contracted nu's update for this weight dtype
    ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
    EXACT: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    offs = rows[:, None] * BLOCK + tl.arange(0, BLOCK)[None, :]
    valid = offs < N
    row_valid = rows < N_BLOCKS
    rc1, rc2 = _ademamix_scalars(STEP, BETA1, BETA2, (ROWS, 1), EXACT)
    one = tl.full((ROWS, 1), 1.0, tl.float32)
    lr = LR + tl.zeros((ROWS, 1), tl.float32)
    beta1 = BETA1 + tl.zeros((ROWS, 1), tl.float32)
    beta2 = BETA2 + tl.zeros((ROWS, 1), tl.float32)
    beta3 = BETA3 + tl.zeros((ROWS, 1), tl.float32)
    decay = _fma(-lr, WEIGHT_DECAY + tl.zeros((ROWS, 1), tl.float32), one, EXACT)
    g = tl.load(G + offs, valid, 0.0).to(tl.float32)
    c1 = tl.load(S1 + offs, valid, 128).to(tl.int32)
    c2 = tl.load(S2 + offs, valid, 0).to(tl.int32)
    c3 = tl.load(S1 + N + offs, valid, 128).to(tl.int32)
    finite = (g == g) & (tl.abs(g) != float("inf"))
    g = _mul(g, GNORM_SCALE + tl.zeros(g.shape, tl.float32), EXACT)
    a1 = tl.load(A1 + rows, row_valid, 0.0)[:, None]
    a2 = tl.load(A2 + rows, row_valid, 0.0)[:, None]
    a3 = tl.load(A1 + N_BLOCKS + rows, row_valid, 0.0)[:, None]
    s2 = _mul(tl.load(Q2 + c2), a2, EXACT)
    w2g = _mul(_add(one, -beta2, EXACT), g, EXACT)
    if S2_PRODUCT_FMA:
        s2 = _fma(w2g, g, _mul(s2, beta2, EXACT), EXACT)
    else:
        s2 = _fma(s2, beta2, _mul(g, w2g, EXACT), EXACT)
    s1 = _mul(tl.load(Q1 + c1), a1, EXACT)
    s1 = _fma(_add(one, -beta1, EXACT), g, _mul(s1, beta1, EXACT), EXACT)
    s3 = _mul(tl.load(Q1 + c3), a3, EXACT)
    s3 = _fma(_add(one, -beta3, EXACT), g, _mul(s3, beta3, EXACT), EXACT)
    s1 = tl.where(finite, s1, 0.0)
    s2 = tl.where(finite, s2, 0.0)
    s3 = tl.where(finite, s3, 0.0)
    new1 = _absmax(s1)
    new2 = _absmax(s2)
    new3 = _absmax(s3)
    tl.store(A1 + rows, new1, row_valid)
    tl.store(A2 + rows, new2, row_valid)
    tl.store(A1 + N_BLOCKS + rows, new3, row_valid)
    p_in = tl.load(P + offs, valid, 0.0)
    p = _ademamix_p(p_in, s1, s2, s3, rc1, rc2, lr, ALPHA, EPS, decay, HAS_DECAY, EXACT)
    tl.store(P + offs, tl.where(finite, p, p_in), valid)
    tl.store(S1 + offs, _signed_codes(Q1, s1, new1, EXACT), valid)
    q2 = _quantize(Q2, _div(s2, new2[:, None], EXACT), False, EXACT)
    tl.store(S2 + offs, q2.to(tl.uint8), valid)
    tl.store(S1 + N + offs, _signed_codes(Q1, s3, new3, EXACT), valid)


@triton.jit(do_not_specialize = ["N", "STEP"])
def _ademamix32bit_kernel(
    P,
    G,
    S1,  # float32 [2, N]: m1, then m2
    S2,
    N,
    STEP,
    LR,
    BETA1,
    BETA2,
    BETA3,
    ALPHA,
    EPS,
    WEIGHT_DECAY,
    GNORM_SCALE,
    HAS_DECAY: tl.constexpr,
    BLOCK: tl.constexpr,
    EXACT: tl.constexpr,
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = offs < N
    rc1, rc2 = _ademamix_scalars(STEP, BETA1, BETA2, (BLOCK,), EXACT)
    one = tl.full((BLOCK,), 1.0, tl.float32)
    lr = LR + tl.zeros((BLOCK,), tl.float32)
    beta1 = BETA1 + tl.zeros((BLOCK,), tl.float32)
    beta2 = BETA2 + tl.zeros((BLOCK,), tl.float32)
    beta3 = BETA3 + tl.zeros((BLOCK,), tl.float32)
    decay = _fma(-lr, WEIGHT_DECAY + tl.zeros((BLOCK,), tl.float32), one, EXACT)
    g_in = tl.load(G + offs, valid, 0.0)
    g = _mul(g_in.to(tl.float32), GNORM_SCALE + tl.zeros((BLOCK,), tl.float32), EXACT)
    g = g.to(g_in.dtype).to(tl.float32)
    s1 = tl.load(S1 + offs, valid, 0.0)
    s3 = tl.load(S1 + N + offs, valid, 0.0)
    s2 = tl.load(S2 + offs, valid, 0.0)
    s1 = _fma(s1, beta1, _mul(_add(one, -beta1, EXACT), g, EXACT), EXACT)
    s3 = _fma(s3, beta3, _mul(_add(one, -beta3, EXACT), g, EXACT), EXACT)
    s2 = _fma(s2, beta2, _mul(g, _mul(_add(one, -beta2, EXACT), g, EXACT), EXACT), EXACT)
    p_in = tl.load(P + offs, valid, 0.0)
    p = _ademamix_p(p_in, s1, s2, s3, rc1, rc2, lr, ALPHA, EPS, decay, HAS_DECAY, EXACT)
    tl.store(P + offs, p, valid)
    tl.store(S1 + offs, s1, valid)
    tl.store(S1 + N + offs, s3, valid)
    tl.store(S2 + offs, s2, valid)


tag_compile_cache(__file__)


def _scalar(x, cast):
    # bitsandbytes takes Python numbers; a tensor is read once (not inside a captured graph)
    if torch.is_tensor(x):
        if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
            raise Adam8bitUsageError(
                "Unsloth: Lion / AdEMAMix steps take Python step / lr values; they cannot be "
                "recorded in a CUDA graph"
            )
        x = x.item()
    return cast(x)


def _check(name, p, g, states):
    """states: (tensor, dtype, numel) each operand must be."""
    device = p.device
    if any(t.device != device for t in (g, *(s for s, _, _ in states))):
        raise Adam8bitUsageError(
            f"Unsloth: {name} needs the weight, gradient and optimizer state on one device, "
            f"the weight is on {device}"
        )
    if p.dtype not in _S2_PRODUCT_FMA or g.dtype != p.dtype:
        raise Adam8bitUnsupported(
            f"Unsloth: {name} needs float32 / float16 / bfloat16 weights and gradients of the "
            f"same dtype, got weight {p.dtype} and gradient {g.dtype}"
        )
    if not (p.is_contiguous() and g.is_contiguous()) or g.numel() != p.numel():
        raise Adam8bitUnsupported(
            f"Unsloth: {name} needs contiguous weights and gradients of one size"
        )
    for t, dtype, numel in states:
        if t.dtype != dtype or not t.is_contiguous() or t.numel() != numel:
            raise Adam8bitUnsupported(
                f"Unsloth: {name} needs contiguous {dtype} state of {numel} elements, got "
                f"{t.dtype} {tuple(t.shape)}"
            )


def lion_8bit_blockwise_step(
    p,
    g,
    state1,
    qmap1,
    absmax1,
    step,
    lr,
    beta1,
    beta2,
    weight_decay,
    gnorm_scale = 1.0,
):
    """bitsandbytes optimizer_update_8bit_blockwise("lion", ...) in place (step is unused by Lion,
    as in bitsandbytes)."""
    n = p.numel()
    blocks = -(n // -BLOCKSIZE)
    _check(
        "8-bit Lion",
        p,
        g,
        ((state1, torch.uint8, n), (qmap1, torch.float32, 256), (absmax1, torch.float32, blocks)),
    )
    if n == 0:
        return
    lr, weight_decay = _scalar(lr, float), float(weight_decay)
    with torch.cuda.device(p.device):
        _run(
            _lion8bit_blockwise_kernel,
            (-(blocks // -_ROWS),),
            (p, g, state1, qmap1, absmax1, n, blocks, lr, float(beta1), float(beta2), weight_decay,
             float(gnorm_scale)),
            HAS_DECAY = weight_decay > 0.0,
            ROWS = _ROWS,
            BLOCK = BLOCKSIZE,
            EXACT = _EXACT,
        )  # fmt: skip


_FUSED = {}


def _fused_decay(device, dtype):
    """bitsandbytes' 32-bit Lion with float32 weights and weight decay: ptxas fuses
    p * (1 - lr * wd) - lr * sign into one fma for sm_75 .. sm_90 and keeps two roundings on
    sm_100 / sm_120 (SASS of the 0.50.2 CUDA 12.4 .. 13.2 libraries). Half / bfloat16 weights round
    p between the two, so nothing fuses there."""
    if dtype is not torch.float32 or not _EXACT:
        return False
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _FUSED:
        _FUSED[index] = torch.cuda.get_device_capability(index)[0] < 10
    return _FUSED[index]


def lion_32bit_step(
    p,
    g,
    state1,
    step,
    lr,
    beta1,
    beta2,
    weight_decay,
    gnorm_scale = 1.0,
):
    """bitsandbytes optimizer_update_32bit("lion", ...) in place (no max_unorm, no skip_zeros)."""
    n = p.numel()
    _check("32-bit Lion", p, g, ((state1, torch.float32, n),))
    if n == 0:
        return
    lr, weight_decay = _scalar(lr, float), float(weight_decay)
    with torch.cuda.device(p.device):
        _run(
            _lion32bit_kernel,
            (-(n // -_ELEMS_32),),
            (p, g, state1, n, lr, float(beta1), float(beta2), weight_decay, float(gnorm_scale)),
            HAS_DECAY = weight_decay > 0.0,
            FUSED_DECAY = weight_decay > 0.0 and _fused_decay(p.device, p.dtype),
            BLOCK = _ELEMS_32,
            EXACT = _EXACT,
        )


def ademamix_8bit_blockwise_step(
    p,
    g,
    state1,
    state2,
    qmap1,
    qmap2,
    absmax1,
    absmax2,
    step,
    lr,
    beta1,
    beta2,
    beta3,
    alpha,
    eps,
    weight_decay,
    gnorm_scale = 1.0,
):
    """bitsandbytes optimizer_update_8bit_blockwise("ademamix", ...) in place. state1: uint8
    [2, *p.shape] (m1, m2); absmax1: float32 [2, blocks]; beta3 / alpha already scheduled."""
    n = p.numel()
    blocks = -(n // -BLOCKSIZE)
    _check(
        "8-bit AdEMAMix",
        p,
        g,
        (
            (state1, torch.uint8, 2 * n),
            (state2, torch.uint8, n),
            (qmap1, torch.float32, 256),
            (qmap2, torch.float32, 256),
            (absmax1, torch.float32, 2 * blocks),
            (absmax2, torch.float32, blocks),
        ),
    )
    if n == 0:
        return
    step, lr, weight_decay = _scalar(step, int), _scalar(lr, float), float(weight_decay)
    with torch.cuda.device(p.device):
        _run(
            _ademamix8bit_blockwise_kernel,
            (-(blocks // -_ROWS),),
            (p, g, state1, state2, qmap1, qmap2, absmax1, absmax2, n, blocks, step, lr,
             float(beta1), float(beta2), float(beta3), float(alpha), float(eps), weight_decay,
             float(gnorm_scale)),
            HAS_DECAY = weight_decay > 0.0,
            S2_PRODUCT_FMA = _S2_PRODUCT_FMA[p.dtype],
            ROWS = _ROWS,
            BLOCK = BLOCKSIZE,
            EXACT = _EXACT,
        )  # fmt: skip


def ademamix_32bit_step(
    p,
    g,
    state1,
    state2,
    step,
    lr,
    beta1,
    beta2,
    beta3,
    alpha,
    eps,
    weight_decay,
    gnorm_scale = 1.0,
):
    """bitsandbytes optimizer_update_32bit("ademamix", ...) in place. state1: float32
    [2, *p.shape] (m1, m2)."""
    n = p.numel()
    _check("32-bit AdEMAMix", p, g, ((state1, torch.float32, 2 * n), (state2, torch.float32, n)))
    if n == 0:
        return
    step, lr, weight_decay = _scalar(step, int), _scalar(lr, float), float(weight_decay)
    with torch.cuda.device(p.device):
        _run(
            _ademamix32bit_kernel,
            (-(n // -_ELEMS_32),),
            (p, g, state1, state2, n, step, lr, float(beta1), float(beta2), float(beta3),
             float(alpha), float(eps), weight_decay, float(gnorm_scale)),
            HAS_DECAY = weight_decay > 0.0,
            BLOCK = _ELEMS_32,
            EXACT = _EXACT,
        )  # fmt: skip


# Opaque ops for steps inside torch.compile'd code (Dynamo would otherwise trace the launcher).
_OPS_NS = "unsloth_bnb_shim"
_OPS = {
    "lion8bit_blockwise_step": (
        lion_8bit_blockwise_step,
        ("p", "state1", "absmax1"),
        "Tensor(a!) p, Tensor g, Tensor(b!) state1, Tensor qmap1, Tensor(c!) absmax1, int step, "
        "float lr, float beta1, float beta2, float weight_decay, float gnorm_scale=1.0",
    ),
    "lion32bit_step": (
        lion_32bit_step,
        ("p", "state1"),
        "Tensor(a!) p, Tensor g, Tensor(b!) state1, int step, float lr, float beta1, float beta2, "
        "float weight_decay, float gnorm_scale=1.0",
    ),
    "ademamix8bit_blockwise_step": (
        ademamix_8bit_blockwise_step,
        ("p", "state1", "state2", "absmax1", "absmax2"),
        "Tensor(a!) p, Tensor g, Tensor(b!) state1, Tensor(c!) state2, Tensor qmap1, Tensor qmap2, "
        "Tensor(d!) absmax1, Tensor(e!) absmax2, int step, float lr, float beta1, float beta2, "
        "float beta3, float alpha, float eps, float weight_decay, float gnorm_scale=1.0",
    ),
    "ademamix32bit_step": (
        ademamix_32bit_step,
        ("p", "state1", "state2"),
        "Tensor(a!) p, Tensor g, Tensor(b!) state1, Tensor(c!) state2, int step, float lr, "
        "float beta1, float beta2, float beta3, float alpha, float eps, float weight_decay, float gnorm_scale=1.0",
    ),
}


def _register_ops():
    ops = getattr(torch.ops, _OPS_NS, None)
    library = getattr(torch, "library", None)
    if library is None or not hasattr(library, "Library") or not hasattr(library, "register_fake"):
        return
    lib = None
    for name, (fn, _, schema) in _OPS.items():
        if ops is not None and hasattr(ops, name):
            continue  # a second import of this file reuses the registered ops
        if lib is None:
            lib = library.Library(_OPS_NS, "FRAGMENT")
            _register_ops.lib = lib  # keep the fragment alive
        lib.define(f"{name}({schema}) -> ()")
        lib.impl(name, fn, "CUDA")
        library.register_fake(f"{_OPS_NS}::{name}")(lambda *args, **kwargs: None)


try:
    _register_ops()
except Exception:  # an older torch: compiled callers graph-break instead
    pass


def _compiled_safe(name, fn, scalar_at):
    def call(*args):
        if torch.compiler.is_compiling() and not any(torch.is_tensor(args[i]) for i in scalar_at):
            op = getattr(getattr(torch.ops, _OPS_NS, None), name, None)
            if op is not None:
                return op(*args)
        return fn(*args)

    call.__name__ = f"compiled_safe_{name}"
    return call


# (step, lr) positions: a tensor there keeps the eager call
compiled_safe_lion_8bit_step = _compiled_safe(
    "lion8bit_blockwise_step", lion_8bit_blockwise_step, (5, 6)
)
compiled_safe_lion_32bit_step = _compiled_safe("lion32bit_step", lion_32bit_step, (3, 4))
compiled_safe_ademamix_8bit_step = _compiled_safe(
    "ademamix8bit_blockwise_step", ademamix_8bit_blockwise_step, (8, 9)
)
compiled_safe_ademamix_32bit_step = _compiled_safe(
    "ademamix32bit_step", ademamix_32bit_step, (4, 5)
)
