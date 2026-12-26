# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Triton Adam / AdamW steps for Unsloth's bitsandbytes stand-in (unsloth/bnb_shim), bit-identical
to bitsandbytes' CUDA kernels on NVIDIA: blockwise 8-bit state (kOptimizerStatic8bit2StateBlockwise)
and 32-bit state (kOptimizer32bit2State), float32 / bfloat16 / float16 weights.

bitsandbytes builds with --use_fast_math, so its kernels compute with flush-to-zero float32 ops,
approximate lg2 / ex2 (powf), sqrt and division (rcp * x), and nvcc contracts some a * b + c into
fma differently per kernel and weight dtype. These kernels issue the same PTX through inline asm
in the same order (fp fusion cannot change them), so weights, codes and absmax match bit for bit.
ROCm and TRITON_INTERPRET=1 run the same algorithm with IEEE ops.

Per step the update for one weight element is (bitsandbytes' order, Adam and AdamW alike):
    s1 = beta1 * s1 + (1 - beta1) * g
    s2 = beta2 * s2 + (1 - beta2) * g * g
    p  = p * (1 - lr * weight_decay)                     (only when weight_decay > 0)
    p  = p + (-lr * sqrt(1 - beta2**t) / (1 - beta1**t)) * s1 / (sqrt(s2) + sqrt(1 - beta2**t) * eps)
with p rounded to the weight dtype after each of the two lines: decoupled decay of the weight before the
step, as torch.optim.AdamW and bitsandbytes >= 0.51. float32 weights with 32-bit state
below sm_100 take both in one fma, as ptxas emits there. bitsandbytes <= 0.50 decayed after the step:
UNSLOTH_BNB_DECAY_AFTER_STEP=1 keeps that order (unsloth/optimizers/own_8bit.py sets it when the installed
bitsandbytes still does it, so routed steps stay bit-identical to it). 8-bit state dequantizes s1 / s2 as
code[q] * absmax[block] (signed / unsigned dynamic map, 256 values per block), skips elements with
a non-finite gradient, and requantizes against the new per-block absmax by bitsandbytes' binary
search, keeping the first moment's sign.

The step count and the learning rate are scalar arguments (as in bitsandbytes), or, for CUDA graph
capture, read from device tensors (CAPTURABLE). Imported lazily on the first step on a GPU."""

import os
import weakref

import torch
import triton
import triton.language as tl

from ..rocm_build import is_rocm_torch
from .triton_launch import _hooks_set, tag_compile_cache

__all__ = [
    "BLOCKSIZE",
    "adam_8bit_blockwise_step",
    "adam_32bit_step",
    "compiled_safe_8bit_step",
    "compiled_safe_32bit_step",
    "MultiTensorPlan",
    "MAX_GROUPS",
]

BLOCKSIZE = 256  # bitsandbytes' blockwise optimizer block (Optimizer2State.init_state)
_EXACT = not is_rocm_torch(torch) and os.environ.get("TRITON_INTERPRET", "0") != "1"
_ROWS = 4  # 256-element blocks per program
_ELEMS_32 = 1024  # elements per program, 32-bit state
DECAY_AFTER_STEP_ENV = "UNSLOTH_BNB_DECAY_AFTER_STEP"


_DECAY_FIRST = []


def decay_first():
    """Decoupled weight decay on the weight before the step (torch.optim.AdamW, bitsandbytes >= 0.51), unless
    UNSLOTH_BNB_DECAY_AFTER_STEP=1 (bitsandbytes <= 0.50's CUDA kernels). Read once per process (a per-launch
    environment read cost ~1% of a per-weight LoRA step); unsloth/optimizers/own_8bit.py resets it after the probe."""
    if not _DECAY_FIRST:
        _DECAY_FIRST.append(os.environ.get(DECAY_AFTER_STEP_ENV, "0").strip() != "1")
    return _DECAY_FIRST[0]


def reset_decay_order():
    _DECAY_FIRST.clear()


_FUSED = {}


def _fused_decay(device, dtype):
    """ptxas fuses a float32 weight's decay into the step's fma in bitsandbytes' 32-bit kernels below sm_100
    (fast math only); sm_100 and up keep two roundings."""
    if dtype is not torch.float32 or not _EXACT:
        return False
    index = device.index if device.index is not None else torch.cuda.current_device()
    if index not in _FUSED:
        _FUSED[index] = torch.cuda.get_device_capability(index)[0] < 10
    return _FUSED[index]


@triton.jit
def _mul(a, b, EXACT: tl.constexpr):  # EXACT: bnb-exact PTX rounding
    if EXACT:
        return tl.inline_asm_elementwise(
            "mul.rn.ftz.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype = tl.float32, is_pure = True, pack = 1
        )
    else:
        return a * b


@triton.jit
def _clip(
    g,
    CLIP_SCALE,
    DTYPE: tl.constexpr,  # gradient dtype
    EXACT: tl.constexpr,  # bnb-exact PTX rounding
):
    # clip_grad_norm_'s in place `grad.mul_(coef)` folded in: the coefficient in the gradient dtype (the in place
    # multiply's result dtype), an fp32 product (torch's opmath, no flush to zero), rounded to the gradient dtype as
    # torch stores it, then read back as the unscaled path reads the gradient
    c = tl.load(CLIP_SCALE).to(DTYPE).to(tl.float32) + tl.zeros(g.shape, tl.float32)
    if EXACT:
        g = tl.inline_asm_elementwise(
            "mul.rn.f32 $0, $1, $2;", "=r,r,r", [g, c], dtype = tl.float32, is_pure = True, pack = 1
        )
    else:
        g = g * c
    return g.to(DTYPE).to(tl.float32)


@triton.jit
def _add(a, b, EXACT: tl.constexpr):  # EXACT: bnb-exact PTX rounding
    if EXACT:
        return tl.inline_asm_elementwise(
            "add.rn.ftz.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype = tl.float32, is_pure = True, pack = 1
        )
    else:
        return a + b


@triton.jit
def _fma(a, b, c, EXACT: tl.constexpr):  # EXACT: bnb-exact PTX rounding
    if EXACT:
        return tl.inline_asm_elementwise(
            "fma.rn.ftz.f32 $0, $1, $2, $3;",
            "=r,r,r,r",
            [a, b, c],
            dtype = tl.float32,
            is_pure = True,
            pack = 1,
        )
    else:
        # explicit: `a * b + c * d` left to LLVM may fuse either product, and the all-weights and per-weight kernels
        # then round a float32 weight's decay + step differently
        return tl.fma(a, b, c)


@triton.jit
def _fma_moment(a, b, c, EXACT: tl.constexpr):  # EXACT: bnb-exact PTX rounding
    # 8-bit moment updates: an explicit fma off NVIDIA too. LLVM may contract `a * b + c * d` on either product,
    # and bitsandbytes' ROCm kernel fuses (1 - beta) * g for both moments (measured bitwise on gfx1151).
    if EXACT:
        return _fma(a, b, c, EXACT)
    else:
        return tl.fma(a, b, c)


@triton.jit
def _div(a, b, EXACT: tl.constexpr):  # EXACT: bnb-exact PTX rounding
    # __fdividef and fast-math `/`: rcp.approx(b) * a
    if EXACT:
        return tl.inline_asm_elementwise(
            "div.approx.ftz.f32 $0, $1, $2;",
            "=r,r,r",
            [a, b],
            dtype = tl.float32,
            is_pure = True,
            pack = 1,
        )
    else:
        return a / b


@triton.jit
def _sqrt(x, EXACT: tl.constexpr):  # EXACT: bnb-exact PTX rounding
    if EXACT:
        return tl.inline_asm_elementwise(
            "sqrt.approx.ftz.f32 $0, $1;", "=r,r", [x], dtype = tl.float32, is_pure = True, pack = 1
        )
    else:
        return tl.sqrt(x)


@triton.jit
def _pow(x, y, EXACT: tl.constexpr):  # EXACT: bnb-exact PTX rounding
    # __powf / fast-math powf: ex2.approx(y * lg2.approx(x))
    if EXACT:
        lg = tl.inline_asm_elementwise(
            "lg2.approx.ftz.f32 $0, $1;", "=r,r", [x], dtype = tl.float32, is_pure = True, pack = 1
        )
        return tl.inline_asm_elementwise(
            "ex2.approx.ftz.f32 $0, $1;",
            "=r,r",
            [_mul(y, lg, EXACT)],
            dtype = tl.float32,
            is_pure = True,
            pack = 1,
        )
    else:
        return tl.exp2(y * tl.log2(x))


@triton.jit
def _scalars(
    STEP,
    LR,
    BETA1,
    BETA2,
    WEIGHT_DECAY,
    shape,
    CAPTURABLE: tl.constexpr,  # STEP / LR are device pointers
    EXACT: tl.constexpr,  # bnb-exact PTX rounding
):
    # The per-step constants as bitsandbytes' kernels form them, broadcast to `shape`.
    if CAPTURABLE:
        step = tl.load(STEP).to(tl.float32)
        lr = tl.load(LR).to(tl.float32)
    else:
        step = STEP.to(tl.float32)
        lr = LR
    one = tl.full(shape, 1.0, tl.float32)
    lr = lr + tl.zeros(shape, tl.float32)
    beta1 = BETA1 + tl.zeros(shape, tl.float32)
    beta2 = BETA2 + tl.zeros(shape, tl.float32)
    step = step + tl.zeros(shape, tl.float32)
    correction1 = _add(one, -_pow(beta1, step, EXACT), EXACT)
    correction2 = _sqrt(_add(one, -_pow(beta2, step, EXACT), EXACT), EXACT)
    step_size = _div(_mul(correction2, -lr, EXACT), correction1, EXACT)
    decay = _fma(-lr, WEIGHT_DECAY + tl.zeros(shape, tl.float32), one, EXACT)
    return beta1, beta2, correction2, step_size, decay


@triton.jit
def _quantize(
    Q,
    x,
    SIGNED: tl.constexpr,  # signed code (first moment)
    EXACT: tl.constexpr,  # bnb-exact PTX rounding
):
    # bitsandbytes' quantize_2D: binary search over the sorted 256-entry code, then the nearer
    # side by midpoint (its quadrant shortcut reads the same entries as code[pivot]).
    pivot = tl.full(x.shape, 127, tl.int32)
    upper_pivot = tl.full(x.shape, 255, tl.int32)
    lower_pivot = tl.zeros(x.shape, tl.int32)
    lower = tl.full(x.shape, -1.0 if SIGNED else 0.0, tl.float32)
    upper = tl.full(x.shape, 1.0, tl.float32)
    val = tl.load(Q + pivot)
    for k in tl.static_range(7):
        up = x > val
        lower_pivot = tl.where(up, pivot, lower_pivot)
        lower = tl.where(up, val, lower)
        upper_pivot = tl.where(up, upper_pivot, pivot)
        upper = tl.where(up, upper, val)
        pivot = tl.where(up, pivot + (64 >> k), pivot - (64 >> k))
        val = tl.load(Q + pivot)
    half = tl.full(x.shape, 0.5, tl.float32)
    up = x > val
    return tl.where(
        up,
        tl.where(x > _mul(_add(upper, val, EXACT), half, EXACT), upper_pivot, pivot),
        tl.where(x < _mul(_add(lower, val, EXACT), half, EXACT), lower_pivot, pivot),
    )


@triton.jit
def _step_weight(p, DTYPE: tl.constexpr,  # the weight dtype
                 step_size, ratio, decay, HAS_DECAY: tl.constexpr,  # weight_decay > 0
                 DECAY_FIRST: tl.constexpr,  # decay before the step, else after
                 FUSED: tl.constexpr,  # float32 decay and step in one fma (32-bit state below sm_100)
                 EXACT: tl.constexpr):  # fmt: skip  # bnb-exact PTX rounding
    # p: the float32 weight. Rounds to DTYPE after the decay and after the step, as bitsandbytes stores both.
    if HAS_DECAY:
        if DECAY_FIRST:
            if FUSED:
                out = _fma(decay, p, _mul(step_size, ratio, EXACT), EXACT).to(DTYPE)
            else:
                out = _fma(
                    step_size, ratio, _mul(decay, p, EXACT).to(DTYPE).to(tl.float32), EXACT
                ).to(DTYPE)
        else:
            out = _fma(step_size, ratio, p, EXACT).to(DTYPE)
            out = _mul(decay, out.to(tl.float32), EXACT).to(DTYPE)
    else:
        out = _fma(step_size, ratio, p, EXACT).to(DTYPE)
    return out


# n and the step only bound masks / feed arithmetic: one compiled variant per (weight dtype, mode).
@triton.jit(do_not_specialize = ["N", "N_BLOCKS", "STEP"])
def _adam8bit_blockwise_kernel(
    P,
    G,
    S1,
    S2,
    Q1,
    Q2,
    A1,
    A2,
    N,
    N_BLOCKS,
    STEP,  # int, or an int32 / float32 device scalar when CAPTURABLE
    LR,  # float, or a float32 device scalar when CAPTURABLE
    BETA1,
    BETA2,
    EPS,
    WEIGHT_DECAY,
    GNORM_SCALE,
    HAS_DECAY: tl.constexpr,  # weight_decay > 0: bitsandbytes skips the decay multiply at 0
    DECAY_FIRST: tl.constexpr,  # decay the weight before the step (bitsandbytes >= 0.51), else after
    S2_PRODUCT_FMA: tl.constexpr,  # where nvcc contracted s2's update for this weight dtype
    CAPTURABLE: tl.constexpr,  # step / lr from device memory (CUDA graphs)
    ROWS: tl.constexpr,  # 256-element blocks per program
    BLOCK: tl.constexpr,  # 256: one absmax per block
    EXACT: tl.constexpr,  # PTX fast-math ops (NVIDIA) vs IEEE (ROCm, interpreter): per process
    V_FLOOR: tl.constexpr = False,  # a positive second moment never encodes to zero (8-bit embedding state)
    SCALE_PTR: tl.constexpr = False,  # GNORM_SCALE is a device pointer to the clipping scale, not a float
):
    rows = tl.program_id(0).to(tl.int64) * ROWS + tl.arange(0, ROWS)
    offs = rows[:, None] * BLOCK + tl.arange(0, BLOCK)[None, :]
    valid = offs < N
    row_valid = rows < N_BLOCKS
    beta1, beta2, correction2, step_size, decay = _scalars(
        STEP, LR, BETA1, BETA2, WEIGHT_DECAY, (ROWS, 1), CAPTURABLE, EXACT
    )
    one = tl.full((ROWS, 1), 1.0, tl.float32)
    # Padding as bitsandbytes' block loads: gradient 0, codes 128 / 0, so the tail absmax agrees.
    g = tl.load(G + offs, valid, 0.0).to(tl.float32)
    c1 = tl.load(S1 + offs, valid, 128).to(tl.int32)
    c2 = tl.load(S2 + offs, valid, 0).to(tl.int32)
    finite = (g == g) & (tl.abs(g) != float("inf"))
    if SCALE_PTR:
        gnorm_scale = tl.load(GNORM_SCALE)
    else:
        gnorm_scale = GNORM_SCALE
    g = _mul(g, gnorm_scale + tl.zeros(g.shape, tl.float32), EXACT)
    a1 = tl.load(A1 + rows, row_valid, 0.0)[:, None]
    a2 = tl.load(A2 + rows, row_valid, 0.0)[:, None]
    s2 = _mul(tl.load(Q2 + c2), a2, EXACT)
    w2g = _mul(_add(one, -beta2, EXACT), g, EXACT)
    if S2_PRODUCT_FMA:
        s2 = _fma_moment(w2g, g, _mul(s2, beta2, EXACT), EXACT)
    else:
        s2 = _fma(s2, beta2, _mul(g, w2g, EXACT), EXACT)
    s1 = _mul(tl.load(Q1 + c1), a1, EXACT)
    s1 = _fma_moment(_add(one, -beta1, EXACT), g, _mul(s1, beta1, EXACT), EXACT)
    s1 = tl.where(finite, s1, 0.0)
    s2 = tl.where(finite, s2, 0.0)
    new1 = tl.max(tl.abs(s1), axis = 1)
    new2 = tl.max(tl.abs(s2), axis = 1)
    tl.store(A1 + rows, new1, row_valid)
    tl.store(A2 + rows, new2, row_valid)
    p_in = tl.load(P + offs, valid, 0.0)
    p = p_in.to(tl.float32)
    denom = _fma(correction2, EPS + tl.zeros((ROWS, 1), tl.float32), _sqrt(s2, EXACT), EXACT)
    p = _step_weight(
        p,
        p_in.dtype,
        step_size,
        _div(s1, denom, EXACT),
        decay,
        HAS_DECAY,
        DECAY_FIRST,
        False,
        EXACT,
    )
    tl.store(P + offs, tl.where(finite, p, p_in), valid)
    q1 = _quantize(Q1, _div(s1, new1[:, None], EXACT), True, EXACT)
    # Keep the first moment's sign (bitsandbytes nudges the code one step towards it).
    code_neg = tl.load(Q1 + q1).to(tl.int32, bitcast = True) < 0
    s1_neg = s1.to(tl.int32, bitcast = True) < 0
    flip = code_neg != s1_neg
    if V_FLOOR:
        # As the multi-tensor kernel's OWN: a -0.0 moment keeps the zero code.
        flip = flip & (s1 != 0.0)
    q1 = tl.where(flip, tl.where(s1 > 0.0, q1 + 1, q1 - 1), q1)
    q2 = _quantize(Q2, _div(s2, new2[:, None], EXACT), False, EXACT)
    if V_FLOOR:
        q2 = tl.where((s2 > 0.0) & (q2 == 0), 1, q2)
    tl.store(S1 + offs, (q1 & 255).to(tl.uint8), valid)
    tl.store(S2 + offs, q2.to(tl.uint8), valid)


@triton.jit(do_not_specialize = ["N", "STEP"])
def _adam32bit_kernel(
    P,
    G,
    S1,
    S2,
    N,
    STEP,
    LR,
    BETA1,
    BETA2,
    EPS,
    WEIGHT_DECAY,
    GNORM_SCALE,
    HAS_DECAY: tl.constexpr,  # weight decay folded into the update
    DECAY_FIRST: tl.constexpr,  # decay the weight before the step (bitsandbytes >= 0.51), else after
    FUSED_DECAY: tl.constexpr,  # float32 decay and step in one fma, as ptxas emits below sm_100
    CAPTURABLE: tl.constexpr,  # STEP / LR are device pointers
    BLOCK: tl.constexpr,  # elements per program
    EXACT: tl.constexpr,  # bnb-exact PTX rounding
    SCALE_PTR: tl.constexpr = False,  # GNORM_SCALE points at device [gradient scale, step-size scale]
):
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    valid = offs < N
    beta1, beta2, correction2, step_size, decay = _scalars(
        STEP, LR, BETA1, BETA2, WEIGHT_DECAY, (BLOCK,), CAPTURABLE, EXACT
    )
    one = tl.full((BLOCK,), 1.0, tl.float32)
    g_in = tl.load(G + offs, valid, 0.0)
    g = g_in.to(tl.float32)
    if SCALE_PTR:
        # bitsandbytes' 32-bit kernel rounds the scaled gradient to its dtype
        g = _mul(g, tl.load(GNORM_SCALE) + tl.zeros(g.shape, tl.float32), EXACT)
        g = g.to(g_in.dtype).to(tl.float32)
        step_size = _mul(tl.load(GNORM_SCALE + 1) + tl.zeros(g.shape, tl.float32), step_size, EXACT)
    else:
        g = _mul(g, GNORM_SCALE + tl.zeros(g.shape, tl.float32), EXACT)
    s1 = tl.load(S1 + offs, valid, 0.0)
    s2 = tl.load(S2 + offs, valid, 0.0)
    s1 = _fma(s1, beta1, _mul(_add(one, -beta1, EXACT), g, EXACT), EXACT)
    s2 = _fma(s2, beta2, _mul(_add(one, -beta2, EXACT), _mul(g, g, EXACT), EXACT), EXACT)
    p_in = tl.load(P + offs, valid, 0.0)
    p = p_in.to(tl.float32)
    denom = _fma(correction2, EPS + tl.zeros((BLOCK,), tl.float32), _sqrt(s2, EXACT), EXACT)
    ratio = _div(s1, denom, EXACT)
    p = _step_weight(
        p, p_in.dtype, step_size, ratio, decay, HAS_DECAY, DECAY_FIRST, FUSED_DECAY, EXACT
    )
    tl.store(P + offs, p, valid)
    tl.store(S1 + offs, s1, valid)
    tl.store(S2 + offs, s2, valid)


@triton.jit
def _round_bf16(x, random):
    # Stochastic float32 -> bfloat16: up with probability low / 2**16 (E[result] = x); inf / nan kept. The same
    # law and draws (Philox lane 0 at the element index) as unsloth/optimizers/bf16_stochastic_rounding.py.
    bits = x.to(tl.uint32, bitcast = True)
    low = bits & 65535
    upper = bits & 4294901760
    special = (bits & 2139095040) == 2139095040
    rounded = tl.where((random & 65535) < low, upper + 65536, upper)
    return tl.where(special, bits, rounded).to(tl.float32, bitcast = True).to(tl.bfloat16)


@triton.jit
def _write_weight(p, p_in, offs, step_size, ratio, decay, wd, seed, DTYPE: tl.constexpr,  # the weight dtype
                  STOCHASTIC: tl.constexpr, DECAY_FIRST: tl.constexpr,  # decay before the step, else after
                  FUSED_DECAY: tl.constexpr,  # float32 decay and step in one fma (32-bit state below sm_100)
                  EXACT: tl.constexpr):  # fmt: skip
    # bitsandbytes' write: round to the weight dtype after the decay and again after the update (the other way
    # round with DECAY_FIRST off). A weight with a seed >= 0 (STOCHASTIC launches, bfloat16 only) keeps both in
    # float32 and rounds once, stochastically.
    if wd > 0.0:
        near = _step_weight(
            p, DTYPE, step_size, ratio, decay, True, DECAY_FIRST, FUSED_DECAY, EXACT
        )
    else:
        near = _step_weight(
            p, DTYPE, step_size, ratio, decay, False, DECAY_FIRST, FUSED_DECAY, EXACT
        )
    if STOCHASTIC:
        if wd > 0.0:
            if DECAY_FIRST:
                full = _fma(step_size, ratio, _mul(decay, p, EXACT), EXACT)
            else:
                full = _mul(decay, _fma(step_size, ratio, p, EXACT), EXACT)
        else:
            full = _fma(step_size, ratio, p, EXACT)
        r0, _, _, _ = tl.randint4x(tl.maximum(seed, 0), offs)
        near = tl.where(seed >= 0, _round_bf16(full, r0), near)
    return near


@triton.jit
def _pick(g, V0, V1, V2, V3):
    # a per-group scalar (at most 4 param groups per multi-tensor launch)
    return tl.where(g == 0, V0, tl.where(g == 1, V1, tl.where(g == 2, V2, V3)))


@triton.jit
def _tensor_args(t, GROUPS, STEPS, LR0, LR1, LR2, LR3, B10, B11, B12, B13, B20, B21, B22, B23,
                 EPS0, EPS1, EPS2, EPS3, WD0, WD1, WD2, WD3):  # fmt: skip
    g = tl.load(GROUPS + t)
    step = tl.load(STEPS + t)
    return (
        g,
        step,
        _pick(g, LR0, LR1, LR2, LR3),
        _pick(g, B10, B11, B12, B13),
        _pick(g, B20, B21, B22, B23),
        _pick(g, EPS0, EPS1, EPS2, EPS3),
        _pick(g, WD0, WD1, WD2, WD3),
    )


# Multi-tensor launches: one program per chunk of a weight (ROWS blocks of 256 for 8-bit state, as the
# per-tensor kernel, which keeps large weights as fast; 1024 elements for 32-bit), driven by
# device tables of data pointers / sizes / (tensor, block) per program. Same op sequence per element
# as the per-tensor kernels above, so the bits are bitsandbytes' too.
@triton.jit(do_not_specialize = ["T"])
def _adam8bit_multi_kernel(
    PTRS,  # int64 [6, T]: weight, gradient, state1, state2, absmax1, absmax2 data pointers
    NUMELS,  # int64 [T]
    GROUPS,  # int32 [T]: param group of each weight (0..3)
    STEPS,  # int32 [T]: step count, already advanced for this step
    BLOCK_T,  # int32 [programs]: weight of each program
    BLOCK_J,  # int32 [programs]: chunk (ROWS blocks of 256) of that weight
    T,
    Q1,
    Q2,
    SEEDS,  # int64 [T]: stochastic rounding seed per weight, -1 = round to nearest (STOCHASTIC only)
    LR0, LR1, LR2, LR3, B10, B11, B12, B13, B20, B21, B22, B23,
    EPS0, EPS1, EPS2, EPS3, WD0, WD1, WD2, WD3,
    GNORM_SCALE,
    CLIP_SCALE,  # CLIP: device pointer to clip_grad_norm_'s clamped coefficient (any float dtype, 1 element)
    DTYPE: tl.constexpr,  # weight / gradient dtype of the whole launch
    STOCHASTIC: tl.constexpr,  # bfloat16 weights rounded stochastically where SEEDS >= 0
    DECAY_FIRST: tl.constexpr,  # decay the weight before the step (bitsandbytes >= 0.51), else after
    S2_PRODUCT_FMA: tl.constexpr,  # where nvcc contracted s2's update
    ALIGNED: tl.constexpr,  # every pointer 16 byte aligned
    ROWS: tl.constexpr,  # 256-element blocks per program, as the per-tensor kernel
    BLOCK: tl.constexpr,  # 256
    EXACT: tl.constexpr,  # bnb-exact PTX rounding
    OWN: tl.constexpr,  # adamw_4bit_unsloth (not bitsandbytes): positive v keeps a code, the weight rounds once
    V_FLOOR: tl.constexpr = False,  # positive v keeps a code, bitsandbytes' weight rounding (8-bit embedding state)
    CLIP: tl.constexpr = False,  # scale the gradient by CLIP_SCALE first, as clip_grad_norm_ would have in place
):  # fmt: skip
    b = tl.program_id(0)
    if T == 1:
        t = tl.full((), 0, tl.int32)
        j = b.to(tl.int64)
    else:
        t = tl.load(BLOCK_T + b)
        j = tl.load(BLOCK_J + b).to(tl.int64)
    n = tl.load(NUMELS + t)
    grp, step, lr, beta1, beta2, eps, wd = _tensor_args(
        t, GROUPS, STEPS, LR0, LR1, LR2, LR3, B10, B11, B12, B13, B20, B21, B22, B23,
        EPS0, EPS1, EPS2, EPS3, WD0, WD1, WD2, WD3,
    )  # fmt: skip
    P = tl.load(PTRS + t).to(tl.pointer_type(DTYPE))
    G = tl.load(PTRS + T + t).to(tl.pointer_type(DTYPE))
    S1 = tl.load(PTRS + 2 * T + t).to(tl.pointer_type(tl.uint8))
    S2 = tl.load(PTRS + 3 * T + t).to(tl.pointer_type(tl.uint8))
    A1 = tl.load(PTRS + 4 * T + t).to(tl.pointer_type(tl.float32))
    A2 = tl.load(PTRS + 5 * T + t).to(tl.pointer_type(tl.float32))
    if ALIGNED:
        P = tl.multiple_of(P, 16)
        G = tl.multiple_of(G, 16)
        S1 = tl.multiple_of(S1, 16)
        S2 = tl.multiple_of(S2, 16)
    n_blocks = (n + BLOCK - 1) // BLOCK
    rows = j * ROWS + tl.arange(0, ROWS)
    offs = rows[:, None] * BLOCK + tl.arange(0, BLOCK)[None, :]
    valid = offs < n
    row_valid = rows < n_blocks
    beta1, beta2, correction2, step_size, decay = _scalars(
        step, lr, beta1, beta2, wd, (ROWS, 1), False, EXACT
    )
    one = tl.full((ROWS, 1), 1.0, tl.float32)
    g = tl.load(G + offs, valid, 0.0).to(tl.float32)
    if CLIP:
        # padding lanes stay 0 (0 * a non-finite coefficient would reach the block's reductions)
        g = tl.where(valid, _clip(g, CLIP_SCALE, DTYPE, EXACT), 0.0)
    c1 = tl.load(S1 + offs, valid, 128).to(tl.int32)
    c2 = tl.load(S2 + offs, valid, 0).to(tl.int32)
    finite = (g == g) & (tl.abs(g) != float("inf"))
    g = _mul(g, GNORM_SCALE + tl.zeros(g.shape, tl.float32), EXACT)
    a1 = tl.load(A1 + rows, row_valid, 0.0)[:, None]
    a2 = tl.load(A2 + rows, row_valid, 0.0)[:, None]
    s2 = _mul(tl.load(Q2 + c2), a2, EXACT)
    w2g = _mul(_add(one, -beta2, EXACT), g, EXACT)
    if S2_PRODUCT_FMA:
        s2 = _fma_moment(w2g, g, _mul(s2, beta2, EXACT), EXACT)
    else:
        s2 = _fma(s2, beta2, _mul(g, w2g, EXACT), EXACT)
    s1 = _mul(tl.load(Q1 + c1), a1, EXACT)
    s1 = _fma_moment(_add(one, -beta1, EXACT), g, _mul(s1, beta1, EXACT), EXACT)
    s1 = tl.where(finite, s1, 0.0)
    s2 = tl.where(finite, s2, 0.0)
    new1 = tl.max(tl.abs(s1), axis = 1)
    new2 = tl.max(tl.abs(s2), axis = 1)
    tl.store(A1 + rows, new1, row_valid)
    tl.store(A2 + rows, new2, row_valid)
    p_in = tl.load(P + offs, valid, 0.0)
    p = p_in.to(tl.float32)
    denom = _fma(correction2, eps + tl.zeros((ROWS, 1), tl.float32), _sqrt(s2, EXACT), EXACT)
    if STOCHASTIC:
        seed = tl.load(SEEDS + t)
    else:
        seed = -1
    p = _write_weight(
        p, p_in, offs, step_size, _div(s1, denom, EXACT), decay, wd, seed, DTYPE, STOCHASTIC, DECAY_FIRST,
        OWN, EXACT,
    )  # fmt: skip
    tl.store(P + offs, tl.where(finite, p, p_in), valid)
    q1 = _quantize(Q1, _div(s1, new1[:, None], EXACT), True, EXACT)
    code_neg = tl.load(Q1 + q1).to(tl.int32, bitcast = True) < 0
    s1_neg = s1.to(tl.int32, bitcast = True) < 0
    flip = code_neg != s1_neg
    if OWN or V_FLOOR:
        # A -0.0 moment keeps the zero code (a negative code is momentum with v = 0).
        flip = flip & (s1 != 0.0)
    q1 = tl.where(flip, tl.where(s1 > 0.0, q1 + 1, q1 - 1), q1)
    q2 = _quantize(Q2, _div(s2, new2[:, None], EXACT), False, EXACT)
    if OWN or V_FLOOR:
        q2 = tl.where((s2 > 0.0) & (q2 == 0), 1, q2)
    tl.store(S1 + offs, (q1 & 255).to(tl.uint8), valid)
    tl.store(S2 + offs, q2.to(tl.uint8), valid)


@triton.jit(do_not_specialize = ["T"])
def _adam32bit_multi_kernel(
    PTRS,  # int64 [4, T]: weight, gradient, state1, state2
    NUMELS,
    GROUPS,
    STEPS,
    BLOCK_T,
    BLOCK_J,
    T,
    SEEDS,  # int64 [T]: stochastic rounding seed per weight, -1 = round to nearest (STOCHASTIC only)
    LR0, LR1, LR2, LR3, B10, B11, B12, B13, B20, B21, B22, B23,
    EPS0, EPS1, EPS2, EPS3, WD0, WD1, WD2, WD3,
    GNORM_SCALE,
    CLIP_SCALE,  # CLIP: device pointer to clip_grad_norm_'s clamped coefficient
    DTYPE: tl.constexpr,  # weight / gradient dtype of the launch
    STOCHASTIC: tl.constexpr,  # bfloat16 weights rounded stochastically where SEEDS >= 0
    DECAY_FIRST: tl.constexpr,  # decay the weight before the step (bitsandbytes >= 0.51), else after
    FUSED_DECAY: tl.constexpr,  # float32 decay and step in one fma, as ptxas emits below sm_100
    ALIGNED: tl.constexpr,  # every pointer 16 byte aligned
    BLOCK: tl.constexpr,  # elements per program
    EXACT: tl.constexpr,  # bnb-exact PTX rounding
    CLIP: tl.constexpr = False,  # scale the gradient by CLIP_SCALE first, as clip_grad_norm_ would have in place
):  # fmt: skip
    b = tl.program_id(0)
    t = tl.load(BLOCK_T + b)
    j = tl.load(BLOCK_J + b).to(tl.int64)
    n = tl.load(NUMELS + t)
    grp, step, lr, beta1, beta2, eps, wd = _tensor_args(
        t, GROUPS, STEPS, LR0, LR1, LR2, LR3, B10, B11, B12, B13, B20, B21, B22, B23,
        EPS0, EPS1, EPS2, EPS3, WD0, WD1, WD2, WD3,
    )  # fmt: skip
    P = tl.load(PTRS + t).to(tl.pointer_type(DTYPE))
    G = tl.load(PTRS + T + t).to(tl.pointer_type(DTYPE))
    S1 = tl.load(PTRS + 2 * T + t).to(tl.pointer_type(tl.float32))
    S2 = tl.load(PTRS + 3 * T + t).to(tl.pointer_type(tl.float32))
    if ALIGNED:
        P = tl.multiple_of(P, 16)
        G = tl.multiple_of(G, 16)
        S1 = tl.multiple_of(S1, 16)
        S2 = tl.multiple_of(S2, 16)
    offs = j * BLOCK + tl.arange(0, BLOCK)
    valid = offs < n
    beta1, beta2, correction2, step_size, decay = _scalars(
        step, lr, beta1, beta2, wd, (1,), False, EXACT
    )
    one = tl.full((1,), 1.0, tl.float32)
    g = tl.load(G + offs, valid, 0.0).to(tl.float32)
    if CLIP:
        # padding lanes stay 0 (0 * a non-finite coefficient would reach the block's reductions)
        g = tl.where(valid, _clip(g, CLIP_SCALE, DTYPE, EXACT), 0.0)
    g = _mul(g, GNORM_SCALE + tl.zeros(g.shape, tl.float32), EXACT)
    s1 = tl.load(S1 + offs, valid, 0.0)
    s2 = tl.load(S2 + offs, valid, 0.0)
    s1 = _fma(s1, beta1, _mul(_add(one, -beta1, EXACT), g, EXACT), EXACT)
    s2 = _fma(s2, beta2, _mul(_add(one, -beta2, EXACT), _mul(g, g, EXACT), EXACT), EXACT)
    p_in = tl.load(P + offs, valid, 0.0)
    p = p_in.to(tl.float32)
    denom = _fma(correction2, eps + tl.zeros((1,), tl.float32), _sqrt(s2, EXACT), EXACT)
    if STOCHASTIC:
        seed = tl.load(SEEDS + t)
    else:
        seed = -1
    p = _write_weight(
        p, p_in, offs, step_size, _div(s1, denom, EXACT), decay, wd, seed, DTYPE, STOCHASTIC, DECAY_FIRST,
        FUSED_DECAY, EXACT,
    )  # fmt: skip
    tl.store(P + offs, p, valid)
    tl.store(S1 + offs, s1, valid)
    tl.store(S2 + offs, s2, valid)


tag_compile_cache(__file__)

# Compiled kernels by specialization: later launches skip JITFunction's argument binding and, where the Triton
# build allows, CompiledKernel's per-call launcher setup.
_LAUNCHERS = {}
_FAST_LAUNCH = None  # None: untried, True: works, False: this Triton's CompiledKernel differs
# Whether a CompiledKernel launcher takes the constexpr values after the runtime arguments (Triton 3.3 - 3.6 do)
_TAIL = None
_raw_stream = getattr(torch._C, "_cuda_getCurrentRawStream", None)
_DIRECT = _raw_stream is not None and not is_rocm_torch(torch)
_INT32 = 1 << 31


_HIP = is_rocm_torch(torch)


def _key(kernel, device, args, constexprs):
    # what Triton specializes on: tensor dtype + 16 byte alignment; int width, == 1, % 16
    key = (
        kernel,
        device,
        *constexprs.values(),
        *[
            (a.dtype, a.data_ptr() % 16 == 0)
            if isinstance(a, torch.Tensor)
            else ((-_INT32 <= a < _INT32, a == 1, a % 16 == 0) if type(a) is int else type(a))
            for a in args
        ],
    )
    if _HIP:
        # HIP also specializes each tensor on storage < 2 GiB (32-bit buffer offsets): it cannot address a 2 GiB+ tail.
        # Triton <= 3.9 uses size <= 2**31 - 1, newer Triton size <= 2**31 - 2: key on both.
        key += tuple(
            (a.untyped_storage().size() < _INT32 - 1) + (a.untyped_storage().size() < _INT32)
            for a in args
            if isinstance(a, torch.Tensor)
        )
    return key


def _new_entry(kernel, grid, args, constexprs):
    compiled = kernel.warmup(*args, grid = grid, **constexprs, enable_fp_fusion = True)
    # launch options (num_warps) are no kernel argument: the tail is the constexpr arguments only
    names = kernel.arg_names[len(args) :]
    tail = (
        tuple(constexprs[name] for name in names) if all(n in constexprs for n in names) else None
    )
    direct = _DIRECT and hasattr(compiled, "packed_metadata")
    if direct:
        init = getattr(compiled, "_init_handles", None)
        if init is not None:
            init()
        direct = getattr(compiled, "function", None) is not None
    return [compiled, tail, direct]


def _launch_entry(entry, grid, device, args, tail):
    compiled, _, direct = entry
    if direct and not _hooks_set():
        compiled.run(grid[0], grid[1], grid[2], _raw_stream(device), compiled.function,
                     compiled.packed_metadata, None, None, None, *args, *tail)  # fmt: skip
    else:
        compiled[grid](*args, *tail)


def _run(
    kernel,
    grid,
    args,
    device = None,
    **constexprs,
):
    """kernel[grid](*args, **constexprs) on the current device (`device`: its index, when the caller has it)."""
    global _FAST_LAUNCH, _TAIL
    if _FAST_LAUNCH is not False:
        if device is None:
            device = torch.cuda.current_device()
        key = _key(kernel, device, args, constexprs)
        entry = _LAUNCHERS.get(key)
        if entry is None:
            entry = _LAUNCHERS[key] = _new_entry(kernel, grid, args, constexprs)
        grid = (grid[0], grid[1] if len(grid) > 1 else 1, grid[2] if len(grid) > 2 else 1)
        if _TAIL is not None:
            if not (_TAIL and entry[1] is None):
                _launch_entry(entry, grid, device, args, entry[1] if _TAIL else ())
                return entry
            kernel[grid](*args, **constexprs, enable_fp_fusion = True)
            return None
        # First launch of the process: which calling convention this Triton's launcher takes. A launcher given
        # the wrong argument count raises TypeError before launching.
        for tail in (False, True):
            if tail and entry[1] is None:
                break
            try:
                _launch_entry(entry, grid, device, args, entry[1] if tail else ())
                _TAIL, _FAST_LAUNCH = tail, True
                return entry
            except TypeError:
                pass
        _FAST_LAUNCH = False
    kernel[grid](*args, **constexprs, enable_fp_fusion = True)
    return None


def _run_on(device, kernel, grid, args, **constexprs):
    """_run on `device` (a torch.device), entering it only when it is not the current device. Returns the
    launcher cache entry used (None: Triton's own launch)."""
    index = device.index
    current = torch.cuda.current_device()
    if index is None or index == current:
        return _run(kernel, grid, args, current, **constexprs)
    with torch.cuda.device(index):
        return _run(kernel, grid, args, index, **constexprs)


# Per weight launch plans: after a weight's first launch, later steps with the same tensors at the same addresses
# skip the operand checks and the specialization key. Keyed by the first state tensor; dropped with it.
_PLANS = {}
PLANNED_LAUNCHES = [0]  # engagement count
_PLANS_ON = os.environ.get("UNSLOTH_OPTIM_LAUNCH_PLANS", "1") != "0"


class _LaunchPlan:
    __slots__ = ("owner", "refs", "ptrs", "mode", "dtype", "n", "sizes", "device", "galign", "grid", "run",
                 "function", "packed", "tail")  # fmt: skip


def _plan(owner, tensors, g, mode):
    """The launch plan for these operands (weight first), or None."""
    if not _PLANS_ON:
        return None
    plan = _PLANS.get(id(owner))
    if plan is None or plan.mode != mode or plan.owner() is not owner:
        return None
    for ref, t, ptr in zip(plan.refs, tensors, plan.ptrs):
        # the kernels index every operand flat: an in-place layout change (transpose_) keeps the address
        if ref() is not t or t.data_ptr() != ptr or not t.is_contiguous():
            return None
    if (
        tensors[0].numel() != plan.n
        or g.dtype != plan.dtype
        or g.numel() != plan.n
        or not g.is_contiguous()
        or g.get_device() != plan.device
        or (g.data_ptr() % 16 == 0) != plan.galign
        or torch.cuda.current_device() != plan.device
        or _hooks_set()
    ):
        return None
    return plan


def _remember(owner, tensors, g, mode, entry, grid, sizes):
    """Keep a plan for the launch that just went through `entry` (a direct-launch cache entry)."""
    if not _PLANS_ON or entry is None or not entry[2] or _TAIL is None:
        return
    compiled = entry[0]
    plan = _LaunchPlan()
    key = id(owner)

    def drop(ref, key = key):
        old = _PLANS.get(key)
        if old is not None and old.owner is ref:
            del _PLANS[key]

    plan.owner = weakref.ref(owner, drop)
    plan.refs = tuple(weakref.ref(t) for t in tensors)
    plan.ptrs = tuple(t.data_ptr() for t in tensors)
    plan.mode, plan.dtype, plan.n, plan.sizes = mode, g.dtype, tensors[0].numel(), sizes
    plan.device = tensors[0].get_device()
    plan.galign = g.data_ptr() % 16 == 0
    plan.grid = (grid[0], grid[1] if len(grid) > 1 else 1, grid[2] if len(grid) > 2 else 1)
    plan.run, plan.function, plan.packed = compiled.run, compiled.function, compiled.packed_metadata
    plan.tail = entry[1] if _TAIL else ()
    _PLANS[key] = plan


def _relaunch(plan, args):
    """Launch through a plan; args[0] is the weight."""
    PLANNED_LAUNCHES[0] += 1
    plan.run(
        *plan.grid,
        _raw_stream(plan.device),
        plan.function,
        plan.packed,
        None,
        None,
        None,
        *args,
        *plan.tail,
    )
    bump_versions((args[0],))


# Where nvcc fused s2 = s2 * beta2 + (1 - beta2) * g * g in the 8-bit kernel, per weight dtype:
# float32 folds the g * g product into the fma, half / bfloat16 the s2 * beta2 one. bitsandbytes' ROCm build
# folds the g * g product for every weight dtype.
_S2_PRODUCT_FMA = {torch.float32: True, torch.float16: not _EXACT, torch.bfloat16: not _EXACT}


def bump_versions(tensors):
    """Bump autograd versions of weights the kernels wrote through raw pointers, as an in-place op would."""
    increment = getattr(torch.autograd.graph, "increment_version", None)
    if increment is None:
        return
    try:
        increment(list(tensors))  # torch >= 2.5 takes a list
        return
    except Exception:
        pass
    for t in tensors:
        try:
            increment(t)
        except Exception:  # no counter (inference tensor)
            pass


class Adam8bitUsageError(ValueError):
    """Operands on another device, or a capture the step cannot be recorded in: the caller's to fix
    (raised as is; the stand-in does not switch to the torch path over it)."""


class Adam8bitUnsupported(ValueError):
    """A dtype / layout these kernels do not take: the torch path steps this weight instead."""


def _check(p, g, *tensors):
    device = p.device
    if any(t.device != device for t in (g, *tensors) if torch.is_tensor(t)):
        raise Adam8bitUsageError(
            f"Unsloth: 8-bit Adam needs the weight, gradient and optimizer state on one device, "
            f"the weight is on {device}"
        )
    if p.dtype not in _S2_PRODUCT_FMA or g.dtype != p.dtype:
        raise Adam8bitUnsupported(
            f"Unsloth: 8-bit Adam needs float32 / float16 / bfloat16 weights and gradients of the "
            f"same dtype, got weight {p.dtype} and gradient {g.dtype}"
        )
    if not (p.is_contiguous() and g.is_contiguous()) or g.numel() != p.numel():
        raise Adam8bitUnsupported(
            "Unsloth: 8-bit Adam needs contiguous weights and gradients of one size"
        )


def _no_temporary_in_capture(step, lr):
    # A scalar turned into a tensor here would be freed while a captured graph still reads it.
    if (
        not (torch.is_tensor(step) and torch.is_tensor(lr))
        and torch.cuda.is_current_stream_capturing()
    ):
        raise Adam8bitUsageError(
            "Unsloth: under CUDA graph capture pass both step and lr as device tensors "
            "(optimizer capturable=True does)"
        )


def adam_8bit_blockwise_step(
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
    eps,
    weight_decay,
    gnorm_scale = 1.0,
    s2_product_fma = None,
    v_floor = False,
    decay_before = None,
):
    """bitsandbytes optimizer_update_8bit_blockwise("adam", ...) in place. step / lr: Python
    numbers, or device tensors (CUDA graph capture). v_floor: a positive second moment keeps a nonzero
    code (embedding state that bitsandbytes keeps in 32-bit)."""
    v_floor = bool(v_floor)
    scale_ptr = torch.is_tensor(gnorm_scale)
    first = decay_first() if decay_before is None else bool(decay_before)
    planned = s2_product_fma is None and type(step) is int and type(lr) is float and not scale_ptr
    if planned:
        tensors = (p, state1, state2, qmap1, qmap2, absmax1, absmax2)
        mode = (float(weight_decay) > 0.0, first, v_floor)
        plan = _plan(state1, tensors, g, mode)
        if plan is not None:
            _relaunch(plan, (p, g, state1, state2, qmap1, qmap2, absmax1, absmax2, plan.n, plan.sizes, step,
                             lr, float(beta1), float(beta2), float(eps), float(weight_decay),
                             float(gnorm_scale)))  # fmt: skip
            return
    _check(p, g, state1, state2, qmap1, qmap2, absmax1, absmax2, step, lr)
    n = p.numel()
    if n == 0:
        return
    blocks = -(n // -BLOCKSIZE)
    capturable = torch.is_tensor(step) or torch.is_tensor(lr)
    if capturable:
        _no_temporary_in_capture(step, lr)
        step = step if torch.is_tensor(step) else torch.tensor(step, device = p.device)
        lr = lr if torch.is_tensor(lr) else torch.tensor(lr, dtype = torch.float32, device = p.device)
    if s2_product_fma is None:
        s2_product_fma = _S2_PRODUCT_FMA[p.dtype]
    grid = (-(blocks // -_ROWS),)
    entry = _run_on(
        p.device,
        _adam8bit_blockwise_kernel,
        grid,
        (
            p,
            g,
            state1,
            state2,
            qmap1,
            qmap2,
            absmax1,
            absmax2,
            n,
            blocks,
            step,
            lr,
            float(beta1),
            float(beta2),
            float(eps),
            float(weight_decay),
            gnorm_scale if scale_ptr else float(gnorm_scale),
        ),
        HAS_DECAY = float(weight_decay) > 0.0,
        DECAY_FIRST = first,
        S2_PRODUCT_FMA = bool(s2_product_fma),
        CAPTURABLE = capturable,
        ROWS = _ROWS,
        BLOCK = BLOCKSIZE,
        EXACT = _EXACT,
        V_FLOOR = v_floor,
        SCALE_PTR = scale_ptr,  # always passed: the launcher needs every trailing constexpr
    )
    if planned:
        _remember(state1, tensors, g, mode, entry, grid, blocks)
    bump_versions((p,))


def adam_32bit_step(
    p,
    g,
    state1,
    state2,
    step,
    lr,
    beta1,
    beta2,
    eps,
    weight_decay,
    gnorm_scale = 1.0,
    decay_before = None,
):
    """gnorm_scale: a number, or a float32 device tensor [gnorm_scale, update_scale], read with no host sync."""
    scale_ptr = torch.is_tensor(gnorm_scale)
    first = decay_first() if decay_before is None else bool(decay_before)
    planned = type(step) is int and type(lr) is float and not scale_ptr
    if planned:
        tensors = (p, state1, state2)
        wd = float(weight_decay)
        mode = (wd > 0.0, first, wd > 0.0 and _fused_decay(p.device, p.dtype))
        plan = _plan(state1, tensors, g, mode)
        if plan is not None:
            _relaunch(plan, (p, g, state1, state2, plan.n, step, lr, float(beta1), float(beta2),
                             float(eps), wd, float(gnorm_scale)))  # fmt: skip
            return
    _check(p, g, state1, state2, step, lr)
    n = p.numel()
    if n == 0:
        return
    capturable = torch.is_tensor(step) or torch.is_tensor(lr)
    if capturable:
        _no_temporary_in_capture(step, lr)
        step = step if torch.is_tensor(step) else torch.tensor(step, device = p.device)
        lr = lr if torch.is_tensor(lr) else torch.tensor(lr, dtype = torch.float32, device = p.device)
    grid = (-(n // -_ELEMS_32),)
    entry = _run_on(
        p.device,
        _adam32bit_kernel,
        grid,
        (
            p,
            g,
            state1,
            state2,
            n,
            step,
            lr,
            float(beta1),
            float(beta2),
            float(eps),
            float(weight_decay),
            gnorm_scale if scale_ptr else float(gnorm_scale),
        ),
        HAS_DECAY = float(weight_decay) > 0.0,
        DECAY_FIRST = first,
        FUSED_DECAY = float(weight_decay) > 0.0 and _fused_decay(p.device, p.dtype),
        CAPTURABLE = capturable,
        BLOCK = _ELEMS_32,
        EXACT = _EXACT,
        SCALE_PTR = scale_ptr,
    )
    if planned:
        _remember(state1, tensors, g, mode, entry, grid, None)
    bump_versions((p,))


_MULTI_BLOCK_32 = 1024  # elements per program, 32-bit state multi-tensor launch
MAX_GROUPS = 4  # param groups one multi-tensor launch can serve


class MultiTensorPlan:
    """Device tables for one multi-tensor launch: weights of one dtype and one state kind (8-bit or
    32-bit) on one device. Weight / state pointers are fixed at build; the gradient row is refreshed
    when a gradient moved; the step counts live on the device and advance in place."""

    def __init__(self, params, states, groups, eight):
        device = params[0].device
        self.eight, self.dtype, self.device = eight, params[0].dtype, device
        self.T = len(params)
        block = BLOCKSIZE * _ROWS if eight else _MULTI_BLOCK_32  # elements per program
        self.block = block
        keys = ("state1", "state2", "absmax1", "absmax2") if eight else ("state1", "state2")
        rows = [[p.data_ptr() for p in params], [0] * self.T]
        rows += [[st[k].data_ptr() for st in states] for k in keys]
        self.grad_ptrs = None
        tensors = list(params) + [st[k] for st in states for k in keys]
        self.aligned = all(t.data_ptr() % 16 == 0 for t in tensors)
        with torch.cuda.device(device):
            self.ptrs = torch.tensor(rows, dtype = torch.int64, device = "cpu").to(device)
            numels = torch.tensor([p.numel() for p in params], dtype = torch.int64, device = "cpu")
            nblocks = -(numels // -block)
            self.blocks = int(nblocks.sum())
            self.numels = numels.to(device)
            self.groups = torch.tensor(groups, dtype = torch.int32, device = "cpu").to(device)
            self.steps = torch.tensor(
                [int(st["step"]) for st in states], dtype = torch.int32, device = "cpu"
            ).to(device)
            self.seeds = torch.full((self.T,), -1, dtype = torch.int64, device = device)
            self.stochastic = False
            if eight and self.T == 1:
                # The T == 1 8-bit kernel never reads these tables; any int32 tensor fills them.
                self.block_t = self.block_j = self.groups
            else:
                starts = torch.cumsum(nblocks, 0) - nblocks
                ids = torch.arange(self.T, dtype = torch.int64, device = device)
                nb = nblocks.to(device)
                self.block_t = torch.repeat_interleave(ids, nb).to(torch.int32)
                self.block_j = (
                    torch.arange(self.blocks, dtype = torch.int64, device = device)
                    - torch.repeat_interleave(starts.to(device), nb)
                ).to(torch.int32)
        self.qmap1 = states[0].get("qmap1") if eight else None
        self.qmap2 = states[0].get("qmap2") if eight else None

    def set_grads(self, grads):
        ptrs = [g.data_ptr() for g in grads]
        if ptrs != self.grad_ptrs:
            # pageable host -> device copy, stream ordered; no device sync
            self.ptrs[1].copy_(
                torch.tensor(ptrs, dtype = torch.int64, device = "cpu"), non_blocking = True
            )
            self.grad_ptrs = ptrs
            self.aligned_grads = all(p % 16 == 0 for p in ptrs)

    def set_seeds(self, seeds):
        """Per weight stochastic rounding seeds for the next launch (-1: round to nearest), or None for none."""
        self.stochastic = seeds is not None and self.dtype is torch.bfloat16
        if self.stochastic:
            self.seeds.copy_(
                torch.tensor(seeds, dtype = torch.int64, device = "cpu"), non_blocking = True
            )

    def launch(
        self,
        group_scalars,
        gnorm_scale = 1.0,
        decay_before = None,
        own = False,
        v_floor = False,
        clip_scale = None,
    ):
        """group_scalars: up to MAX_GROUPS (lr, beta1, beta2, eps, weight_decay) tuples. decay_before: None follows
        decay_first() (bitsandbytes' installed order), True / False pins it. own (adamw_4bit_unsloth): a positive
        second moment never encodes to zero (m / eps would jump the weight), decay and update round to the weight
        dtype once. v_floor: the same second-moment floor with bitsandbytes' weight rounding (8-bit embedding
        state, as adam_8bit_blockwise_step's v_floor). clip_scale: a one element float tensor on this plan's device,
        clip_grad_norm_'s clamped coefficient, applied to each gradient as its in place multiply would have been
        (read on the device, no host sync); None: the gradients are used as they are."""
        if self.blocks == 0:
            return
        first = decay_first() if decay_before is None else bool(decay_before)
        cols = list(zip(*group_scalars))
        pad = lambda xs: [float(x) for x in xs] + [0.0] * (MAX_GROUPS - len(xs))
        scalars = []
        for col in cols:
            scalars += pad(col)
        self.steps.add_(1)
        aligned = self.aligned and self.aligned_grads
        # unread unless CLIP; any device tensor fills the pointer argument
        clip = self.numels if clip_scale is None else clip_scale
        with torch.cuda.device(self.device):
            if self.eight:
                _run(
                    _adam8bit_multi_kernel,
                    (self.blocks,),
                    (self.ptrs, self.numels, self.groups, self.steps, self.block_t, self.block_j,
                     self.T, self.qmap1, self.qmap2, self.seeds, *scalars, float(gnorm_scale), clip),
                    DTYPE = _TL_DTYPE[self.dtype],
                    STOCHASTIC = self.stochastic,
                    DECAY_FIRST = first,
                    S2_PRODUCT_FMA = _S2_PRODUCT_FMA[self.dtype],
                    ALIGNED = aligned,
                    ROWS = _ROWS,
                    BLOCK = BLOCKSIZE,
                    EXACT = _EXACT,
                    OWN = bool(own),
                    V_FLOOR = bool(v_floor) and not own,
                    CLIP = clip_scale is not None,
                )  # fmt: skip
            else:
                _run(
                    _adam32bit_multi_kernel,
                    (self.blocks,),
                    (self.ptrs, self.numels, self.groups, self.steps, self.block_t, self.block_j,
                     self.T, self.seeds, *scalars, float(gnorm_scale), clip),
                    DTYPE = _TL_DTYPE[self.dtype],
                    STOCHASTIC = self.stochastic,
                    DECAY_FIRST = first,
                    FUSED_DECAY = _fused_decay(self.device, self.dtype),
                    ALIGNED = aligned,
                    BLOCK = _MULTI_BLOCK_32,
                    EXACT = _EXACT,
                    CLIP = clip_scale is not None,
                )  # fmt: skip


_TL_DTYPE = {torch.float32: tl.float32, torch.float16: tl.float16, torch.bfloat16: tl.bfloat16}


# Opaque ops for steps inside torch.compile'd code (Dynamo would otherwise trace the launcher).
# A second import of this file under another name reuses the registered ops.
_OPS_NS = "unsloth_bnb_shim"


def _register_ops():
    ops = getattr(torch.ops, _OPS_NS, None)
    if ops is not None and hasattr(ops, "adam8bit_blockwise_step"):
        return
    custom_op = getattr(getattr(torch, "library", None), "custom_op", None)
    if custom_op is None:
        return

    @custom_op(
        f"{_OPS_NS}::adam8bit_blockwise_step",
        mutates_args = ("p", "state1", "state2", "absmax1", "absmax2"),
        device_types = "cuda",
    )
    def _adam8bit_op(
        p: torch.Tensor,
        g: torch.Tensor,
        state1: torch.Tensor,
        state2: torch.Tensor,
        qmap1: torch.Tensor,
        qmap2: torch.Tensor,
        absmax1: torch.Tensor,
        absmax2: torch.Tensor,
        step: int,
        lr: float,
        beta1: float,
        beta2: float,
        eps: float,
        weight_decay: float,
        v_floor: bool = False,
    ) -> None:
        adam_8bit_blockwise_step(
            p, g, state1, state2, qmap1, qmap2, absmax1, absmax2, step, lr, beta1, beta2, eps,
            weight_decay, v_floor = v_floor,
        )  # fmt: skip

    @_adam8bit_op.register_fake
    def _adam8bit_fake(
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
        eps,
        weight_decay,
        v_floor = False,
    ):
        return None

    @custom_op(
        f"{_OPS_NS}::adam32bit_step",
        mutates_args = ("p", "state1", "state2"),
        device_types = "cuda",
    )
    def _adam32bit_op(
        p: torch.Tensor,
        g: torch.Tensor,
        state1: torch.Tensor,
        state2: torch.Tensor,
        step: int,
        lr: float,
        beta1: float,
        beta2: float,
        eps: float,
        weight_decay: float,
    ) -> None:
        adam_32bit_step(p, g, state1, state2, step, lr, beta1, beta2, eps, weight_decay)

    @_adam32bit_op.register_fake
    def _adam32bit_fake(p, g, state1, state2, step, lr, beta1, beta2, eps, weight_decay):
        return None


try:
    _register_ops()
except Exception:  # an older torch without custom_op support: compiled callers graph-break instead
    pass


def compiled_safe_8bit_step(*args, v_floor = False):
    """adam_8bit_blockwise_step through the opaque op when traced (scalar step / lr only)."""
    v_floor = bool(v_floor)
    if torch.compiler.is_compiling() and not (torch.is_tensor(args[8]) or torch.is_tensor(args[9])):
        ops = getattr(torch.ops, _OPS_NS, None)
        if ops is not None and hasattr(ops, "adam8bit_blockwise_step"):
            return ops.adam8bit_blockwise_step(*args, v_floor = v_floor)
    return adam_8bit_blockwise_step(*args, v_floor = v_floor)


def compiled_safe_32bit_step(*args):
    if torch.compiler.is_compiling() and not (torch.is_tensor(args[4]) or torch.is_tensor(args[5])):
        ops = getattr(torch.ops, _OPS_NS, None)
        if ops is not None and hasattr(ops, "adam32bit_step"):
            return ops.adam32bit_step(*args)
    return adam_32bit_step(*args)
