# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Triton SGD (momentum), RMSprop, Adagrad, LARS and LAMB steps with bitsandbytes' 8-bit blockwise or 32-bit state.

SGD, RMSprop and Adagrad follow the SASS of bitsandbytes' CUDA kernels (op order and fma contraction), so weights and
state match bit for bit on NVIDIA. On purpose different: bitsandbytes' 8-bit RMSprop / Adagrad put weight decay into
the second moment only and step with the undecayed gradient; here the step uses the decayed one, as its 32-bit kernel.

LARS / LAMB run two passes: update_norm_* sums the squared update per program, trust_scale turns it into bitsandbytes'
min(max_unorm * |p| / |update|, 1), and the step reads that from the device. bitsandbytes adds block sums with atomics
in any order, so its own norm moves in the last bits from run to run. It has no 8-bit kernel for these two."""

import torch
import triton
import triton.language as tl

from .adam8bit_blockwise import (
    _EXACT,
    _ROWS,
    _S2_PRODUCT_FMA,
    BLOCKSIZE,
    _add,
    _div,
    _fma,
    _fma_moment,
    _mul,
    _plan,
    _pow,
    _quantize,
    _relaunch,
    _remember,
    _run_on,
    _scalars,
    _sqrt,
    _step_weight,
    adam_32bit_step,
    bump_versions,
    decay_first,
)
from .lion_ademamix_8bit import _ELEMS_32, _absmax, _check, _rcp, _signed_codes
from .triton_launch import tag_compile_cache

__all__ = ["one_state_step", "lamb_step", "trust_scale"]

_KINDS = {"momentum": 0, "lars": 0, "rmsprop": 1, "adagrad": 2}


@triton.jit
def _moment(s, g, beta1, STEP, KIND: tl.constexpr,  # 0 momentum, 1 rmsprop, 2 adagrad
            EIGHT: tl.constexpr,  # 8-bit state: nvcc grouped rmsprop's product differently
            EXACT: tl.constexpr):  # fmt: skip  # PTX fast-math ops, else IEEE
    if KIND == 0:
        s = tl.where(STEP == 1, g, _fma(s, beta1, g, EXACT))
    elif KIND == 1:
        rest = _add(1.0 + tl.zeros(g.shape, tl.float32), -beta1, EXACT)
        if EIGHT:
            s = _fma(rest, _mul(g, g, EXACT), _mul(s, beta1, EXACT), EXACT)
        else:
            s = _fma(s, beta1, _mul(g, _mul(rest, g, EXACT), EXACT), EXACT)
    else:
        s = _fma(g, g, s, EXACT)
    return s


@triton.jit
def _stepped(p, s, g, lr, EPS, scale, KIND: tl.constexpr,  # 0 momentum, 1 rmsprop, 2 adagrad
             ONE_FMA: tl.constexpr,  # lr * update and the subtraction in one fma, else lr * update rounds first
             EXACT: tl.constexpr):  # fmt: skip  # PTX fast-math ops, else IEEE
    x = s
    if KIND != 0:
        x = _div(g, _add(_sqrt(s, EXACT), EPS + tl.zeros(s.shape, tl.float32), EXACT), EXACT)
    if ONE_FMA:
        out = _fma(-x, lr, p, EXACT)
    else:
        out = _fma(_mul(x, -lr, EXACT), scale, p, EXACT)
    return out


@triton.jit(do_not_specialize = ["N", "N_BLOCKS", "STEP"])
def _one_state_8bit_kernel(
    P,
    G,
    S1,
    Q1,
    A1,
    N,
    N_BLOCKS,
    STEP,
    LR,
    BETA1,
    EPS,
    WEIGHT_DECAY,
    SCALE,  # SCALED: device pointer to the trust scale
    OUT,  # NORM: float32 [programs], the squared update norm of each program
    KIND: tl.constexpr,  # 0 momentum / LARS, 1 rmsprop, 2 adagrad
    HAS_DECAY: tl.constexpr,  # weight_decay > 0
    SCALED: tl.constexpr,  # LARS: scale the update
    NORM: tl.constexpr,  # only sum the squared update into OUT, change nothing
    ROWS: tl.constexpr,  # 256-element quantization blocks per program
    BLOCK: tl.constexpr,  # quantization block size: elements per row
    EXACT: tl.constexpr,  # PTX fast-math ops (NVIDIA) vs IEEE (ROCm, interpreter): per process
):
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * ROWS + tl.arange(0, ROWS)
    offs = rows[:, None] * BLOCK + tl.arange(0, BLOCK)[None, :]
    valid = offs < N
    row_valid = rows < N_BLOCKS
    one = tl.full((ROWS, BLOCK), 1.0, tl.float32)
    beta1 = BETA1 * one
    lr = LR * one
    g = _mul(tl.load(G + offs, valid, 0.0).to(tl.float32), one, EXACT)
    p_in = tl.load(P + offs, valid, 0.0)
    p = p_in.to(tl.float32)
    if HAS_DECAY:
        g = _fma(p, WEIGHT_DECAY * one, g, EXACT)
    # Padding as bitsandbytes' block loads: gradient and weight 0, code 128.
    codes = tl.load(S1 + offs, valid, 128).to(tl.int32)
    s1 = _mul(tl.load(Q1 + codes), tl.load(A1 + rows, row_valid, 0.0)[:, None], EXACT)
    s1 = _moment(s1, g, beta1, STEP, KIND, True, EXACT)
    if NORM:
        s1 = tl.where(valid, s1, 0.0)
        tl.store(OUT + pid, tl.sum(tl.sum(s1 * s1, axis = 1), axis = 0))
    else:
        new1 = _absmax(s1)
        tl.store(A1 + rows, new1, row_valid)
        scale = one
        if SCALED:
            scale = tl.load(SCALE) * one
        p = _stepped(p, s1, g, lr, EPS, scale, KIND, not SCALED, EXACT)
        tl.store(P + offs, p.to(p_in.dtype), valid)
        tl.store(S1 + offs, _signed_codes(Q1, s1, new1, EXACT), valid)


@triton.jit(do_not_specialize = ["N", "STEP"])
def _one_state_32bit_kernel(
    P,
    G,
    S1,
    N,
    STEP,
    LR,
    BETA1,
    EPS,
    WEIGHT_DECAY,
    SCALE,  # SCALED: device pointer to the trust scale
    OUT,  # NORM: float32 [programs], the squared update norm of each program
    KIND: tl.constexpr,  # 0 momentum / LARS, 1 rmsprop, 2 adagrad
    HAS_DECAY: tl.constexpr,  # weight_decay > 0
    ROUND_G: tl.constexpr,  # float16: bitsandbytes stores the decayed gradient back into its dtype
    SCALED: tl.constexpr,  # LARS: scale the update
    NORM: tl.constexpr,  # only sum the squared update into OUT, change nothing
    BLOCK: tl.constexpr,  # elements per program
    EXACT: tl.constexpr,  # PTX fast-math ops (NVIDIA) vs IEEE (ROCm, interpreter): per process
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    valid = offs < N
    one = tl.full((BLOCK,), 1.0, tl.float32)
    beta1 = BETA1 * one
    lr = LR * one
    g_in = tl.load(G + offs, valid, 0.0)
    g = _mul(g_in.to(tl.float32), one, EXACT)
    p_in = tl.load(P + offs, valid, 0.0)
    p = p_in.to(tl.float32)
    if ROUND_G:
        g = g.to(g_in.dtype).to(tl.float32)
    if HAS_DECAY:
        if ROUND_G:
            g = _fma(p, WEIGHT_DECAY * one, g, EXACT).to(g_in.dtype).to(tl.float32)
        else:
            g = _add(g, _mul(p, WEIGHT_DECAY * one, EXACT), EXACT)
    s1 = _moment(tl.load(S1 + offs, valid, 0.0), g, beta1, STEP, KIND, False, EXACT)
    if NORM:
        tl.store(OUT + pid, tl.sum(s1 * s1, axis = 0))
    else:
        scale = one
        if SCALED:
            scale = tl.load(SCALE) * one
        p = _stepped(p, s1, g, lr, EPS, scale, KIND, KIND == 2, EXACT)
        tl.store(P + offs, p.to(p_in.dtype), valid)
        tl.store(S1 + offs, s1, valid)


@triton.jit
def _squared_lamb_update(s1, s2, STEP, BETA1, BETA2, EPS,
                         EXACT: tl.constexpr):  # fmt: skip  # PTX fast-math ops, else IEEE
    one = tl.full(s1.shape, 1.0, tl.float32)
    step = STEP.to(tl.float32) * one
    c1 = _rcp(_add(one, -_pow(BETA1 * one, step, EXACT), EXACT), EXACT)
    c2 = _rcp(_add(one, -_pow(BETA2 * one, step, EXACT), EXACT), EXACT)
    den = _add(_sqrt(_mul(s2, c2, EXACT), EXACT), EPS * one, EXACT)
    x = _div(_mul(s1, c1, EXACT), den, EXACT)
    return x * x


@triton.jit(do_not_specialize = ["N", "N_BLOCKS", "STEP"])
def _lamb_8bit_kernel(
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
    STEP,
    LR,
    BETA1,
    BETA2,
    EPS,
    WEIGHT_DECAY,
    SCALE,  # SCALED: device pointer to the trust scale
    OUT,  # NORM: float32 [programs], the squared update norm of each program
    HAS_DECAY: tl.constexpr,  # weight_decay > 0
    DECAY_FIRST: tl.constexpr,  # decay the weight before the step (bitsandbytes >= 0.51), else after
    S2_PRODUCT_FMA: tl.constexpr,  # where nvcc contracted the second moment's update for this weight dtype
    SCALED: tl.constexpr,  # scale the update (max_unorm > 0)
    NORM: tl.constexpr,  # only sum the squared update into OUT, change nothing
    ROWS: tl.constexpr,  # 256-element quantization blocks per program
    BLOCK: tl.constexpr,  # quantization block size: elements per row
    EXACT: tl.constexpr,  # PTX fast-math ops (NVIDIA) vs IEEE (ROCm, interpreter): per process
):
    # 8-bit Adam (adam8bit_blockwise.py) with the trust scale on the step
    pid = tl.program_id(0).to(tl.int64)
    rows = pid * ROWS + tl.arange(0, ROWS)
    offs = rows[:, None] * BLOCK + tl.arange(0, BLOCK)[None, :]
    valid = offs < N
    row_valid = rows < N_BLOCKS
    beta1, beta2, correction2, step_size, decay = _scalars(
        STEP, LR, BETA1, BETA2, WEIGHT_DECAY, (ROWS, 1), False, EXACT
    )
    one = tl.full((ROWS, 1), 1.0, tl.float32)
    g = tl.load(G + offs, valid, 0.0).to(tl.float32)
    c1 = tl.load(S1 + offs, valid, 128).to(tl.int32)
    c2 = tl.load(S2 + offs, valid, 0).to(tl.int32)
    finite = (g == g) & (tl.abs(g) != float("inf"))
    s1 = _mul(tl.load(Q1 + c1), tl.load(A1 + rows, row_valid, 0.0)[:, None], EXACT)
    s2 = _mul(tl.load(Q2 + c2), tl.load(A2 + rows, row_valid, 0.0)[:, None], EXACT)
    w2g = _mul(_add(one, -beta2, EXACT), g, EXACT)
    if S2_PRODUCT_FMA:
        s2 = _fma_moment(w2g, g, _mul(s2, beta2, EXACT), EXACT)
    else:
        s2 = _fma(s2, beta2, _mul(g, w2g, EXACT), EXACT)
    s1 = _fma_moment(_add(one, -beta1, EXACT), g, _mul(s1, beta1, EXACT), EXACT)
    s1 = tl.where(finite, s1, 0.0)
    s2 = tl.where(finite, s2, 0.0)
    if NORM:
        x2 = _squared_lamb_update(s1, s2, STEP, BETA1, BETA2, EPS, EXACT)
        x2 = tl.where(finite & valid, x2, 0.0)
        tl.store(OUT + pid, tl.sum(tl.sum(x2, axis = 1), axis = 0))
    else:
        new1 = tl.max(tl.abs(s1), axis = 1)
        new2 = tl.max(tl.abs(s2), axis = 1)
        tl.store(A1 + rows, new1, row_valid)
        tl.store(A2 + rows, new2, row_valid)
        if SCALED:
            step_size = _mul(tl.load(SCALE) * one, step_size, EXACT)
        p_in = tl.load(P + offs, valid, 0.0)
        denom = _fma(correction2, EPS + tl.zeros((ROWS, 1), tl.float32), _sqrt(s2, EXACT), EXACT)
        p = _step_weight(
            p_in.to(tl.float32),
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
        tl.store(S1 + offs, _signed_codes(Q1, s1, new1, EXACT), valid)
        q2 = _quantize(Q2, _div(s2, new2[:, None], EXACT), False, EXACT)
        tl.store(S2 + offs, q2.to(tl.uint8), valid)


@triton.jit(do_not_specialize = ["N", "STEP"])
def _lamb_32bit_norm_kernel(
    P,  # unused: the launch plan belongs to the weight
    G,
    S1,
    S2,
    N,
    STEP,
    BETA1,
    BETA2,
    EPS,
    OUT,
    BLOCK: tl.constexpr,  # elements per program
    EXACT: tl.constexpr,  # PTX fast-math ops (NVIDIA) vs IEEE (ROCm, interpreter): per process
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    valid = offs < N
    one = tl.full((BLOCK,), 1.0, tl.float32)
    beta1 = BETA1 * one
    beta2 = BETA2 * one
    g = tl.load(G + offs, valid, 0.0).to(tl.float32)
    s1 = tl.load(S1 + offs, valid, 0.0)
    s2 = tl.load(S2 + offs, valid, 0.0)
    s1 = _fma(s1, beta1, _mul(_add(one, -beta1, EXACT), g, EXACT), EXACT)
    s2 = _fma(s2, beta2, _mul(_add(one, -beta2, EXACT), _mul(g, g, EXACT), EXACT), EXACT)
    x2 = _squared_lamb_update(s1, s2, STEP, BETA1, BETA2, EPS, EXACT)
    tl.store(OUT + pid, tl.sum(tl.where(valid, x2, 0.0), axis = 0))


tag_compile_cache(__file__)


def trust_scale(p, unorm_vec, max_unorm):
    """bitsandbytes' factor on the update, from its squared norm. A weight that is all zero (LoRA B, a fresh bias)
    steps unscaled, as LARS / LAMB define it: bitsandbytes scales it by 0, so it never leaves zero."""
    norm = torch.linalg.vector_norm(p, dtype = torch.float32)
    update = torch.sqrt(unorm_vec[0])
    limit = norm * max_unorm
    return torch.where((update > limit) & (norm > 0), limit / update, 1.0)


def _launch(kernel, owner, tensors, g, mode, grid, args, **constexprs):
    """Run `kernel` for the weight tensors[0], through the plan kept on `owner` after its first launch."""
    plan = _plan(owner, tensors, g, mode)
    if plan is not None:
        _relaunch(plan, args)
        return
    entry = _run_on(tensors[0].device, kernel, grid, args, EXACT = _EXACT, **constexprs)
    _remember(owner, tensors, g, mode, entry, grid, None)
    bump_versions((tensors[0],))


def one_state_step(
    name,
    p,
    g,
    state,
    step,
    lr,
    beta1,
    eps,
    weight_decay,
    max_unorm = 0.0,
):
    """bitsandbytes' "momentum" / "rmsprop" / "adagrad" / "lars" update in place, on an Optimizer1State state dict."""
    n = p.numel()
    state1 = state["state1"]
    eight = state1.dtype == torch.uint8
    kind = _KINDS[name]
    scaled = max_unorm > 0.0
    blocks = -(n // -BLOCKSIZE)
    if eight:
        qmap, absmax = state["qmap1"], state["absmax1"]
        layout = (
            (state1, torch.uint8, n),
            (qmap, torch.float32, 256),
            (absmax, torch.float32, blocks),
        )
        tensors, sizes = (p, state1, qmap, absmax), (n, blocks)
        kernel = _one_state_8bit_kernel
        grid = (-(blocks // -_ROWS),)
        shape = dict(ROWS = _ROWS, BLOCK = BLOCKSIZE)
    else:
        layout = ((state1, torch.float32, n),)
        tensors, sizes = (p, state1), (n,)
        kernel = _one_state_32bit_kernel
        grid = (-(n // -_ELEMS_32),)
        shape = dict(ROUND_G = p.dtype == torch.float16, BLOCK = _ELEMS_32)
    _check(f"{name} with {8 if eight else 32}-bit state", p, g, layout)
    if n == 0:
        return
    decay = float(weight_decay)
    args = (p, g, *tensors[1:], *sizes, step, float(lr), float(beta1), float(eps), decay)
    scale = 0.0
    if scaled:
        unorm_vec = state["unorm_vec"]
        out = torch.empty(grid[0], dtype = torch.float32, device = p.device)
        # without this step's weight decay, as bitsandbytes' norm kernel
        _launch(kernel, unorm_vec, tensors, g, ("norm", kind), grid, (*args, 0.0, out),
                KIND = kind, HAS_DECAY = False, SCALED = False, NORM = True, **shape)  # fmt: skip
        torch.sum(out, 0, keepdim = True, out = unorm_vec)
        scale = trust_scale(p, unorm_vec, max_unorm)
    mode = (kind, decay > 0.0, scaled)
    _launch(kernel, state1, tensors, g, mode, grid, (*args, scale, 0.0),
            KIND = kind, HAS_DECAY = decay > 0.0, SCALED = scaled, NORM = False, **shape)  # fmt: skip


def lamb_step(
    p,
    g,
    state,
    step,
    lr,
    beta1,
    beta2,
    eps,
    weight_decay,
    max_unorm = 0.0,
):
    """bitsandbytes' "lamb" update (Adam with the trust scale) in place, on an Optimizer2State state dict."""
    n = p.numel()
    state1, state2 = state["state1"], state["state2"]
    eight = state1.dtype == torch.uint8
    blocks = -(n // -BLOCKSIZE)
    if eight:
        qmaps, absmax = (state["qmap1"], state["qmap2"]), (state["absmax1"], state["absmax2"])
        layout = (
            *((t, torch.uint8, n) for t in (state1, state2)),
            *((t, torch.float32, 256) for t in qmaps),
            *((t, torch.float32, blocks) for t in absmax),
        )
    else:
        layout = ((state1, torch.float32, n), (state2, torch.float32, n))
    _check(f"LAMB with {8 if eight else 32}-bit state", p, g, layout)
    if n == 0:
        return
    lr, decay = float(lr), float(weight_decay)
    beta1, beta2, eps = float(beta1), float(beta2), float(eps)
    scaled = max_unorm > 0.0
    grid = (-(blocks // -_ROWS),) if eight else (-(n // -_ELEMS_32),)
    out = torch.empty(grid[0], dtype = torch.float32, device = p.device) if scaled else 0.0
    unorm_vec = state.get("unorm_vec")
    if not eight:
        scales = 1.0
        if scaled:
            _launch(_lamb_32bit_norm_kernel, unorm_vec, (p, state1, state2), g, ("norm",), grid,
                    (p, g, state1, state2, n, step, beta1, beta2, eps, out), BLOCK = _ELEMS_32)  # fmt: skip
            torch.sum(out, 0, keepdim = True, out = unorm_vec)
            scale = trust_scale(p, unorm_vec, max_unorm)
            scales = torch.stack((torch.ones_like(scale), scale))
        adam_32bit_step(p, g, state1, state2, step, lr, beta1, beta2, eps, decay, scales)
        return
    tensors = (p, state1, state2, *qmaps, *absmax)
    args = (p, g, *tensors[1:], n, blocks, step, lr, beta1, beta2, eps, decay)
    const = dict(HAS_DECAY = decay > 0.0, DECAY_FIRST = decay_first(), ROWS = _ROWS, BLOCK = BLOCKSIZE,
                 S2_PRODUCT_FMA = _S2_PRODUCT_FMA[p.dtype])  # fmt: skip
    mode = (const["HAS_DECAY"], const["DECAY_FIRST"], scaled)
    scale = 0.0
    if scaled:
        _launch(_lamb_8bit_kernel, unorm_vec, tensors, g, ("norm", *mode), grid, (*args, 0.0, out),
                SCALED = False, NORM = True, **const)  # fmt: skip
        torch.sum(out, 0, keepdim = True, out = unorm_vec)
        scale = trust_scale(p, unorm_vec, max_unorm)
    _launch(_lamb_8bit_kernel, state1, tensors, g, mode, grid, (*args, scale, 0.0),
            SCALED = scaled, NORM = False, **const)  # fmt: skip
