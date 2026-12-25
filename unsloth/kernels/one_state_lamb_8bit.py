# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Triton SGD (momentum), RMSprop, Adagrad, LARS and LAMB steps with bitsandbytes' 8-bit blockwise or 32-bit state, for
all weights of one dtype and state kind in one launch.

SGD, RMSprop and Adagrad follow the SASS of bitsandbytes' CUDA kernels (op order and fma contraction), so weights and
state match bit for bit on NVIDIA. On purpose different: bitsandbytes' 8-bit RMSprop / Adagrad put weight decay into
the second moment only and step with the undecayed gradient; here the step uses the decayed one, as its 32-bit kernel.

LARS / LAMB take three launches: squared norms of update and weight per program, their sums and the trust scale
min(max_unorm * |p| / |update|, 1) per weight, then the step. The sums run in a fixed order, so a step repeats bit for
bit; bitsandbytes adds its blocks with atomics in any order. It has no 8-bit kernel for these two."""

import torch
import triton
import triton.language as tl

from .adam8bit_blockwise import (
    _EXACT,
    _ROWS,
    _S2_PRODUCT_FMA,
    _TL_DTYPE,
    BLOCKSIZE,
    MAX_GROUPS,
    _add,
    _div,
    _fma,
    _fma_moment,
    _fused_decay,
    _mul,
    _pow,
    _quantize,
    _run,
    _scalars,
    _sqrt,
    _tensor_args,
    _write_weight,
    bump_versions,
    decay_first,
)
from .lion_ademamix_8bit import _absmax, _rcp, _signed_codes
from .triton_launch import tag_compile_cache

__all__ = ["StepPlan", "MAX_GROUPS"]

_KINDS = {"momentum": 0, "lars": 0, "rmsprop": 1, "adagrad": 2, "lamb": None}
_PER_PROGRAM = _ROWS * BLOCKSIZE  # elements
_KEYS = ("state1", "state2", "absmax1", "absmax2", "unorm_vec")


@triton.jit
def _load(BASE, offs, valid, other, TYPE: tl.constexpr,  # what BASE points at
          ALIGNED: tl.constexpr):  # fmt: skip  # BASE is 16 byte aligned
    ptr = BASE.to(tl.pointer_type(TYPE))
    if ALIGNED:
        ptr = tl.multiple_of(ptr, 16)
    return ptr, tl.load(ptr + offs, valid, other)


@triton.jit
def _moment(s, g, beta1, step, KIND: tl.constexpr,  # 0 momentum, 1 rmsprop, 2 adagrad
            EIGHT: tl.constexpr,  # 8-bit state: nvcc grouped rmsprop's product differently
            EXACT: tl.constexpr):  # fmt: skip  # PTX fast-math ops, else IEEE
    if KIND == 0:
        s = tl.where(step == 1, g, _fma(s, beta1, g, EXACT))
    elif KIND == 1:
        rest = _add(1.0 + tl.zeros(g.shape, tl.float32), -beta1, EXACT)
        if EIGHT:
            s = _fma(rest, _mul(g, g, EXACT), _mul(s, beta1, EXACT), EXACT)
        else:
            s = _fma(s, beta1, _mul(g, _mul(rest, g, EXACT), EXACT), EXACT)
    else:
        s = _fma(g, g, s, EXACT)
    return s


@triton.jit(do_not_specialize = ["T", "PROGRAMS", "AGE"])
def _one_state_kernel(
    TABLE,  # int64 [11, T]: addresses of weight, gradient and _KEYS, then size, param group, step, first program
    WEIGHT_OF,  # int32 [programs]: the weight of each program
    T,
    PROGRAMS,
    AGE,  # steps since TABLE was built, this one included
    Q1,
    SCALE,  # SCALED: float32 [T], the trust scale of each weight
    NORMS,  # NORM: float32 [2, programs], squared norms of update and weight
    LR0, LR1, LR2, LR3, B10, B11, B12, B13, B20, B21, B22, B23,
    EPS0, EPS1, EPS2, EPS3, WD0, WD1, WD2, WD3,
    KIND: tl.constexpr,  # 0 momentum / LARS, 1 rmsprop, 2 adagrad
    EIGHT: tl.constexpr,  # 8-bit blockwise state, else float32
    SCALED: tl.constexpr,  # LARS: scale the update
    NORM: tl.constexpr,  # only sum the squares into NORMS, change nothing
    ROUND_G: tl.constexpr,  # float16, 32-bit state: bitsandbytes stores the decayed gradient back into its dtype
    DTYPE: tl.constexpr,  # weight and gradient dtype
    ALIGNED: tl.constexpr,  # every address 16 byte aligned
    ROWS: tl.constexpr,  # 256-element quantization blocks per program
    BLOCK: tl.constexpr,  # quantization block size: elements per row
    EXACT: tl.constexpr,  # PTX fast-math ops (NVIDIA) vs IEEE (ROCm, interpreter): per process
):  # fmt: skip
    pid = tl.program_id(0)
    t = tl.load(WEIGHT_OF + pid)
    n = tl.load(TABLE + 7 * T + t)
    _, step, lr, beta1, _, eps, wd = _tensor_args(
        t, TABLE + 8 * T, TABLE + 9 * T, LR0, LR1, LR2, LR3, B10, B11, B12, B13, B20, B21, B22, B23,
        EPS0, EPS1, EPS2, EPS3, WD0, WD1, WD2, WD3,
    )  # fmt: skip
    step = step + AGE
    rows = (pid - tl.load(TABLE + 10 * T + t)) * ROWS + tl.arange(0, ROWS)
    offs = rows[:, None] * BLOCK + tl.arange(0, BLOCK)[None, :]
    valid = offs < n
    row_valid = rows * BLOCK < n
    one = tl.full((ROWS, BLOCK), 1.0, tl.float32)
    beta1 = beta1 * one
    lr = lr * one
    P, p_in = _load(tl.load(TABLE + t), offs, valid, 0.0, DTYPE, ALIGNED)
    _, g_in = _load(tl.load(TABLE + T + t), offs, valid, 0.0, DTYPE, ALIGNED)
    p = p_in.to(tl.float32)
    g = _mul(g_in.to(tl.float32), one, EXACT)
    if not NORM:  # bitsandbytes' norm leaves out this step's weight decay
        if ROUND_G:
            decayed = _fma(p, wd * one, g, EXACT).to(DTYPE).to(tl.float32)
        elif EIGHT:
            decayed = _fma(p, wd * one, g, EXACT)
        else:
            decayed = _add(g, _mul(p, wd * one, EXACT), EXACT)
        g = tl.where(wd > 0.0, decayed, g)
    s_at = tl.load(TABLE + 2 * T + t)
    if EIGHT:
        # Padding as bitsandbytes' block loads: gradient and weight 0, code 128.
        S1, codes = _load(s_at, offs, valid, 128, tl.uint8, ALIGNED)
        A1 = tl.load(TABLE + 4 * T + t).to(tl.pointer_type(tl.float32))
        s1 = tl.load(Q1 + codes.to(tl.int32))
        s1 = _mul(s1, tl.load(A1 + rows, row_valid, 0.0)[:, None], EXACT)
    else:
        S1, s1 = _load(s_at, offs, valid, 0.0, tl.float32, ALIGNED)
    s1 = _moment(s1, g, beta1, step, KIND, EIGHT, EXACT)
    if NORM:
        s1 = tl.where(valid, s1, 0.0)
        tl.store(NORMS + pid, tl.sum(tl.sum(s1 * s1, axis = 1), axis = 0))
        tl.store(NORMS + PROGRAMS + pid, tl.sum(tl.sum(p * p, axis = 1), axis = 0))
    else:
        x = s1
        if KIND != 0:
            x = _div(g, _add(_sqrt(s1, EXACT), eps * one, EXACT), EXACT)
        if KIND == 2 or (EIGHT and not SCALED):
            p = _fma(-x, lr, p, EXACT)
        else:  # nvcc rounds lr * update first
            scale = one
            if SCALED:
                scale = tl.load(SCALE + t) * one
            p = _fma(_mul(x, -lr, EXACT), scale, p, EXACT)
        tl.store(P + offs, p.to(DTYPE), valid)
        if EIGHT:
            new1 = _absmax(s1)
            tl.store(A1 + rows, new1, row_valid)
            tl.store(S1 + offs, _signed_codes(Q1, s1, new1, EXACT), valid)
        else:
            tl.store(S1 + offs, s1, valid)


@triton.jit(do_not_specialize = ["T", "PROGRAMS", "AGE"])
def _lamb_kernel(
    TABLE,  # as _one_state_kernel's
    WEIGHT_OF,
    T,
    PROGRAMS,
    AGE,
    Q1,
    Q2,
    SCALE,  # SCALED: float32 [T], the trust scale of each weight
    NORMS,  # NORM: float32 [2, programs], squared norms of update and weight
    LR0, LR1, LR2, LR3, B10, B11, B12, B13, B20, B21, B22, B23,
    EPS0, EPS1, EPS2, EPS3, WD0, WD1, WD2, WD3,
    DECAY_FIRST: tl.constexpr,  # decay the weight before the step (bitsandbytes >= 0.51), else after
    FUSED_DECAY: tl.constexpr,  # float32 decay and step in one fma, 32-bit state below sm_100
    S2_PRODUCT_FMA: tl.constexpr,  # where nvcc contracted the 8-bit second moment's update for this weight dtype
    EIGHT: tl.constexpr,  # 8-bit blockwise state, else float32
    SCALED: tl.constexpr,  # scale the update (max_unorm > 0)
    NORM: tl.constexpr,  # only sum the squares into NORMS, change nothing
    DTYPE: tl.constexpr,  # weight and gradient dtype
    ALIGNED: tl.constexpr,  # every address 16 byte aligned
    ROWS: tl.constexpr,  # 256-element quantization blocks per program
    BLOCK: tl.constexpr,  # quantization block size: elements per row
    EXACT: tl.constexpr,  # PTX fast-math ops (NVIDIA) vs IEEE (ROCm, interpreter): per process
):  # fmt: skip
    # Adam as in adam8bit_blockwise.py, with the trust scale on the step
    pid = tl.program_id(0)
    t = tl.load(WEIGHT_OF + pid)
    n = tl.load(TABLE + 7 * T + t)
    _, step, lr, b1, b2, eps, wd = _tensor_args(
        t, TABLE + 8 * T, TABLE + 9 * T, LR0, LR1, LR2, LR3, B10, B11, B12, B13, B20, B21, B22, B23,
        EPS0, EPS1, EPS2, EPS3, WD0, WD1, WD2, WD3,
    )  # fmt: skip
    step = step + AGE
    rows = (pid - tl.load(TABLE + 10 * T + t)) * ROWS + tl.arange(0, ROWS)
    offs = rows[:, None] * BLOCK + tl.arange(0, BLOCK)[None, :]
    valid = offs < n
    row_valid = rows * BLOCK < n
    beta1, beta2, correction2, step_size, decay = _scalars(
        step, lr, b1, b2, wd, (ROWS, 1), False, EXACT
    )
    one = tl.full((ROWS, 1), 1.0, tl.float32)
    P, p_in = _load(tl.load(TABLE + t), offs, valid, 0.0, DTYPE, ALIGNED)
    _, g_in = _load(tl.load(TABLE + T + t), offs, valid, 0.0, DTYPE, ALIGNED)
    p = p_in.to(tl.float32)
    g = g_in.to(tl.float32)
    s1_at, s2_at = tl.load(TABLE + 2 * T + t), tl.load(TABLE + 3 * T + t)
    if EIGHT:
        finite = (g == g) & (tl.abs(g) != float("inf"))
        S1, c1 = _load(s1_at, offs, valid, 128, tl.uint8, ALIGNED)
        S2, c2 = _load(s2_at, offs, valid, 0, tl.uint8, ALIGNED)
        A1 = tl.load(TABLE + 4 * T + t).to(tl.pointer_type(tl.float32))
        A2 = tl.load(TABLE + 5 * T + t).to(tl.pointer_type(tl.float32))
        s1 = tl.load(Q1 + c1.to(tl.int32))
        s2 = tl.load(Q2 + c2.to(tl.int32))
        s1 = _mul(s1, tl.load(A1 + rows, row_valid, 0.0)[:, None], EXACT)
        s2 = _mul(s2, tl.load(A2 + rows, row_valid, 0.0)[:, None], EXACT)
        w2g = _mul(_add(one, -beta2, EXACT), g, EXACT)
        if S2_PRODUCT_FMA:
            s2 = _fma_moment(w2g, g, _mul(s2, beta2, EXACT), EXACT)
        else:
            s2 = _fma(s2, beta2, _mul(g, w2g, EXACT), EXACT)
        s1 = _fma_moment(_add(one, -beta1, EXACT), g, _mul(s1, beta1, EXACT), EXACT)
        s1 = tl.where(finite, s1, 0.0)
        s2 = tl.where(finite, s2, 0.0)
    else:
        finite = valid
        S1, s1 = _load(s1_at, offs, valid, 0.0, tl.float32, ALIGNED)
        S2, s2 = _load(s2_at, offs, valid, 0.0, tl.float32, ALIGNED)
        g = _mul(g, one, EXACT)
        s1 = _fma(s1, beta1, _mul(_add(one, -beta1, EXACT), g, EXACT), EXACT)
        s2 = _fma(s2, beta2, _mul(_add(one, -beta2, EXACT), _mul(g, g, EXACT), EXACT), EXACT)
    if NORM:
        at = step.to(tl.float32) * one
        rc1 = _rcp(_add(one, -_pow(beta1, at, EXACT), EXACT), EXACT)
        rc2 = _rcp(_add(one, -_pow(beta2, at, EXACT), EXACT), EXACT)
        den = _add(_sqrt(_mul(s2, rc2, EXACT), EXACT), eps * one, EXACT)
        x = tl.where(finite & valid, _div(_mul(s1, rc1, EXACT), den, EXACT), 0.0)
        tl.store(NORMS + pid, tl.sum(tl.sum(x * x, axis = 1), axis = 0))
        tl.store(NORMS + PROGRAMS + pid, tl.sum(tl.sum(p * p, axis = 1), axis = 0))
    else:
        if SCALED:
            step_size = _mul(tl.load(SCALE + t) * one, step_size, EXACT)
        denom = _fma(correction2, eps * one, _sqrt(s2, EXACT), EXACT)
        p = _write_weight(
            p, p_in, offs, step_size, _div(s1, denom, EXACT), decay, wd, -1, DTYPE, False, DECAY_FIRST,
            FUSED_DECAY, EXACT,
        )  # fmt: skip
        tl.store(P + offs, p, finite & valid)
        if EIGHT:
            new1 = tl.max(tl.abs(s1), axis = 1)
            new2 = tl.max(tl.abs(s2), axis = 1)
            tl.store(A1 + rows, new1, row_valid)
            tl.store(A2 + rows, new2, row_valid)
            tl.store(S1 + offs, _signed_codes(Q1, s1, new1, EXACT), valid)
            q2 = _quantize(Q2, _div(s2, new2[:, None], EXACT), False, EXACT)
            tl.store(S2 + offs, q2.to(tl.uint8), valid)
        else:
            tl.store(S1 + offs, s1, valid)
            tl.store(S2 + offs, s2, valid)


@triton.jit(do_not_specialize = ["T", "PROGRAMS"])
def _trust_scale_kernel(
    TABLE,  # as _one_state_kernel's
    T,
    PROGRAMS,
    NORMS,  # float32 [2, programs]
    SCALE,  # float32 [T]
    MAX_UNORM,
    PER_PROGRAM: tl.constexpr,  # weight elements one entry of NORMS covers
    BLOCK: tl.constexpr,  # entries of NORMS added at once
):
    t = tl.program_id(0)
    first = tl.load(TABLE + 10 * T + t)
    count = (tl.load(TABLE + 7 * T + t) + PER_PROGRAM - 1) // PER_PROGRAM
    update = 0.0
    weight = 0.0
    for at in range(0, count, BLOCK):
        i = at + tl.arange(0, BLOCK)
        update += tl.sum(tl.load(NORMS + first + i, i < count, 0.0), axis = 0)
        weight += tl.sum(tl.load(NORMS + PROGRAMS + first + i, i < count, 0.0), axis = 0)
    tl.store(tl.load(TABLE + 6 * T + t).to(tl.pointer_type(tl.float32)), update)
    # A weight that is all zero (LoRA B, a fresh bias) steps unscaled, as LARS / LAMB define it: bitsandbytes scales
    # it by 0, so it never leaves zero.
    update = tl.sqrt(update)
    limit = MAX_UNORM * tl.sqrt(weight)
    scale = tl.where((update > limit) & (weight > 0.0), limit / update, 1.0)
    tl.store(SCALE + t, scale)


tag_compile_cache(__file__)


class StepPlan:
    """The launch table of weights that step together: one device, one weight dtype, one kind of state. It holds
    addresses, so sign(members) must still give the plan's signature; gradients may move."""

    def __init__(self, name, members, signature):
        """members: (weight, its state dict, param group slot below MAX_GROUPS) of non-empty weights."""
        weight, state, _ = members[0]
        self.name, self.dtype, self.device = name, weight.dtype, weight.device
        self.eight = state["state1"].dtype == torch.uint8
        self.signature = signature
        numels = [p.numel() for p, _, _ in members]
        counts = [-(n // -_PER_PROGRAM) for n in numels]
        firsts, self.programs = [], 0
        for count in counts:
            firsts.append(self.programs)
            self.programs += count
        columns = [
            (address, 0, *addresses, n, slot, step, first)
            for (address, _, slot, step, *addresses), n, first in zip(signature, numels, firsts)
        ]
        self.grads = None
        self.aligned = all(a % 16 == 0 for column in columns for a in (column[0], *column[2:4]))
        self.qmaps = [state.get("qmap1"), state.get("qmap2")] if self.eight else [None, None]
        self.table = torch.tensor(list(zip(*columns)), dtype = torch.int64).to(self.device)
        self.grad_row = self.table[1]
        self.age = 0
        self.weight_of = torch.repeat_interleave(
            torch.arange(len(members), dtype = torch.int32, device = self.device),
            torch.tensor(counts, device = self.device),
            output_size = self.programs,
        )

    @staticmethod
    def sign(members):
        return [
            (p.data_ptr(), p.numel(), slot, state["step"])
            + tuple(state[k].data_ptr() if k in state else 0 for k in _KEYS)
            for p, state, slot in members
        ]

    def launch(
        self,
        weights,
        grads,
        scalars,
        max_unorm = 0.0,
    ):
        """One step. scalars: (lr, beta1, beta2, eps, weight_decay) of each slot."""
        T = len(weights)
        table = self.table
        grads = [g.data_ptr() for g in grads]
        if grads != self.grads:
            self.grad_row.copy_(torch.tensor(grads, dtype = torch.int64), non_blocking = True)
            self.grads = grads
        self.age += 1
        lamb = self.name == "lamb"
        filled = [*scalars, *[(0.0,) * 5] * (MAX_GROUPS - len(scalars))]
        values = [float(x) for column in zip(*filled) for x in column]
        # any device tensor fills a pointer a variant does not read
        maps = [table if q is None else q for q in self.qmaps]
        const = dict(
            EIGHT = self.eight,
            DTYPE = _TL_DTYPE[self.dtype],
            ALIGNED = self.aligned and all(a % 16 == 0 for a in grads),
            ROWS = _ROWS,
            BLOCK = BLOCKSIZE,
            EXACT = _EXACT,
        )
        if lamb:
            kernel = _lamb_kernel
            const.update(
                DECAY_FIRST = decay_first(),
                FUSED_DECAY = not self.eight and _fused_decay(self.device, self.dtype),
                S2_PRODUCT_FMA = _S2_PRODUCT_FMA[self.dtype],
            )
        else:
            kernel, maps = _one_state_kernel, maps[:1]
            const["KIND"] = _KINDS[self.name]
            const["ROUND_G"] = not self.eight and self.dtype == torch.float16
        scaled = max_unorm > 0.0

        def run(scale, norms, norm):
            args = (table, self.weight_of, T, self.programs, self.age, *maps, scale, norms, *values)
            _run(kernel, (self.programs,), args, SCALED = scaled and not norm, NORM = norm, **const)

        with torch.cuda.device(self.device):
            scale = table
            if scaled:
                work = torch.empty(2 * self.programs + T, dtype = torch.float32, device = self.device)
                scale = work[2 * self.programs :]
                run(table, work, True)
                _run(
                    _trust_scale_kernel,
                    (T,),
                    (table, T, self.programs, work, scale, float(max_unorm)),
                    PER_PROGRAM = _PER_PROGRAM,
                    BLOCK = 1024,
                )
            run(scale, table, False)
        self.signature = [(*s[:3], s[3] + 1, *s[4:]) for s in self.signature]
        bump_versions(weights)
