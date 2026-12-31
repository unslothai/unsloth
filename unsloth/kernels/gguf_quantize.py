# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""The scale searches of ggml's K quants on an NVIDIA card, bit for bit those of its C code."""

import triton
import triton.language as tl

import torch

__all__ = ["make_qkx2_quants", "make_qx_quants_rmse1"]


# Instructions, not `a * b + c`: LLVM and ptxas may fuse those, and a fused product rounds once instead of twice.
@triton.jit
def _add(a, b):
    return tl.inline_asm_elementwise(
        "add.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype = tl.float32, is_pure = True, pack = 1
    )


@triton.jit
def _sub(a, b):
    return tl.inline_asm_elementwise(
        "sub.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype = tl.float32, is_pure = True, pack = 1
    )


@triton.jit
def _mul(a, b):
    return tl.inline_asm_elementwise(
        "mul.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype = tl.float32, is_pure = True, pack = 1
    )


@triton.jit
def _div(a, b):
    return tl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;", "=r,r,r", [a, b], dtype = tl.float32, is_pure = True, pack = 1
    )


@triton.jit
def _nearest(a):  # half to even
    return tl.inline_asm_elementwise(
        "cvt.rni.f32.f32 $0, $1;", "=r,r", [a], dtype = tl.float32, is_pure = True, pack = 1
    )


@triton.jit
def _level(iscale, x, low, high):
    return tl.minimum(tl.maximum(_nearest(_mul(iscale, x)), low), high)


@triton.jit
def _qkx2_kernel(
    x_ptr,  # (N, 32) float32
    w_ptr,  # (N, 32) float32
    first_ptr,  # (STEPS,) float32: nmax + rmin + rdelta * step
    scale_ptr,  # (N,)
    low_ptr,  # (N,)
    level_ptr,  # (N, 32) uint8
    N,
    nmax: tl.float32,
    STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = row < N
    x_row, w_row = x_ptr + row * 32, w_ptr + row * 32
    one = tl.full([BLOCK], 1.0, tl.float32)
    zero = tl.full([BLOCK], 0.0, tl.float32)
    top = tl.full([BLOCK], nmax, tl.float32)

    x = tl.load(x_row, mask = mask, other = 0.0)
    w = tl.load(w_row, mask = mask, other = 0.0)
    lo, hi, sum_w, sum_x = tl.minimum(x, 0.0), x, w, _mul(w, x)
    for j in range(1, 32):
        x = tl.load(x_row + j, mask = mask, other = 0.0)
        w = tl.load(w_row + j, mask = mask, other = 0.0)
        lo, hi = tl.minimum(lo, x), tl.maximum(hi, x)
        sum_w, sum_x = _add(sum_w, w), _add(sum_x, _mul(w, x))
    flat = hi == lo
    iscale = _div(top, tl.where(flat, one, _sub(hi, lo)))
    scale = _div(one, iscale)
    best = zero
    for j in range(32):
        x = tl.load(x_row + j, mask = mask, other = 0.0)
        w = tl.load(w_row + j, mask = mask, other = 0.0)
        level = _level(iscale, _sub(x, lo), 0.0, nmax)
        diff = _sub(_add(_mul(scale, level), lo), x)
        best = _add(best, _mul(w, _mul(diff, diff)))

    # The levels follow from the inverse scale and the minimum they were searched with.
    taken_iscale, taken_low = iscale, lo
    for step in range(STEPS):
        first = tl.full([BLOCK], 1.0, tl.float32) * tl.load(first_ptr + step)
        iscale = _div(first, tl.where(flat, one, _sub(hi, lo)))
        sum_l, sum_l2, sum_xl = zero, zero, zero
        for j in range(32):
            x = tl.load(x_row + j, mask = mask, other = 0.0)
            w = tl.load(w_row + j, mask = mask, other = 0.0)
            level = _level(iscale, _sub(x, lo), 0.0, nmax)
            wl = _mul(w, level)
            sum_l = _add(sum_l, wl)
            sum_l2 = _add(sum_l2, _mul(wl, level))
            sum_xl = _add(sum_xl, _mul(wl, x))
        D = _sub(_mul(sum_w, sum_l2), _mul(sum_l, sum_l))
        good = D > 0
        safe = tl.where(good, D, one)
        new_scale = _div(_sub(_mul(sum_w, sum_xl), _mul(sum_x, sum_l)), safe)
        new_low = _div(_sub(_mul(sum_l2, sum_x), _mul(sum_l, sum_xl)), safe)
        positive = new_low > 0
        new_low = tl.where(positive, zero, new_low)
        new_scale = tl.where(positive, _div(sum_xl, tl.where(sum_l2 > 0, sum_l2, one)), new_scale)
        error = zero
        for j in range(32):
            x = tl.load(x_row + j, mask = mask, other = 0.0)
            w = tl.load(w_row + j, mask = mask, other = 0.0)
            level = _level(iscale, _sub(x, lo), 0.0, nmax)
            diff = _sub(_add(_mul(new_scale, level), new_low), x)
            error = _add(error, _mul(w, _mul(diff, diff)))
        take = good & (error < best)
        best = tl.where(take, error, best)
        scale = tl.where(take, new_scale, scale)
        taken_iscale = tl.where(take, iscale, taken_iscale)
        taken_low = tl.where(take, lo, taken_low)
        lo = tl.where(take, new_low, lo)

    for j in range(32):
        x = tl.load(x_row + j, mask = mask, other = 0.0)
        level = _level(taken_iscale, _sub(x, taken_low), 0.0, nmax)
        level = tl.where(flat, zero, level)
        tl.store(level_ptr + row * 32 + j, level.to(tl.uint8), mask = mask)
    tl.store(scale_ptr + row, tl.where(flat, zero, scale), mask = mask)
    tl.store(low_ptr + row, lo, mask = mask)


@triton.jit
def _qx_kernel(
    x_ptr,  # (N, 16) float32
    first_ptr,  # (STEPS,) float32: -nmax, then -(nmax + 0.1 * step)
    scale_ptr,  # (N,)
    level_ptr,  # (N, 16) uint8
    N,
    nmax: tl.float32,
    tiny: tl.float32,
    STEPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = row < N
    x_row = x_ptr + row * 16
    one = tl.full([BLOCK], 1.0, tl.float32)
    zero = tl.full([BLOCK], 0.0, tl.float32)

    signed = tl.load(x_row, mask = mask, other = 0.0)
    most = tl.abs(signed)
    for j in range(1, 16):
        x = tl.load(x_row + j, mask = mask, other = 0.0)
        larger = tl.abs(x) > most  # the first of equal ones, as ggml
        signed, most = tl.where(larger, x, signed), tl.where(larger, tl.abs(x), most)
    empty = most < tiny
    safe_max = tl.where(empty, one, signed)

    scale, best, taken = zero, zero, zero
    for step in range(STEPS):
        iscale = _div(one * tl.load(first_ptr + step), safe_max)
        sum_xl, sum_l2 = zero, zero
        for j in range(16):
            x = tl.load(x_row + j, mask = mask, other = 0.0)
            level = _level(iscale, x, -nmax, nmax - 1.0)
            w = _mul(x, x)
            sum_xl = _add(sum_xl, _mul(_mul(w, x), level))
            sum_l2 = _add(sum_l2, _mul(_mul(w, level), level))
        some = sum_l2 > 0
        if step == 0:
            take = tl.full([BLOCK], True, tl.int1)
        else:
            take = some & (_mul(sum_xl, sum_xl) > _mul(best, sum_l2))
        new_scale = tl.where(some, _div(sum_xl, tl.where(some, sum_l2, one)), zero)
        scale = tl.where(take, new_scale, scale)
        best = tl.where(take, _mul(new_scale, sum_xl), best)
        taken = tl.where(take, iscale, taken)

    for j in range(16):
        x = tl.load(x_row + j, mask = mask, other = 0.0)
        level = tl.where(empty, zero, _add(_level(taken, x, -nmax, nmax - 1.0), one * nmax))
        tl.store(level_ptr + row * 16 + j, level.to(tl.uint8), mask = mask)
    tl.store(scale_ptr + row, tl.where(empty, zero, scale), mask = mask)


_BLOCK = 128


def make_qkx2_quants(x, weights, nmax, first):
    """(scales, minima, levels) of ggml's make_qkx2_quants; `first`: the numerators of its search."""
    rows = x.shape[0]
    scale = torch.empty(rows, dtype = torch.float32, device = x.device)
    low = torch.empty_like(scale)
    levels = torch.empty((rows, 32), dtype = torch.uint8, device = x.device)
    first = torch.tensor(first, dtype = torch.float32, device = x.device)
    with torch.cuda.device(x.device):
        _qkx2_kernel[(triton.cdiv(rows, _BLOCK),)](
            x, weights, first, scale, low, levels, rows, float(nmax), STEPS = len(first), BLOCK = _BLOCK
        )  # fmt: skip
    return scale, low, levels


def make_qx_quants_rmse1(x, nmax, first, tiny):
    rows = x.shape[0]
    scale = torch.empty(rows, dtype = torch.float32, device = x.device)
    levels = torch.empty((rows, 16), dtype = torch.uint8, device = x.device)
    first = torch.tensor(first, dtype = torch.float32, device = x.device)
    with torch.cuda.device(x.device):
        _qx_kernel[(triton.cdiv(rows, _BLOCK),)](
            x, first, scale, levels, rows, float(nmax), float(tiny), STEPS = len(first), BLOCK = _BLOCK
        )  # fmt: skip
    return scale, levels
