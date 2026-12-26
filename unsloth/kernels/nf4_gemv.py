# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

# Batch-1 NF4 GEMV for decoding, out[1, 1, N] = X @ dequant(W).T in one launch, registered as
# unsloth::gemv_nf4 for torch.compile and CUDA graphs; each block is summed before scaling, matching
# bitsandbytes to fp32 noise, not bitwise; every row must start a quant block (K % blocksize == 0).

import functools
import os
from typing import Optional

import torch
import triton
import triton.language as tl

from ..rocm_build import is_rocm_torch
from .nf4 import _HAS_MUL_RN, _HAS_TL_GATHER, _mul, _nf4_lut
from .triton_launch import launch, relaunch, tag_compile_cache

__all__ = [
    "gemv_nf4",
    "gemv_nf4_planned",
    "gemv_nf4_rows",
    "gemv_nf4_rows_planned",
    "triton_gemv_eager",
]


@triton.jit
def _row_part(
    w,
    X,
    xk,
    xmask,
    BLOCK_N: tl.constexpr,  # the caller's tile rows
    NB: tl.constexpr,  # the caller's quant blocks per tile
    BLOCKSIZE: tl.constexpr,  # nf4 absmax block, per weight
):
    # One activation row against a dequantized tile, summed per quant block in batch 1's order.
    x = tl.load(X + xk, mask = xmask, other = 0.0).to(tl.float32)
    return tl.sum(tl.reshape(w * x, (BLOCK_N, NB, BLOCKSIZE)), axis = 2)


# M_GROUPS stays specialized: == 1 (every M <= 4) folds the row split (unspecialized 0.5-0.9% slower
# on T4). N_ROWS only masks the last group's rows: a runtime value, so a traced dynamic batch keeps
# M_ROWS rows per program (one compiled kernel for every M).
@triton.jit
def _held(OUT, rows, mask):
    return tl.load(OUT + rows, mask = mask, other = 0.0).to(tl.float32)


@triton.jit
def _gemv_nf4_body(
    X,
    W,
    ABSMAX,
    CODE2,
    ABSMAX2,
    OFFSET,
    LUT,
    OUT,
    BIAS,  # (N,) in OUT's dtype, added in fp32 before the cast; read only with HAS_BIAS
    N,
    K,
    M_GROUPS,  # specialized on == 1 (see above)
    OUT_STRIDE,
    N_ROWS,
    BLOCKSIZE: tl.constexpr,  # nf4 absmax block, per weight
    BLOCKSIZE2: tl.constexpr,  # nested absmax block, per weight
    NESTED: tl.constexpr,  # double quantized state
    USE_MUL_RN: tl.constexpr,  # libdevice mul_rn available (CUDA)
    BLOCK_N: tl.constexpr,  # output rows per program, from N
    BLOCK_K: tl.constexpr,  # K tile, from K and blocksize
    EVEN_K: tl.constexpr,  # K % BLOCK_K == 0, per weight
    LUT_MODE: tl.constexpr,  # codebook lookup, from BLOCK_K
    M_ROWS: tl.constexpr,  # rows per program (1 to 8), unrolled accumulators
    HAS_BIAS: tl.constexpr,  # BIAS is added to the fp32 sums
    ADD_OUT: tl.constexpr,  # OUT already holds a part of the result (LoRA), added to the fp32 sums
):
    # FSDP-QLoRA packs the 4bit weight into float storage; it is bytes either way.
    W = W.to(tl.pointer_type(tl.uint8))
    # A tile is dequantized once for M_ROWS rows; its M_GROUPS row groups run adjacently.
    pid = tl.program_id(0)
    # Rows of this program's group that exist: the last group of a non-multiple M is partial.
    rows_left = N_ROWS - (pid % M_GROUPS) * M_ROWS
    X += (pid % M_GROUPS) * M_ROWS * K
    OUT += (pid % M_GROUPS) * M_ROWS * OUT_STRIDE
    pid = pid // M_GROUPS
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < N
    rows64 = rows.to(tl.int64)
    HALF_K: tl.constexpr = BLOCK_K // 2
    NB: tl.constexpr = BLOCK_K // BLOCKSIZE
    half_k = tl.arange(0, HALF_K)
    ks = tl.arange(0, BLOCK_K)
    nbs = tl.arange(0, NB)
    blocks_per_row = K // BLOCKSIZE
    acc = tl.zeros([BLOCK_N], dtype = tl.float32)
    if M_ROWS >= 2:
        acc1 = tl.zeros([BLOCK_N], dtype = tl.float32)
    if M_ROWS >= 3:
        acc2 = tl.zeros([BLOCK_N], dtype = tl.float32)
    if M_ROWS >= 4:
        acc3 = tl.zeros([BLOCK_N], dtype = tl.float32)
    if M_ROWS >= 5:
        acc4 = tl.zeros([BLOCK_N], dtype = tl.float32)
    if M_ROWS >= 6:
        acc5 = tl.zeros([BLOCK_N], dtype = tl.float32)
    if M_ROWS >= 7:
        acc6 = tl.zeros([BLOCK_N], dtype = tl.float32)
    if M_ROWS >= 8:
        acc7 = tl.zeros([BLOCK_N], dtype = tl.float32)
    if NESTED:
        offset = tl.load(OFFSET)
    for k0 in range(0, K, BLOCK_K):
        kmask = ((k0 + 2 * half_k) < K) | EVEN_K
        m = rmask[:, None] & kmask[None, :]
        b = tl.load(W + rows64[:, None] * (K // 2) + (k0 // 2 + half_k)[None, :], mask = m, other = 0)
        b = b.to(tl.int32)
        # High nibble is the earlier element, as bitsandbytes packs it.
        hi = _nf4_lut(LUT, b >> 4, LUT_MODE)
        lo = _nf4_lut(LUT, b & 15, LUT_MODE)
        w = tl.reshape(tl.join(hi, lo), (BLOCK_N, BLOCK_K))
        xk = k0 + ks
        xmask = (xk < K) | EVEN_K
        part = _row_part(w, X, xk, xmask, BLOCK_N, NB, BLOCKSIZE)
        if M_ROWS >= 2:
            part1 = _row_part(w, X + K, xk, xmask & (rows_left > 1), BLOCK_N, NB, BLOCKSIZE)
        if M_ROWS >= 3:
            part2 = _row_part(w, X + 2 * K, xk, xmask & (rows_left > 2), BLOCK_N, NB, BLOCKSIZE)
        if M_ROWS >= 4:
            part3 = _row_part(w, X + 3 * K, xk, xmask & (rows_left > 3), BLOCK_N, NB, BLOCKSIZE)
        if M_ROWS >= 5:
            part4 = _row_part(w, X + 4 * K, xk, xmask & (rows_left > 4), BLOCK_N, NB, BLOCKSIZE)
        if M_ROWS >= 6:
            part5 = _row_part(w, X + 5 * K, xk, xmask & (rows_left > 5), BLOCK_N, NB, BLOCKSIZE)
        if M_ROWS >= 7:
            part6 = _row_part(w, X + 6 * K, xk, xmask & (rows_left > 6), BLOCK_N, NB, BLOCKSIZE)
        if M_ROWS >= 8:
            part7 = _row_part(w, X + 7 * K, xk, xmask & (rows_left > 7), BLOCK_N, NB, BLOCKSIZE)
        bmask = rmask[:, None] & (((k0 + nbs * BLOCKSIZE) < K) | EVEN_K)[None, :]
        blk = rows64[:, None] * blocks_per_row + (k0 // BLOCKSIZE + nbs)[None, :]
        if NESTED:
            q = tl.load(ABSMAX + blk, mask = bmask, other = 0).to(tl.int32)
            c2 = tl.load(CODE2 + q, mask = bmask, other = 0.0)
            s2 = tl.load(ABSMAX2 + blk // BLOCKSIZE2, mask = bmask, other = 0.0)
            # Two separate fp32 roundings as in fast_dequantize, even with fp fusion on.
            a = _mul(c2, s2, USE_MUL_RN)
            a = a + offset
        else:
            a = tl.load(ABSMAX + blk, mask = bmask, other = 0.0)
        acc += tl.sum(part * a, axis = 1)
        if M_ROWS >= 2:
            acc1 += tl.sum(part1 * a, axis = 1)
        if M_ROWS >= 3:
            acc2 += tl.sum(part2 * a, axis = 1)
        if M_ROWS >= 4:
            acc3 += tl.sum(part3 * a, axis = 1)
        if M_ROWS >= 5:
            acc4 += tl.sum(part4 * a, axis = 1)
        if M_ROWS >= 6:
            acc5 += tl.sum(part5 * a, axis = 1)
        if M_ROWS >= 7:
            acc6 += tl.sum(part6 * a, axis = 1)
        if M_ROWS >= 8:
            acc7 += tl.sum(part7 * a, axis = 1)
    if HAS_BIAS:
        # One rounding: an fp16 sum that only fits once the bias is added stays finite.
        bias = tl.load(BIAS + rows, mask = rmask, other = 0.0).to(tl.float32)
        acc += bias
        if M_ROWS >= 2:
            acc1 += bias
        if M_ROWS >= 3:
            acc2 += bias
        if M_ROWS >= 4:
            acc3 += bias
        if M_ROWS >= 5:
            acc4 += bias
        if M_ROWS >= 6:
            acc5 += bias
        if M_ROWS >= 7:
            acc6 += bias
        if M_ROWS >= 8:
            acc7 += bias
    if ADD_OUT:
        acc += _held(OUT, rows, rmask)
        if M_ROWS >= 2:
            acc1 += _held(OUT + OUT_STRIDE, rows, rmask & (rows_left > 1))
        if M_ROWS >= 3:
            acc2 += _held(OUT + 2 * OUT_STRIDE, rows, rmask & (rows_left > 2))
        if M_ROWS >= 4:
            acc3 += _held(OUT + 3 * OUT_STRIDE, rows, rmask & (rows_left > 3))
        if M_ROWS >= 5:
            acc4 += _held(OUT + 4 * OUT_STRIDE, rows, rmask & (rows_left > 4))
        if M_ROWS >= 6:
            acc5 += _held(OUT + 5 * OUT_STRIDE, rows, rmask & (rows_left > 5))
        if M_ROWS >= 7:
            acc6 += _held(OUT + 6 * OUT_STRIDE, rows, rmask & (rows_left > 6))
        if M_ROWS >= 8:
            acc7 += _held(OUT + 7 * OUT_STRIDE, rows, rmask & (rows_left > 7))
    tl.store(OUT + rows, acc.to(OUT.dtype.element_ty), mask = rmask)
    if M_ROWS >= 2:
        tl.store(
            OUT + OUT_STRIDE + rows, acc1.to(OUT.dtype.element_ty), mask = rmask & (rows_left > 1)
        )
    if M_ROWS >= 3:
        tl.store(
            OUT + 2 * OUT_STRIDE + rows, acc2.to(OUT.dtype.element_ty), mask = rmask & (rows_left > 2)
        )
    if M_ROWS >= 4:
        tl.store(
            OUT + 3 * OUT_STRIDE + rows, acc3.to(OUT.dtype.element_ty), mask = rmask & (rows_left > 3)
        )
    if M_ROWS >= 5:
        tl.store(
            OUT + 4 * OUT_STRIDE + rows, acc4.to(OUT.dtype.element_ty), mask = rmask & (rows_left > 4)
        )
    if M_ROWS >= 6:
        tl.store(
            OUT + 5 * OUT_STRIDE + rows, acc5.to(OUT.dtype.element_ty), mask = rmask & (rows_left > 5)
        )
    if M_ROWS >= 7:
        tl.store(
            OUT + 6 * OUT_STRIDE + rows, acc6.to(OUT.dtype.element_ty), mask = rmask & (rows_left > 6)
        )
    if M_ROWS >= 8:
        tl.store(
            OUT + 7 * OUT_STRIDE + rows, acc7.to(OUT.dtype.element_ty), mask = rmask & (rows_left > 7)
        )


@triton.jit
def _gemv_nf4_words_body(
    X,
    W,
    ABSMAX,
    CODE2,
    ABSMAX2,
    OFFSET,
    LUT,
    OUT,
    BIAS,  # (N,) in OUT's dtype, added in fp32 before the cast; read only with HAS_BIAS
    N,
    K,
    M_GROUPS,  # specialized on == 1 (see above)
    OUT_STRIDE,
    N_ROWS,
    BLOCKSIZE: tl.constexpr,  # nf4 absmax block, per weight
    BLOCKSIZE2: tl.constexpr,  # nested absmax block, per weight
    NESTED: tl.constexpr,  # double quantized state
    USE_MUL_RN: tl.constexpr,  # libdevice mul_rn available (CUDA)
    BLOCK_N: tl.constexpr,  # output rows per program, 1 here
    BLOCK_K: tl.constexpr,  # K tile, from K and blocksize
    M_ROWS: tl.constexpr,  # rows per program (1 to 8), unrolled accumulators
    HAS_BIAS: tl.constexpr,  # BIAS is added to the fp32 sums
    ADD_OUT: tl.constexpr,  # OUT already holds a part of the result (LoRA), added to the fp32 sums
):
    # _gemv_nf4_kernel reading int32 words of 8 nibbles; faster before Triton 3.7, slower on 3.7.
    W = W.to(tl.pointer_type(tl.int32))
    # A tile is dequantized once for M_ROWS rows; its M_GROUPS row groups run adjacently.
    pid = tl.program_id(0)
    # Rows of this program's group that exist: the last group of a non-multiple M is partial.
    rows_left = N_ROWS - (pid % M_GROUPS) * M_ROWS
    X += (pid % M_GROUPS) * M_ROWS * K
    OUT += (pid % M_GROUPS) * M_ROWS * OUT_STRIDE
    pid = pid // M_GROUPS
    rows = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    rmask = rows < N
    rows64 = rows.to(tl.int64)
    WORDS: tl.constexpr = BLOCK_K // 8
    NB: tl.constexpr = BLOCK_K // BLOCKSIZE
    wk = tl.arange(0, WORDS)
    j = tl.arange(0, 8)
    # Little endian: byte b of a word holds values 2b (high nibble) and 2b + 1 (low nibble).
    shifts = (j // 2) * 8 + (1 - (j % 2)) * 4
    nbs = tl.arange(0, NB)
    words_per_row = K // 8
    blocks_per_row = K // BLOCKSIZE
    acc = tl.zeros([BLOCK_N], dtype = tl.float32)
    if M_ROWS >= 2:
        acc1 = tl.zeros([BLOCK_N], dtype = tl.float32)
    if M_ROWS >= 3:
        acc2 = tl.zeros([BLOCK_N], dtype = tl.float32)
    if M_ROWS >= 4:
        acc3 = tl.zeros([BLOCK_N], dtype = tl.float32)
    if M_ROWS >= 5:
        acc4 = tl.zeros([BLOCK_N], dtype = tl.float32)
    if M_ROWS >= 6:
        acc5 = tl.zeros([BLOCK_N], dtype = tl.float32)
    if M_ROWS >= 7:
        acc6 = tl.zeros([BLOCK_N], dtype = tl.float32)
    if M_ROWS >= 8:
        acc7 = tl.zeros([BLOCK_N], dtype = tl.float32)
    if NESTED:
        offset = tl.load(OFFSET)
    for k0 in range(0, K, BLOCK_K):
        kw = k0 // 8 + wk
        m = rmask[:, None] & (kw < words_per_row)[None, :]
        w = tl.load(W + rows64[:, None] * words_per_row + kw[None, :], mask = m, other = 0)
        v = tl.load(LUT + ((w[:, :, None] >> shifts[None, None, :]) & 15))
        xk = k0 + wk[:, None] * 8 + j[None, :]
        xmask = xk < K
        part = _row_part(v, X, xk, xmask, BLOCK_N, NB, BLOCKSIZE)
        if M_ROWS >= 2:
            part1 = _row_part(v, X + K, xk, xmask & (rows_left > 1), BLOCK_N, NB, BLOCKSIZE)
        if M_ROWS >= 3:
            part2 = _row_part(v, X + 2 * K, xk, xmask & (rows_left > 2), BLOCK_N, NB, BLOCKSIZE)
        if M_ROWS >= 4:
            part3 = _row_part(v, X + 3 * K, xk, xmask & (rows_left > 3), BLOCK_N, NB, BLOCKSIZE)
        if M_ROWS >= 5:
            part4 = _row_part(v, X + 4 * K, xk, xmask & (rows_left > 4), BLOCK_N, NB, BLOCKSIZE)
        if M_ROWS >= 6:
            part5 = _row_part(v, X + 5 * K, xk, xmask & (rows_left > 5), BLOCK_N, NB, BLOCKSIZE)
        if M_ROWS >= 7:
            part6 = _row_part(v, X + 6 * K, xk, xmask & (rows_left > 6), BLOCK_N, NB, BLOCKSIZE)
        if M_ROWS >= 8:
            part7 = _row_part(v, X + 7 * K, xk, xmask & (rows_left > 7), BLOCK_N, NB, BLOCKSIZE)
        bmask = rmask[:, None] & ((k0 + nbs * BLOCKSIZE) < K)[None, :]
        blk = rows64[:, None] * blocks_per_row + (k0 // BLOCKSIZE + nbs)[None, :]
        if NESTED:
            q = tl.load(ABSMAX + blk, mask = bmask, other = 0).to(tl.int32)
            c2 = tl.load(CODE2 + q, mask = bmask, other = 0.0)
            s2 = tl.load(ABSMAX2 + blk // BLOCKSIZE2, mask = bmask, other = 0.0)
            a = _mul(c2, s2, USE_MUL_RN)
            a = a + offset
        else:
            a = tl.load(ABSMAX + blk, mask = bmask, other = 0.0)
        acc += tl.sum(part * a, axis = 1)
        if M_ROWS >= 2:
            acc1 += tl.sum(part1 * a, axis = 1)
        if M_ROWS >= 3:
            acc2 += tl.sum(part2 * a, axis = 1)
        if M_ROWS >= 4:
            acc3 += tl.sum(part3 * a, axis = 1)
        if M_ROWS >= 5:
            acc4 += tl.sum(part4 * a, axis = 1)
        if M_ROWS >= 6:
            acc5 += tl.sum(part5 * a, axis = 1)
        if M_ROWS >= 7:
            acc6 += tl.sum(part6 * a, axis = 1)
        if M_ROWS >= 8:
            acc7 += tl.sum(part7 * a, axis = 1)
    if HAS_BIAS:
        # One rounding: an fp16 sum that only fits once the bias is added stays finite.
        bias = tl.load(BIAS + rows, mask = rmask, other = 0.0).to(tl.float32)
        acc += bias
        if M_ROWS >= 2:
            acc1 += bias
        if M_ROWS >= 3:
            acc2 += bias
        if M_ROWS >= 4:
            acc3 += bias
        if M_ROWS >= 5:
            acc4 += bias
        if M_ROWS >= 6:
            acc5 += bias
        if M_ROWS >= 7:
            acc6 += bias
        if M_ROWS >= 8:
            acc7 += bias
    if ADD_OUT:
        acc += _held(OUT, rows, rmask)
        if M_ROWS >= 2:
            acc1 += _held(OUT + OUT_STRIDE, rows, rmask & (rows_left > 1))
        if M_ROWS >= 3:
            acc2 += _held(OUT + 2 * OUT_STRIDE, rows, rmask & (rows_left > 2))
        if M_ROWS >= 4:
            acc3 += _held(OUT + 3 * OUT_STRIDE, rows, rmask & (rows_left > 3))
        if M_ROWS >= 5:
            acc4 += _held(OUT + 4 * OUT_STRIDE, rows, rmask & (rows_left > 4))
        if M_ROWS >= 6:
            acc5 += _held(OUT + 5 * OUT_STRIDE, rows, rmask & (rows_left > 5))
        if M_ROWS >= 7:
            acc6 += _held(OUT + 6 * OUT_STRIDE, rows, rmask & (rows_left > 6))
        if M_ROWS >= 8:
            acc7 += _held(OUT + 7 * OUT_STRIDE, rows, rmask & (rows_left > 7))
    tl.store(OUT + rows, acc.to(OUT.dtype.element_ty), mask = rmask)
    if M_ROWS >= 2:
        tl.store(
            OUT + OUT_STRIDE + rows, acc1.to(OUT.dtype.element_ty), mask = rmask & (rows_left > 1)
        )
    if M_ROWS >= 3:
        tl.store(
            OUT + 2 * OUT_STRIDE + rows, acc2.to(OUT.dtype.element_ty), mask = rmask & (rows_left > 2)
        )
    if M_ROWS >= 4:
        tl.store(
            OUT + 3 * OUT_STRIDE + rows, acc3.to(OUT.dtype.element_ty), mask = rmask & (rows_left > 3)
        )
    if M_ROWS >= 5:
        tl.store(
            OUT + 4 * OUT_STRIDE + rows, acc4.to(OUT.dtype.element_ty), mask = rmask & (rows_left > 4)
        )
    if M_ROWS >= 6:
        tl.store(
            OUT + 5 * OUT_STRIDE + rows, acc5.to(OUT.dtype.element_ty), mask = rmask & (rows_left > 5)
        )
    if M_ROWS >= 7:
        tl.store(
            OUT + 6 * OUT_STRIDE + rows, acc6.to(OUT.dtype.element_ty), mask = rmask & (rows_left > 6)
        )
    if M_ROWS >= 8:
        tl.store(
            OUT + 7 * OUT_STRIDE + rows, acc7.to(OUT.dtype.element_ty), mask = rmask & (rows_left > 7)
        )


# The launched kernels: without a bias the signature (and launch cost) is the pre-bias one; with a bias the
# body adds it to the fp32 sums before the cast. Both inline the same body.
@triton.jit(do_not_specialize = ["N_ROWS"])
def _gemv_nf4_kernel(
    X,
    W,
    ABSMAX,
    CODE2,
    ABSMAX2,
    OFFSET,
    LUT,
    OUT,
    N,
    K,
    M_GROUPS,  # specialized on == 1 (see above)
    OUT_STRIDE,
    N_ROWS,
    BLOCKSIZE: tl.constexpr,  # nf4 absmax block, per weight
    BLOCKSIZE2: tl.constexpr,  # nested absmax block, per weight
    NESTED: tl.constexpr,  # double quantized state
    USE_MUL_RN: tl.constexpr,  # libdevice mul_rn available (CUDA)
    BLOCK_N: tl.constexpr,  # output rows per program, from N
    BLOCK_K: tl.constexpr,  # K tile, from K and blocksize
    EVEN_K: tl.constexpr,  # K % BLOCK_K == 0, per weight
    LUT_MODE: tl.constexpr,  # codebook lookup, from BLOCK_K
    M_ROWS: tl.constexpr,  # rows per program (1 to 8), unrolled accumulators
    ADD_OUT: tl.constexpr,  # OUT already holds a part of the result (LoRA), added to the fp32 sums
):
    _gemv_nf4_body(
        X,
        W,
        ABSMAX,
        CODE2,
        ABSMAX2,
        OFFSET,
        LUT,
        OUT,
        OUT,
        N,
        K,
        M_GROUPS,
        OUT_STRIDE,
        N_ROWS,
        BLOCKSIZE,
        BLOCKSIZE2,
        NESTED,
        USE_MUL_RN,
        BLOCK_N,
        BLOCK_K,
        EVEN_K,
        LUT_MODE,
        M_ROWS,
        False,
        ADD_OUT,
    )


@triton.jit(do_not_specialize = ["N_ROWS"])
def _gemv_nf4_bias_kernel(
    X,
    W,
    ABSMAX,
    CODE2,
    ABSMAX2,
    OFFSET,
    LUT,
    OUT,
    BIAS,  # (N,) in OUT's dtype
    N,
    K,
    M_GROUPS,  # specialized on == 1 (see above)
    OUT_STRIDE,
    N_ROWS,
    BLOCKSIZE: tl.constexpr,  # nf4 absmax block, per weight
    BLOCKSIZE2: tl.constexpr,  # nested absmax block, per weight
    NESTED: tl.constexpr,  # double quantized state
    USE_MUL_RN: tl.constexpr,  # libdevice mul_rn available (CUDA)
    BLOCK_N: tl.constexpr,  # output rows per program, from N
    BLOCK_K: tl.constexpr,  # K tile, from K and blocksize
    EVEN_K: tl.constexpr,  # K % BLOCK_K == 0, per weight
    LUT_MODE: tl.constexpr,  # codebook lookup, from BLOCK_K
    M_ROWS: tl.constexpr,  # rows per program (1 to 8), unrolled accumulators
    ADD_OUT: tl.constexpr,  # OUT already holds a part of the result (LoRA), added to the fp32 sums
):
    _gemv_nf4_body(
        X,
        W,
        ABSMAX,
        CODE2,
        ABSMAX2,
        OFFSET,
        LUT,
        OUT,
        BIAS,
        N,
        K,
        M_GROUPS,
        OUT_STRIDE,
        N_ROWS,
        BLOCKSIZE,
        BLOCKSIZE2,
        NESTED,
        USE_MUL_RN,
        BLOCK_N,
        BLOCK_K,
        EVEN_K,
        LUT_MODE,
        M_ROWS,
        True,
        ADD_OUT,
    )


@triton.jit(do_not_specialize = ["N_ROWS"])
def _gemv_nf4_words_kernel(
    X,
    W,
    ABSMAX,
    CODE2,
    ABSMAX2,
    OFFSET,
    LUT,
    OUT,
    N,
    K,
    M_GROUPS,  # specialized on == 1 (see above)
    OUT_STRIDE,
    N_ROWS,
    BLOCKSIZE: tl.constexpr,  # nf4 absmax block, per weight
    BLOCKSIZE2: tl.constexpr,  # nested absmax block, per weight
    NESTED: tl.constexpr,  # double quantized state
    USE_MUL_RN: tl.constexpr,  # libdevice mul_rn available (CUDA)
    BLOCK_N: tl.constexpr,  # output rows per program, 1 here
    BLOCK_K: tl.constexpr,  # K tile, from K and blocksize
    M_ROWS: tl.constexpr,  # rows per program (1 to 8), unrolled accumulators
    ADD_OUT: tl.constexpr,  # OUT already holds a part of the result (LoRA), added to the fp32 sums
):
    _gemv_nf4_words_body(
        X,
        W,
        ABSMAX,
        CODE2,
        ABSMAX2,
        OFFSET,
        LUT,
        OUT,
        OUT,
        N,
        K,
        M_GROUPS,
        OUT_STRIDE,
        N_ROWS,
        BLOCKSIZE,
        BLOCKSIZE2,
        NESTED,
        USE_MUL_RN,
        BLOCK_N,
        BLOCK_K,
        M_ROWS,
        False,
        ADD_OUT,
    )


@triton.jit(do_not_specialize = ["N_ROWS"])
def _gemv_nf4_words_bias_kernel(
    X,
    W,
    ABSMAX,
    CODE2,
    ABSMAX2,
    OFFSET,
    LUT,
    OUT,
    BIAS,  # (N,) in OUT's dtype
    N,
    K,
    M_GROUPS,  # specialized on == 1 (see above)
    OUT_STRIDE,
    N_ROWS,
    BLOCKSIZE: tl.constexpr,  # nf4 absmax block, per weight
    BLOCKSIZE2: tl.constexpr,  # nested absmax block, per weight
    NESTED: tl.constexpr,  # double quantized state
    USE_MUL_RN: tl.constexpr,  # libdevice mul_rn available (CUDA)
    BLOCK_N: tl.constexpr,  # output rows per program, 1 here
    BLOCK_K: tl.constexpr,  # K tile, from K and blocksize
    M_ROWS: tl.constexpr,  # rows per program (1 to 8), unrolled accumulators
    ADD_OUT: tl.constexpr,  # OUT already holds a part of the result (LoRA), added to the fp32 sums
):
    _gemv_nf4_words_body(
        X,
        W,
        ABSMAX,
        CODE2,
        ABSMAX2,
        OFFSET,
        LUT,
        OUT,
        BIAS,
        N,
        K,
        M_GROUPS,
        OUT_STRIDE,
        N_ROWS,
        BLOCKSIZE,
        BLOCKSIZE2,
        NESTED,
        USE_MUL_RN,
        BLOCK_N,
        BLOCK_K,
        M_ROWS,
        True,
        ADD_OUT,
    )


_TRITON_VERSION = tuple(int(x) for x in triton.__version__.split(".")[:2])
_TRITON_37 = _TRITON_VERSION >= (3, 7)
# None picks per GPU and Triton version below; "bytes" or "words" forces one kernel (tests, sweeps).
_FORCE_KERNEL = None
# Oldest Triton whose eager GEMV was measured faster than bitsandbytes' on HIP (gfx1151, Triton 3.6).
_HIP_EAGER_MIN_TRITON = (3, 6)


def triton_gemv_eager(device = None):
    """Whether eager (uncompiled) decode should take the Triton GEMV. On CUDA it does: with the
    direct launch (triton_launch.py) it beat bitsandbytes' GEMV in batch-1 decode on T4, L4, A100,
    RTX PRO 6000 and B200. HIP launches through Triton's own path; on gfx1151 with Triton 3.6 the
    words kernel still ran Llama 8B decode shapes 1.5x to 3.4x faster than bitsandbytes' GEMV.
    UNSLOTH_TRITON_GEMV_EAGER=0 keeps bitsandbytes' GEMV, =1 takes the Triton GEMV on any GPU."""
    env = os.environ.get("UNSLOTH_TRITON_GEMV_EAGER")
    if env in ("0", "1"):
        return env == "1"
    return not is_rocm_torch(torch) or _TRITON_VERSION >= _HIP_EAGER_MIN_TRITON


def _word_aligned(W):
    # Rows are K / 2 bytes (K % blocksize == 0), so only a view can break 4 byte alignment.
    return (W.storage_offset() * W.element_size()) % 4 == 0


_NARROW_CAPS = ((7, 5), (8, 9))


@functools.lru_cache(maxsize = None)
def _gemv_config(N: int, K: int, blocksize: int, capability, words_ok: bool, force):
    """(use the words kernel, grid, BLOCK_N, BLOCK_K, num_warps).

    Kernel time (CUDA graphs) over Llama 1B to 70B shapes: before Triton 3.7 the words kernel at
    one row per program and one warp beat bitsandbytes on T4, L4, A100, RTX PRO 6000 and B200
    (1.1x to 2.2x, lower error too); Triton 3.7 compiles the byte kernel better, best at 4 rows, BLOCK_K 2048 and
    4 warps (measured on B200)."""
    block_k = max(blocksize, min(2048, triton.next_power_of_2(K)))
    use_words = words_ok and (force == "words" or (force is None and not _TRITON_37))
    if use_words:
        # One row per program and BLOCK_K 2048 was the fastest config at every Llama 1B / 8B shape on
        # T4, L4 and A100 (interleaved CUDA graph timing; T4 throttles, so sweeps must interleave).
        return True, (N,), 1, block_k, 1
    if force is None:
        if capability in _NARROW_CAPS and N * K > 1 << 25 and K >= 4096:
            # T4 / L4: 3% to 9% faster on 8B MLP shapes; slower on A100 and B200.
            return False, (-(-N // 4),), 4, max(blocksize, 1024), 2
        return False, (-(-N // 4),), 4, block_k, 4
    # Forced byte kernel (tests): the pre-3.7 byte config.
    block_k = max(blocksize, min(1024, triton.next_power_of_2(K)))
    block_n, num_warps = (2, 4) if N <= 2048 else (4, 2)
    return False, (-(-N // block_n),), block_n, block_k, num_warps


# (compute capability, SMs) of the cards _one_row_tile was timed on and won: the T4 and the RTX 5060 Ti. A 5090 is
# (12, 0) too, but with 170 SMs fewer, larger programs may lose there. RTX 4060 Ti: whole models gained nothing.
_ONE_ROW_CARDS = {((7, 5), 40), ((12, 0), 36)}
# UNSLOTH_NF4_ONE_ROW_TILE=0 keeps the tile of _gemv_config.
_ONE_ROW_TILE = os.environ.get("UNSLOTH_NF4_ONE_ROW_TILE", "1") != "0"


@functools.lru_cache(maxsize = None)
def _one_row_tile(N, K, blocksize, card):
    """(grid, BLOCK_N, BLOCK_K, num_warps) of the byte kernel for a single row of X on the cards it was timed on,
    or None for _gemv_config's. A 2048 wide tile reads a 3072 wide row as 4096 columns.

    One block's projections, CUDA graph replay from memory, error unchanged. RTX 5060 Ti, bf16: 25% to 29% less time
    on Llama-3.2-3B, Qwen3-4B and Qwen3-14B, 16% on Qwen2.5-7B, 6% on Llama-3.1-8B. T4, fp16: 32% less on the first
    two, 22% on Qwen2.5-7B, 9% on Qwen3-14B, the same on Llama-3.1-8B and Llama-3.2-1B."""
    if card not in _ONE_ROW_CARDS or not _TRITON_37 or N <= 512 or K < 1024 or blocksize > 512:
        return None
    block_n, block_k = (8, 512) if K % 1024 and K < 4096 else (4, 1024)
    return (-(-N // block_n),), block_n, block_k, 2


def _lut_mode(block_k):
    # 2 = register tl.gather, 0 = L1 table load; a 256 wide tile is too small to pay for the gather.
    return 2 if _HAS_TL_GATHER and block_k >= 512 else 0


@functools.lru_cache(maxsize = None)
def _capability(index):
    return torch.cuda.get_device_capability(index)


@functools.lru_cache(maxsize = None)
def _card(index):
    return _capability(index), torch.cuda.get_device_properties(index).multi_processor_count


_ROCM = is_rocm_torch(torch)


def _rows_per_program(M, max_rows = None):
    """Rows one program takes. Above 4 (UNSLOTH_GEMV_MAX_ROWS) the largest of 4, 3, 2 dividing M; on ROCm one
    row per program above 4: gfx1151 (Triton 3.6) gets two 3-row groups of a 4096 x 14336 weight wrong.
    max_rows (the bitsandbytes stand-in, CUDA only): programs of up to max_rows rows, the last group masked by
    N_ROWS."""
    if max_rows is not None and not _ROCM:
        # The kernels unroll at most 8 rows per program.
        return max(min(M, max_rows, 8), 1)
    if M <= 4:
        return max(M, 1)
    if _ROCM:
        return 1
    return next(r for r in (4, 3, 2, 1) if M % r == 0)


@functools.lru_cache(maxsize = None)
def _wide_rows_tile(N, K, blocksize, capability):
    """(grid, BLOCK_N, BLOCK_K, num_warps) for programs of 5 to 8 rows on T4 (the bitsandbytes stand-in), or
    None for the batch 1 tile. Colab T4 fp16, CUDA graph replay, 5 and 8 rows: 8 output rows and 2 warps per
    program, with the widest K tile padding K by at most 1/8, ran 10% to 45% faster than the batch 1 tile on
    Gemma-3-1B, Qwen3-0.6B and Llama-3.2-3B projections, except the 3072 x 8192 down projection (kept)."""
    if capability != (7, 5) or K >= 8192:
        return None
    block_k = next(
        (b for b in (1024, 512, 256) if b >= blocksize and -(-K // b) * b - K <= K // 8),
        max(blocksize, 128),
    )
    return (-(-N // 8),), 8, block_k, 2


def _launch(
    kernels,
    X,
    W,
    absmax,
    code2,
    absmax2,
    offset,
    code,
    out,
    N,
    K,
    blocksize,
    blocksize2,
    plan = False,
    max_rows = None,
    bias = None,
    add_out = False,
):
    nested = code2 is not None
    # Under dynamic=True the weight sizes arrive as SymInts; specialize them (an unhashable SymInt
    # in the cached config made Dynamo skip the frame).
    N, K, blocksize, blocksize2 = int(N), int(K), int(blocksize), int(blocksize2)
    # From X, not out: an out with spare rows must not read past X.
    M = X.numel() // K
    use_words, grid, block_n, block_k, num_warps = _gemv_config(
        N, K, blocksize, _capability(X.device.index), _word_aligned(W), _FORCE_KERNEL
    )
    kernel = kernels[(2 if bias is not None else 0) + use_words]
    if isinstance(M, torch.SymInt):
        # A dynamic batch under torch.compile: a row-count constexpr would pin the graph to one M
        # (mark_dynamic raised, dynamic=True compiled a graph per M). One row per program keeps M runtime;
        # with max_rows (the stand-in), programs of max_rows rows, the last group masked by N_ROWS.
        m_rows = 1 if max_rows is None or _ROCM else min(max_rows, 8)
    else:
        m_rows = _rows_per_program(M, max_rows)
    if max_rows is not None and m_rows > 4 and not use_words:
        tile = _wide_rows_tile(N, K, blocksize, _capability(X.device.index))
        if tile is not None:
            grid, block_n, block_k, num_warps = tile
    elif (
        _ONE_ROW_TILE
        and not isinstance(M, torch.SymInt)
        and M == 1
        and not use_words
        and _FORCE_KERNEL is None
    ):
        tile = _one_row_tile(N, K, blocksize, _card(X.device.index))
        if tile is not None:
            grid, block_n, block_k, num_warps = tile
    m_groups = (M + m_rows - 1) // m_rows
    args = (
        X,
        W,
        absmax,
        code2 if nested else absmax,
        absmax2 if nested else absmax,
        offset if nested else absmax,
        code,
        out,
        *(() if bias is None else (bias,)),
        N,
        K,
        m_groups,
        out.stride(0) if M > 1 else 0,
        M,
    )
    grid = (grid[0] * m_groups,)
    constexprs = dict(
        BLOCKSIZE = blocksize,
        BLOCKSIZE2 = blocksize2 if nested else 1,
        NESTED = nested,
        USE_MUL_RN = _HAS_MUL_RN,
        BLOCK_N = block_n,
        BLOCK_K = block_k,
        M_ROWS = m_rows,
        ADD_OUT = add_out,
    )
    if not use_words:
        # Even K skips K masks; register gather replaces LUT loads: 16-23% faster (A100/L4/T4, Triton 3.7).
        constexprs["EVEN_K"] = K % block_k == 0
        constexprs["LUT_MODE"] = _lut_mode(block_k)
    if kernel in _KERNELS:
        entry = launch(
            kernel,
            grid,
            args,
            8 if bias is None else 9,
            constexprs,
            X.device.index,
            num_warps = num_warps,
            enable_fp_fusion = True,
        )
        if plan:
            return _rerun(entry, grid, args, X.device.index, bias is not None)
    else:
        kernel[grid](*args, **constexprs, num_warps = num_warps, enable_fp_fusion = True)
    return out


def _rerun(
    entry,
    grid,
    args,
    device_index,
    has_bias = False,
):
    if entry is None:
        return None
    weights = args[1:7]
    if has_bias:
        sizes = args[9:]

        def rerun_bias(X, out, bias):
            # As rerun; bias must match the first launch's bias in dtype and 16 byte alignment.
            return relaunch(entry, grid, device_index, (X, *weights, out, bias, *sizes))

        return rerun_bias
    sizes = args[8:]

    def rerun(
        X,
        out,
        bias = None,
    ):
        # X and out must match the first launch's in dtype and 16 byte alignment; a plan without a bias
        # is only reused for calls without one.
        return relaunch(entry, grid, device_index, (X, *weights, out, *sizes))

    return rerun


@torch.library.triton_op("unsloth::gemv_nf4", mutates_args = ())
def _gemv_nf4_op(
    X: torch.Tensor,
    W: torch.Tensor,
    absmax: torch.Tensor,
    code2: Optional[torch.Tensor],
    absmax2: Optional[torch.Tensor],
    offset: Optional[torch.Tensor],
    code: torch.Tensor,
    blocksize: int,
    blocksize2: int,
    out_features: int,
    in_features: int,
) -> torch.Tensor:
    out = torch.empty((1, 1, out_features), dtype = X.dtype, device = X.device)
    return _launch(
        (
            torch.library.wrap_triton(_gemv_nf4_kernel),
            torch.library.wrap_triton(_gemv_nf4_words_kernel),
            torch.library.wrap_triton(_gemv_nf4_bias_kernel),
            torch.library.wrap_triton(_gemv_nf4_words_bias_kernel),
        ),
        X,
        W,
        absmax,
        code2,
        absmax2,
        offset,
        code,
        out,
        out_features,
        in_features,
        blocksize,
        blocksize2,
    )


_KERNELS = (
    _gemv_nf4_kernel,
    _gemv_nf4_words_kernel,
    _gemv_nf4_bias_kernel,
    _gemv_nf4_words_bias_kernel,
)
tag_compile_cache(__file__)
_is_compiling = torch.compiler.is_compiling
_current_device = torch.cuda.current_device


def _out_writable(out, X, M, out_features):
    if (
        out.dtype != X.dtype
        or out.device != X.device
        or out.stride(-1) != 1
        or out.shape[-1] != out_features
    ):
        return False
    return M <= 1 or (
        out.dim() >= 2
        and out.shape[0] >= M
        and out.stride(0) >= out_features
        and all(d == 1 for d in out.shape[1:-1])
    )


def _copy_rows(out, result):
    # A taller out keeps its spare rows (see gemv_nf4's direct store).
    dst = out if out.numel() == result.numel() else out[: result.shape[0]]
    if dst.numel() != result.numel():
        raise ValueError("Unsloth: gemv_nf4 out has the wrong shape")
    dst.copy_(result.view(dst.shape))
    return out


def gemv_nf4(
    X,
    W_u8,
    absmax,
    code2,
    absmax2,
    offset,
    code,
    blocksize,
    blocksize2,
    shape,
    dtype,
    out = None,
):
    """X @ dequant(W).T for one token, returning (1, 1, shape[0]) in X's dtype; code2, absmax2 and
    offset are None without double quant (offset is a 0-dim device tensor, so no host sync);
    eager calls skip the torch.library dispatcher (costly at decode sizes), compiled code uses
    the registered op."""
    out_features, in_features = int(shape[0]), int(shape[1])
    if not X.is_contiguous():
        X = X.contiguous()
    blocksize2 = int(blocksize2) if code2 is not None else 0
    M = X.numel() // in_features
    if out is not None and not isinstance(M, torch.SymInt) and out.numel() < M * out_features:
        raise ValueError("Unsloth: gemv_nf4 out has the wrong size")
    if _is_compiling():
        result = _gemv_nf4_op(
            X,
            W_u8,
            absmax,
            code2,
            absmax2,
            offset,
            code,
            int(blocksize),
            blocksize2,
            out_features,
            in_features,
        )
        if out is not None:
            return _copy_rows(out, result)
        return result
    if out is None:
        out = torch.empty((max(M, 1), 1, out_features), dtype = X.dtype, device = X.device)
    elif not _out_writable(out, X, M, out_features):
        # The kernel stores contiguous rows at out + r * stride(0): stage anything else.
        result = gemv_nf4(
            X, W_u8, absmax, code2, absmax2, offset, code, blocksize, blocksize2, shape, dtype
        )
        return _copy_rows(out, result)
    args = (
        _KERNELS,
        X,
        W_u8,
        absmax,
        code2,
        absmax2,
        offset,
        code,
        out,
        out_features,
        in_features,
        int(blocksize),
        blocksize2,
    )
    # Triton launches on the current device's current stream, so only switch when X lives elsewhere.
    if X.device.index == _current_device():
        return _launch(*args)
    with torch.cuda.device(X.device):
        return _launch(*args)


def gemv_nf4_planned(
    X, W_u8, absmax, code2, absmax2, offset, code, blocksize, blocksize2, shape, out
):
    """Eager gemv_nf4 into out on the current device, returning a function (X, out) that repeats
    the launch for this same weight, skipping the per-call argument handling (decode runs every
    weight once per token). None when that is unavailable."""
    return _launch(
        _KERNELS,
        X,
        W_u8,
        absmax,
        code2,
        absmax2,
        offset,
        code,
        out,
        int(shape[0]),
        int(shape[1]),
        int(blocksize),
        int(blocksize2) if code2 is not None else 0,
        plan = True,
    )


# At 8 rows dequantize + matmul won end to end on A100 and RTX PRO 6000.
GEMV_MAX_ROWS = int(os.environ.get("UNSLOTH_GEMV_MAX_ROWS", "4"))  # 1 = always dequantize


@torch.library.triton_op("unsloth::gemv_nf4_rows", mutates_args = ())
def _gemv_nf4_rows_op(
    X: torch.Tensor,
    W: torch.Tensor,
    absmax: torch.Tensor,
    code2: Optional[torch.Tensor],
    absmax2: Optional[torch.Tensor],
    offset: Optional[torch.Tensor],
    code: torch.Tensor,
    blocksize: int,
    blocksize2: int,
    out_features: int,
    in_features: int,
    max_rows: Optional[int] = None,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    out = torch.empty((X.shape[0], 1, out_features), dtype = X.dtype, device = X.device)
    return _launch(
        (
            torch.library.wrap_triton(_gemv_nf4_kernel),
            torch.library.wrap_triton(_gemv_nf4_words_kernel),
            torch.library.wrap_triton(_gemv_nf4_bias_kernel),
            torch.library.wrap_triton(_gemv_nf4_words_bias_kernel),
        ),
        X,
        W,
        absmax,
        code2,
        absmax2,
        offset,
        code,
        out,
        out_features,
        in_features,
        blocksize,
        blocksize2,
        max_rows = max_rows,
        bias = bias,
    )


def gemv_nf4_rows(
    X,
    W_u8,
    absmax,
    code2,
    absmax2,
    offset,
    code,
    blocksize,
    blocksize2,
    shape,
    out,
    max_rows = None,
    bias = None,
    add_out = False,
):
    """X (M, 1, K) contiguous -> out (M, 1, N), maybe strided. Each row sums as gemv_nf4 does, but fp fusion
    can contract a multi-row binary differently, so a few outputs can differ from gemv_nf4 by fp32 rounding.
    bias (N,) contiguous in X's dtype, no autograd: added to the fp32 sums before the cast. add_out: so is what out
    already holds (eager only)."""
    N, K = int(shape[0]), int(shape[1])
    blocksize, blocksize2 = int(blocksize), int(blocksize2) if code2 is not None else 0
    if _is_compiling():
        result = _gemv_nf4_rows_op(
            X,
            W_u8,
            absmax,
            code2,
            absmax2,
            offset,
            code,
            blocksize,
            blocksize2,
            N,
            K,
            max_rows,
            bias,
        )
        out.copy_(result)
        return out
    args = (
        _KERNELS,
        X,
        W_u8,
        absmax,
        code2,
        absmax2,
        offset,
        code,
        out,
        N,
        K,
        blocksize,
        blocksize2,
    )
    if X.device.index == _current_device():
        return _launch(*args, max_rows = max_rows, bias = bias, add_out = add_out)
    with torch.cuda.device(X.device):
        return _launch(*args, max_rows = max_rows, bias = bias, add_out = add_out)


def gemv_nf4_rows_planned(
    X,
    W_u8,
    absmax,
    code2,
    absmax2,
    offset,
    code,
    blocksize,
    blocksize2,
    shape,
    out,
    max_rows = None,
    bias = None,
    add_out = False,
):
    """gemv_nf4_planned for gemv_nf4_rows."""
    return _launch(
        _KERNELS,
        X,
        W_u8,
        absmax,
        code2,
        absmax2,
        offset,
        code,
        out,
        int(shape[0]),
        int(shape[1]),
        int(blocksize),
        int(blocksize2) if code2 is not None else 0,
        plan = True,
        max_rows = max_rows,
        bias = bias,
        add_out = add_out,
    )
