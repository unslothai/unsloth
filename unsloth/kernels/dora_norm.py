# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

# Packed NF4 decodes bit for bit as fast_dequantize. B A stays float32 (no TF32): nearly cancelling rows keep precision.

import functools

import torch
import triton
import triton.language as tl

from ..rocm_build import is_rocm_torch
from .nf4 import _HAS_MUL_RN, _mul, _nf4_lut
from .triton_launch import launch

__all__ = ["dora_row_norm", "MAX_RANK", "MAX_RANK_16BIT"]

# A 16-bit weight gains less (nothing to unpack): at rank 32 a 14B model's layers ran slower than the factored form.
MAX_RANK = 32
MAX_RANK_16BIT = 16


@triton.jit(do_not_specialize = ["N", "K", "R", "k_per_split"])
def _dora_row_norm_kernel(
    W,
    A,
    B,
    ABSMAX,
    CODE2,
    ABSMAX2,
    OFFSET,
    LUT,
    OUT,
    N,
    K,
    R,
    k_per_split,
    SCALING,
    PACKED: tl.constexpr,  # NF4 bytes, else a dense 16-bit weight
    NESTED: tl.constexpr,  # double quantized state
    BLOCKSIZE: tl.constexpr,  # nf4 absmax block, per weight
    BLOCKSIZE2: tl.constexpr,  # nested absmax block, per weight
    WTYPE: tl.constexpr,  # the 16-bit dtype the weight decodes to
    USE_MUL_RN: tl.constexpr,  # libdevice mul_rn available (CUDA)
    SPLIT: tl.constexpr,  # K splits; > 1 writes float32 partial sums
    BLOCK_R: tl.constexpr,  # rank columns per dot product: a whole large rank would spill registers
    R_TILES: tl.constexpr,  # dot products that cover the rank
    BLOCK_N: tl.constexpr,  # weight rows per program
    BLOCK_K: tl.constexpr,  # columns per step, a multiple of BLOCKSIZE when packed
):
    if PACKED:
        # FSDP-QLoRA stores the packed bytes in a float tensor; read them as bytes.
        W = W.to(tl.pointer_type(tl.uint8))
    pid_k = tl.program_id(1)
    rn = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    rr = tl.arange(0, BLOCK_R)
    n_mask = rn < N
    rn64 = rn.to(tl.int64)
    HALF_K: tl.constexpr = BLOCK_K // 2
    NB: tl.constexpr = BLOCK_K // BLOCKSIZE
    half_k = tl.arange(0, HALF_K)
    nbs = tl.arange(0, NB)
    ks = tl.arange(0, BLOCK_K)
    if NESTED:
        offset = tl.load(OFFSET)
    acc = tl.zeros((BLOCK_N,), dtype = tl.float32)
    for k0 in range(pid_k * k_per_split, tl.minimum((pid_k + 1) * k_per_split, K), BLOCK_K):
        rk = k0 + ks
        if PACKED:
            rh = k0 // 2 + half_k
            byte = tl.load(
                W + rn64[:, None] * (K // 2) + rh[None, :],
                mask = n_mask[:, None] & (rh < K // 2)[None, :],
                other = 0,
            ).to(tl.int32)
            # High nibble first, as bitsandbytes packs it.
            hi = _nf4_lut(LUT, byte >> 4, 0)
            lo = _nf4_lut(LUT, byte & 15, 0)
            w = tl.reshape(tl.join(hi, lo), (BLOCK_N, NB, BLOCKSIZE))
            rb = k0 // BLOCKSIZE + nbs
            blk = rn64[:, None] * (K // BLOCKSIZE) + rb[None, :]
            b_mask = n_mask[:, None] & (rb < K // BLOCKSIZE)[None, :]
            if NESTED:
                q = tl.load(ABSMAX + blk, mask = b_mask, other = 0).to(tl.int32)
                c2 = tl.load(CODE2 + q, mask = b_mask, other = 0.0)
                s2 = tl.load(ABSMAX2 + blk // BLOCKSIZE2, mask = b_mask, other = 0.0)
                # Two float32 roundings as in fast_dequantize, even with fp fusion on.
                scale = _mul(c2, s2, USE_MUL_RN)
                scale = scale + offset
            else:
                scale = tl.load(ABSMAX + blk, mask = b_mask, other = 0.0)
            scale = tl.broadcast_to(scale[:, :, None], (BLOCK_N, NB, BLOCKSIZE))
            w = tl.reshape(_mul(w, scale, USE_MUL_RN), (BLOCK_N, BLOCK_K)).to(WTYPE)
            # Past the last column a nested scale is OFFSET, not 0.
            w = tl.where((rk < K)[None, :], w.to(tl.float32), 0.0)
        else:
            w = tl.load(
                W + rn64[:, None] * K + rk[None, :],
                mask = n_mask[:, None] & (rk < K)[None, :],
                other = 0.0,
            ).to(tl.float32)
        v = w
        for t in tl.static_range(R_TILES):
            rt = t * BLOCK_R + rr
            b = tl.load(
                B + rn64[:, None] * R + rt[None, :],
                mask = n_mask[:, None] & (rt < R)[None, :],
                other = 0.0,
            ).to(tl.float32)
            a = tl.load(
                A + rt[:, None] * K + rk[None, :],
                mask = (rt < R)[:, None] & (rk < K)[None, :],
                other = 0.0,
            ).to(tl.float32)
            v += SCALING * tl.dot(b, a, input_precision = "ieee")
        acc += tl.sum(v * v, axis = 1)
    if SPLIT == 1:
        tl.store(OUT + rn, tl.sqrt(acc).to(OUT.dtype.element_ty), mask = n_mask)
    else:
        tl.store(OUT + pid_k * N + rn, acc, mask = n_mask)


@triton.jit(do_not_specialize = ["N"])
def _sqrt_of_sum_kernel(
    P,
    OUT,
    N,
    SPLIT: tl.constexpr,  # number of partial sums, added in index order
    BLOCK_N: tl.constexpr,  # rows per program
):
    rn = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = rn < N
    acc = tl.zeros((BLOCK_N,), dtype = tl.float32)
    for s in tl.static_range(SPLIT):
        acc += tl.load(P + s * N + rn, mask = mask, other = 0.0)
    tl.store(OUT + rn, tl.sqrt(acc).to(OUT.dtype.element_ty), mask = mask)


_FORCED = None  # tests: a fixed _config result


@functools.lru_cache(maxsize = None)
def _config(N, K, blocksize):
    block_n, block_k = 64, max(blocksize, 128)
    programs, steps = -(-N // block_n), -(-K // block_k)
    split = 1
    while split < 8 and programs * split < 128 and steps >= split * 4:
        split *= 2
    return block_n, block_k, split, 4, 16


@functools.lru_cache(maxsize = None)
def _rows_per_program(index):
    """64 rows ran up to 3x slower than the factored norm on a T4, 32 rows faster; 0: a V100 was never timed."""
    capability = torch.cuda.get_device_capability(index)
    return 64 if capability[0] >= 8 else 32 if capability == (7, 5) else 0


@functools.lru_cache(maxsize = None)
def _least_inner_size():
    """Least inner size of a float32 tl.dot on NVIDIA cards: 16 up to Triton 3.7, 8 from 3.8 on."""
    try:
        from triton.backends.nvidia.compiler import min_dot_size
        return max(8, min_dot_size(None)(tl.float32, tl.float32)[2])
    except Exception:
        return 16


_TYPES = {torch.float16: tl.float16, torch.bfloat16: tl.bfloat16}


@torch.no_grad()
def dora_row_norm(
    weight,
    lora_A_weight,
    lora_B_weight,
    scaling,
    dtype,
    nf4 = None,
):
    """Row norms as dtype, or None; nf4=(absmax,code,offset,absmax2,code2,bs,bs2,dtype16), items 3-5 None if flat"""
    R, K = lora_A_weight.shape
    N = lora_B_weight.shape[0]
    if (
        is_rocm_torch(torch)
        or not 1 <= R <= (MAX_RANK_16BIT if nf4 is None else MAX_RANK)
        or not (N and K)
        or lora_B_weight.shape[1] != R
        or not (
            lora_A_weight.is_contiguous()
            and lora_B_weight.is_contiguous()
            and weight.is_contiguous()
        )
    ):
        return None
    if nf4 is None:
        if weight.dtype not in _TYPES or weight.shape != (N, K):
            return None
        absmax = code = code2 = absmax2 = offset = lora_A_weight
        nested, blocksize, blocksize2, wtype = False, 1, 1, weight.dtype
    else:
        absmax, code, offset, absmax2, code2, blocksize, blocksize2, wtype = nf4
        nested = code2 is not None
        if (
            wtype not in _TYPES
            or blocksize < 2
            or blocksize & (blocksize - 1)
            or K % blocksize  # an absmax block would span two rows
            or weight.numel() * weight.element_size() * 2 != N * K
        ):
            return None
        if not nested:
            code2 = absmax2 = offset = absmax
            blocksize2 = 1
    block_n, block_k, split, num_warps, block_r = _FORCED or _config(N, K, blocksize)
    block_k = max(block_k, blocksize)
    device = weight.device
    if _FORCED is None and device.type == "cuda":
        rows = _rows_per_program(device.index)
        if not rows:
            return None
        block_n = min(block_n, rows)
    out = torch.empty((N,), dtype = dtype, device = device)
    partial = torch.empty((split, N), dtype = torch.float32, device = device) if split > 1 else out
    block_r = min(block_r, max(_least_inner_size(), 1 << (R - 1).bit_length()))
    steps = -(-K // (block_k * split))
    args = (weight, lora_A_weight, lora_B_weight, absmax, code2, absmax2, offset, code, partial)
    constexprs = dict(
        PACKED = nf4 is not None,
        NESTED = nested,
        BLOCKSIZE = int(blocksize),
        BLOCKSIZE2 = int(blocksize2),
        WTYPE = _TYPES[wtype],
        USE_MUL_RN = _HAS_MUL_RN,
        SPLIT = split,
        BLOCK_R = block_r,
        R_TILES = -(-R // block_r),
        BLOCK_N = block_n,
        BLOCK_K = block_k,
    )
    options = {"num_warps": num_warps, "enable_fp_fusion": True}
    grid = (-(-N // block_n), split)
    with torch.cuda.device(device) if device.type == "cuda" else torch.no_grad():
        index = device.index
        args += (N, K, R, steps * block_k, float(scaling))
        launch(_dora_row_norm_kernel, grid, args, 9, constexprs, index, **options)
        if split > 1:
            launch(
                _sqrt_of_sum_kernel,
                (-(-N // 256),),
                (partial, out, N),
                2,
                dict(SPLIT = split, BLOCK_N = 256),
                index,
                **options,
            )
    return out
