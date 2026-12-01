# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

# Small batch NF4 linear for decoding, out[M, N] = X[M, K] @ dequant(W).T for 2 to 16 rows, in one pass
# over the packed weight: each tile is dequantized in registers (as fast_dequantize rounds it, so the
# 16-bit weight values are bit-identical to fast_dequantize's) and fed to tl.dot with every row in one
# 16-row tile, accumulating in fp32. bitsandbytes >= 0.50 runs its own fused small batch GEMM here;
# without it (Unsloth's bitsandbytes stand-in) these rows would dequantize the whole weight and run a
# 16-bit GEMM per decode step. Tensor cores only: Triton emits no mma on sm75, so T4 never takes it.
# Split K (SPLIT_K > 1) writes fp32 partials that a second launch sums in a fixed order (deterministic).
# A bias is added to the fp32 sum before the one rounding to 16 bits, as F.linear and bitsandbytes' fused fp16
# gemm_4bit do: adding it after the rounding turned a finite fp16 result into inf when the bias cancels.

import functools
from typing import Optional

import torch
import triton
import triton.language as tl

from ..rocm_build import is_rocm_torch
from .nf4 import _HAS_MUL_RN, _mul, _nf4_lut
from .triton_launch import tag_compile_cache

__all__ = ["nf4_gemm_rows", "nf4_gemm_rows_supported", "MAX_ROWS"]

MAX_ROWS = 16


# M (2 to MAX_ROWS) and the sizes stay runtime arguments: one compiled variant per weight config.
@triton.jit(do_not_specialize = ["M", "N", "K", "k_per_split"])
def _nf4_gemm_rows_kernel(
    X,
    W,
    ABSMAX,
    CODE2,
    ABSMAX2,
    OFFSET,
    LUT,
    BIAS,
    Y,
    P,
    M,
    N,
    K,
    k_per_split,
    BLOCKSIZE: tl.constexpr,  # nf4 absmax block, per weight
    BLOCKSIZE2: tl.constexpr,  # nested absmax block, per weight
    NESTED: tl.constexpr,  # double quantized state
    USE_MUL_RN: tl.constexpr,  # libdevice mul_rn available (CUDA)
    SPLIT_K: tl.constexpr,  # K splits; > 1 writes fp32 partials for the reduce kernel
    HAS_BIAS: tl.constexpr,  # BIAS (N,) added in fp32 before the store
    BLOCK_M: tl.constexpr,  # every row in one tile (MAX_ROWS)
    BLOCK_N: tl.constexpr,  # output columns per program
    BLOCK_K: tl.constexpr,  # reduction step, a multiple of BLOCKSIZE
):
    # FSDP-QLoRA packs the 4bit weight into float storage; it is bytes either way.
    W = W.to(tl.pointer_type(tl.uint8))
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    rm = tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = rm < M
    n_mask = rn < N
    rn64 = rn.to(tl.int64)
    HALF_K: tl.constexpr = BLOCK_K // 2
    NB: tl.constexpr = BLOCK_K // BLOCKSIZE
    half_k = tl.arange(0, HALF_K)
    nbs = tl.arange(0, NB)
    blocks_per_row = K // BLOCKSIZE
    if NESTED:
        offset = tl.load(OFFSET)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype = tl.float32)
    k_start = pid_k * k_per_split
    for k0 in range(k_start, k_start + k_per_split, BLOCK_K):
        # Callers guarantee K % BLOCK_K == 0, so only the column mask is needed.
        b = tl.load(
            W + rn64[:, None] * (K // 2) + (k0 // 2 + half_k)[None, :],
            mask = n_mask[:, None],
            other = 0,
        ).to(tl.int32)
        # High nibble is the earlier element, as bitsandbytes packs it.
        hi = _nf4_lut(LUT, b >> 4, 0)
        lo = _nf4_lut(LUT, b & 15, 0)
        w = tl.reshape(tl.join(hi, lo), (BLOCK_N, NB, BLOCKSIZE))
        blk = rn64[:, None] * blocks_per_row + (k0 // BLOCKSIZE + nbs)[None, :]
        if NESTED:
            q = tl.load(ABSMAX + blk, mask = n_mask[:, None], other = 0).to(tl.int32)
            c2 = tl.load(CODE2 + q, mask = n_mask[:, None], other = 0.0)
            s2 = tl.load(ABSMAX2 + blk // BLOCKSIZE2, mask = n_mask[:, None], other = 0.0)
            # Two separate fp32 roundings as in fast_dequantize, even with fp fusion on.
            a = _mul(c2, s2, USE_MUL_RN)
            a = a + offset
        else:
            a = tl.load(ABSMAX + blk, mask = n_mask[:, None], other = 0.0)
        # fast_dequantize's value: one fp32 product rounded to the activation dtype.
        a = tl.broadcast_to(a[:, :, None], (BLOCK_N, NB, BLOCKSIZE))
        w = tl.reshape(_mul(w, a, USE_MUL_RN), (BLOCK_N, BLOCK_K)).to(X.dtype.element_ty)
        rk = k0 + tl.arange(0, BLOCK_K)
        x = tl.load(X + rm[:, None] * K + rk[None, :], mask = m_mask[:, None], other = 0.0)
        # 16-bit operands: input_precision does not apply (no TF32 rounding of fp32 inputs here).
        acc = tl.dot(x, tl.trans(w), acc)
    if SPLIT_K == 1:
        if HAS_BIAS:
            acc += tl.load(BIAS + rn, mask = n_mask, other = 0.0).to(tl.float32)[None, :]
        tl.store(
            Y + rm[:, None] * N + rn[None, :],
            acc.to(Y.dtype.element_ty),
            mask = m_mask[:, None] & n_mask[None, :],
        )
    else:
        tl.store(
            P + pid_k * (BLOCK_M * N) + rm[:, None] * N + rn[None, :],
            acc,
            mask = m_mask[:, None] & n_mask[None, :],
        )


@triton.jit(do_not_specialize = ["M", "N"])
def _splitk_sum_kernel(
    P,
    BIAS,
    Y,
    M,
    N,
    SPLIT_K: tl.constexpr,  # number of partials, summed in index order
    HAS_BIAS: tl.constexpr,  # BIAS (N,) added in fp32 after the partials
    BLOCK_M: tl.constexpr,  # every row in one tile (MAX_ROWS)
    BLOCK_N: tl.constexpr,  # output columns per program
):
    pid = tl.program_id(0)
    rm = tl.arange(0, BLOCK_M)
    rn = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = (rm < M)[:, None] & (rn < N)[None, :]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype = tl.float32)
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(P + s * (BLOCK_M * N) + rm[:, None] * N + rn[None, :], mask = mask, other = 0.0)
    if HAS_BIAS:
        acc += tl.load(BIAS + rn, mask = rn < N, other = 0.0).to(tl.float32)[None, :]
    tl.store(Y + rm[:, None] * N + rn[None, :], acc.to(Y.dtype.element_ty), mask = mask)


tag_compile_cache(__file__)


@functools.lru_cache(maxsize = None)
def _capability(index):
    return torch.cuda.get_device_capability(index)


def nf4_gemm_rows_supported(device):
    """sm80+ NVIDIA (tensor cores through Triton). Read lazily, never at import."""
    if is_rocm_torch(torch) or device.type != "cuda":
        return False
    try:
        return _capability(device.index)[0] >= 8
    except Exception:
        return False


# (BLOCK_N, BLOCK_K, SPLIT_K, num_warps, num_stages) for sweeps and tests; None picks per shape below.
_FORCED = None


def _config(N, K, blocksize):
    if _FORCED is not None:
        block_n, block_k, split, num_warps, num_stages = _FORCED
        return block_n, max(blocksize, block_k), split, num_warps, num_stages
    return _auto_config(N, K, blocksize)


@functools.lru_cache(maxsize = None)
def _auto_config(N, K, blocksize):
    """(BLOCK_N, BLOCK_K, SPLIT_K, num_warps, num_stages)."""
    block_k = max(blocksize, 128)
    tiles = -(-N // 64)
    steps = K // block_k
    # Enough programs to cover the SMs for narrow outputs, while each split keeps at least 3 K steps. Colab L4,
    # 8 and 12 rows, CUDA graph replay: splits of 3 and 6 (K = 1152, 3072, 6912) ran Gemma-3-1B q / k / v and
    # down 1.5x to 2x faster than the power of 2 splits alone.
    split = 1
    for candidate in (2, 3, 4, 6, 8):
        if tiles * split >= 96:
            break
        if steps % candidate == 0 and steps // candidate >= 3:
            split = candidate
    return 64, block_k, split, 4, 2


def _check(X, N, K, blocksize, blocksize2, nested):
    """(BLOCK_N, BLOCK_K, SPLIT_K, num_warps, num_stages), or None where the kernel does not apply."""
    M = X.shape[0]
    if (
        not 2 <= M <= MAX_ROWS
        or X.dim() != 2
        or X.shape[1] != K
        or X.dtype not in (torch.float16, torch.bfloat16)
        or not X.is_contiguous()
        or blocksize & (blocksize - 1)
        or (nested and blocksize2 & (blocksize2 - 1))
        or N % 16
    ):
        return None
    config = _config(N, K, blocksize)
    if K % (config[1] * config[2]):
        return None
    return config


def _run(
    kernel,
    reduce,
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
    config,
    bias = None,
):
    block_n, block_k, split, num_warps, num_stages = config
    has_bias = bias is not None
    M = X.shape[0]
    nested = code2 is not None
    out = torch.empty((M, N), dtype = X.dtype, device = X.device)
    partials = (
        torch.empty((split, MAX_ROWS, N), dtype = torch.float32, device = X.device)
        if split > 1
        else out
    )
    kernel[(triton.cdiv(N, block_n), split)](
        X,
        W_u8,
        absmax,
        code2 if nested else absmax,
        absmax2 if nested else absmax,
        offset if nested else absmax,
        code,
        bias if has_bias else absmax,
        out,
        partials,
        M,
        N,
        K,
        K // split,
        BLOCKSIZE = blocksize,
        BLOCKSIZE2 = blocksize2 if nested else 1,
        NESTED = nested,
        USE_MUL_RN = _HAS_MUL_RN,
        SPLIT_K = split,
        HAS_BIAS = has_bias and split == 1,
        BLOCK_M = MAX_ROWS,
        BLOCK_N = block_n,
        BLOCK_K = block_k,
        num_warps = num_warps,
        num_stages = num_stages,
        enable_fp_fusion = True,
    )
    if split > 1:
        reduce[(triton.cdiv(N, 128),)](
            partials,
            bias if has_bias else partials,
            out,
            M,
            N,
            SPLIT_K = split,
            HAS_BIAS = has_bias,
            BLOCK_M = MAX_ROWS,
            BLOCK_N = 128,
            num_warps = 4,
            enable_fp_fusion = True,
        )
    return out


@torch.library.triton_op("unsloth::nf4_gemm_rows", mutates_args = ())
def _nf4_gemm_rows_op(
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
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    # Under dynamic=True the weight sizes arrive as SymInts: specialize them, as nf4_gemv._launch does (an
    # unhashable SymInt in the config lookup made Dynamo run the whole frame eagerly).
    out_features, in_features = int(out_features), int(in_features)
    blocksize, blocksize2 = int(blocksize), int(blocksize2)
    config = _config(out_features, in_features, blocksize)
    return _run(
        torch.library.wrap_triton(_nf4_gemm_rows_kernel),
        torch.library.wrap_triton(_splitk_sum_kernel),
        X,
        W,
        absmax,
        code2,
        absmax2,
        offset,
        code,
        blocksize,
        blocksize2,
        out_features,
        in_features,
        config,
        bias,
    )


def nf4_gemm_rows(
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
    bias = None,
):
    """X (M, K) contiguous 16-bit, 2 <= M <= MAX_ROWS -> (M, N) in X's dtype, or None where the kernel does
    not apply (the caller dequantizes). bias: a contiguous (N,) tensor on X's device, added in fp32 before the
    rounding. Traced as unsloth::nf4_gemm_rows under torch.compile."""
    N, K = int(shape[0]), int(shape[1])
    blocksize = int(blocksize)
    nested = code2 is not None
    blocksize2 = int(blocksize2) if nested else 0
    config = _check(X, N, K, blocksize, blocksize2, nested)
    if config is None or (
        bias is not None
        and (bias.shape != (N,) or not bias.is_contiguous() or bias.device != X.device)
    ):
        return None
    if torch.compiler.is_compiling():
        return _nf4_gemm_rows_op(
            X, W_u8, absmax, code2, absmax2, offset, code, blocksize, blocksize2, N, K, bias
        )
    with torch.cuda.device(X.device):
        return _run(
            _nf4_gemm_rows_kernel,
            _splitk_sum_kernel,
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
            config,
            bias,
        )
