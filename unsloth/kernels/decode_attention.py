# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""One-token attention: the kernel reads cached length on GPU, so one CUDA graph fits any length"""

import functools

import torch
from packaging.version import Version

from ..rocm_build import is_rocm_torch

try:
    import triton
    import triton.language as tl
    if getattr(triton, "__name__", None) != "triton":
        triton = None
except Exception:
    triton = None

__all__ = ["decode_attention", "supported"]

BLOCK = 32
PARTS = 4
BUILT = set()
WARPS = 2


if triton is not None:
    TRITON = Version(triton.__version__).release[:2]

    @triton.jit
    def _decode_attention_kernel(
        q_ptr,
        kv_ptr,
        keep_ptr,
        slot_ptr,
        part_ptr,
        scale,
        row_stride,
        v_offset,
        keep_stride,
        GROUPS: tl.constexpr,  # query heads that share one K / V head
        PAD: tl.constexpr,  # power of two >= GROUPS
        KV_HEADS: tl.constexpr,  # K / V heads of the model
        D: tl.constexpr,  # head dimension
        BLOCK: tl.constexpr,  # cache rows per step
        PARTS: tl.constexpr,  # programs that share the rows of one K / V head
        PRECISION: tl.constexpr,  # of the float32 products
    ):
        """Every PARTS-th block of a K/V head: sums of w V and w = exp(score - top), then top"""
        part, head = tl.program_id(0) % PARTS, tl.program_id(0) // PARTS
        dims, rows, heads = tl.arange(0, D), tl.arange(0, BLOCK), tl.arange(0, PAD)
        q_at = q_ptr + (head * GROUPS + heads)[:, None] * D + dims[None, :]
        # Scaling Q first overflows later than (Q K^T) * scale
        q = tl.load(q_at, mask = heads[:, None] < GROUPS, other = 0).to(tl.float32) * scale
        length = tl.load(slot_ptr).to(tl.int32) + 1
        kv = kv_ptr + head * D
        keep = keep_ptr + (head // KV_HEADS) * keep_stride
        top = tl.full((PAD,), float("-inf"), tl.float32)
        total = tl.zeros((PAD,), tl.float32)
        acc = tl.zeros((PAD, D), tl.float32)
        for start in range(part * BLOCK, length, BLOCK * PARTS):
            at = start + rows
            on = at < length
            on = on & (tl.load(keep + at, mask = on, other = 0) != 0)
            cell = at.to(tl.int64)[:, None] * row_stride + dims[None, :]
            k = tl.load(kv + cell, mask = on[:, None], other = 0).to(tl.float32)
            v = tl.load(kv + v_offset + cell, mask = on[:, None], other = 0).to(tl.float32)
            s = tl.where(
                on[None, :], tl.dot(q, tl.trans(k), input_precision = PRECISION), float("-inf")
            )
            now = tl.maximum(top, tl.max(s, 1))
            seen = now > float("-inf")
            base = tl.where(seen, now, 0.0)
            p = tl.where(on[None, :], tl.exp(s - base[:, None]), 0.0)
            fade = tl.where(seen, tl.exp(top - base), 0.0)
            acc = acc * fade[:, None] + tl.dot(p, v, input_precision = PRECISION)
            total = total * fade + tl.sum(p, 1)
            top = now
        row = part_ptr + (tl.program_id(0) * GROUPS + heads) * (D + 2)
        real = heads < GROUPS
        tl.store(row[:, None] + dims[None, :], acc, mask = real[:, None])
        tl.store(row + D, total, mask = real)
        tl.store(row + D + 1, top, mask = real)

    @triton.jit
    def _decode_attention_join_kernel(
        part_ptr,
        out_ptr,
        GROUPS: tl.constexpr,  # query heads that share one K / V head
        D: tl.constexpr,  # head dimension
        PARTS: tl.constexpr,  # programs that share the rows of one K / V head
    ):
        head, group = tl.program_id(0) // GROUPS, tl.program_id(0) % GROUPS
        dims, parts = tl.arange(0, D), tl.arange(0, PARTS)
        row = part_ptr + ((head * PARTS + parts) * GROUPS + group) * (D + 2)
        acc = tl.load(row[:, None] + dims[None, :])
        total = tl.load(row + D)
        top = tl.load(row + D + 1)
        weight = tl.where(top > float("-inf"), tl.exp(top - tl.max(top, 0)), 0.0)
        out = tl.sum(acc * weight[:, None], 0) / tl.sum(total * weight, 0)
        tl.store(out_ptr + tl.program_id(0) * D + dims, out.to(out_ptr.dtype.element_ty))


def supported(device, n_heads, n_kv_heads, head_dim) -> bool:
    if triton is None or device.type != "cuda" or is_rocm_torch(torch):
        return False
    if TRITON < (3, 5):
        card = torch.cuda.get_device_capability(device)
        if TRITON < (3, 3) and card[0] >= 10:
            return False  # Triton aborts the process
        # 16 rows for 8 or fewer query heads only where timed and not slower; most models lose up to 16% on a T4
        if n_heads <= 8 * n_kv_heads and card != (12, 0):
            if (*card, n_heads / n_kv_heads, head_dim) != (7, 5, 7, 64):
                return False
    return n_heads % n_kv_heads == 0 and head_dim >= 16 and head_dim & (head_dim - 1) == 0


def _precision(dtype):
    """16 bit keeps TF32, Triton's faster default; float32 is exact unless torch allows TF32."""
    if dtype != torch.float32:
        return None
    flags = torch.backends.cuda.matmul
    # torch >= 2.9: reading allow_tf32 raises once fp32_precision is set
    allowed = (
        flags.fp32_precision == "tf32" if hasattr(flags, "fp32_precision") else flags.allow_tf32
    )
    return "tf32" if allowed else "ieee"


# Compute capabilities with a timed card: A100, RTX 30, RTX 40, RTX 50.
_TIMED = {(8, 0), (8, 6), (8, 9), (12, 0)}


@functools.lru_cache(maxsize = None)
def pays_without_padding(device):
    """On a T4 torch's own attention, started from Python, is up to 14% faster than this kernel."""
    return torch.cuda.get_device_capability(device) in _TIMED


def parts(cache, padding = False):
    """Programs per head: more past 2048 rows; PARTS for 3+ padded prompts (RTX 3090 is up to 8% slower with more)."""
    rows, _, bsz, _, _ = cache.shape
    if rows <= 2048 or (padding and bsz > 2) or not pays_without_padding(cache.device):
        return PARTS
    return 4 * PARTS if bsz <= 2 else 2 * PARTS


def kernel_key(cache, n_heads, split):
    _, _, _, n_kv_heads, head_dim = cache.shape
    return cache.dtype, n_heads, n_kv_heads, head_dim, split


def decode_attention(
    Q,
    cache,
    keep,
    slot,
    scale,
    split = PARTS,
):
    _, _, bsz, n_kv_heads, head_dim = cache.shape
    n_heads = Q.shape[1]
    q = Q.reshape(bsz, n_heads, head_dim).contiguous()
    out = torch.empty_like(q)
    groups = n_heads // n_kv_heads
    pad = 1 << (groups - 1).bit_length()
    precision = _precision(q.dtype)
    if TRITON < (3, 5) and pad < 16:
        pad = 16  # the least tl.dot takes
        if TRITON < (3, 3) and q.is_cuda and torch.cuda.get_device_capability(q.device)[0] < 8:
            precision = "ieee"  # no TF32 on a T4
    programs = bsz * n_kv_heads * split
    parts = torch.empty((programs * groups, head_dim + 2), dtype = torch.float32, device = q.device)
    _decode_attention_kernel[(programs,)](
        q, cache, keep.view(torch.uint8), slot, parts, scale, cache.stride(0), cache.stride(1), keep.stride(0),
        GROUPS = groups, PAD = pad, KV_HEADS = n_kv_heads, D = head_dim, BLOCK = BLOCK, PARTS = split, PRECISION = precision,
        num_warps = WARPS, enable_fp_fusion = True,
    )  # fmt: skip
    _decode_attention_join_kernel[(bsz * n_heads,)](
        parts, out, GROUPS = groups, D = head_dim, PARTS = split, num_warps = 1, enable_fp_fusion = True,
    )  # fmt: skip
    BUILT.add(kernel_key(cache, n_heads, split))
    return out.view(bsz, n_heads, 1, head_dim)
