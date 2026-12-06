# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU Affero General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU Affero General Public License for more details.
# You should have received a copy of the GNU Affero General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""DeepSeek-V4.1 indexer score without the [b, s, heads, t] fp32 intermediate.

score[b, i, j] = sum_h w[b, i, h] * relu(q[b, i, h] . k[b, j]), -inf where key j is not yet visible to query i
(j >= (row_offset + i + 1) // ratio). The torch path materialises the per-head score; under torch.compile the
indexer runs as one query chunk, so that intermediate is s * heads * t * 4 bytes (16 GiB at 16K tokens with 32
heads). The Triton kernel keeps a [BLOCK_M, BLOCK_N] tile per head in registers and writes only [b, s, t].

Opaque custom op (no gradient: the indexer only selects). UNSLOTH_DSV41_INDEXER_FUSED=0 turns it off.
"""

import os

import torch

__all__ = [
    "INDEXER_SCORE_STATS",
    "indexer_score",
    "indexer_score_reference",
    "fused_indexer_enabled",
]

INDEXER_SCORE_STATS = {"fused": 0, "torch": 0, "fallback": 0}
# Elements of one torch-path per-head score chunk [b, rows, heads, t] (fp32): 1 << 26 = 256 MiB.
_TORCH_BUDGET = 1 << 26


def _count(key):
    if not torch.compiler.is_compiling():
        INDEXER_SCORE_STATS[key] += 1


def fused_indexer_enabled():
    return os.environ.get("UNSLOTH_DSV41_INDEXER_FUSED", "1") != "0"


def indexer_score_reference(
    q,
    index_k,
    weights,
    ratio,
    row_offset = 0,
):
    """The modeling code's score, row-chunked so the per-head intermediate stays bounded."""
    bsz, seqlen, heads, _ = q.shape
    n_comp = index_k.shape[1]
    k = index_k.float()
    out = torch.empty(bsz, seqlen, n_comp, dtype = torch.float32, device = q.device)
    lens = (torch.arange(1, seqlen + 1, device = q.device) + row_offset) // ratio
    visible = torch.arange(n_comp, device = q.device)
    chunk = max(1, _TORCH_BUDGET // max(1, bsz * heads * max(1, n_comp)))
    for start in range(0, seqlen, chunk):
        end = min(start + chunk, seqlen)
        score = torch.einsum("bshd,btd->bsht", q[:, start:end].float(), k)
        score = (score.relu() * weights[:, start:end].float().unsqueeze(-1)).sum(dim = 2)
        out[:, start:end] = score.masked_fill(
            visible >= lens[start:end].unsqueeze(-1), float("-inf")
        )
    return out


_KERNEL = None


def _build_kernel():
    import triton
    import triton.language as tl

    # seqlen / n_comp stay specialized (% 16: 1.35x faster at 8K on L4); the rest: no speed, more compiled variants.
    @triton.jit(do_not_specialize = ["ratio", "row_offset", "stride_wb", "stride_ob"])
    def _indexer_score_kernel(
        Q,
        K,
        W,
        OUT,
        seqlen,
        n_comp,
        heads,
        ratio,
        row_offset,
        stride_qb,
        stride_qs,
        stride_qh,
        stride_kb,
        stride_kt,
        stride_wb,
        stride_ws,
        stride_ob,
        stride_os,
        HEAD_DIM: tl.constexpr,  # indexer head dim, fixed per model
        BLOCK_D: tl.constexpr,  # HEAD_DIM padded to a power of two (min 16) for tl.dot
        BLOCK_M: tl.constexpr,  # query rows per program
        BLOCK_N: tl.constexpr,  # key rows per program
        IEEE: tl.constexpr,  # float32 inputs: full-precision dot instead of TF32
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        b = tl.program_id(2).to(tl.int64)
        rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        dims = tl.arange(0, BLOCK_D)
        row_ok = rows < seqlen
        col_ok = cols < n_comp
        dim_ok = dims < HEAD_DIM
        lens = (rows + row_offset + 1) // ratio
        visible = (cols[None, :] < lens[:, None]) & row_ok[:, None] & col_ok[None, :]
        # Tiles whose keys are all in the future of every query row: only the -inf mask.
        last_row = tl.minimum(pid_m * BLOCK_M + BLOCK_M, seqlen) - 1
        last_len = (last_row + row_offset + 1) // ratio
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype = tl.float32)
        if pid_n * BLOCK_N < last_len:
            k_ptrs = K + b * stride_kb + cols[:, None].to(tl.int64) * stride_kt + dims[None, :]
            k = tl.load(k_ptrs, mask = col_ok[:, None] & dim_ok[None, :], other = 0.0)
            q_base = Q + b * stride_qb + rows[:, None].to(tl.int64) * stride_qs + dims[None, :]
            w_base = W + b * stride_wb + rows.to(tl.int64) * stride_ws
            for h in range(0, heads):
                q = tl.load(
                    q_base + h * stride_qh, mask = row_ok[:, None] & dim_ok[None, :], other = 0.0
                )
                if IEEE:
                    s = tl.dot(q, tl.trans(k), input_precision = "ieee")
                else:
                    s = tl.dot(q, tl.trans(k))
                w = tl.load(w_base + h, mask = row_ok, other = 0.0)
                acc += tl.maximum(s, 0.0) * w[:, None]
        acc = tl.where(visible, acc, float("-inf"))
        o_ptrs = OUT + b * stride_ob + rows[:, None].to(tl.int64) * stride_os + cols[None, :]
        tl.store(o_ptrs, acc, mask = row_ok[:, None] & col_ok[None, :])
        tl.static_assert(BLOCK_D >= HEAD_DIM)

    return _indexer_score_kernel


def _fused_supported(q, index_k, weights):
    from ...rocm_build import is_rocm_torch

    # AMD SDK / Radeon wheels can leave torch.version.hip unset; is_rocm_torch also reads the +rocm tag.
    if q.device.type != "cuda" or is_rocm_torch(torch):
        return False
    if q.dim() != 4 or index_k.dim() != 3 or weights.dim() != 3:
        return False
    if q.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        return False
    if q.shape[-1] > 256 or q.shape[-1] != index_k.shape[-1]:
        return False
    # bf16 tensor-core dot needs sm80+.
    if (
        _dot_dtype(q, index_k) == torch.bfloat16
        and torch.cuda.get_device_capability(q.device)[0] < 8
    ):
        return False
    return True


def _dot_dtype(q, index_k):
    # Mixed operands run in fp32: rounding the wider one to 16 bits would change the score.
    return q.dtype if index_k.dtype == q.dtype else torch.float32


def _fused(q, index_k, weights, ratio, row_offset):
    global _KERNEL
    import triton

    if _KERNEL is None:
        _KERNEL = _build_kernel()
    bsz, seqlen, heads, head_dim = q.shape
    n_comp = index_k.shape[1]
    # bf16 / fp16 products are exact in fp32, like the reference's fp32 GEMM.
    dtype = _dot_dtype(q, index_k)
    q, k = q.to(dtype), index_k.to(dtype)
    if q.stride(-1) != 1:
        q = q.contiguous()
    if k.stride(-1) != 1:
        k = k.contiguous()
    w = weights.float()
    if w.stride(-1) != 1:
        w = w.contiguous()
    out = torch.empty(bsz, seqlen, n_comp, dtype = torch.float32, device = q.device)
    BLOCK_M, BLOCK_N = 64, 64
    BLOCK_D = max(16, triton.next_power_of_2(head_dim))
    grid = (triton.cdiv(seqlen, BLOCK_M), triton.cdiv(n_comp, BLOCK_N), bsz)
    with torch.cuda.device(q.device):
        _KERNEL[grid](
            q,
            k,
            w,
            out,
            seqlen,
            n_comp,
            heads,
            ratio,
            row_offset,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            w.stride(0),
            w.stride(1),
            out.stride(0),
            out.stride(1),
            HEAD_DIM = head_dim,
            BLOCK_D = BLOCK_D,
            BLOCK_M = BLOCK_M,
            BLOCK_N = BLOCK_N,
            IEEE = q.dtype == torch.float32,
            num_warps = 4,
            num_stages = 2,
        )
    return out


def _is_fatal(exc):
    if (
        isinstance(exc, getattr(torch, "OutOfMemoryError", ()))
        or "out of memory" in str(exc).lower()
    ):
        return True
    return type(exc).__module__.startswith("torch._dynamo")


_FUSED_BROKEN = set()


def _indexer_score_impl(q, index_k, weights, ratio, row_offset):
    if (
        fused_indexer_enabled()
        and q.device not in _FUSED_BROKEN
        and _fused_supported(q, index_k, weights)
    ):
        try:
            out = _fused(q, index_k, weights, ratio, row_offset)
            _count("fused")
            return out
        except Exception as exc:
            if _is_fatal(exc):
                raise
            _FUSED_BROKEN.add(q.device)
            _count("fallback")
    _count("torch")
    return indexer_score_reference(q, index_k, weights, ratio, row_offset)


def _indexer_score_fake(q, index_k, weights, ratio, row_offset):
    return q.new_empty((q.shape[0], q.shape[1], index_k.shape[1]), dtype = torch.float32)


def _register():
    custom_op = getattr(getattr(torch, "library", None), "custom_op", None)
    if custom_op is None:
        return None
    try:
        existing = getattr(torch.ops.unsloth, "dsv41_indexer_score", None)
    except Exception:
        existing = None
    if existing is not None:
        return existing
    try:
        op = custom_op("unsloth::dsv41_indexer_score", mutates_args = ())(_indexer_score_op)
        op.register_fake(_indexer_score_fake)
        return op
    except Exception:
        return None


def _indexer_score_op(
    q: torch.Tensor, index_k: torch.Tensor, weights: torch.Tensor, ratio: int, row_offset: int
) -> torch.Tensor:
    return _indexer_score_impl(q, index_k, weights, ratio, row_offset)


_OP = _register()


def indexer_score(
    q,
    index_k,
    weights,
    ratio,
    row_offset = 0,
):
    """[b, s, t] fp32 masked indexer score for queries q [b, s, heads, d] (rows row_offset ..) against keys
    index_k [b, t, d] with per-head weights [b, s, heads]."""
    if _OP is not None and torch.compiler.is_compiling():
        return _OP(q, index_k, weights, int(ratio), int(row_offset))
    return _indexer_score_impl(q, index_k, weights, int(ratio), int(row_offset))
