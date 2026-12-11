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

Opaque custom op (no gradient: the indexer only selects). UNSLOTH_DSV41_INDEXER_FUSED=0 turns it off;
UNSLOTH_DSV41_TIE_KERNEL=0 keeps lowest_index_topk's host-checked tie fix-up on CUDA.
"""

import os
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from ...rocm_build import is_rocm_torch

__all__ = [
    "INDEXER_SCORE_STATS",
    "indexer_score",
    "indexer_score_reference",
    "fused_indexer_enabled",
    "indexer_row_ranges",
    "indexer_select",
    "lowest_index_topk",
    "select_candidate_blocks",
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


def select_candidate_blocks(logits, compress_lens, topk_blocks, block_size):
    """model.py:584-611 verbatim: keep the ``topk_blocks`` best blocks per query (bool mask shaped like logits)."""
    width = logits.size(-1)
    scores = F.pad(logits, (0, -width % block_size), value = float("-inf"))
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim = -1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(
        torch.arange(num_blocks, device = logits.device) == last, float("inf")
    )
    # Lowest block index among equal block scores: the same blocks at any padded width.
    # Blocks past ``last`` are -inf: the lens hint skips the tie fix-up for them.
    top = lowest_index_topk(scores, min(topk_blocks, num_blocks), last + 1)
    keep = torch.zeros_like(scores, dtype = torch.bool).scatter_(
        -1, top, scores.gather(-1, top) > float("-inf")
    )
    return keep.repeat_interleave(block_size, dim = -1)[..., :width]


def indexer_row_ranges(q_len, per_row, budget):
    """Query-row chunks holding at most ``budget`` score elements each (UNSLOTH_DSV41_INDEXER_Q_CHUNK: rows)."""
    if q_len <= 0:
        return [(0, q_len)]
    chunk = 0
    env = os.environ.get("UNSLOTH_DSV41_INDEXER_Q_CHUNK")
    if env:
        try:
            chunk = max(1, int(env))
        except ValueError:
            chunk = 0
    if chunk <= 0:
        chunk = max(1, budget // max(1, per_row))
    return [(start, min(start + chunk, q_len)) for start in range(0, q_len, chunk)]


# Elements of one row slice of the tie fix-up in lowest_index_topk (bool + int32 rank: 80 MiB at 1 << 24).
_TIE_SLICE = 1 << 24


def _fix_tied_rows(score, above, thr, need, rows, out, k):
    """Rows ``rows`` of the flattened [R, n] score: ``above`` holds the picks scoring above ``thr`` (n elsewhere);
    add the first ``need`` positions scoring ``thr`` (lowest index) and sort. Written into ``out`` [R, k]."""
    n = score.shape[-1]
    want = torch.arange(1, k + 1, device = score.device, dtype = torch.int32)
    slot = torch.arange(k, device = score.device)
    step = max(1, _TIE_SLICE // max(1, n))
    for start in range(0, rows.numel(), step):
        r = rows[start : start + step]
        # Position of the j-th (1-based) entry equal to thr, in index order; n past a row's last one.
        rank = (score.index_select(0, r) == thr.index_select(0, r)).cumsum(
            dim = -1, dtype = torch.int32
        )
        first = torch.searchsorted(rank, want.expand(r.numel(), k).contiguous())
        del rank
        fill = torch.where(slot < need.index_select(0, r), first, n)
        out[r] = torch.cat([above.index_select(0, r), fill], dim = -1).sort(dim = -1).values[..., :k]


# Score elements up to which lowest_index_topk ranks by a unique (score, index) key: no host round trip, which
# matters in launch-bound forwards (decoding, short rows). Larger inputs take the checked path.
_UNIQUE_KEY_MAX = 1 << 22
_KEY_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


_TIE_KERNEL = None
# Devices where the tie kernel failed once: they keep the host-checked fix-up.
_TIE_KERNEL_BROKEN = set()


def _build_tie_kernel():
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize = ["n", "stride_r"])
    def _fill_ties_kernel(
        SCORE,
        THR,
        NEED,
        PICKS,
        SCRATCH,
        n,
        stride_r,
        K1,
        BLOCK: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        # Row r with NEED[r] > 0: the first NEED[r] positions scoring THR[r] (index order) go into the slots of
        # PICKS[r] holding n, in order. Rows with NEED 0 (no tie left out: nearly all) read nothing.
        row = tl.program_id(0).to(tl.int64)
        need = tl.load(NEED + row)
        if need > 0:
            thr = tl.load(THR + row)
            found = need * 0
            for start in range(0, n, BLOCK):
                offs = start + tl.arange(0, BLOCK)
                live = (offs < n) & (found < need)
                v = tl.load(SCORE + row * stride_r + offs, mask = live, other = 0.0)
                hit = live & (v == thr)
                slot = found + tl.cumsum(hit.to(tl.int32), 0) - 1
                tl.store(SCRATCH + row * K1 + slot, offs.to(tl.int64), mask = hit & (slot < need))
                found += tl.sum(hit.to(tl.int32), 0)
            tl.debug_barrier()
            cols = tl.arange(0, BLOCK_K)
            in_row = cols < K1
            picks = tl.load(PICKS + row * K1 + cols, mask = in_row, other = 0)
            empty = in_row & (picks == n)
            rank = tl.cumsum(empty.to(tl.int32), 0) - 1
            take = empty & (rank < need)
            ties = tl.load(SCRATCH + row * K1 + rank, mask = take, other = 0)
            tl.store(PICKS + row * K1 + cols, ties, mask = take)

    return _fill_ties_kernel


def _tie_kernel_ok(score):
    return (
        score.is_cuda
        and os.environ.get("UNSLOTH_DSV41_TIE_KERNEL", "1") != "0"
        and not is_rocm_torch(torch)
        and score.dtype in _KEY_DTYPES
        and score.device not in _TIE_KERNEL_BROKEN
    )


def _fill_ties_on_device(score, picks, low, need, scratch):
    """The tie fix-up of `_checked_topk` with no host round trip: in each row with ``need`` > 0, the lowest-index
    positions tying the k-th value ``low`` fill the slots of ``picks`` [..., k + 1] holding n, in place, so sorting
    picks gives `_fix_tied_rows`' result. ``scratch``: a dead [..., k + 1] int64 buffer. False if the kernel cannot
    run (the caller takes the host-checked path; picks is then untouched)."""
    global _TIE_KERNEL
    # The kernel indexes picks and scratch as dense [rows, k + 1].
    if not (picks.is_contiguous() and scratch.is_contiguous()):
        return False
    try:
        import triton

        if _TIE_KERNEL is None:
            _TIE_KERNEL = _build_tie_kernel()
        n, k1 = score.shape[-1], picks.shape[-1]
        flat = score.reshape(-1, n)
        if flat.stride(-1) != 1:
            flat = flat.contiguous()
        rows = flat.shape[0]
        with torch.cuda.device(score.device):
            _TIE_KERNEL[(rows,)](
                flat,
                low.reshape(rows).contiguous(),
                need.reshape(rows).to(torch.int32),
                picks,
                scratch,
                n,
                flat.stride(0),
                k1,
                BLOCK = 1024,
                BLOCK_K = triton.next_power_of_2(k1),
                num_warps = 4,
            )
        return True
    except Exception as exc:
        if _is_fatal(exc):
            raise
        _TIE_KERNEL_BROKEN.add(score.device)
        return False


def _unique_key_topk(score, k):
    """Top-k of an int64 key that orders by score, then by lower index: no two keys are equal, so the pick is unique.
    The fp32 bits map to an int32 in score order (negatives flip their magnitude bits; -0.0 is folded into +0.0)."""
    n = score.shape[-1]
    bits = (score.float() + 0.0).contiguous().view(torch.int32)
    bits = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits)
    order = torch.arange(n - 1, -1, -1, device = score.device, dtype = torch.int64)
    key = (bits.to(torch.int64) << 32) | order
    del bits
    return key.topk(k, dim = -1, sorted = False).indices.sort(dim = -1).values


def _checked_topk(
    score,
    k,
    lens = None,
):
    """lowest_index_topk for large inputs, cheap without ties: one top-k of k + 1. If its smallest value occurs once,
    it is the only value below the k-th and is dropped; else a position tying the k-th value was left out and only
    that row is redone in index order. On CUDA a kernel scans just the tied rows (no host round trip); elsewhere one
    host check per call picks them (no pass over the full width otherwise)."""
    n = score.shape[-1]
    if k >= n:
        return score.topk(k, dim = -1, sorted = False).indices.sort(dim = -1).values
    vals, idx = score.topk(k + 1, dim = -1, sorted = False)
    low = vals.amin(dim = -1, keepdim = True)
    is_low = vals == low
    count = is_low.sum(dim = -1, keepdim = True)
    # Resolved: the lowest value is unique (drop it), or every tie is an invisible -inf (dropped by the caller).
    resolved = count <= 1
    above = torch.where(is_low, n, idx)
    picks = above
    if lens is not None:
        finite = (vals > float("-inf")).sum(dim = -1, keepdim = True)
        invisible_tie = (low == float("-inf")) & (finite >= lens)
        resolved |= invisible_tie
        # Every visible key is picked; the largest index dropped is an invisible -inf. Indices stay below n.
        picks = torch.where(invisible_tie, idx, above)
    if _tie_kernel_ok(score):
        # An unresolved row's picks are `above`, and its `idx` row is dead: the kernel's scratch. A kernel that fails
        # to build writes nothing, so the checked path below still sees `above` as it was.
        need = torch.where(resolved, 0, count - 1)
        if _fill_ties_on_device(score, picks, low, need, idx):
            return picks.sort(dim = -1).values[..., :k].contiguous()
    out = picks.sort(dim = -1).values[..., :k].contiguous()
    unresolved = ~resolved.reshape(-1)
    if not bool(unresolved.any()):
        return out
    _fix_tied_rows(
        score.reshape(-1, n),
        above.reshape(-1, k + 1),
        low.reshape(-1, 1),
        (count - 1).reshape(-1, 1),
        unresolved.nonzero().squeeze(-1),
        out.view(-1, k),
        k,
    )
    return out


def _lowest_index_topk(
    score,
    k,
    lens = None,
):
    """Indices of the ``k`` largest entries per row of ``score`` [..., n], ascending. Among equal scores the lowest
    index wins, so a row's selection does not depend on how wide the tensor is (padding only appends keys that are
    never visible, hence -inf, past every visible one) nor on the top-k kernel torch picks for that width. Without
    ties the result is the plain sorted top-k.

    ``lens`` (broadcastable to ``score[..., :1]``): positions at or past it are invisible (-inf) and the caller drops
    them; on the checked path those slots may hold any invisible index (the visible picks are exact)."""
    if k >= score.shape[-1]:
        return score.topk(k, dim = -1, sorted = False).indices.sort(dim = -1).values
    # The key holds fp32 bits: wider dtypes would round, so they take the checked path.
    if score.numel() <= _UNIQUE_KEY_MAX and score.dtype in _KEY_DTYPES:
        return _unique_key_topk(score, k)
    return _checked_topk(score, k, lens)


def _lowest_index_topk_op(
    score: torch.Tensor,
    k: int,
    lens: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    return _lowest_index_topk(score, k, lens)


def _lowest_index_topk_fake(
    score,
    k,
    lens = None,
):
    return score.new_empty((*score.shape[:-1], k), dtype = torch.int64)


def _register_lowest_index_topk():
    custom_op = getattr(getattr(torch, "library", None), "custom_op", None)
    if custom_op is None:
        return None
    try:
        existing = getattr(torch.ops.unsloth, "dsv41_lowest_index_topk", None)
    except Exception:
        existing = None
    if existing is not None:
        return existing
    try:
        op = custom_op("unsloth::dsv41_lowest_index_topk", mutates_args = ())(_lowest_index_topk_op)
        op.register_fake(_lowest_index_topk_fake)
        return op
    except Exception:
        return None


_LOWEST_INDEX_TOPK_OP = _register_lowest_index_topk()


def lowest_index_topk(
    score,
    k,
    lens = None,
):
    # Opaque under torch.compile: off CUDA the tie check reads one bool on the host (a graph break if traced).
    if _LOWEST_INDEX_TOPK_OP is not None and torch.compiler.is_compiling():
        return _LOWEST_INDEX_TOPK_OP(score, k, lens)
    return _lowest_index_topk(score, k, lens)


def _sorted_topk(
    score,
    k,
    lens = None,
):
    return lowest_index_topk(score, k, lens)


def _select_rows(
    q,
    index_k,
    weights,
    ratio,
    topk,
    offset,
    candidates,
    candidate_source,
    topk_blocks,
    block_size,
    fused,
    ranges,
    topk_fn = _sorted_topk,
):
    """Score, candidate mask and sorted top-k per query-row chunk; rows are independent, so the result does not
    depend on the chunking. Returns (int32 indices [b, s, topk], candidate keep mask or None)."""
    seqlen, n_comp = q.shape[1], index_k.shape[1]
    compress_lens = (torch.arange(1, seqlen + 1, device = q.device) // ratio).unsqueeze(-1)
    visible = torch.arange(n_comp, device = q.device)
    out, picked = [], []
    for start, end in ranges:
        lens = compress_lens[start:end]
        if fused:
            score = indexer_score(q[:, start:end], index_k, weights[:, start:end], ratio, start)
        else:
            score = torch.einsum("bshd,btd->bsht", q[:, start:end].float(), index_k)
            score = (score.relu() * weights[:, start:end].unsqueeze(-1)).sum(dim = 2)  # [b, c, t]
            score = score.masked_fill_(visible >= lens, float("-inf"))
        if candidate_source:
            picked.append(select_candidate_blocks(score, lens, topk_blocks, block_size))
        elif candidates is not None:
            # In place: a copy would double the chunk's peak.
            score = score.masked_fill_(~candidates[:, start:end].to(q.device), float("-inf"))
        idxs = topk_fn(score, topk, lens)
        del score
        out.append(torch.where(idxs < lens, idxs + offset, -1).to(torch.int32))
    idxs = out[0] if len(out) == 1 else torch.cat(out, dim = 1)
    if not candidate_source:
        return idxs, None
    return idxs, picked[0] if len(picked) == 1 else torch.cat(picked, dim = 1)


def _select_op(
    q: torch.Tensor,
    index_k: torch.Tensor,
    weights: torch.Tensor,
    ratio: int,
    topk: int,
    offset: int,
    candidates: Optional[torch.Tensor],
    candidate_source: bool,
    topk_blocks: int,
    block_size: int,
    fused: bool,
    budget: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    heads = 1 if fused else q.shape[2]
    per_row = q.shape[0] * max(1, index_k.shape[1]) * heads
    idxs, picked = _select_rows(
        q,
        index_k,
        weights,
        ratio,
        topk,
        offset,
        candidates,
        candidate_source,
        topk_blocks,
        block_size,
        fused,
        indexer_row_ranges(q.shape[1], per_row, budget),
    )
    if picked is None:
        return idxs, q.new_empty((0,), dtype = torch.bool)
    # One chunk's mask is a [..., :width] slice; the fake (and Inductor's stride assert) is contiguous.
    return idxs, picked.contiguous()


def _select_fake(
    q,
    index_k,
    weights,
    ratio,
    topk,
    offset,
    candidates,
    candidate_source,
    topk_blocks,
    block_size,
    fused,
    budget,
):
    idxs = q.new_empty((q.shape[0], q.shape[1], topk), dtype = torch.int32)
    shape = (q.shape[0], q.shape[1], index_k.shape[1]) if candidate_source else (0,)
    return idxs, q.new_empty(shape, dtype = torch.bool)


def _register_select():
    custom_op = getattr(getattr(torch, "library", None), "custom_op", None)
    if custom_op is None:
        return None
    try:
        existing = getattr(torch.ops.unsloth, "dsv41_indexer_select", None)
    except Exception:
        existing = None
    if existing is not None:
        return existing
    try:
        op = custom_op("unsloth::dsv41_indexer_select", mutates_args = ())(_select_op)
        op.register_fake(_select_fake)
        return op
    except Exception:
        return None


_SELECT_OP = _register_select()


def indexer_select(
    q,
    index_k,
    weights,
    ratio,
    topk,
    offset,
    candidates,
    candidate_source,
    topk_blocks,
    block_size,
    fused,
    ranges,
    budget,
    topk_fn = _sorted_topk,
):
    """Sorted indexer top-k (and the candidate-source keep mask). ``ranges`` None under torch.compile: one opaque
    op runs the row-chunked loop, so the traced graph never holds the whole [b, s, t] fp32 score."""
    if ranges is None:
        if _SELECT_OP is not None and torch.compiler.is_compiling():
            idxs, picked = _SELECT_OP(
                q,
                index_k,
                weights,
                int(ratio),
                topk,
                offset,
                candidates,
                bool(candidate_source),
                int(topk_blocks),
                int(block_size),
                bool(fused),
                int(budget),
            )
            return idxs, (picked if candidate_source else None)
        ranges = [(0, q.shape[1])]
    return _select_rows(
        q,
        index_k,
        weights,
        ratio,
        topk,
        offset,
        candidates,
        candidate_source,
        topk_blocks,
        block_size,
        fused,
        ranges,
        topk_fn = topk_fn,
    )
