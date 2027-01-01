# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

"""Fused DeepSeek-V4.1 indexer score: a Triton kernel avoids the [b, s, heads, t] fp32 intermediate."""

import os
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from ...out_of_memory import is_out_of_memory
from ...fake_tensors import dispatch_modes_active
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
# Elements of one torch-path per-head score chunk [b, rows, heads, t] (fp32).
_TORCH_BUDGET = 1 << 26


def _tracing():
    """True under torch.compile or any trace, which cannot see Triton launches and host branches."""
    if torch.compiler.is_compiling() or _jit_tracing():
        return True
    return dispatch_modes_active() > 0 or _pre_dispatch_stack_len() > 0


_jit_tracing = getattr(torch._C, "_is_tracing", lambda: False)
try:
    from torch._ops import _len_torch_dispatch_stack_pre_dispatch as _pre_dispatch_stack_len
except ImportError:  # pragma: no cover - older torch

    def _pre_dispatch_stack_len():
        return 0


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
    from ._indexer_kernels import _indexer_score_kernel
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
    return is_out_of_memory(exc) or type(exc).__module__.startswith("torch._dynamo")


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
    except Exception:
        return None
    try:
        op.register_autograd(_indexer_score_backward, setup_context = _indexer_score_setup)
    except Exception:
        pass
    return op


def _indexer_score_setup(ctx, inputs, output):
    q, index_k, weights, ratio, row_offset = inputs
    ctx.save_for_backward(q, index_k, weights)
    ctx.ratio, ctx.row_offset = ratio, row_offset


def _indexer_score_backward(ctx, grad):
    """The torch reference's own backward (the fused kernel has none): recompute it under autograd."""
    inputs = ctx.saved_tensors
    needs = ctx.needs_input_grad[:3]
    with torch.enable_grad():
        leaves = [t.detach().requires_grad_(need) for t, need in zip(inputs, needs)]
        out = indexer_score_reference(*leaves, ctx.ratio, ctx.row_offset)
        wanted = [t for t, need in zip(leaves, needs) if need]
        got = (
            iter(torch.autograd.grad(out, wanted, grad, allow_unused = True)) if wanted else iter(())
        )
    return (*(next(got) if need else None for need in needs), None, None)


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
    """[b, s, t] fp32 masked score: q [b, s, heads, d] from row row_offset, index_k [b, t, d], weights [b, s, heads]."""
    if _OP is not None and _tracing():
        return _OP(q, index_k, weights, int(ratio), int(row_offset))
    return _indexer_score_impl(q, index_k, weights, int(ratio), int(row_offset))


def select_candidate_blocks(logits, compress_lens, topk_blocks, block_size):
    """model.py:584-611: keep the ``topk_blocks`` best blocks per query (bool mask shaped like logits)."""
    width = logits.size(-1)
    scores = F.pad(logits, (0, -width % block_size), value = float("-inf"))
    scores = scores.unflatten(-1, (-1, block_size)).amax(dim = -1)
    num_blocks = scores.size(-1)
    last = (compress_lens - 1) // block_size
    scores = scores.masked_fill(
        torch.arange(num_blocks, device = logits.device) == last, float("inf")
    )
    # Lowest block index wins among equal block scores: the same blocks at any padded width.
    top = lowest_index_topk(scores, min(topk_blocks, num_blocks), last + 1)
    keep = torch.zeros_like(scores, dtype = torch.bool).scatter_(
        -1, top, scores.gather(-1, top) > float("-inf")
    )
    # Not repeat_interleave and a slice: its contiguity varies with width, so mask readers would recompile.
    return keep.index_select(-1, torch.arange(width, device = logits.device) // block_size)


def indexer_row_ranges(q_len, per_row, budget):
    """Query-row chunks of at most ``budget`` score elements; UNSLOTH_DSV41_INDEXER_Q_CHUNK sets the rows."""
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
    if q_len <= chunk:
        return [(0, q_len)]  # range() would tie a compiled layer to this row length
    return [(start, min(start + chunk, q_len)) for start in range(0, q_len, chunk)]


# Elements of one row slice of the tie fix-up in lowest_index_topk (bool + int32 rank).
_TIE_SLICE = 1 << 24


def _fix_tied_rows(score, above, thr, need, rows, out, k):
    """``above`` holds picks scoring above ``thr`` (n elsewhere); add the first ``need`` positions equal to ``thr``."""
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


# Up to this many score elements, lowest_index_topk uses a unique (score, index) key: no host round trip.
_UNIQUE_KEY_MAX = 1 << 22
_KEY_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


_TIE_KERNEL = None
_TIE_KERNEL_BROKEN = set()


def _build_tie_kernel():
    from ._indexer_kernels import _fill_ties_kernel
    return _fill_ties_kernel


def _tie_kernel_ok(score):
    return (
        score.is_cuda
        and os.environ.get("UNSLOTH_DSV41_TIE_KERNEL", "1") != "0"
        and not is_rocm_torch(torch)
        and score.dtype in _KEY_DTYPES
        and (score.device, score.dtype) not in _TIE_KERNEL_BROKEN
    )


def _row_layout(score):
    dims = []
    for size, stride in zip(score.shape[:-1], score.stride()[:-1]):
        if size == 1:
            continue
        if dims and dims[-1][1] == size * stride:
            dims[-1] = (dims[-1][0] * size, stride)
        else:
            dims.append((size, stride))
    return dims or [(1, 0)]


def _launch_tie_kernel(score, picks, low, need, scratch):
    n, k1 = score.shape[-1], picks.shape[-1]
    dims = _row_layout(score)
    if len(dims) > 2:
        # The kernel addresses two coalesced dims: more means one launch per leading index.
        for i in range(score.shape[0]):
            _launch_tie_kernel(score[i], picks[i], low[i], need[i], scratch[i])
        return
    (size_a, stride_a), (size_b, stride_b) = dims if len(dims) == 2 else (dims[0], (1, 0))
    rows = size_a * size_b
    _TIE_KERNEL[(rows,)](
        score,
        low.reshape(rows),
        need.reshape(rows).to(torch.int32),
        picks,
        scratch,
        n,
        size_b,
        stride_a,
        stride_b,
        score.stride(-1),
        k1,
        BLOCK = 1024,
        BLOCK_K = _next_power_of_2(k1),
        num_warps = 4,
    )


def _next_power_of_2(x):
    return 1 << max(0, int(x) - 1).bit_length()


def _fill_ties_on_device(score, picks, low, need, scratch):
    """True if the kernel ran, False if not (picks untouched), None if it raised (picks and scratch may be written)."""
    global _TIE_KERNEL
    if not (
        picks.is_contiguous()
        and scratch.is_contiguous()
        and low.is_contiguous()
        and need.is_contiguous()
    ):
        return False
    try:
        if _TIE_KERNEL is None:
            _TIE_KERNEL = _build_tie_kernel()
        with torch.cuda.device(score.device):
            _launch_tie_kernel(score, picks, low, need, scratch)
        return True
    except Exception as exc:
        if _is_fatal(exc):
            raise
        _TIE_KERNEL_BROKEN.add((score.device, score.dtype))
        return None


def _unique_key_topk(score, k):
    """int64 key: fp32 bits mapped to int32 in score order (-0.0 folded into +0.0), then lower index first."""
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
    on_device = True,
):
    """Top-k of k + 1: a unique smallest value is dropped, else ties at the k-th value are redone in index order."""
    n = score.shape[-1]
    if k >= n:
        return score.topk(k, dim = -1, sorted = False).indices.sort(dim = -1).values
    vals, idx = score.topk(k + 1, dim = -1, sorted = False)
    low = vals.amin(dim = -1, keepdim = True)
    is_low = vals == low
    count = is_low.sum(dim = -1, keepdim = True)
    # Resolved: the lowest value is unique (dropped), or every tie is an invisible -inf (the caller drops it).
    resolved = count <= 1
    above = torch.where(is_low, n, idx)
    picks = above
    if lens is not None:
        finite = (vals > float("-inf")).sum(dim = -1, keepdim = True)
        invisible_tie = (low == float("-inf")) & (finite >= lens)
        resolved |= invisible_tie
        # Every visible key is picked; the largest index dropped is an invisible -inf. Indices stay below n.
        picks = torch.where(invisible_tie, idx, above)
    if on_device and _tie_kernel_ok(score):
        # idx is dead from here on: the kernel's scratch.
        need = torch.where(resolved, 0, count - 1)
        filled = _fill_ties_on_device(score, picks, low, need, idx)
        if filled:
            return picks.sort(dim = -1).values[..., :k].contiguous()
        if filled is None:
            # A failed launch may have written picks and idx: start over on the host-checked path.
            return _checked_topk(score, k, lens, on_device = False)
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
    """Ascending top-k indices, lowest index wins ties; the caller must drop indices at or past ``lens`` (-inf)."""
    if k >= score.shape[-1]:
        return score.topk(k, dim = -1, sorted = False).indices.sort(dim = -1).values
    # ROCm's int64 top-k returns indices past the row's end (torch 2.11 + ROCm 7.13 on gfx1151).
    int64_topk_ok = not (score.is_cuda and is_rocm_torch(torch))
    if int64_topk_ok and score.numel() <= _UNIQUE_KEY_MAX and score.dtype in _KEY_DTYPES:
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
    # Opaque when traced: off CUDA the host tie check breaks the graph; on CUDA the tie kernel's fill is invisible.
    if _LOWEST_INDEX_TOPK_OP is not None and _tracing():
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
    first_row = 0,
):
    """Rows are independent, so chunking does not change the result; ``first_row`` is q's first sequence position."""
    seqlen, n_comp = q.shape[1], index_k.shape[1]
    rows = torch.arange(first_row + 1, first_row + seqlen + 1, device = q.device)
    compress_lens = (rows // ratio).unsqueeze(-1)
    visible = torch.arange(n_comp, device = q.device)
    out, picked = [], []
    for start, end in ranges:
        lens = compress_lens[start:end]
        if fused:
            score = indexer_score(
                q[:, start:end], index_k, weights[:, start:end], ratio, first_row + start
            )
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
    # The fake returns a contiguous mask, and Inductor asserts its strides.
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
    """``ranges`` None under torch.compile: one opaque op chunks rows, so the graph never holds the whole score."""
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
