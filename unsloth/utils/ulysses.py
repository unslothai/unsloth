# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Ulysses sequence parallelism: all-to-all from sequence shards to head shards around attention."""

import os
from dataclasses import replace
from typing import NamedTuple

import torch
import torch.distributed as dist

__all__ = [
    "UlyssesHeadPlan",
    "ulysses_head_plan",
    "ulysses_padded_head_plan",
    "ulysses_uneven_kv_counts",
    "seq_to_head",
    "head_to_seq",
    "ulysses_attention",
]


def _all_to_all(x, scatter_dim, gather_dim, group):
    world = dist.get_world_size(group)
    if world == 1:
        return x
    if x.shape[scatter_dim] % world != 0:
        raise ValueError(
            f"Unsloth: Ulysses cannot split dim {scatter_dim} of size {x.shape[scatter_dim]} "
            f"across {world} ranks."
        )
    # [..., N * c, ...] -> [N, ..., c, ...]: a view, not a copy, when the input is already rank major (one row).
    send = x.unflatten(scatter_dim, (world, -1)).movedim(scatter_dim, 0).contiguous()
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group = group)
    del send
    # [N, ..., c, ...] -> [..., N * c, ...]; again a view when ranks and chunks are adjacent in memory.
    return recv.movedim(0, gather_dim).flatten(gather_dim, gather_dim + 1).contiguous()


class _AllToAll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, scatter_dim, gather_dim, group):
        ctx.scatter_dim = scatter_dim
        ctx.gather_dim = gather_dim
        ctx.group = group
        return _all_to_all(x, scatter_dim, gather_dim, group)

    @staticmethod
    def backward(ctx, grad):
        return _all_to_all(grad, ctx.gather_dim, ctx.scatter_dim, ctx.group), None, None, None


class _UnevenAllToAll(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, send_counts, recv_counts, group):
        ctx.send_counts, ctx.recv_counts, ctx.group = send_counts, recv_counts, group
        return _uneven_all_to_all(x, send_counts, recv_counts, group)

    @staticmethod
    def backward(ctx, grad):
        return (
            _uneven_all_to_all(grad, ctx.recv_counts, ctx.send_counts, ctx.group),
            None,
            None,
            None,
        )


def _uneven_all_to_all(x, send_counts, recv_counts, group):
    x = x.contiguous()
    recv = x.new_empty((sum(recv_counts),) + tuple(x.shape[1:]))
    dist.all_to_all_single(
        recv, x, output_split_sizes = recv_counts, input_split_sizes = send_counts, group = group
    )
    return recv


def _uneven_seq_to_head(x, counts, rank, group):
    B, _, S, D = x.shape
    world, mine = len(counts), counts[rank]
    recv = _UnevenAllToAll.apply(x.transpose(0, 1), counts, [mine] * world, group)
    return recv.view(world, mine, B, S, D).permute(2, 1, 0, 3, 4).reshape(B, mine, world * S, D)


def _uneven_head_to_seq(x, counts, rank, group):
    B, T, mine, D = x.shape
    world = len(counts)
    S = T // world
    send = x.view(B, world, S, mine, D).permute(1, 3, 0, 2, 4).reshape(world * mine, B, S, D)
    recv = _UnevenAllToAll.apply(send, [mine] * world, counts, group)
    return recv.permute(1, 2, 0, 3).contiguous()


def ulysses_uneven_kv_counts(n_heads, n_kv_heads, cp_size):
    if (
        cp_size <= 1
        or n_kv_heads <= cp_size
        or n_kv_heads % cp_size == 0
        or n_heads % n_kv_heads != 0
    ):
        return None
    base, extra = divmod(n_kv_heads, cp_size)
    return [base + (r < extra) for r in range(cp_size)]


def seq_to_head(x, group):
    """[B, H, T/N, D] sequence shard -> [B, H/N, T, D] head shard (rank r gets heads r*H/N ...)."""
    return _AllToAll.apply(x, 1, 2, group)


def head_to_seq(x, group):
    """run_attention output [B, T, H/N, D] -> [B, T/N, H, D] (the local shard's run_attention layout)."""
    return _AllToAll.apply(x, 1, 2, group)


class UlyssesHeadPlan(NamedTuple):
    kv_replication: int
    local_heads: int
    local_kv_heads: int
    local_groups: int


def ulysses_head_plan(n_heads, n_kv_heads, cp_size):
    if n_heads % cp_size != 0:
        raise ValueError(
            f"Unsloth: Ulysses context parallelism needs the number of attention heads ({n_heads}) "
            f"to be divisible by context_parallel_size ({cp_size})."
        )
    if n_heads % n_kv_heads != 0:
        raise ValueError(
            f"Unsloth: attention heads ({n_heads}) must be a multiple of key/value heads ({n_kv_heads})."
        )
    if n_kv_heads % cp_size == 0:
        replication = 1
    elif cp_size % n_kv_heads == 0:
        replication = cp_size // n_kv_heads
    else:
        raise ValueError(
            f"Unsloth: Ulysses context parallelism needs key/value heads ({n_kv_heads}) and "
            f"context_parallel_size ({cp_size}) to divide one another."
        )
    local_heads = n_heads // cp_size
    local_kv_heads = n_kv_heads * replication // cp_size
    return UlyssesHeadPlan(replication, local_heads, local_kv_heads, local_heads // local_kv_heads)


def _padded_head_counts(n_heads, n_kv_heads, cp_size):
    """The fewest zero heads that make ulysses_head_plan hold: (key/value heads, query heads per group)."""
    if n_kv_heads <= 0 or n_heads % n_kv_heads != 0:
        raise ValueError(
            f"Unsloth: attention heads ({n_heads}) must be a multiple of key/value heads ({n_kv_heads})."
        )
    groups = n_heads // n_kv_heads
    kv = n_kv_heads
    # Whole zero groups first, until kv and cp divide one another (a multiple of cp always does).
    while kv % cp_size and cp_size % kv:
        kv += 1
    if kv % cp_size:
        # Each kv head is replicated over cp / kv ranks, which split its query heads evenly.
        replication = cp_size // kv
        groups = -(-groups // replication) * replication
    return kv, groups


class UlyssesPaddedPlan(NamedTuple):
    plan: UlyssesHeadPlan  # over the padded head counts
    n_kv_heads: int  # padded key/value heads (whole zero groups appended)
    n_groups: int  # padded query heads per key/value head (zero heads appended to each group)

    @property
    def n_heads(self):
        return self.n_kv_heads * self.n_groups


def ulysses_padded_head_plan(n_heads, n_kv_heads, cp_size):
    """ulysses_head_plan, or when the heads do not split over cp (Phi-4's 40 / 10 at cp 4 or 8, any model at
    cp 3 or 6), the plan over the fewest appended zero heads that split: zero query and key heads give uniform
    weights over zero values, so their output is zero and is dropped before the output projection."""
    try:
        plan = ulysses_head_plan(n_heads, n_kv_heads, cp_size)
    except ValueError:
        kv, groups = _padded_head_counts(n_heads, n_kv_heads, cp_size)
        return UlyssesPaddedPlan(ulysses_head_plan(kv * groups, kv, cp_size), kv, groups)
    return UlyssesPaddedPlan(plan, n_kv_heads, n_heads // n_kv_heads)


# Calls that ran on zero-padded heads (tests read it to prove the padded path engaged).
PADDED_HEAD_CALLS = [0]
UNEVEN_HEAD_CALLS = [0]
UNEVEN_HEADS = os.environ.get("UNSLOTH_CP_UNEVEN_HEADS", "1").strip().lower() not in (
    "0",
    "false",
    "no",
    "off",
)


def _pad_heads(Q, K, V, n_kv_heads, n_groups, padded):
    """Q [B, kv * g, T, D] -> [B, kv_p * g_p, T, D] (query head j of group i stays at i * g_p + j); K / V get
    zero heads appended."""
    B, _, T, D = Q.shape
    extra_groups = padded.n_groups - n_groups
    extra_kv = padded.n_kv_heads - n_kv_heads
    Q = Q.reshape(B, n_kv_heads, n_groups, T, D)
    Q = torch.nn.functional.pad(Q, (0, 0, 0, 0, 0, extra_groups, 0, extra_kv))
    Q = Q.reshape(B, padded.n_heads, T, D)
    K = torch.nn.functional.pad(K, (0, 0, 0, 0, 0, extra_kv))
    V = torch.nn.functional.pad(V, (0, 0, 0, 0, 0, extra_kv))
    return Q, K, V


def ulysses_attention(run_attention_fn, config, context, Q, K, V, group):
    """Q [B, H, T/N, D], K/V [B, Hkv, T/N, D] (post RoPE) -> [B, T/N, H, D]."""
    if context.attention_mask is not None or isinstance(context.causal_mask, torch.Tensor):
        raise RuntimeError(
            "Unsloth: Ulysses context parallelism does not take a dense attention mask; padding is "
            "handled by ignoring padded labels and packing by global sequence lengths."
        )
    if context.prefix_seg_info is not None:
        raise RuntimeError("Unsloth: Ulysses context parallelism does not support PrefixGrouper.")
    if context.q_len != context.kv_seq_len:
        raise RuntimeError("Unsloth: Ulysses context parallelism does not support a KV cache.")

    size = dist.get_world_size(group)
    n_heads, n_kv_heads = context.n_heads, config.n_kv_heads
    counts = ulysses_uneven_kv_counts(n_heads, n_kv_heads, size) if UNEVEN_HEADS else None
    if counts is not None:
        return _uneven_ulysses_attention(run_attention_fn, config, context, Q, K, V, group, counts)
    padded = ulysses_padded_head_plan(n_heads, n_kv_heads, size)
    plan = padded.plan
    pad = padded.n_heads != n_heads
    if pad:
        PADDED_HEAD_CALLS[0] += 1
        Q, K, V = _pad_heads(Q, K, V, n_kv_heads, n_heads // n_kv_heads, padded)
    if plan.kv_replication > 1:
        # Consecutive copies keep query head h on kv head h // n_groups after the split.
        K = K.repeat_interleave(plan.kv_replication, dim = 1)
        V = V.repeat_interleave(plan.kv_replication, dim = 1)

    Q = seq_to_head(Q, group)
    K = seq_to_head(K, group)
    V = seq_to_head(V, group)

    config = replace(config, n_kv_heads = plan.local_kv_heads, n_groups = plan.local_groups)
    context = replace(
        context,
        q_len = context.q_len * size,
        kv_seq_len = context.kv_seq_len * size,
        n_heads = plan.local_heads,
    )
    A = run_attention_fn(config = config, context = context, Q = Q, K = K, V = V)
    A = A.reshape(context.bsz, context.q_len, plan.local_heads, context.head_dim)
    A = head_to_seq(A, group)
    if pad:
        B, local_len = A.shape[0], A.shape[1]
        A = A.reshape(B, local_len, padded.n_kv_heads, padded.n_groups, context.head_dim)
        A = A[:, :, :n_kv_heads, : n_heads // n_kv_heads].reshape(
            B, local_len, n_heads, context.head_dim
        )
    return A


def _uneven_ulysses_attention(run_attention_fn, config, context, Q, K, V, group, kv_counts):
    UNEVEN_HEAD_CALLS[0] += 1
    size, rank = len(kv_counts), dist.get_rank(group)
    n_groups = context.n_heads // config.n_kv_heads
    q_counts = [c * n_groups for c in kv_counts]
    Q = _uneven_seq_to_head(Q, q_counts, rank, group)
    K = _uneven_seq_to_head(K, kv_counts, rank, group)
    V = _uneven_seq_to_head(V, kv_counts, rank, group)
    local_heads = q_counts[rank]
    config = replace(config, n_kv_heads = kv_counts[rank], n_groups = n_groups)
    context = replace(
        context,
        q_len = context.q_len * size,
        kv_seq_len = context.kv_seq_len * size,
        n_heads = local_heads,
    )
    A = run_attention_fn(config = config, context = context, Q = Q, K = K, V = V)
    A = A.reshape(context.bsz, context.q_len, local_heads, context.head_dim)
    return _uneven_head_to_seq(A, q_counts, rank, group)


_FEW_DOCUMENTS = 16


def _document_positions(packed_seq_lengths, total, device):
    """[1, total] positions restarting at each document (and at a padded tail). Past a few documents: one range
    minus each token's document start, so the launches do not grow with the number of documents."""
    lengths = torch.as_tensor(packed_seq_lengths).reshape(-1)
    host = [int(x) for x in lengths.tolist()]
    used = sum(host)
    if any(length < 0 for length in host) or used > total:
        raise ValueError(
            f"Unsloth: packed_seq_lengths (sum {used}, smallest {min(host)}) do not fit a packed row of "
            f"{total} tokens."
        )
    if used < total:
        host.append(total - used)
    if len(host) <= _FEW_DOCUMENTS:
        # A handful of ranges is cheaper than the fixed cumsum / repeat_interleave launches below.
        return torch.cat([torch.arange(n, device = device) for n in host])[None]
    positions = torch.arange(total, device = device)
    lengths = torch.tensor(host, dtype = torch.int64).to(device, non_blocking = True)
    starts = lengths.cumsum(0) - lengths
    return positions.sub_(torch.repeat_interleave(starts, lengths, output_size = total))[None]
