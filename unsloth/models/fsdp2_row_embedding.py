# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Row-sharded input embedding (torchtitan/Megatron style): each rank looks up its rows; the table is never gathered."""

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "ROW_SHARDED_MARK",
    "ROW_SHARDED_CALLS",
    "row_sharded_embedding_requested",
    "row_sharded_embedding_problem",
    "install_row_sharded_embedding",
]

ROW_SHARDED_MARK = "_unsloth_fsdp2_row_sharded_embedding"
ROW_SHARDED_ENV = "UNSLOTH_FSDP2_ROW_SHARDED_EMBEDDING"
ROW_SHARDED_CALLS = {"forward": 0, "backward": 0, "plain": 0}
_FSDP_FORWARD_HOOKS = ("_pre_forward_hook_handle", "_post_forward_hook_handle")


def row_sharded_embedding_requested():
    import os
    return os.environ.get(ROW_SHARDED_ENV, "0").strip().lower() in ("1", "true", "yes", "on")


def _local(t):
    return t.to_local() if hasattr(t, "to_local") else t


def row_sharded_embedding_problem(
    table,
    mesh,
    cpu_offload = False,
):
    if not isinstance(table, nn.Embedding):
        return "it is not an nn.Embedding"
    # The FSDP2 class wraps the original one: only a plain nn.Embedding (Gemma's scaled one multiplies in forward).
    original = [c for c in type(table).__mro__ if issubclass(c, nn.Embedding)]
    if (
        not original
        or original[-1] is not nn.Embedding
        or any(c.forward is not nn.Embedding.forward for c in original)
    ):
        return f"{type(table).__name__} overrides nn.Embedding.forward"
    if table.max_norm is not None or table.scale_grad_by_freq or table.sparse:
        return "max_norm / scale_grad_by_freq / sparse embeddings"
    if cpu_offload:
        return "CPU offload of the embedding unit"
    if getattr(mesh, "ndim", 1) != 1:
        return "a multi-dimensional mesh (HSDP)"
    weight = table._parameters.get("weight")
    if weight is None or not hasattr(weight, "placements"):
        return "the weight is not an FSDP2 sharded DTensor"
    placements = tuple(weight.placements)
    if (
        len(placements) != 1
        or not placements[0].is_shard()
        or getattr(placements[0], "dim", 0) != 0
    ):
        return f"placements {placements} (needs Shard(0))"
    state = getattr(table, "_get_fsdp_state", None)
    state = state() if state is not None else None
    if state is None or not all(hasattr(state, n) for n in _FSDP_FORWARD_HOOKS):
        return "this torch's FSDP2 forward hooks cannot be detached"
    return None


def _all_gather(t, group, world):
    import torch.distributed as dist

    out = t.new_empty((world * t.shape[0], *t.shape[1:]))
    dist.all_gather_into_tensor(out, t.contiguous(), group = group)
    return out


def _all_gather_padded_rows(t, longest, fill, group, world):
    if t.shape[0] < longest:
        padded = t.new_full((longest, *t.shape[1:]), fill)
        padded[: t.shape[0]].copy_(t)
        t = padded
    elif t.is_neg() or t.is_conj():
        # A collective reads storage. The padding copy otherwise resolves lazy views.
        t = t.resolve_neg().resolve_conj()
    return _all_gather(t, group, world)


def _reduce_scatter(t, group, world):
    import torch.distributed as dist

    n = t.shape[0] // world
    if t.device.type == "cpu":
        # gloo has no reduce_scatter: all-reduce, then keep this rank's block.
        dist.all_reduce(t, group = group)
        rank = dist.get_rank(group)
        return t[rank * n : (rank + 1) * n].clone()
    out = t.new_empty((n, *t.shape[1:]))
    dist.reduce_scatter_tensor(out, t.contiguous(), group = group)
    return out


class _RowShardedLookup(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, ids, lo, group, world, out_dtype, padding_idx, vocab):
        import torch.distributed as dist

        n = ids.numel()
        # An out-of-vocab id matches no shard and would silently come back as a zero row; nn.Embedding raises.
        meta = torch.tensor([n, 0, 0], device = ids.device, dtype = torch.int64)
        if n:
            meta[1:].copy_(torch.stack(torch.aminmax(ids.reshape(-1))))
        peers = _all_gather(meta, group, world).view(world, 3).tolist()
        for peer, (count, low, high) in enumerate(peers):
            if count and (low < 0 or high >= vocab):
                # Every rank sees the same gathered bounds, so all ranks raise together (no hang).
                raise IndexError(
                    f"Unsloth: embedding ids in [{low}, {high}] on shard group rank {peer} are outside "
                    f"the vocabulary [0, {vocab})."
                )
        longest = max(count for count, _, _ in peers)
        every = _all_gather_padded_rows(ids.reshape(-1), longest, -1, group, world)
        rows = weight.shape[0]
        local = every - lo
        owned = (every >= 0) & (local >= 0) & (local < rows)
        index = torch.where(owned, local, 0)
        if rows == 0:
            # An empty shard (vocab below the world size) owns no ids, but still joins the collectives.
            partial = weight.new_zeros((every.shape[0], weight.shape[-1]), dtype = out_dtype)
        else:
            partial = F.embedding(index, weight).to(out_dtype)
            partial.masked_fill_(~owned.unsqueeze(-1), 0)
        mine = _reduce_scatter(partial, group, world)[:n]
        ctx.save_for_backward(index, owned)
        ctx.group, ctx.world, ctx.n, ctx.longest = group, world, n, longest
        ctx.rows, ctx.weight_dtype, ctx.padding_idx, ctx.lo = rows, weight.dtype, padding_idx, lo
        ROW_SHARDED_CALLS["forward"] += 1
        return mine

    @staticmethod
    def backward(ctx, grad):
        index, owned = ctx.saved_tensors
        world, longest = ctx.world, ctx.longest
        # An empty batch (n = 0) still joins the all-gather; reshape(0, -1) would be ambiguous.
        every = _all_gather_padded_rows(
            grad.reshape(ctx.n, grad.shape[-1]), longest, 0, ctx.group, world
        )
        keep = owned
        if ctx.padding_idx is not None:
            keep = keep & (index != ctx.padding_idx - ctx.lo)
        out = torch.zeros((ctx.rows, every.shape[-1]), dtype = ctx.weight_dtype, device = every.device)
        if ctx.rows > 0:
            rows = torch.where(keep, index, 0)
            # masked_fill, not a 0/1 multiply: 0 * NaN / Inf would leak a dropped gradient into row 0.
            every.masked_fill_(~keep.unsqueeze(-1), 0)
            out.index_add_(0, rows, every.to(ctx.weight_dtype))
        out.div_(world)  # FSDP2 averages the reduce-scattered gradient over the shard group
        ROW_SHARDED_CALLS["backward"] += 1
        return out, None, None, None, None, None, None, None


def _row_sharded_forward(module, input):
    weight = module._parameters["weight"]
    if not hasattr(weight, "placements"):
        # Generate / saves swap in the whole weight.
        ROW_SHARDED_CALLS["plain"] += 1
        return F.embedding(input, weight, module.padding_idx)
    info = module.__dict__[ROW_SHARDED_MARK]
    local = weight.to_local()
    out = _RowShardedLookup.apply(
        local,
        input,
        info["lo"],
        info["group"],
        info["world"],
        info["dtype"] or local.dtype,
        module.padding_idx,
        info["vocab"],
    )
    return out.reshape(*input.shape, local.shape[-1])


def install_row_sharded_embedding(
    table,
    mesh,
    param_dtype = None,
):
    import torch.distributed as dist

    weight = table._parameters["weight"]
    group = mesh.get_group()
    world = dist.get_world_size(group)
    rank = dist.get_rank(group)
    rows_per_rank = -(
        -weight.shape[0] // world
    )  # FSDP2's dim-0 chunks: ceil, the last ones shorter or empty
    lo = rank * rows_per_rank
    table.__dict__[ROW_SHARDED_MARK] = dict(
        lo = lo,
        group = group,
        world = world,
        dtype = param_dtype,
        rows = _local(weight).shape[0],
        vocab = weight.shape[0],
    )
    # Only FSDP2's own forward hooks go (no gather); user hooks (NEFTune, require-grads) still run.
    state = table._get_fsdp_state()
    for name in _FSDP_FORWARD_HOOKS:
        getattr(state, name).remove()
    cls = type(table)
    table.__class__ = type(
        f"RowSharded{cls.__name__}",
        (cls,),
        {"forward": _row_sharded_forward, "__module__": __name__},
    )
    return lo, lo + _local(weight).shape[0]
