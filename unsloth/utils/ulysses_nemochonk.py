# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Ulysses context parallelism for NemoChonk.

Its sparse attention has one key and value head and no positions, so every rank keeps its own queries and gets the
keys and values of the tokens before its shard. Its linear attention scans the whole sequence on head shards, like
the Gated DeltaNet of ulysses_hybrid.py. The residual streams, the MLPs and the experts work token by token."""

import functools

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .ulysses import _AllToAll

__all__ = [
    "NEMOCHONK_MODEL_TYPES",
    "check_nemochonk_heads",
    "is_ulysses_nemochonk_attention",
    "wrap_nemochonk_attention_forward",
]

# config.model_type -> the attention class that refuses packed rows, for a model that is not built yet.
NEMOCHONK_MODEL_TYPES = {"nemochonk": "NemoChonkSparseAttention"}
_LINEAR, _SPARSE = "NemoChonkLinearAttention", "NemoChonkSparseAttention"


def is_ulysses_nemochonk_attention(module) -> bool:
    return type(module).__name__ in (_LINEAR, _SPARSE)


def check_nemochonk_heads(model, cp_size) -> None:
    for module in model.modules():
        if type(module).__name__ == _LINEAR and module.heads % cp_size:
            raise ValueError(
                f"Unsloth: Ulysses context parallelism needs linear attention heads ({module.heads}) to be "
                f"divisible by context_parallel_size ({cp_size})."
            )


def _with_earlier_shards(x, group):
    """[B, T / N, C] shard -> [B, (rank + 1) * T / N, C]: every token up to the end of this shard."""
    from .ulysses_inkling2 import preceding_ranks_history

    size, rank, local = dist.get_world_size(group), dist.get_rank(group), x.shape[1]
    if size == 1:
        return x
    # Every rank asks for the same length, so the gradients come back in one all-reduce; the zeros are cut off.
    history = preceding_ranks_history(x, (size - 1) * local, group)
    return torch.cat([history[:, (size - 1 - rank) * local :], x], dim = 1)


def ulysses_nemochonk_sparse_forward(
    module,
    x,
    attention_mask = None,
    *,
    group,
    full_mask = None,
):
    b, t, _ = x.shape
    q = module.q_proj(x).view(b, t, module.heads, module.head_dim)
    k, v = module.k_proj(x), module.v_proj(x)
    k, v = _with_earlier_shards(torch.cat([k, v], dim = -1), group).chunk(2, dim = -1)
    n, keys = k.shape[1], None
    if (
        t * dist.get_world_size(group) > module.indexer.topk
    ):  # some rank selects: every rank joins the gather
        with torch.no_grad():
            keys = _with_earlier_shards(module.indexer.keys(x), group)
    key_mask = None if full_mask is None else full_mask[:, :n].to(x.device).bool()
    if n > module.indexer.topk:
        with torch.no_grad():
            picked = module.indexer.select(x, keys, key_mask)
        out = module._sparse(q, k, v, picked)
    else:
        out = module._dense(q, k, v, key_mask)
    return module.o_proj(out.reshape(b, t, module.heads * module.head_dim))


def ulysses_nemochonk_linear_forward(
    module,
    x,
    attention_mask = None,
    *,
    group,
    full_mask = None,
):
    import sys

    from .ulysses_hybrid import _exchange_mixer_inputs

    size, rank = dist.get_world_size(group), dist.get_rank(group)
    b, t, _ = x.shape
    total, r, dk, dv = t * size, module.updates, module.dk, module.dv
    if attention_mask is not None:
        x = x * attention_mask[:, -t:, None].to(x.dtype)
    inputs = (
        module.q_proj(x),
        module.k_proj(x),
        module.v_proj(x),
        module.decay_proj(x),
        module.beta_proj(x),
    )
    pieces = [p.reshape(b, t, size, -1) for p in inputs]
    widths = [p.shape[-1] for p in pieces]
    mixed = _exchange_mixer_inputs(pieces, group)
    del inputs, pieces
    qkv, decay, beta = mixed.split([sum(widths[:3]), *widths[3:]], dim = -1)
    # This rank's heads in the q, k and v parts of the convolution.
    starts, offset = [], 0
    for width in widths[:3]:
        starts.append(offset + rank * width)
        offset += size * width
    rows = torch.cat([torch.arange(s, s + w, device = x.device) for s, w in zip(starts, widths)])
    weight = module.qkv_conv.index_select(0, rows).to(qkv.dtype).unsqueeze(1)
    qkv = F.pad(qkv.transpose(1, 2), (module.kernel - 1, 0))
    qkv = F.silu(F.conv1d(qkv, weight, groups = qkv.shape[1])).transpose(1, 2)
    q, k, v = qkv.split(widths[:3], dim = -1)
    modeling = sys.modules[type(module).__module__]
    acc = modeling._acc(x)
    heads = module.heads // size
    own = slice(rank * heads, (rank + 1) * heads)
    log_decay = -module.decay_log[own].to(acc).exp() * F.softplus(
        decay.to(acc) + module.decay_bias[own].to(acc)
    )
    if module.lower_bound is not None:
        log_decay = log_decay.clamp_min(module.lower_bound)
    out, _ = modeling.delta_product(
        q.reshape(b, total, heads, dk),
        k.reshape(b, total, heads, r, dk),
        v.reshape(b, total, heads, r, dv),
        log_decay,
        beta.to(acc).sigmoid().view(b, total, heads, r),
        state = None,
        output_state = False,
    )
    out = _AllToAll.apply(out.reshape(b, total, heads, dv).contiguous(), 1, 2, group)
    out = out.reshape(b, t, module.heads * dv).to(x.dtype) * F.silu(module.output_gate(x))
    return module.o_proj(module.o_norm(out))


@torch.compiler.disable
def _run_eager(fn, *args, **kwargs):
    return fn(*args, **kwargs)


def wrap_nemochonk_attention_forward(module, get_cp_manager) -> None:
    if getattr(module, "_unsloth_cp_orig_forward", None) is not None:
        return
    forward, name = module.forward, type(module).__name__

    @functools.wraps(forward)
    def wrapped(
        x,
        attention_mask = None,
        cache = None,
        **kwargs,
    ):
        manager = get_cp_manager()
        if manager is None or manager.backend != "ulysses":
            return forward(x, attention_mask, cache, **kwargs)
        if cache is not None:
            raise RuntimeError("Unsloth: Ulysses context parallelism does not support a cache.")
        if getattr(manager, "packed_seq_lengths", None) is not None:
            raise NotImplementedError(
                f"Unsloth: Ulysses context parallelism does not support packed rows for {name}. "
                "Use packing = False."
            )
        run = (
            ulysses_nemochonk_sparse_forward
            if name == _SPARSE
            else ulysses_nemochonk_linear_forward
        )
        return _run_eager(
            run,
            module,
            x,
            attention_mask,
            group = manager.group,
            full_mask = getattr(manager, "full_attention_mask", None),
        )

    module._unsloth_cp_orig_forward = forward
    module.forward = wrapped
