# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Ulysses for Qwen4-MoE and Qwen4Exp (transformers >= 5.26); linear attention is in ulysses_hybrid.py."""

import functools
import math
import sys

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .ulysses import head_to_seq, seq_to_head, ulysses_head_plan

__all__ = [
    "QWEN4_MODEL_TYPES",
    "is_ulysses_qwen4_attention",
    "is_ulysses_qwen4_table_layer",
    "needs_newer_transformers",
    "ulysses_qwen4_attention_forward",
    "wrap_qwen4_attention_forward",
    "wrap_qwen4_table_layer",
]

# config.model_type -> the attention class that refuses packed rows, for a model that is not built yet.
QWEN4_MODEL_TYPES = {
    "qwen4": "Qwen4TextAttention",
    "qwen4_text": "Qwen4TextAttention",
    "qwen4_moe": "Qwen4MoeTextAttention",
    "qwen4_moe_text": "Qwen4MoeTextAttention",
    "qwen4_exp": "Qwen4ExpTextAttention",
    "qwen4_exp_text": "Qwen4ExpTextAttention",
}
QWEN4_LAYER_TYPES = ("indexed_attention",)
_INDEXER_PARTS = (
    "index_qk_proj",
    "q_layernorm",
    "k_layernorm",
    "index_n_heads",
    "index_kv_heads",
    "index_head_dim",
    "compress_ratio",
)
_MODELING_PARTS = (
    "prepare_compression_groups",
    "select_compression_indices",
    "build_attention_mask_from_topk",
    "apply_rotary_pos_emb",
    "eager_attention_forward",
    "ALL_ATTENTION_FUNCTIONS",
)
# Scores of one block of query rows, as unsloth_zoo's indexer caps them.
_SCORE_BYTES = 256 << 20


def _modeling(module):
    return sys.modules.get(type(module).__module__)


def _selector(indexer):
    """transformers >= 5.28 selects in a layer of its own, which holds the budget."""
    return getattr(indexer, "selector", indexer)


def is_ulysses_qwen4_attention(module) -> bool:
    if type(module).__name__ not in set(QWEN4_MODEL_TYPES.values()):
        return False
    indexer, modeling = getattr(module, "indexer", None), _modeling(module)
    return (
        hasattr(_selector(indexer), "token_budget")
        and all(hasattr(indexer, n) for n in _INDEXER_PARTS)
        and all(hasattr(modeling, n) for n in _MODELING_PARTS)
    )


def needs_newer_transformers(model) -> bool:
    """Qwen3.8-Flash before transformers 5.26 selects its tokens inside the indexer, which cannot see other shards."""
    if not isinstance(model, torch.nn.Module):
        return False
    names = set(QWEN4_MODEL_TYPES.values())
    return any(
        type(m).__name__ in names and not hasattr(_modeling(m), "prepare_compression_groups")
        for m in model.modules()
    )


def is_ulysses_qwen4_table_layer(module) -> bool:
    if type(module).__name__ not in ("Qwen4MoeTextPLELayer", "Qwen4ExpTextPLELayer"):
        return False
    table = getattr(module, "ple_embedding", None)
    return (
        callable(getattr(module, "_short_conv", None))
        and isinstance(getattr(module, "short_conv_state_len", None), int)
        and isinstance(getattr(table, "context_len", None), int)
        and isinstance(getattr(table, "eos_token_id", None), int)
    )


def _gather(x, group):
    parts = [torch.empty_like(x) for _ in range(dist.get_world_size(group))]
    dist.all_gather(parts, x.contiguous(), group = group)
    return parts


@torch.no_grad()
def _selected_positions(module, modeling, hidden_states, position_embeddings, full_mask, group):
    """Key positions [B, T, K] for every query of the whole sequence (-1: none), identical on every rank."""
    indexer = module.indexer
    size, rank = dist.get_world_size(group), dist.get_rank(group)
    batch, local, _ = hidden_states.shape
    total, ratio, width = local * size, indexer.compress_ratio, indexer.index_head_dim
    cos, sin = position_embeddings
    rope = modeling.apply_rotary_pos_emb
    qk = indexer.index_qk_proj(hidden_states)
    q, k = torch.split(qk, [indexer.index_n_heads * width, indexer.index_kv_heads * width], dim = -1)
    q = indexer.q_layernorm(q.reshape(batch, local, -1, width))
    q = rope(q, cos = cos, sin = sin, unsqueeze_dim = 2)
    k = k.reshape(batch, local, -1, width).squeeze(2)
    states = torch.cat((k, cos.expand(batch, -1, -1), sin.expand(batch, -1, -1)), dim = -1)
    states = torch.cat(_gather(states, group), dim = 1)
    if full_mask is None:
        counts = torch.arange(total + 1, device = states.device).expand(batch, -1).contiguous()
    else:
        counts = F.pad(full_mask.to(states.device).cumsum(-1, dtype = torch.long), (1, 0))
    groups, _ = modeling.prepare_compression_groups(states, counts, group_size = ratio, tail = None)
    keys, cos_groups, sin_groups = groups.split([width, cos.shape[-1], sin.shape[-1]], dim = -1)
    k = indexer.k_layernorm(keys.float().mean(dim = 2).to(k.dtype))
    k = rope(k.unsqueeze(2), cos = cos_groups[:, :, 0], sin = sin_groups[:, :, 0], unsqueeze_dim = 2)
    k = k.squeeze(2).float()
    row_bytes = max(1, batch * indexer.index_n_heads * k.shape[1] * 4)
    rows = max(64, _SCORE_BYTES // row_bytes)
    parts, start = [], rank * local
    for lo in range(0, local, rows):
        hi = min(local, lo + rows)
        scores = torch.einsum("bqhd,bkd->bqhk", q[:, lo:hi].float(), k)
        scores = scores.relu().sum(dim = -2) / math.sqrt(width)
        # Counts up to the last query of the block: its queries are the tail, as in a cached step.
        parts.append(
            modeling.select_compression_indices(
                scores,
                counts[:, : start + hi + 1],
                _selector(indexer).token_budget,
                group_size = ratio,
            ).to(torch.int32)
        )
    return torch.cat(_gather(torch.cat(parts, dim = 1), group), dim = 1)


def _sparse_backend(module, hidden_states, shape, position_embeddings):
    try:
        from unsloth_zoo.temporary_patches.qwen4_exp import (
            _qsa_topk_sparse_attend,
            _qsa_topk_sparse_ok,
        )
    except ImportError:
        return None, None
    backend = _qsa_topk_sparse_ok(module, hidden_states, shape, {}, position_embeddings)
    return (None, None) if backend is None else (_qsa_topk_sparse_attend, backend)


def ulysses_qwen4_attention_forward(
    module,
    hidden_states,
    position_embeddings,
    attention_mask = None,
    cache = None,
    *,
    group,
    full_mask = None,
    **kwargs,
):
    """Training forward of a Qwen4 attention layer on a contiguous sequence shard."""
    from .ulysses_hybrid import _HeadShard

    if cache is not None or kwargs.get("past_key_values") is not None:
        raise RuntimeError("Unsloth: Ulysses context parallelism does not support a cache.")
    dropout = module.attention_dropout if module.training else 0.0
    if dropout:
        raise NotImplementedError(
            "Unsloth: Ulysses context parallelism does not support attention dropout."
        )
    modeling = _modeling(module)
    size = dist.get_world_size(group)
    batch, local = hidden_states.shape[:2]
    total, width = local * size, module.head_dim
    query, gate = torch.chunk(
        module.q_proj(hidden_states).view(batch, local, -1, 2 * width), 2, dim = -1
    )
    gate = gate.reshape(batch, local, -1)
    query = module.q_norm(query).transpose(1, 2)
    key = module.k_norm(module.k_proj(hidden_states).view(batch, local, -1, width)).transpose(1, 2)
    value = module.v_proj(hidden_states).view(batch, local, -1, width).transpose(1, 2)
    cos, sin = position_embeddings
    query, key = modeling.apply_rotary_pos_emb(query, key, cos, sin)
    query, key = query.to(value.dtype), key.to(value.dtype)

    # A budget that holds the whole sequence keeps every earlier token: plain causal attention.
    selected = None
    if total > _selector(module.indexer).token_budget:
        selected = _selected_positions(
            module, modeling, hidden_states, position_embeddings, full_mask, group
        )
    plan = ulysses_head_plan(query.shape[1], key.shape[1], size)
    if plan.kv_replication > 1:
        key = key.repeat_interleave(plan.kv_replication, dim = 1)
        value = value.repeat_interleave(plan.kv_replication, dim = 1)
    query, key, value = (seq_to_head(x, group) for x in (query, key, value))

    attend = backend = None
    if selected is not None:
        attend, backend = _sparse_backend(
            module, hidden_states, (batch, total), position_embeddings
        )
    if attend is not None:
        out = attend(
            query, key, value, selected, module.scaling, None if backend == "auto" else backend
        )
    else:
        shard = _HeadShard(module, num_key_value_groups = plan.local_groups)
        extra, mask = {}, None
        if selected is not None:
            mask = modeling.build_attention_mask_from_topk(
                module.config, topk_indices = selected, query_states = query, kv_length = total
            )
            extra["indices"] = selected
        elif module.config._attn_implementation == "eager":
            causal = torch.ones(total, total, dtype = torch.bool, device = query.device).tril()
            mask = query.new_zeros(total, total).masked_fill(~causal, torch.finfo(query.dtype).min)
            mask = mask[None, None]
        interface = modeling.ALL_ATTENTION_FUNCTIONS.get_interface(
            module.config._attn_implementation, modeling.eager_attention_forward
        )
        out, _ = interface(
            shard, query, key, value, mask, dropout = 0.0, scaling = module.scaling, **extra
        )
    out = head_to_seq(out.reshape(batch, total, plan.local_heads, -1), group)
    out = out.reshape(batch, local, -1) * torch.sigmoid(gate)
    return module.o_proj(out.to(value.dtype)), None


class _PrecedingTokens:
    """What the n-gram table reads from a cache: the tokens before this shard."""

    def __init__(self, tokens):
        self.tokens = tokens

    def get_conv_state(self, *args, **kwargs):
        return self.tokens

    def update_conv_state(self, *args, **kwargs):
        return None


def _tokens_before(input_ids, count, fill, group):
    rank = dist.get_rank(group)
    parts = _gather(input_ids[:, -count:], group)[:rank]
    history = torch.cat([input_ids.new_full((input_ids.shape[0], count), fill), *parts], dim = 1)
    return history[:, -count:]


def _states_before(hidden_states, count, group):
    from .ulysses_inkling2 import preceding_ranks_history, previous_rank_halo

    # Peers hold equal shards, so every rank takes the same branch.
    if hidden_states.shape[1] >= count:
        return previous_rank_halo(hidden_states[:, -count:], group)
    return preceding_ranks_history(hidden_states, count, group)


@torch.compiler.disable
def _run_eager(fn, *args, **kwargs):
    return fn(*args, **kwargs)


def _active(get_cp_manager, name):
    manager = get_cp_manager()
    if manager is None or manager.backend != "ulysses":
        return None
    if getattr(manager, "packed_seq_lengths", None) is not None:
        raise NotImplementedError(
            f"Unsloth: Ulysses context parallelism does not support packed rows for {name}. "
            "Use packing = False."
        )
    return manager


def wrap_qwen4_attention_forward(module, get_cp_manager) -> None:
    if getattr(module, "_unsloth_cp_orig_forward", None) is not None:
        return
    forward = module.forward

    @functools.wraps(forward)
    def wrapped(*args, **kwargs):
        manager = _active(get_cp_manager, type(module).__name__)
        if manager is None:
            return forward(*args, **kwargs)
        return _run_eager(
            ulysses_qwen4_attention_forward,
            module,
            *args,
            group = manager.group,
            full_mask = getattr(manager, "full_attention_mask", None),
            **kwargs,
        )

    module._unsloth_cp_orig_forward = forward
    module.forward = wrapped


def wrap_qwen4_table_layer(module, get_cp_manager) -> None:
    """The n-gram table layer: its hashes and its convolution see the tokens before the shard."""
    if getattr(module, "_unsloth_cp_orig_short_conv", None) is not None:
        return
    table, name = module.ple_embedding, type(module).__name__
    lookup, short_conv = table.forward, module._short_conv

    @functools.wraps(lookup)
    def table_forward(
        input_ids,
        cache = None,
        **kwargs,
    ):
        manager = _active(get_cp_manager, name)
        if manager is None:
            return lookup(input_ids, cache, **kwargs)
        count = table.context_len
        before = _run_eager(
            _tokens_before, input_ids.long(), count, table.eos_token_id, manager.group
        )
        return lookup(input_ids, _PrecedingTokens(before), **kwargs)

    @functools.wraps(short_conv)
    def conv_forward(
        hidden_states,
        cache = None,
        **kwargs,
    ):
        manager = _active(get_cp_manager, name)
        if manager is None:
            return short_conv(hidden_states, cache, **kwargs)
        count = module.short_conv_state_len
        before = _run_eager(_states_before, hidden_states, count, manager.group)
        out = short_conv(torch.cat([before, hidden_states], dim = 1), None, **kwargs)
        return out[:, count:]

    module._unsloth_cp_orig_short_conv = short_conv
    table.forward, module._short_conv = table_forward, conv_forward
