# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Context parallelism for Unsloth's DeepSeek-V4.1 (models/deepseek_v41).

Its attention has one key / value head, so every rank keeps its own queries with all their heads and gets what they
read: the keys and values of the window before its shard, and the compressed keys and values of every earlier token.
Compression pools groups of tokens, so a shard holds whole groups (the manager's `align`)."""

import functools
import math
import sys

import torch
import torch.distributed as dist

from .ulysses_nemochonk import _run_eager, _with_earlier_shards
from .ulysses_qwen4 import _states_before, _tokens_before

__all__ = [
    "DEEPSEEK_V41_MODEL_TYPES",
    "deepseek_v41_group_tokens",
    "is_deepseek_v41_attention",
    "is_deepseek_v41_text_model",
    "wrap_deepseek_v41_attention_forward",
    "wrap_deepseek_v41_text_model",
]

# config.model_type -> the attention class that refuses packed rows, for a model that is not built yet.
DEEPSEEK_V41_MODEL_TYPES = {
    "deepseek_v41": "DeepseekV41Attention",
    "deepseek_v41_text": "DeepseekV41Attention",
}
DEEPSEEK_V41_LAYER_TYPES = ("sliding_attention",)


def _ours(module, name) -> bool:
    return type(module).__name__ == name and hasattr(
        sys.modules.get(type(module).__module__), "sparse_attn_reference"
    )


def is_deepseek_v41_attention(module) -> bool:
    return _ours(module, "DeepseekV41Attention")


def is_deepseek_v41_text_model(module) -> bool:
    return _ours(module, "DeepseekV41TextModel")


def deepseek_v41_group_tokens(model) -> int:
    """Tokens a shard's length must be a multiple of, so that no compressed group is cut."""
    ratios = {m.compress_ratio for m in model.modules() if is_deepseek_v41_attention(m)}
    return math.lcm(*(r for r in ratios if r)) if any(ratios) else 1


def context_parallel_deepseek_v41_forward(module, x, positions, shared, *, group):
    """DeepseekV41Attention.forward for the queries of one shard."""
    modeling = sys.modules[type(module).__module__]
    batch, local, _ = x.shape
    first, ratio = dist.get_rank(group) * local, module.compress_ratio
    positions = positions + first
    inv_freq = modeling._inv_freq_on(
        *module._rope_key, positions.device, torch.is_inference_mode_enabled()
    )
    cos, sin = modeling._rope_cos_sin(positions, inv_freq)
    rotary, linear = modeling.apply_rotary, modeling.lora_linear
    qr = module.q_a_norm(linear(module.q_a_proj, x))
    q = rotary(linear(module.q_b_proj, qr).unflatten(-1, (-1, module.head_dim)), cos, sin)
    kv = rotary(module.kv_norm(linear(module.kv_proj, x)), cos, sin)
    before = module.window - 1
    if before > 0:
        kv = torch.cat([_states_before(kv, before, group), kv], dim = 1)
    # Row i reads rows i .. i + window - 1 of kv, itself last; rows before the sequence start hold zeros.
    rows = torch.arange(local, device = x.device).unsqueeze(1)
    picked = rows + torch.arange(module.window, device = x.device)
    picked = torch.where(first - before + picked >= 0, picked, -1).to(torch.int32)
    picked = picked.unsqueeze(0).expand(batch, -1, -1)
    if ratio:
        if local % ratio:
            raise RuntimeError(
                f"Unsloth: a context parallel shard of {local} tokens cuts a compressed group of {ratio}."
            )
        ccos, csin = modeling._rope_cos_sin(positions[..., ::ratio], inv_freq)
        latent = module.compressor(x) if module.is_kv_source else None
        if module.is_index_source:
            shared["topk_idxs"] = _select(
                module.indexer,
                modeling,
                x,
                qr,
                latent,
                (cos, sin, ccos, csin),
                first,
                shared,
                group,
            )
        if latent is not None:
            shared["compress_kv"] = _with_earlier_shards(rotary(latent, ccos, csin), group)
        compressed = shared["compress_kv"].to(device = x.device, dtype = kv.dtype)
        chosen = shared["topk_idxs"].to(x.device)
        chosen = torch.where(chosen >= 0, chosen + kv.shape[1], -1).to(torch.int32)
        kv = torch.cat([kv, compressed], dim = 1)
        picked = torch.cat([picked, chosen], dim = -1)
    out = modeling.sparse_attn(q, kv, module.sinks, picked, module.softmax_scale)
    out = rotary(out, cos, sin, inverse = True)
    out = modeling.grouped_projection(
        module.o_a_proj,
        out.reshape(batch, local, -1, module.o_a_proj.in_features),
        module.o_lora_rank,
    )
    return linear(module.o_b_proj, out.flatten(2))


@torch.no_grad()
def _select(indexer, modeling, x, qr, latent, rope, first, shared, group):
    """DeepseekV41Indexer.forward for this shard's queries: positions among the compressed groups, -1 for none."""
    from ..models.deepseek_v41.indexer_score import _select_rows

    cos, sin, ccos, csin = rope
    if indexer.owns_k and latent is not None:
        dtype = indexer.k_proj.weight.dtype
        k = indexer.k_proj(
            latent.to(dtype) if indexer.k_proj.weight.element_size() >= 2 else latent
        )
        k = modeling.apply_rotary(indexer.k_norm(k), ccos, csin)
        shared["index_k"] = _with_earlier_shards(k, group)
    keys = shared["index_k"].to(x.device)
    q = indexer.q_b_proj(qr).unflatten(-1, (indexer.n_heads, indexer.head_dim))
    q = modeling.apply_rotary(q, cos, sin)
    weights = indexer.weights_proj(x).float() * (indexer.softmax_scale * indexer.n_heads**-0.5)
    fused = modeling._FUSED_INDEXER and q.is_cuda
    if not fused:
        keys = keys.float()
    batch, local, count = q.shape[0], q.shape[1], keys.shape[1]
    per_row = batch * max(1, count) * (1 if fused else indexer.n_heads)
    chosen, kept = _select_rows(
        q,
        keys,
        weights,
        indexer.compress_ratio,
        min(indexer.index_topk, count),
        0,
        shared.get("candidates") if indexer.uses_candidates else None,
        indexer.is_candidate_source,
        indexer.candidate_topk_blocks,
        indexer.candidate_block_size,
        fused,
        modeling._indexer_q_ranges(local, per_row),
        first_row = first,
    )
    if indexer.is_candidate_source:
        shared["candidates"] = kept
    return chosen


def _active(get_cp_manager):
    manager = get_cp_manager()
    if manager is None or manager.backend != "ulysses":
        return None
    if getattr(manager, "packed_seq_lengths", None) is not None:
        raise NotImplementedError(
            "Unsloth: context parallelism does not support packed rows for DeepSeek-V4.1. Use packing = False."
        )
    return manager


def wrap_deepseek_v41_attention_forward(module, get_cp_manager) -> None:
    if getattr(module, "_unsloth_cp_orig_forward", None) is not None:
        return
    forward = module.forward

    @functools.wraps(forward)
    def wrapped(x, positions, shared, **kwargs):
        manager = _active(get_cp_manager)
        if manager is None:
            return forward(x, positions, shared = shared, **kwargs)
        return _run_eager(
            context_parallel_deepseek_v41_forward, module, x, positions, shared, group = manager.group
        )

    module._unsloth_cp_orig_forward = forward
    module.forward = wrapped


def wrap_deepseek_v41_text_model(model, get_cp_manager) -> None:
    """The engram tables hash the tokens before each position: a shard gets the ones before it."""
    if getattr(model, "_unsloth_cp_engram_hooked", False):
        return

    def left_context(module, args, kwargs):
        manager = _active(get_cp_manager)
        ids = kwargs.get("input_ids", args[0] if args else None)
        if manager is None:
            return None
        mask = getattr(manager, "full_attention_mask", None)
        if mask is not None and mask.dim() == 2 and bool((mask[:, 1:] > mask[:, :-1]).any()):
            raise NotImplementedError(
                "Unsloth: context parallelism needs right padded rows for DeepSeek-V4.1. Set tokenizer.padding_side"
                ' = "right".'
            )
        # The keys generate keeps between tokens are those of whole rows.
        kwargs["use_cache"] = False
        # Its positions count from 0; the attention adds the shard's offset.
        kwargs["position_ids"] = None
        # Nothing reads a right pad, and a shard of pads only would look left padded.
        kwargs["attention_mask"] = None
        count = module.ngram_hash.max_ngram_size - 1 if module.ngram_hash is not None else 0
        if count > 0 and ids is not None:
            kwargs["engram_left_context"] = _tokens_before(ids, count, -1, manager.group)
        return args, kwargs

    model.register_forward_pre_hook(left_context, with_kwargs = True)
    model._unsloth_cp_engram_hooked = True
