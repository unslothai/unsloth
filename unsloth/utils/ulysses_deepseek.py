# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Ulysses context parallelism for DeepSeek attention that bypasses ALL_ATTENTION_FUNCTIONS.

DeepSeek-V3.2 folds a DSA indexer's top-k selection into its mask, and DeepSeek-V4 mixes sliding,
compressed sparse (CSA) and heavily compressed (HCA) sink attention with K == V. Both forwards are
replaced while Ulysses is active: projections run on the local sequence shard, queries move to head
shards, and the indexer / compressor see the full sequence. Attention runs in query chunks so the
score matrix is [H / N, chunk, T] instead of [H / N, T, T] (UNSLOTH_CP_ATTN_CHUNK, default 1024);
with grad each chunk is recomputed in backward by a single autograd op, so this composes with
activation checkpointing of the decoder layer.
"""

import functools
import os
import sys

import torch
import torch.distributed as dist
import torch.nn.functional as F

from ..device_type import DEVICE_TYPE_TORCH
from .ulysses import _AllToAll

__all__ = [
    "DEEPSEEK_ULYSSES_ATTENTION_CLASSES",
    "ulysses_deepseek_v4_forward",
    "ulysses_deepseek_v32_forward",
    "wrap_deepseek_attention_forward",
]

DEEPSEEK_ULYSSES_ATTENTION_CLASSES = ("DeepseekV32Attention", "DeepseekV4Attention")
# model_type -> attention class, for configs whose model is not built yet (SFT given a model ID).
DEEPSEEK_ULYSSES_MODEL_TYPES = {
    "deepseek_v32": "DeepseekV32Attention",
    "deepseek_v4": "DeepseekV4Attention",
}

# torch.amp.custom_fwd(device_type =) is 2.4+; older torch only has torch.cuda.amp (kernels/utils.py).
_AMP_DEVICE = DEVICE_TYPE_TORCH if DEVICE_TYPE_TORCH in ("xpu", "npu") else "cuda"
if hasattr(torch.amp, "custom_fwd") and hasattr(torch.amp, "custom_bwd"):
    _custom_fwd = torch.amp.custom_fwd(device_type = _AMP_DEVICE)
    _custom_bwd = torch.amp.custom_bwd(device_type = _AMP_DEVICE)
else:
    _custom_fwd = torch.cuda.amp.custom_fwd
    _custom_bwd = torch.cuda.amp.custom_bwd


def _apply_rotary_fn(mod):
    module = sys.modules[type(mod).__module__]
    return module.apply_rotary_pos_emb


def _gather_seq(
    x,
    group,
    dim = 1,
):
    """All-gather sequence shards along dim; backward reduce-scatters the summed gradient, since
    torch.distributed.nn.all_gather's gloo backward treats group ranks as global, failing on
    every CP group but the first under DP x CP."""
    from ..context_parallel import _GatherSequence

    out = _GatherSequence.apply(
        x.movedim(dim, 1), group, dist.get_rank(group), dist.get_world_size(group)
    )
    return out.movedim(1, dim)


def _attn_chunk() -> int:
    return max(1, int(os.environ.get("UNSLOTH_CP_ATTN_CHUNK", "1024")))


def _sink_attention_chunk(
    q, kv, block_bias, sinks, q_start, full_seq, window, scaling, dropout_p, training
):
    """Sink-softmax attention for query rows from q_start: q [B, H, rows, D], kv [B, 1, full_seq +
    n_blocks, D] (K == V), block_bias [B, 1, rows, n_blocks]; returns [B, rows, H, D]. Only the
    causal / sliding-window token keys [lo, hi) and the compressed block keys are scored: every
    other token key is masked to a zero probability, so dropping it gives the same output."""
    batch, _, rows, _ = q.shape
    dtype = q.dtype
    hi = min(full_seq, q_start + rows)
    lo = 0 if window is None else min(hi, max(0, q_start - window + 1))
    width = hi - lo
    extra = kv.shape[2] - full_seq
    if lo == 0 and hi == full_seq:
        keys = kv
    elif extra > 0:
        keys = torch.cat([kv[:, :, lo:hi], kv[:, :, full_seq:]], dim = 2)
    else:
        keys = kv[:, :, lo:hi]
    q_idx = torch.arange(q_start, q_start + rows, device = q.device)
    k_idx = torch.arange(lo, hi, device = q.device)
    diff = q_idx[:, None] - k_idx[None, :]
    keep = diff >= 0
    if window is not None:
        keep = keep & (diff < window)
    mask = torch.zeros((1, 1, rows, width), dtype = dtype, device = q.device)
    mask.masked_fill_(~keep.view(1, 1, rows, width), torch.finfo(dtype).min)
    if extra > 0:
        if block_bias is not None:
            mask = torch.cat([mask.expand(batch, -1, -1, -1), block_bias.to(dtype)], dim = -1)
        else:
            mask = F.pad(mask, (0, extra), value = 0.0)

    logits = torch.matmul(q, keys.transpose(2, 3)) * scaling + mask
    sink = sinks.reshape(1, -1, 1, 1).expand(batch, -1, rows, -1)
    combined = torch.cat([logits, sink], dim = -1)
    combined = combined - combined.max(dim = -1, keepdim = True).values
    probs = F.softmax(combined, dim = -1, dtype = combined.dtype)[..., :-1]
    probs = F.dropout(probs, p = dropout_p, training = training).to(keys.dtype)
    return torch.matmul(probs, keys).transpose(1, 2).contiguous()


def _refuse_dropout(dropout_p, training):
    if training and dropout_p:
        raise NotImplementedError(
            "Unsloth: Ulysses context parallelism does not support attention dropout."
        )


def _recompute_rows(
    chunk,
    full_seq,
    run,
    grad_out,
    row_inputs,
    full_inputs,
    needs,
    first_spans = None,
):
    """first_spans(start, end) -> [(lo, hi), ...]: the only dim 2 ranges of full_inputs[0] a chunk reads."""
    row_need, full_need = needs[: len(row_inputs)], needs[len(row_inputs) :]
    row_grads = [torch.zeros_like(t) if n else None for t, n in zip(row_inputs, row_need)]
    full_grads = [
        torch.zeros(t.shape, dtype = torch.float32, device = t.device) if n else None
        for t, n in zip(full_inputs, full_need)
    ]
    for start in range(0, full_seq, chunk):
        end = min(full_seq, start + chunk)
        with torch.enable_grad():
            rows = [
                t[:, :, start:end].detach().requires_grad_(n) for t, n in zip(row_inputs, row_need)
            ]
            full = [t.detach() for t in full_inputs]
            spans = None if first_spans is None else first_spans(start, end)
            if spans is not None:
                merged = []
                for lo, hi in spans:
                    if merged and merged[-1][1] == lo:
                        merged[-1] = (merged[-1][0], hi)
                    else:
                        merged.append((lo, hi))
                spans = merged
                parts = [full[0][:, :, lo:hi] for lo, hi in spans]
                full[0] = (parts[0] if len(parts) == 1 else torch.cat(parts, dim = 2)).detach()
            full = [t.requires_grad_(n) for t, n in zip(full, full_need)]
            out = run(start, end, *rows, *full)
            wanted = [t for t in rows + full if t.requires_grad]
            grads = iter(torch.autograd.grad(out, wanted, grad_out[:, start:end]))
        for i, t in enumerate(rows):
            if t.requires_grad:
                row_grads[i][:, :, start:end] = next(grads)
        for i, t in enumerate(full):
            if not t.requires_grad:
                continue
            grad = next(grads)
            if i == 0 and spans is not None:
                offset = 0
                for lo, hi in spans:
                    full_grads[0][:, :, lo:hi] += grad[:, :, offset : offset + hi - lo]
                    offset += hi - lo
            else:
                full_grads[i] += grad.float()
            del grad
    full_grads = [g if g is None else g.to(t.dtype) for g, t in zip(full_grads, full_inputs)]
    return row_grads, full_grads


class _ChunkedSinkAttention(torch.autograd.Function):
    """Sink attention over query chunks; only the inputs are saved and each chunk is recomputed in
    backward. Being one autograd op (no nested torch.utils.checkpoint) it composes with activation
    checkpointing of the whole layer; custom_fwd / custom_bwd replay the forward's autocast state."""

    @staticmethod
    @_custom_fwd
    def forward(ctx, q, kv, sinks, block_bias, window, scaling, chunk):
        ctx.save_for_backward(q, kv, sinks, block_bias)
        ctx.window, ctx.scaling, ctx.chunk = window, scaling, chunk
        full_seq = q.shape[2]
        with torch.no_grad():
            outs = [
                _sink_attention_chunk(
                    q[:, :, s : s + chunk],
                    kv,
                    None if block_bias is None else block_bias[:, :, s : s + chunk],
                    sinks,
                    s,
                    full_seq,
                    window,
                    scaling,
                    0.0,
                    False,
                )
                for s in range(0, full_seq, chunk)
            ]
        return torch.cat(outs, dim = 1)

    @staticmethod
    @_custom_bwd
    def backward(ctx, grad_out):
        q, kv, sinks, block_bias = ctx.saved_tensors
        full_seq = q.shape[2]

        window = ctx.window
        extra = kv.shape[2] - full_seq

        def visible(start, end):
            # As in _sink_attention_chunk.
            return 0 if window is None else min(end, max(0, start - window + 1))

        def spans(start, end):
            lo = visible(start, end)
            return [(lo, end), (full_seq, full_seq + extra)] if extra > 0 else [(lo, end)]

        def run(start, end, q_rows, kv_rows, sinks_full):
            # kv_rows = keys [lo, end) then the compressed tail; positions rebased by lo.
            lo = visible(start, end)
            bias = None if block_bias is None else block_bias[:, :, start:end]
            return _sink_attention_chunk(
                q_rows,
                kv_rows,
                bias,
                sinks_full,
                start - lo,
                end - lo,
                ctx.window,
                ctx.scaling,
                0.0,
                False,
            )

        (gq,), (gkv, gsinks) = _recompute_rows(
            ctx.chunk, full_seq, run, grad_out, [q], [kv, sinks], ctx.needs_input_grad[:3], spans
        )
        return gq, gkv, gsinks, None, None, None, None


def _sink_attention(q, kv, block_bias, sinks, window, scaling, dropout_p, training):
    """Query-chunked sink attention: scores are [H/cp, chunk, S] not [H/cp, S, S]; with grad, chunks
    are recomputed in backward (_ChunkedSinkAttention) for O(chunk * S) memory."""
    _refuse_dropout(dropout_p, training)
    full_seq = q.shape[2]
    chunk = _attn_chunk()
    if block_bias is not None and block_bias.requires_grad:
        raise RuntimeError("Unsloth: DeepSeek-V4 block bias is a mask and must not require grad.")
    if torch.is_grad_enabled() and full_seq > chunk:
        return _ChunkedSinkAttention.apply(q, kv, sinks, block_bias, window, scaling, chunk)
    outs = [
        _sink_attention_chunk(
            q[:, :, s : s + chunk],
            kv,
            None if block_bias is None else block_bias[:, :, s : s + chunk],
            sinks,
            s,
            full_seq,
            window,
            scaling,
            0.0,
            False,
        )
        for s in range(0, full_seq, chunk)
    ]
    return outs[0] if len(outs) == 1 else torch.cat(outs, dim = 1)


def _gather_position_ids(position_ids, group):
    pos_local = position_ids.contiguous()
    pos_list = [torch.empty_like(pos_local) for _ in range(dist.get_world_size(group))]
    dist.all_gather(pos_list, pos_local, group = group)
    return torch.cat(pos_list, dim = -1)


def _full_position_ids(position_ids, group):
    """Full-sequence positions for the compressor. The CP manager keeps the step's unsharded
    position_ids from before it shards the batch, so every compressor layer, and its gradient
    checkpoint recompute, reads them with no collective. Only the shapes, which every rank in the
    group shares, pick that route over an all-gather, so ranks never disagree on issuing one."""
    from ..context_parallel import get_cp_manager

    manager = get_cp_manager()
    full = getattr(manager, "full_position_ids", None)
    if (
        isinstance(full, torch.Tensor)
        and position_ids.ndim == 2
        and full.shape
        == (position_ids.shape[0], position_ids.shape[1] * dist.get_world_size(group))
        and full.dtype == position_ids.dtype
    ):
        return full.to(position_ids.device)
    return _gather_position_ids(position_ids, group)


@functools.lru_cache(maxsize = None)
def _compressor_takes_mask(forward_fn) -> bool:
    """transformers 5.26+ DeepseekV4Compressor.forward(hidden, q_residual, position_ids, attention_mask,
    cache) takes cumulative valid-token counts and returns a boolean block mask; older releases take
    (hidden, q_residual, position_ids, past_key_values, layer_idx) and return an additive block bias."""
    import inspect

    try:
        params = inspect.signature(forward_fn).parameters
    except (TypeError, ValueError):
        return False
    return "attention_mask" in params


def _v4_compress(compressor, full_hidden, full_q_res, full_pos_ids, layer_idx):
    """Compressed KV [B, 1, n_blocks, D] and additive block bias [B, 1, S_full, n_blocks] (or None)
    over the full sequence, as the single-rank model builds them with no cache and no padding."""
    if not _compressor_takes_mask(type(compressor).forward):
        return compressor(full_hidden, full_q_res, full_pos_ids, None, layer_idx)
    # Ulysses drops the attention mask (right padding only), so the counts are those
    # masking_utils.create_compression_mask builds for attention_mask = None: 0..S_full per row.
    batch, full_seq = full_hidden.shape[:2]
    counts = torch.arange(full_seq + 1, device = full_hidden.device).expand(batch, -1).contiguous()
    compressed_kv, block_mask = compressor(full_hidden, full_q_res, full_pos_ids, counts, None)
    block_bias = torch.zeros(block_mask.shape, dtype = compressed_kv.dtype, device = block_mask.device)
    block_bias = block_bias.masked_fill(~block_mask, float("-inf")).unsqueeze(1)
    return compressed_kv, block_bias


def ulysses_deepseek_v4_forward(
    module,
    hidden_states,
    position_embeddings = None,
    position_ids = None,
    attention_mask = None,
    past_key_values = None,
    *,
    group,
    **kwargs,
):
    """Training forward of a DeepSeek-V4 attention layer on a contiguous sequence shard."""
    cp = dist.get_world_size(group)
    if past_key_values is not None or kwargs.get("cache") is not None:
        raise RuntimeError("DeepSeek-V4 context parallel is the training path; cache is off.")
    if module.num_heads % cp != 0:
        raise RuntimeError(
            f"DeepSeek-V4 CP needs cp={cp} to divide attention heads {module.num_heads}."
        )

    apply_rotary_pos_emb = _apply_rotary_fn(module)
    rank = dist.get_rank(group)
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, module.head_dim)
    cos, sin = position_embeddings[module.rope_layer_type]

    q_residual = module.q_a_norm(module.q_a_proj(hidden_states))
    q = module.q_b_proj(q_residual).view(*hidden_shape).transpose(1, 2)
    q = module.q_b_norm(q)
    q = apply_rotary_pos_emb(q, cos, sin)

    kv = module.kv_norm(module.kv_proj(hidden_states)).view(*hidden_shape).transpose(1, 2)
    kv = apply_rotary_pos_emb(kv, cos, sin)

    # Scatter query heads across cp ranks and gather full sequence [B, H/cp, S_full, D].
    q = _AllToAll.apply(q, 1, 2, group)
    # Gather single-head KV [B, 1, S_full, D]; backward sums head-rank grads per token shard.
    kv = _gather_seq(kv, group, dim = 2)

    local_heads = q.shape[1]
    block_bias = None
    if module.compressor is not None:
        full_hidden = _gather_seq(hidden_states, group)
        full_q_res = _gather_seq(q_residual, group)
        full_pos_ids = _full_position_ids(position_ids, group)
        compressed_kv, block_bias = _v4_compress(
            module.compressor, full_hidden, full_q_res, full_pos_ids, module.layer_idx
        )
        kv = torch.cat([kv, compressed_kv], dim = 2)

    attn_output = _sink_attention(
        q,
        kv,
        block_bias,
        module.sinks[rank * local_heads : (rank + 1) * local_heads],
        module.sliding_window,
        module.scaling,
        0.0 if not module.training else module.attention_dropout,
        module.training,
    )

    # [B, S_full, H/cp, D] -> [B, S_local, H, D]
    attn_output = _AllToAll.apply(attn_output, 1, 2, group)
    attn_output = apply_rotary_pos_emb(attn_output.transpose(1, 2), cos, -sin).transpose(1, 2)

    grouped = attn_output.reshape(*input_shape, module.config.o_groups, -1)
    grouped = module.o_a_proj(grouped).flatten(2)
    output = module.o_b_proj(grouped)
    return output, None


_SHORT_POSITIONS_MAX = 1 << 16


def _position_dtype(full_seq):
    return torch.int16 if full_seq <= _SHORT_POSITIONS_MAX else torch.int32


def _all_gather_positions(local, group):
    """All-gather positions; int16 travels as bytes (gloo/NCCL lack int16 collectives) and comes back as uint16."""
    world = dist.get_world_size(group)
    if local.dtype != torch.int16:
        gathered = [torch.empty_like(local) for _ in range(world)]
        dist.all_gather(gathered, local.contiguous(), group = group)
        return torch.cat(gathered, dim = 1)
    send = local.contiguous().view(torch.uint8)
    gathered = [torch.empty_like(send) for _ in range(world)]
    dist.all_gather(gathered, send, group = group)
    batch, rows, k = local.shape
    out = torch.cat([part.view(batch, rows, 2 * k) for part in gathered], dim = 1)
    return out.view(torch.uint16)


@torch.no_grad()
def _v32_global_topk(indexer, hidden_states, q_resid, position_embeddings, group, module):
    """DSA indexer top-k for this rank's queries against the *full* key sequence, then gathered.

    Indexer keys are a single 128-d vector per token, so gathering them is cheap. Scores are
    ``[B, chunk, H_idx, S]`` in fp32, so queries are processed in chunks.
    Returns ``[B, S_full, topk]`` positions, uint16 up to 65,536 tokens else int32, identical on every rank.
    """
    cp = dist.get_world_size(group)
    rank = dist.get_rank(group)
    batch, local_seq, _ = hidden_states.shape
    cos, sin = position_embeddings
    rope = indexer.qk_rope_head_dim

    q = indexer.wq_b(q_resid).view(batch, local_seq, indexer.n_heads, indexer.head_dim)
    q_rot, q_pass = torch.split(q, [rope, indexer.head_dim - rope], dim = -1)
    k = indexer.k_norm(indexer.wk(hidden_states)).unsqueeze(2)
    k_rot, k_pass = torch.split(k, [rope, indexer.head_dim - rope], dim = -1)
    q_rot, k_rot = module.apply_rotary_pos_emb(q_rot, k_rot, cos, sin, unsqueeze_dim = 2)
    q = torch.cat([q_rot, q_pass], dim = -1)
    k = torch.cat([k_rot, k_pass], dim = -1).squeeze(2).contiguous()

    k_parts = [torch.empty_like(k) for _ in range(cp)]
    dist.all_gather(k_parts, k, group = group)
    k_full = torch.cat(k_parts, dim = 1)  # [B, S, D]
    full_seq = k_full.shape[1]

    weights = indexer.weights_proj(hidden_states.to(indexer.weights_proj.weight.dtype)).float()
    weights = weights * (indexer.n_heads**-0.5)
    k_t = k_full.transpose(-1, -2).float().unsqueeze(1)  # [B, 1, D, S]
    k_idx = torch.arange(full_seq, device = hidden_states.device)
    topk = min(indexer.index_topk, full_seq)
    # Invariant for the int16 wire format: every index is in [0, full_seq); the -1 fill comes later.
    position_dtype = _position_dtype(full_seq)
    chunk = max(1, _attn_chunk() // 4)
    q_start = rank * local_seq

    parts = []
    for s in range(0, local_seq, chunk):
        e = min(local_seq, s + chunk)
        scores = torch.matmul(q[:, s:e].float(), k_t) * indexer.softmax_scale  # [B, c, H, S]
        scores = F.relu(scores)
        index_scores = torch.matmul(weights[:, s:e].unsqueeze(-2), scores).squeeze(-2)  # [B, c, S]
        q_pos = torch.arange(q_start + s, q_start + e, device = hidden_states.device)
        causal = q_pos[:, None] >= k_idx[None, :]
        index_scores = index_scores.masked_fill(~causal.unsqueeze(0), float("-inf"))
        parts.append(index_scores.topk(topk, dim = -1).indices.to(position_dtype))
    local_topk = torch.cat(parts, dim = 1)
    del parts
    return _all_gather_positions(local_topk, group)


def _sparse_mla_chunk(q, k, v, topk, q_start, scaling, dropout_p, training):
    """Causal attention restricted to each query's indexer-selected keys. Returns [B, rows, H, Dv].
    Keys past the chunk's last query are never kept, so only [0, hi) is scored."""
    batch, _, rows, _ = q.shape
    hi = min(k.shape[2], q_start + rows)
    q_idx = torch.arange(q_start, q_start + rows, device = q.device)
    k_idx = torch.arange(hi, device = q.device)
    causal = q_idx[:, None] >= k_idx[None, :]
    # Indices >= hi (future keys the indexer filled in for short rows) land in a dropped column.
    selected = torch.zeros((batch, rows, hi + 1), dtype = torch.bool, device = q.device)
    selected.scatter_(-1, topk.long().clamp(max = hi), True)
    keep = (selected[..., :hi] & causal.unsqueeze(0)).unsqueeze(1)  # [B, 1, rows, hi]

    logits = torch.matmul(q, k[:, :, :hi].transpose(2, 3)) * scaling
    logits = logits.masked_fill(~keep, torch.finfo(logits.dtype).min)
    probs = F.softmax(logits, dim = -1, dtype = torch.float32).to(q.dtype)
    probs = F.dropout(probs, p = dropout_p, training = training)
    return torch.matmul(probs, v[:, :, :hi]).transpose(1, 2).contiguous()


class _ChunkedSparseMLA(torch.autograd.Function):
    """Indexer-masked MLA attention over query chunks, recomputed per chunk in backward."""

    @staticmethod
    @_custom_fwd
    def forward(ctx, q, k, v, topk, scaling, chunk):
        ctx.save_for_backward(q, k, v, topk)
        ctx.scaling, ctx.chunk = scaling, chunk
        full_seq = q.shape[2]
        with torch.no_grad():
            outs = [
                _sparse_mla_chunk(
                    q[:, :, s : s + chunk], k, v, topk[:, s : s + chunk], s, scaling, 0.0, False
                )
                for s in range(0, full_seq, chunk)
            ]
        return torch.cat(outs, dim = 1)

    @staticmethod
    @_custom_bwd
    def backward(ctx, grad_out):
        q, k, v, topk = ctx.saved_tensors

        def run(start, end, q_rows, k_full, v_full):
            return _sparse_mla_chunk(
                q_rows, k_full, v_full, topk[:, start:end], start, ctx.scaling, 0.0, False
            )

        (gq,), (gk, gv) = _recompute_rows(
            ctx.chunk, q.shape[2], run, grad_out, [q], [k, v], ctx.needs_input_grad[:3]
        )
        return gq, gk, gv, None, None, None


_ZOO_SPARSE_GQA = None


def _zoo_sparse_gqa():
    global _ZOO_SPARSE_GQA
    if os.environ.get("UNSLOTH_CP_SPARSE_MLA_KERNEL", "1") == "0":
        return None
    if _ZOO_SPARSE_GQA is None:
        try:
            from unsloth_zoo.sparse_attention import sparse_gqa_attn, sparse_gqa_fast_path
            _ZOO_SPARSE_GQA = (sparse_gqa_attn, sparse_gqa_fast_path)
        except Exception:
            _ZOO_SPARSE_GQA = False
    return _ZOO_SPARSE_GQA or None


def _kernel_device_ok(q):
    return q.is_cuda and q.dtype in (torch.float16, torch.bfloat16)


# (device, dtype, dk, dv) whose flex kernel failed: the chunked path from then on.
_SPARSE_MLA_KERNEL_FAILED = {}


def _kernel_indices(topk):
    """[B, S, K] positions -> signed int32 kernel indices, future fill-ins -1 (skipped); input is not mutated."""
    idx = topk.to(torch.int32, copy = True)
    q_pos = torch.arange(topk.shape[1], dtype = torch.int32, device = topk.device).view(1, -1, 1)
    return idx.masked_fill_(idx > q_pos, -1)


def _sparse_mla_kernel(q, k, v, topk, scaling):
    """Zoo sparse-kernel attention, or None when it does not apply (CPU, sm75: no faster than chunked)."""
    zoo = _zoo_sparse_gqa()
    if zoo is None or not _kernel_device_ok(q):
        return None
    if k.dtype != q.dtype or v.dtype != q.dtype:
        return None
    key = (str(q.device), q.dtype, q.shape[-1], v.shape[-1])
    if key in _SPARSE_MLA_KERNEL_FAILED:
        return None
    sparse_gqa_attn, sparse_gqa_fast_path = zoo
    if not sparse_gqa_fast_path(q, k, v):
        return None
    # Future fill-in keys become -1 (skipped); each row keeps a visible key, so no softmax row is empty.
    idx = _kernel_indices(topk)
    if os.environ.get("UNSLOTH_SPARSE_ATTN_BACKEND", "").strip():
        return sparse_gqa_attn(q, k, v, idx, scaling).contiguous()
    # MLA's dk + dv (192 + 128) has no [K | V] fold kernel, so flex is the only kernel. Unforced, a flex failure
    # would run the zoo's torch fold, which repeats the indices per head ([b * h, s, K]): far more memory than the
    # chunked path. Force flex and fall back to chunked on its failure instead.
    try:
        return sparse_gqa_attn(q, k, v, idx, scaling, backend = "flex").contiguous()
    except torch.OutOfMemoryError:
        raise
    except Exception as error:
        if q.is_cuda and torch.cuda.is_current_stream_capturing():
            raise
        _SPARSE_MLA_KERNEL_FAILED[key] = repr(error)[:500]
        print(
            f"Unsloth: DeepSeek-V3.2 sparse attention kernel failed, using the chunked path: {error}"
        )
        return None


def _sparse_mla_attention(q, k, v, topk, scaling, dropout_p, training):
    _refuse_dropout(dropout_p, training)
    out = _sparse_mla_kernel(q, k, v, topk, scaling)
    if out is not None:
        return out
    full_seq = q.shape[2]
    chunk = _attn_chunk()
    if torch.is_grad_enabled() and full_seq > chunk:
        return _ChunkedSparseMLA.apply(q, k, v, topk, scaling, chunk)
    outs = [
        _sparse_mla_chunk(
            q[:, :, s : s + chunk], k, v, topk[:, s : s + chunk], s, scaling, 0.0, False
        )
        for s in range(0, full_seq, chunk)
    ]
    return outs[0] if len(outs) == 1 else torch.cat(outs, dim = 1)


def ulysses_deepseek_v32_forward(
    module,
    hidden_states,
    position_embeddings = None,
    attention_mask = None,
    past_key_values = None,
    position_ids = None,
    *,
    group,
    **kwargs,
):
    """Training forward of DeepSeek-V3.2 MLA + DSA indexer on a contiguous sequence shard."""
    cp = dist.get_world_size(group)
    if past_key_values is not None or kwargs.get("cache") is not None:
        raise RuntimeError("DeepSeek-V3.2 context parallel is the training path; cache is off.")
    if module.num_heads % cp != 0:
        raise RuntimeError(
            f"DeepSeek-V3.2 CP needs cp={cp} to divide attention heads {module.num_heads}."
        )

    modeling = sys.modules[type(module).__module__]
    batch, local_seq = hidden_states.shape[:-1]
    cos, sin = position_embeddings

    q_resid = module.q_a_layernorm(module.q_a_proj(hidden_states))
    q_states = (
        module.q_b_proj(q_resid).view(batch, local_seq, -1, module.qk_head_dim).transpose(1, 2)
    )
    q_pass, q_rot = torch.split(
        q_states, [module.qk_nope_head_dim, module.qk_rope_head_dim], dim = -1
    )

    kv_pass, k_rot = torch.split(
        module.kv_a_proj_with_mqa(hidden_states),
        [module.kv_lora_rank, module.qk_rope_head_dim],
        dim = -1,
    )
    k_pass = module.kv_a_layernorm(kv_pass).view(batch, 1, local_seq, module.kv_lora_rank)
    k_rot = k_rot.view(batch, 1, local_seq, module.qk_rope_head_dim)
    q_rot, k_rot = modeling.apply_rotary_pos_emb_interleave(q_rot, k_rot, cos, sin)
    key_states, value_states = module.expand_kv(k_pass, k_rot)
    del kv_pass, k_pass, k_rot

    topk = _v32_global_topk(
        module.indexer, hidden_states, q_resid, position_embeddings, group, modeling
    )

    # Each local Q/K/V is dropped once exchanged; all-to-all saves nothing for backward.
    # [B, H, S_local, D] -> [B, H/cp, S_full, D]
    query_states = torch.cat((q_pass, q_rot), dim = -1)
    del q_states, q_pass, q_rot
    q = _AllToAll.apply(query_states, 1, 2, group)
    del query_states
    k = _AllToAll.apply(key_states, 1, 2, group)
    del key_states
    v = _AllToAll.apply(value_states, 1, 2, group)
    del value_states

    attn_output = _sparse_mla_attention(
        q,
        k,
        v,
        topk,
        module.scaling,
        0.0 if not module.training else module.attention_dropout,
        module.training,
    )
    # [B, S_full, H/cp, Dv] -> [B, S_local, H, Dv]
    attn_output = _AllToAll.apply(attn_output, 1, 2, group)
    attn_output = attn_output.reshape(batch, local_seq, -1).contiguous()
    return module.o_proj(attn_output), None


@torch.compiler.disable
def _run_eager(fn, *args, **kwargs):
    return fn(*args, **kwargs)


def wrap_deepseek_attention_forward(module, get_cp_manager) -> None:
    if getattr(module, "_unsloth_cp_orig_forward", None) is not None:
        return
    forward = module.forward
    name = type(module).__name__
    v4 = name == "DeepseekV4Attention"

    @functools.wraps(forward)
    def wrapped(*args, **kwargs):
        manager = get_cp_manager()
        if manager is None or manager.backend != "ulysses":
            return forward(*args, **kwargs)
        packed = kwargs.get("packed_seq_lengths")
        if packed is not None or getattr(manager, "packed_seq_lengths", None) is not None:
            raise NotImplementedError(
                f"Unsloth: Ulysses context parallelism does not support packing for {name}."
            )
        # Looked up per call (tests substitute it); eager even in the compiled region: traced
        # all_gather, sequence gather or indexer top-k crashed CP (SIGSEGV on L4, torch 2.8, 2.14).
        ulysses_forward = ulysses_deepseek_v4_forward if v4 else ulysses_deepseek_v32_forward
        return _run_eager(ulysses_forward, module, *args, group = manager.group, **kwargs)

    module._unsloth_cp_orig_forward = forward
    module.forward = wrapped
