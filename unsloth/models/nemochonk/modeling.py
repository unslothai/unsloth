# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

import contextvars
import os

import torch
import torch.nn.functional as F
from torch import nn
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_utils import PreTrainedModel

try:
    from transformers.generation import GenerationMixin
except Exception:  # pragma: no cover
    from transformers.generation.utils import GenerationMixin
from transformers.modeling_layers import GradientCheckpointingLayer

from ..deepseek_v41.indexer_score import indexer_row_ranges, indexer_score, lowest_index_topk
from ..deepseek_v41.modeling import fp32_linear, sequence_segments
from .._cache_kwarg import output_cache, pop_cache_kwarg
from .._host_inputs import _inputs_to_model_card
from .configuration import NemoChonkConfig
from .frozen_experts import frozen_experts
from .fused_steps import (
    fused,
    fused_relu2,
    gated_norm,
    mix_qkv,
    next_window,
    read_streams,
    write_streams,
)
from .static_cache import StaticStep, fresh, full_width, is_static, static_supported

__all__ = [
    "NemoChonkCache",
    "NemoChonkDecoderLayer",
    "NemoChonkForCausalLM",
    "NemoChonkModel",
    "NEMOCHONK_STATS",
]

NEMOCHONK_STATS = {
    "delta_kernel": 0,
    "delta_torch": 0,
    "experts_whole": 0,
    "experts_mxfp4": 0,
    "experts_packed": 0,
    "experts_grouped": 0,
    "experts_loop": 0,
    "sparse_topk": 0,
    "dense_attention": 0,
    "fused_steps": 0,
}


# Set by a layer. Not an argument: the experts' parallel wrappers refuse an extra one.
_FUSED = contextvars.ContextVar("nemochonk_fused_steps", default = False)

_ATTENTION_LORA = ("q_proj", "k_proj", "v_proj", "o_proj")


def _fused_generate():
    """A kept cache has no gradient, so only passes without one fuse their steps."""
    value = os.environ.get("UNSLOTH_NEMOCHONK_FUSED_GENERATE", "1").strip().lower()
    return not torch.is_grad_enabled() and value not in ("0", "false", "off", "no")


def _count(key):
    if not torch.compiler.is_compiling():
        NEMOCHONK_STATS[key] += 1


def _acc(x):
    return torch.float64 if x.dtype == torch.float64 else torch.float32


class NemoChonkRMSNorm(nn.Module):
    def __init__(
        self,
        dim,
        eps = 1e-5,
        groups = 1,
    ):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps, self.groups = eps, groups

    def forward(self, x):
        dtype, acc = x.dtype, _acc(x)
        x = x.to(acc)
        h = x.unflatten(-1, (self.groups, -1)) if self.groups > 1 else x
        h = h * torch.rsqrt(h.square().mean(-1, keepdim = True) + self.eps)
        return (self.weight.to(acc) * h.reshape(x.shape)).to(dtype)


class NemoChonkLayerNorm(nn.Module):
    def __init__(self, dim, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x):
        acc = _acc(x)
        return F.layer_norm(
            x.to(acc), (x.shape[-1],), self.weight.to(acc), self.bias.to(acc), self.eps
        ).to(x.dtype)


class NemoChonkStreamRead(nn.Module):
    def __init__(self, streams):
        super().__init__()
        self.read_logit = nn.Parameter(torch.zeros(streams))

    def forward(self, streams):
        acc = _acc(streams)
        weight = torch.sigmoid(self.read_logit.to(acc)).to(streams.dtype).to(acc)
        out = streams[:, :, 0].to(acc) * weight[0]
        for s in range(1, streams.shape[2]):
            out = out + streams[:, :, s].to(acc) * weight[s]
        return out.to(streams.dtype)


class NemoChonkStreamConnection(NemoChonkStreamRead):
    def __init__(self, streams, max_forget):
        super().__init__(streams)
        self.write_logit = nn.Parameter(torch.zeros(streams))
        self.retention_logit = nn.Parameter(torch.zeros(streams))
        self.max_forget = max_forget

    def write(self, streams, update):
        if _FUSED.get() and fused(streams, self.write_logit, self.retention_logit):
            return write_streams(
                streams, update, self.write_logit, self.retention_logit, self.max_forget
            )
        acc = _acc(streams)
        keep = 1.0 - self.max_forget * torch.sigmoid(-self.retention_logit.to(acc))
        gain = 2.0 * torch.sigmoid(self.write_logit.to(acc))
        out = streams.to(acc) * keep.view(1, 1, -1, 1)
        return (out + update.to(acc).unsqueeze(2) * gain.view(1, 1, -1, 1)).to(streams.dtype)


def clamped_relu2(x, scale):
    if _FUSED.get() and fused(x):
        return fused_relu2(x, scale)
    clamped = (scale * torch.tanh(x.to(_acc(x)) / scale)).to(x.dtype)
    rows = F.relu(clamped)
    # Not square(): pow runs in float32 under autocast, and float32 rows keep the experts off the fused kernels.
    return rows * rows


class NemoChonkMLP(nn.Module):
    def __init__(self, hidden_size, intermediate_size, clamp_scale):
        super().__init__()
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias = False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias = False)
        self.clamp_scale = clamp_scale

    def forward(self, x):
        return self.down_proj(clamped_relu2(self.up_proj(x), self.clamp_scale))


class NemoChonkCache:
    is_compileable = False
    visible = None

    def __init__(self, num_layers):
        self.layers_state = [None] * num_layers
        self.seen = 0

    def get_seq_length(self, layer_idx = 0):
        return self.seen

    def get_max_cache_shape(self):
        return None

    def reorder_cache(self, beam_idx):
        self.layers_state = [
            None
            if s is None
            else tuple(None if t is None else t.index_select(0, beam_idx.to(t.device)) for t in s)
            for s in self.layers_state
        ]


_CACHE_NAME = (
    "cache" if "cache" in BaseModelOutputWithPast.__dataclass_fields__ else "past_key_values"
)


def _own_cache(past_key_values, kwargs):
    cache = pop_cache_kwarg(kwargs, past_key_values)
    return cache if isinstance(cache, NemoChonkCache) or is_static(cache) else None


def _delta_backend(q):
    if q.device.type == "cuda" and os.environ.get("UNSLOTH_NEMOCHONK_DELTA_KERNEL", "1") != "0":
        if q.dtype == torch.bfloat16 and torch.cuda.get_device_capability(q.device)[0] >= 8:
            try:
                from fla.ops.gated_delta_rule import chunk_gated_delta_rule
                _count("delta_kernel")
                return chunk_gated_delta_rule
            except Exception:
                pass
    from unsloth_zoo.gdn_torch_chunk import torch_chunk_gated_delta_rule

    _count("delta_torch")
    return torch_chunk_gated_delta_rule


def _l2_normalize(x):
    y = x.to(_acc(x))
    return (y * torch.rsqrt(y.square().sum(-1, keepdim = True) + 1e-6)).to(x.dtype)


def delta_product(
    q,
    k,
    v,
    log_decay,
    beta,
    state = None,
    output_state = False,
):
    """Gated delta rule with r Householder updates per token: the state decays on a token's first step and is read after its last."""
    b, t, h, r, dk = k.shape
    k = _l2_normalize(k).transpose(2, 3).reshape(b, t * r, h, dk)
    v = v.transpose(2, 3).reshape(b, t * r, h, v.shape[-1])
    q = F.pad(_l2_normalize(q).unsqueeze(2), (0, 0, 0, 0, r - 1, 0)).reshape(b, t * r, h, dk)
    out, state = delta_updates(q, k, v, log_decay, beta, state, output_state)
    return out[:, r - 1 :: r], state


def delta_updates(
    q,
    k,
    v,
    log_decay,
    beta,
    state = None,
    output_state = False,
):
    """The rule over one row per update. `q` is zero but on a token's last row, the one to read."""
    b, t, h, r = beta.shape
    beta = beta.transpose(2, 3).reshape(b, t * r, h)
    g = F.pad(log_decay.unsqueeze(2), (0, 0, 0, r - 1)).reshape(b, t * r, h)
    return _delta_backend(q)(q, k, v, g, beta, initial_state = state, output_final_state = output_state)


class NemoChonkLinearAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.heads, self.dk, self.dv = (
            config.linear_num_heads,
            config.linear_key_head_dim,
            config.linear_value_head_dim,
        )
        self.updates, self.kernel = config.linear_num_householder, config.linear_conv_kernel
        self.lower_bound = config.linear_decay_lower_bound
        d, h, r = config.hidden_size, self.heads, self.updates
        self.q_proj = nn.Linear(d, h * self.dk, bias = False)
        self.k_proj = nn.Linear(d, h * r * self.dk, bias = False)
        self.v_proj = nn.Linear(d, h * r * self.dv, bias = False)
        self.output_gate = nn.Linear(d, h * self.dv, bias = False)
        self.o_proj = nn.Linear(h * self.dv, d, bias = False)
        self.decay_proj = nn.Linear(d, h, bias = False)
        self.beta_proj = nn.Linear(d, h * r, bias = False)
        self.qkv_conv = nn.Parameter(
            torch.zeros(h * self.dk + h * r * (self.dk + self.dv), self.kernel)
        )
        self.decay_log = nn.Parameter(torch.zeros(h))
        self.decay_bias = nn.Parameter(torch.zeros(h))
        self.o_norm = NemoChonkRMSNorm(h * self.dv, config.rms_norm_eps, groups = h)

    def _decay(self, x):
        acc = _acc(x)
        log_decay = -self.decay_log.to(acc).exp() * F.softplus(
            self.decay_proj(x).to(acc) + self.decay_bias.to(acc)
        )
        if self.lower_bound is not None:
            log_decay = log_decay.clamp_min(self.lower_bound)
        beta = self.beta_proj(x).to(acc).sigmoid()
        return log_decay, beta.view(*x.shape[:2], self.heads, self.updates)

    def forward(
        self,
        x,
        attention_mask = None,
        cache = None,
    ):
        b, t, _ = x.shape
        if attention_mask is not None:
            # zeroed padding rows add no input to the conv window or the state
            x = x * attention_mask[:, -t:, None].to(x.dtype)
        h, r = self.heads, self.updates
        q, k, v = self.q_proj(x), self.k_proj(x), self.v_proj(x)
        saved = cache.layers_state[self.layer_idx] if cache is not None else None
        if _FUSED.get() and fused(q, self.qkv_conv, self.o_norm.weight):
            window, state = (None, None) if saved is None else saved
            steps = mix_qkv(q, k, v, self.qkv_conv, (h, r, self.dk, self.dv), window)
            out, state = delta_updates(*steps, *self._decay(x), state, cache is not None)
            if cache is not None:
                window = next_window(q, k, v, window, self.kernel - 1)
                cache.layers_state[self.layer_idx] = (window, state)
            gate = self.output_gate(x)
            return self.o_proj(gated_norm(out, gate, self.o_norm.weight, self.o_norm.eps))
        qkv = torch.cat([q, k, v], dim = -1).transpose(1, 2)
        window = saved[0] if saved is not None else qkv.new_zeros(b, qkv.shape[1], self.kernel - 1)
        qkv = torch.cat([window.to(qkv.dtype), qkv], dim = -1)
        weight = self.qkv_conv.to(qkv.dtype).unsqueeze(1)
        mixed = F.silu(F.conv1d(qkv, weight, groups = qkv.shape[1])).transpose(1, 2)
        q, k, v = mixed.split([h * self.dk, h * r * self.dk, h * r * self.dv], dim = -1)
        log_decay, beta = self._decay(x)
        out, state = delta_product(
            q.reshape(b, t, h, self.dk),
            k.reshape(b, t, h, r, self.dk),
            v.reshape(b, t, h, r, self.dv),
            log_decay,
            beta,
            state = None if saved is None else saved[1],
            output_state = cache is not None,
        )
        if cache is not None:
            # A copy: a slice would keep the qkv of the whole prompt alive until the next token.
            cache.layers_state[self.layer_idx] = (qkv[..., 1 - self.kernel :].clone(), state)
        out = out.reshape(b, t, h * self.dv).to(x.dtype) * F.silu(self.output_gate(x))
        return self.o_proj(self.o_norm(out))


class NemoChonkIndexer(nn.Module):
    """Picks the keys each query attends to. Top-k has no gradient, so callers run it under no_grad."""

    def __init__(self, config):
        super().__init__()
        d, self.heads, self.dim = config.hidden_size, config.index_n_heads, config.index_head_dim
        self.topk = config.index_topk
        self.q_input_norm = NemoChonkLayerNorm(d, config.indexer_norm_eps)
        self.q_b_proj = nn.Linear(d, self.heads * self.dim, bias = False)
        self.index_k_proj = nn.Linear(d, self.dim, bias = False)
        self.k_norm = NemoChonkLayerNorm(self.dim, config.indexer_norm_eps)
        self.weights_proj = nn.Linear(d, self.heads, bias = False)

    def keys(self, x):
        return self.k_norm(self.index_k_proj(x))

    def queries(self, x):
        q = self.q_b_proj(self.q_input_norm(x)).view(*x.shape[:2], self.heads, self.dim)
        return q, self.weights_proj(x) * (self.heads * self.dim) ** -0.5

    def select(
        self,
        x,
        keys,
        key_mask = None,
    ):
        b, t, _ = x.shape
        n = keys.shape[1]
        q, weights = self.queries(x)
        k, offset, picked = min(self.topk, n), n - t, []
        for start, end in indexer_row_ranges(t, b * n, 1 << 27):
            score = indexer_score(q[:, start:end], keys, weights[:, start:end], 1, offset + start)
            if key_mask is not None:
                score = score.masked_fill(~key_mask[:, None, :], float("-inf"))
            index = lowest_index_topk(score, k)
            kept = score.gather(-1, index.clamp(max = n - 1)) > float("-inf")
            picked.append(torch.where(kept & (index < n), index, -1))
        return torch.cat(picked, dim = 1)


class NemoChonkSparseAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.heads, self.head_dim = config.num_attention_heads, config.head_dim
        d = config.hidden_size
        self.q_proj = nn.Linear(d, self.heads * self.head_dim, bias = False)
        self.k_proj = nn.Linear(d, self.head_dim, bias = False)
        self.v_proj = nn.Linear(d, self.head_dim, bias = False)
        self.o_proj = nn.Linear(self.heads * self.head_dim, d, bias = False)
        self.indexer = NemoChonkIndexer(config)

    def forward(
        self,
        x,
        attention_mask = None,
        cache = None,
    ):
        b, t, _ = x.shape
        q = self.q_proj(x).view(b, t, self.heads, self.head_dim)
        k, v = self.k_proj(x), self.v_proj(x)
        index_keys = None
        if cache is not None:
            with torch.no_grad():
                index_keys = self.indexer.keys(x)
            if cache.visible is not None:
                out = self._slots(x, q, cache, k, v, index_keys)
                return self.o_proj(out.reshape(b, t, self.heads * self.head_dim))
            saved = cache.layers_state[self.layer_idx]
            if saved is not None:
                k, v, index_keys = (
                    torch.cat([old, new], dim = 1) for old, new in zip(saved, (k, v, index_keys))
                )
            cache.layers_state[self.layer_idx] = (k, v, index_keys)
        n = k.shape[1]
        key_mask = attention_mask.bool() if attention_mask is not None else None
        if n > self.indexer.topk:
            _count("sparse_topk")
            with torch.no_grad():
                if index_keys is None:
                    index_keys = self.indexer.keys(x)
                picked = self.indexer.select(x, index_keys, key_mask)
            out = self._sparse(q, k, v, picked)
        else:
            _count("dense_attention")
            out = self._dense(q, k, v, key_mask)
        return self.o_proj(out.reshape(b, t, self.heads * self.head_dim))

    def _slots(self, x, q, cache, k, v, index_keys):
        """New tokens over a fixed-size cache; no host read, so a CUDA graph can hold the step."""
        k, v, index_keys = cache.append(self.layer_idx, k, v, index_keys)
        cache.visible = cache.visible.to(q.device)  # no-op unless a split model changes cards
        b, t, h, d = q.shape
        n, count, out = k.shape[1], self.indexer.topk, []
        if n <= count:
            _count("dense_attention")
            return self._attend(q, k.unsqueeze(1), v.unsqueeze(1), cache.visible[:, None])
        _count("sparse_topk")
        row = torch.arange(b, device = x.device).view(b, 1, 1)
        for start, end in indexer_row_ranges(t, b * max(n, count * d), 1 << 27):
            with torch.no_grad():
                query, weights = self.indexer.queries(x[:, start:end])
                # Offset n drops the causal mask; `visible` hides later slots.
                score = indexer_score(query, index_keys, weights, 1, n)
                score = score.masked_fill(~cache.visible[:, start:end], float("-inf"))
                picked = lowest_index_topk(score, count)
                seen = score.gather(-1, picked) > float("-inf")
            rows = q[:, start:end].reshape(b * (end - start), 1, h, d)
            keys, values = (y[row, picked].flatten(0, 1).unsqueeze(1) for y in (k, v))
            part = self._attend(rows, keys, values, seen.flatten(0, 1)[:, None, None])
            out.append(part.view(b, end - start, h, d))
        return torch.cat(out, dim = 1)

    def _attend(self, q, k, v, mask):
        size = (-1, q.shape[2], -1, -1)
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.expand(size), v.expand(size), attn_mask = mask
        )
        return out.transpose(1, 2)

    def _sparse(self, q, k, v, picked):
        from unsloth_zoo.sparse_attention import sparse_gqa_attn
        return sparse_gqa_attn(
            q.transpose(1, 2), k.unsqueeze(1), v.unsqueeze(1), picked, self.head_dim**-0.5
        ).to(q.dtype)

    def _dense(self, q, k, v, key_mask):
        b, t, h, d = q.shape
        n = k.shape[1]
        mask = None
        if key_mask is not None or n != t or t > 1:
            mask = torch.ones(t, n, dtype = torch.bool, device = q.device).tril(n - t)
            if key_mask is not None:
                mask = mask & key_mask[:, None, None, :]
                # A padding query sees itself, so no row is all masked (NaN).
                own = torch.eye(t, n, dtype = torch.bool, device = q.device).roll(n - t, 1)
                mask = mask | own
        out = F.scaled_dot_product_attention(
            q.transpose(1, 2),
            k.unsqueeze(1).expand(b, h, n, d),
            v.unsqueeze(1).expand(b, h, n, d),
            attn_mask = mask,
        )
        return out.transpose(1, 2)


class NemoChonkTopKRouter(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.top_k, self.scale = config.num_experts_per_tok, config.routed_scaling_factor
        self.bias_on_logits = config.router_bias_space == "logit"
        self.weight = nn.Parameter(torch.zeros(config.n_routed_experts, config.hidden_size))
        self.e_score_correction_bias = nn.Parameter(
            torch.zeros(config.n_routed_experts, dtype = torch.float32), requires_grad = False
        )

    def forward(self, x):
        logits = (
            F.linear(x, self.weight) if x.dtype == torch.float64 else fp32_linear(x, self.weight)
        )
        scores = logits.sigmoid()
        bias = self.e_score_correction_bias.to(logits.dtype)
        index = ((logits if self.bias_on_logits else scores) + bias).topk(self.top_k, dim = -1)[1]
        weights = scores.gather(1, index)
        return logits, weights / weights.sum(-1, keepdim = True) * self.scale, index


class NemoChonkExperts(nn.Module):
    """Routed experts as stacks. No gate: gate_up_proj keeps the name unsloth_zoo's expert LoRA looks for."""

    def __init__(self, config, layer_idx):
        super().__init__()
        E, H, I = config.n_routed_experts, config.moe_latent_size, config.moe_intermediate_size
        self.num_experts, self.hidden_dim, self.intermediate_dim = E, H, I
        self.clamp_scale = config.relu_clamp_scale
        packed = getattr(config, "unsloth_experts_format", None) == "mxfp4"
        # Stacks merged with a trained LoRA are plain tensors next to packed ones (convert.dense_expert_stacks).
        dense = getattr(config, "unsloth_dense_expert_stacks", None) or ()
        # Not zeros(): an offload plan builds the model on meta and only catches empty().
        for name, rows, cols in (("gate_up", I, H), ("down", H, I)):
            if not packed or f"model.layers.{layer_idx}.mlp.experts.{name}_proj" in dense:
                self.register_parameter(
                    f"{name}_proj", nn.Parameter(torch.empty(E, rows, cols).zero_())
                )
                continue
            for kind, shape in (
                ("blocks", (E, rows, cols // 32, 16)),
                ("scales", (E, rows, cols // 32)),
            ):
                raw = nn.Parameter(
                    torch.empty(shape, dtype = torch.uint8).zero_(), requires_grad = False
                )
                self.register_parameter(f"{name}_{kind}", raw)
        if packed:
            self._register_state_dict_hook(_packed_state_dict_hook)

    def finalize_packed(self):
        if not any(f"{name}_blocks" in self._parameters for name in ("gate_up", "down")):
            return self
        from unsloth_zoo.mxfp4_dequant import Mxfp4ExpertParam

        ready = []
        for name in ("gate_up", "down"):
            raw = [self._parameters.get(f"{name}_{kind}") for kind in ("blocks", "scales")]
            if any(p is None or p.is_meta for p in raw):
                continue
            ready.append((name, raw[0], raw[1]))
        # Validate and restore all disk-backed stacks before deleting any raw parameters.
        prepared = []
        block_swap_disk = None
        for name, blocks, scales in ready:
            blocks_ref = getattr(blocks, "_unsloth_disk", None)
            scales_ref = getattr(scales, "_unsloth_disk", None)
            scales_data = scales.data
            if blocks_ref is not None or scales_ref is not None:
                if block_swap_disk is None:
                    from unsloth_zoo import block_swap_disk as _block_swap_disk
                    block_swap_disk = _block_swap_disk
                if blocks_ref is not None:
                    blocks_ref = block_swap_disk.disk_ref(blocks)
                if scales_ref is not None:
                    scales_ref = block_swap_disk.disk_ref(scales)
                if scales_ref is not None:
                    raw_scales, _owner = block_swap_disk.read_bytes(
                        scales_ref.store, scales_ref.offset, scales_ref.nbytes
                    )
                    scales_data = (
                        raw_scales.clone().view(scales_ref.dtype).reshape(scales_ref.shape)
                    )
                    if scales.device != scales_data.device:
                        scales_data = scales_data.to(scales.device)
            prepared.append((name, blocks, blocks_ref, scales_data))
        for name, blocks, blocks_ref, scales_data in prepared:
            for kind in ("blocks", "scales"):
                del self._parameters[f"{name}_{kind}"]
            param = Mxfp4ExpertParam(
                blocks.data,
                mxfp4_scales = scales_data,
                mxfp4_transposed = False,
                mxfp4_dtype = torch.bfloat16,
            )
            if blocks_ref is not None:
                param._unsloth_disk = blocks_ref
                if block_swap_disk.disk_ref(param) is not blocks_ref:
                    raise RuntimeError(
                        "Unsloth: a NemoChonk MXFP4 expert weight spilled to disk at load was changed "
                        "by finalize_packed."
                    )
            if hasattr(blocks, "_is_hf_initialized"):
                param._is_hf_initialized = blocks._is_hf_initialized
            if getattr(blocks, "_unsloth_pp_placeholder", False):
                param._unsloth_pp_placeholder = True
            # PEFT sizes expert LoRAs from ds_shape, not the packed bytes.
            param.ds_shape = param._original_shape
            self.register_parameter(f"{name}_proj", param)
        _let_peft_read_packed_experts()
        return self

    def _linear(self, name, rows, counts, offsets, experts):
        param = getattr(self, f"{name}_proj")
        lora = _expert_lora(self, f"{name}_proj", rows, offsets, experts)
        inside = {}
        if getattr(param, "mxfp4_scales", None) is not None:
            from unsloth_zoo.mxfp4_stacked_experts import mxfp4_grouped_linear

            _count("experts_mxfp4")
            inside = _lora_inside(lora, rows)
            out = mxfp4_grouped_linear(rows, param, counts, **inside)
        elif getattr(param, "packed_format", None):
            from unsloth_zoo.packed_experts import packed_expert_grouped_linear

            _count("experts_packed")
            inside = _lora_inside(lora, rows)
            out = packed_expert_grouped_linear(rows, param, counts, True, **inside)
        elif rows.is_cuda and rows.dtype != torch.float64:
            # Not torch._grouped_mm: torch 2.8 raises on non-sm90 cards, and older torch lacks it.
            from unsloth_zoo.temporary_patches.moe_utils import native_moe_grouped_mm
            _count("experts_grouped")
            out = native_moe_grouped_mm(rows, param.to(rows.dtype).transpose(1, 2), offsets)
        else:
            _count("experts_loop")
            parts = torch.split(rows, counts.tolist())
            out = torch.cat([F.linear(p, w.to(p.dtype)) for p, w in zip(parts, param.unbind(0))])
        return out if lora is None or inside else out + lora

    def forward(self, x, top_k_index, weights):
        # offload_layers reads only the routed experts in generate: it finds their ids by this name.
        self.finalize_packed()
        whole = frozen_experts(self, x, top_k_index, weights)
        if whole is not None:
            _count("experts_whole")
            return whole
        tokens, top_k = top_k_index.shape
        flat = top_k_index.reshape(-1)
        order = torch.argsort(flat, stable = True)
        counts = torch.zeros(self.num_experts, dtype = torch.int64, device = flat.device)
        counts.scatter_add_(0, flat, torch.ones_like(flat))
        offsets = counts.cumsum(0, dtype = torch.int32)
        rows = x[order // top_k]
        writing = not torch.is_grad_enabled() and _checkpoint_frame() is None
        experts = flat[order] if writing else None
        hidden = self._linear("gate_up", rows, counts, offsets, experts)
        hidden = clamped_relu2(hidden, self.clamp_scale)
        out = self._linear("down", hidden, counts, offsets, experts)
        acc = _acc(x)
        scale = weights.reshape(-1)[order].to(acc).unsqueeze(-1)
        out = out.to(acc) * scale
        if not writing:
            final = torch.zeros(tokens, x.shape[-1], dtype = acc, device = x.device)
            return final.index_add(0, order // top_k, out).to(x.dtype)
        # index_add varies per run on a card, and a decode graph must repeat its eager step.
        from unsloth_zoo.temporary_patches.moe_utils import combine_permuted_moe_outputs

        return combine_permuted_moe_outputs(out, order, tokens, top_k, x.dtype)


def _let_peft_read_packed_experts():
    """The CPU loader runs no patches of unsloth_zoo, and PEFT alone refuses a LoRA on packed experts."""
    try:
        from peft.tuners.lora.layer import ParamWrapper
    except ImportError:
        return
    if hasattr(ParamWrapper.forward, "_unsloth_moe_peft_forward"):
        return
    from unsloth_zoo.temporary_patches.moe_utils import patch_param_wrapper_for_moe
    from unsloth_zoo.temporary_patches.mxfp4 import patch_peft_param_wrapper_mxfp4

    patch_param_wrapper_for_moe()
    patch_peft_param_wrapper_mxfp4()


def _packed_state_dict_hook(module, state_dict, prefix, local_metadata):
    for name in ("gate_up", "down"):
        param = module._parameters.get(f"{name}_proj")
        if getattr(param, "mxfp4_scales", None) is not None:
            state_dict.pop(f"{prefix}{name}_proj", None)
            state_dict[f"{prefix}{name}_blocks"] = param.data
            state_dict[f"{prefix}{name}_scales"] = param.mxfp4_scales
    return state_dict


def _lora_inside(lora, rows):
    """Packed kernels add the LoRA before they round, so that a small one is not lost. An older unsloth_zoo adds it after."""
    try:
        from unsloth_zoo.temporary_patches.moe_utils import _lora_joins_packed_base
    except ImportError:
        return {}
    return {"addend": lora} if lora is not None and _lora_joins_packed_base(rows) else {}


def _checkpoint_frame():
    """Not moe_utils._gc_moe_checkpoint_call: that needs a stored routing, which these experts never store."""
    if torch.compiler.is_compiling():
        return None
    from unsloth_zoo.gradient_checkpointing import _current_routing_frame

    return _current_routing_frame()


def _expert_lora(module, name, rows, offsets, experts):
    from unsloth_zoo.temporary_patches import moe_utils
    from unsloth_zoo.temporary_patches.moe_utils import _apply_lora_grouped_mm, take_moe_lora_stash

    lora = take_moe_lora_stash(module, name)
    if lora is None:
        return None
    by_rows = getattr(moe_utils, "_lora_by_routed_rows", None)
    if experts is not None and by_rows and by_rows(lora, len(rows), module, name):
        width = module.intermediate_dim if name == "gate_up_proj" else module.hidden_dim
        return lora.add_rows(rows.new_zeros(len(rows), width), rows, experts)
    first, second, scaling = lora[0].to(rows.dtype), lora[1].to(rows.dtype), lora[2]
    return _apply_lora_grouped_mm(rows, first, second, offsets, scaling).to(rows.dtype)


class NemoChonkMoE(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        d, latent = config.hidden_size, config.moe_latent_size
        self.shortcut_read = NemoChonkStreamRead(config.num_residual_streams)
        self.shortcut_norm = NemoChonkRMSNorm(d, config.rms_norm_eps)
        self.gate = NemoChonkTopKRouter(config)
        self.latent_down_proj = nn.Linear(d, latent, bias = False)
        self.experts = NemoChonkExperts(config, layer_idx)
        self.latent_norm = NemoChonkRMSNorm(latent, config.rms_norm_eps)
        self.latent_up_proj = nn.Linear(latent, d, bias = False)
        self.shared_experts = NemoChonkMLP(
            d, config.moe_intermediate_size * config.n_shared_experts, config.relu_clamp_scale
        )

    def shortcut(self, streams):
        return self.shortcut_norm(self.shortcut_read(streams))

    def forward(self, x, shortcut):
        flat = shortcut.reshape(-1, shortcut.shape[-1])
        _, weights, index = self.gate(flat)
        routed = self.experts(self.latent_down_proj(flat), index, weights)
        routed = self.latent_up_proj(self.latent_norm(routed)).view(x.shape)
        return self.shared_experts(x) + routed


def _pipeline_stage(module):
    ctx = getattr(module.__dict__.get("_unsloth_pp_stage"), "ctx", None)
    return ctx if ctx is not None and ctx.active else None


class NemoChonkDecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx):
        super().__init__()
        block = config.blocks[layer_idx]
        args = (config.num_residual_streams, config.residual_max_forget)
        mixer = NemoChonkLinearAttention if block[0] == "M" else NemoChonkSparseAttention
        self.self_attn = mixer(config, layer_idx)
        self.input_layernorm = NemoChonkRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attn_streams = NemoChonkStreamConnection(*args)
        self.is_moe = block.endswith("E")
        self.has_mlp = len(block) == 2
        if self.has_mlp:
            self.mlp = (
                NemoChonkMoE(config, layer_idx)
                if self.is_moe
                else NemoChonkMLP(
                    config.hidden_size, config.intermediate_size, config.relu_clamp_scale
                )
            )
            self.post_attention_layernorm = NemoChonkRMSNorm(
                config.hidden_size, config.rms_norm_eps
            )
            self.mlp_streams = NemoChonkStreamConnection(*args)

    def _stream_weights(self):
        parts = [self.attn_streams, self.input_layernorm]
        if self.has_mlp:
            parts += [self.mlp_streams, self.post_attention_layernorm]
        if self.is_moe:
            parts += [self.mlp.shortcut_read, self.mlp.shortcut_norm]
        return [p for part in parts for p in part.parameters()]

    def _attention(self, x, attention_mask, *cache):
        if not isinstance(attention_mask, tuple):
            return self.self_attn(x, attention_mask, *cache)
        # Token mixers would leak across packed documents, so they get per-document padded rows.
        valid, slots = attention_mask
        padded = x.new_zeros(valid.numel(), x.size(-1)).index_copy_(0, slots, x[0])
        y = self.self_attn(padded.view(*valid.shape, -1), valid)
        return y.flatten(0, 1).index_select(0, slots).unsqueeze(0)

    def _fused_forward(self, streams, attention_mask, cache):
        """The steps of forward, each read with its norm and each write as one kernel."""
        _count("fused_steps")
        reads = [(self.attn_streams.read_logit, self.input_layernorm.weight)]
        if self.is_moe:
            reads.append((self.mlp.shortcut_read.read_logit, self.mlp.shortcut_norm.weight))
        x, *shortcut, streams = read_streams(streams, reads, self.input_layernorm.eps)
        streams = self.attn_streams.write(streams, self._attention(x, attention_mask, cache))
        if self.has_mlp:
            reads = [(self.mlp_streams.read_logit, self.post_attention_layernorm.weight)]
            x, streams = read_streams(streams, reads, self.post_attention_layernorm.eps)
            streams = self.mlp_streams.write(streams, self.mlp(x, *shortcut))
        return streams

    def forward(
        self,
        hidden_states,
        attention_mask = None,
        cache = None,
        **kwargs,
    ):
        if torch.compiler.is_compiling():
            return self._forward(hidden_states, attention_mask, cache)
        token = _FUSED.set(cache is None or _fused_generate())
        try:
            return self._forward(hidden_states, attention_mask, cache)
        finally:
            _FUSED.reset(token)

    def _forward(self, streams, attention_mask, cache):
        if _FUSED.get() and fused(streams, *self._stream_weights()):
            return self._fused_forward(streams, attention_mask, cache)
        shortcut = self.mlp.shortcut(streams) if self.is_moe else None
        update = self._attention(
            self.input_layernorm(self.attn_streams(streams)), attention_mask, cache
        )
        streams = self.attn_streams.write(streams, update)
        if self.has_mlp:
            x = self.post_attention_layernorm(self.mlp_streams(streams))
            update = self.mlp(x, shortcut) if self.is_moe else self.mlp(x)
            streams = self.mlp_streams.write(streams, update)
        return streams


class NemoChonkPreTrainedModel(PreTrainedModel):
    config_class = NemoChonkConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["NemoChonkDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values", "cache"]
    _unsloth_packed_rows_per_document = True
    _supports_sdpa = True
    _supports_flash_attn = False
    _supports_flash_attn_2 = False
    _supports_flex_attn = False
    _supports_attention_backend = False
    _can_compile_fullgraph = False
    _supports_cache_class = False
    _supports_static_cache = static_supported()
    _keep_in_fp32_modules = ["e_score_correction_bias", "decay_log", "decay_bias"]
    _keep_in_fp32_modules_strict = ["e_score_correction_bias", "decay_log", "decay_bias"]

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        from .convert import dense_expert_stacks, ensure_converted

        names = ("cache_dir", "token", "revision", "local_files_only")
        hub = {k: kwargs[k] for k in names if k in kwargs}
        path = ensure_converted(pretrained_model_name_or_path, **hub)
        if path != pretrained_model_name_or_path:
            kwargs.pop("revision", None)
        elif path is not None:
            config = kwargs.get("config")
            if not isinstance(config, NemoChonkConfig):
                config = NemoChonkConfig.from_pretrained(path if config is None else config, **hub)
                kwargs["config"] = config
            if getattr(config, "unsloth_experts_format", None) is not None:
                config.unsloth_dense_expert_stacks = dense_expert_stacks(path, **hub)
        model = super().from_pretrained(path, *args, **kwargs)
        target = model[0] if isinstance(model, tuple) else model
        for module in target.modules():
            if callable(getattr(module, "finalize_packed", None)):
                module.finalize_packed()
        # Popped: a merged save must not name the untrained release as the base of its adapters.
        source = target.config.__dict__.pop("unsloth_source", None)
        if source:
            target.name_or_path = target.config._name_or_path = source
        return model

    def unsloth_refuse_merged_gguf(self):
        from . import raise_if_merging_nemochonk
        raise_if_merging_nemochonk(self, "gguf")

    def unsloth_frozen_experts_note(self, r):
        stacks = [
            getattr(param, "_original_shape", param.shape)
            for name, param in self.named_parameters()
            if name.endswith((".experts.gate_up_proj", ".experts.down_proj"))
        ]
        count = sum(int(r) * experts * (rows + columns) for experts, rows, columns in stacks)
        return (
            f"Unsloth: The {sum(shape[0] for shape in stacks) // 2:,} routed experts stay frozen. To train them too, pass "
            'target_parameters = ["mlp.experts.gate_up_proj", "mlp.experts.down_proj"] to get_peft_model: at rank '
            f"{r} that adds {count:,} LoRA parameters, about {count * 16 / 1e9:.1f} GB with gradients and AdamW "
            f"({count * 10 / 1e9:.1f} GB with adamw_8bit)."
        )

    @staticmethod
    def unsloth_lora_target_modules(
        target_modules,
        attention = True,
        mlp = True,
    ):
        if isinstance(target_modules, str) and target_modules != "all-linear":
            return target_modules
        if target_modules is None:
            wanted = [*_ATTENTION_LORA, "up_proj", "down_proj"]
        elif target_modules == "all-linear":
            wanted = [*_ATTENTION_LORA, "output_gate", "decay_proj", "beta_proj"]
            wanted += ["up_proj", "down_proj", "latent_down_proj", "latent_up_proj"]
        else:
            wanted = list(target_modules)
        out = []
        for name in wanted:
            is_mlp = str(name).endswith(("up_proj", "down_proj", "gate_proj"))
            if name == "gate_proj" or not (mlp if is_mlp else attention):
                continue
            bare = name in ("up_proj", "down_proj")
            qualified = (f"mlp.{name}", f"mlp.shared_experts.{name}") if bare else (name,)
            out.extend(n for n in qualified if n not in out)
        return out

    @classmethod
    def _supports_default_dynamic_cache(cls):
        return static_supported()

    def _prepare_cache_for_generation(self, generation_config, model_kwargs, *args, **kwargs):
        given = model_kwargs.get("cache", model_kwargs.get("past_key_values"))
        if given is None and generation_config.cache_implementation != "static":
            return  # the forward makes its own growing cache
        super()._prepare_cache_for_generation(generation_config, model_kwargs, *args, **kwargs)

    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean = 0.0, std = std)
        elif isinstance(module, (NemoChonkRMSNorm, NemoChonkLayerNorm)):
            nn.init.ones_(module.weight)
            if getattr(module, "bias", None) is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, NemoChonkStreamRead):
            nn.init.zeros_(module.read_logit)
            if isinstance(module, NemoChonkStreamConnection):
                nn.init.zeros_(module.write_logit)
                nn.init.constant_(module.retention_logit, 5.0)
        elif isinstance(module, NemoChonkLinearAttention):
            nn.init.normal_(module.qkv_conv, mean = 0.0, std = 0.5)
            nn.init.zeros_(module.decay_log)
            nn.init.constant_(module.decay_bias, -4.0)
        elif isinstance(module, NemoChonkTopKRouter):
            nn.init.normal_(module.weight, mean = 0.0, std = std)
            nn.init.zeros_(module.e_score_correction_bias)
        elif isinstance(module, NemoChonkExperts):
            for param in module.parameters(recurse = False):
                if param.is_floating_point() and not getattr(param, "_is_hf_initialized", False):
                    nn.init.normal_(param, mean = 0.0, std = std)


class NemoChonkModel(NemoChonkPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [NemoChonkDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.streams_read = NemoChonkStreamRead(config.num_residual_streams)
        self.norm = NemoChonkRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.gradient_checkpointing = False
        self.post_init()

    @staticmethod
    def _unsloth_pp_carry(config):
        return [((config.num_residual_streams, config.hidden_size), None)]

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def forward(
        self,
        input_ids = None,
        attention_mask = None,
        position_ids = None,
        past_key_values = None,
        inputs_embeds = None,
        use_cache = None,
        output_hidden_states = None,
        **kwargs,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        b, t, _ = inputs_embeds.shape
        if use_cache is None:
            use_cache = self.config.use_cache and not self.training
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            use_cache = False  # the recomputation would append to the cache again
        cache = _own_cache(past_key_values, kwargs) if use_cache else None
        if cache is None and position_ids is not None and t > 1:
            packed = position_ids if position_ids.dim() == 2 else position_ids.view(1, -1)
            # A 0 after a real token starts another packed document: each runs on its own row.
            restarts = packed[:, 1:] == 0
            if attention_mask is not None and attention_mask.dim() == 2:
                restarts = restarts & (attention_mask[:, 1:] != 0) & (attention_mask[:, :-1] != 0)
            if bool(restarts.any()):
                segments = sequence_segments(position_ids, attention_mask, b, t)
                if segments is not None:
                    return self._forward_documents(segments, inputs_embeds, output_hidden_states)
        if use_cache and cache is None:
            cache = NemoChonkCache(len(self.layers))
        compact = isinstance(attention_mask, tuple)  # from _forward_documents
        if attention_mask is not None and not compact and attention_mask.dim() != 2:
            raise ValueError("Unsloth: NemoChonk takes a 2-D attention mask.")
        step = StaticStep(cache, b, t, inputs_embeds.device) if is_static(cache) else None
        if step is not None and not step.fresh:
            attention_mask = step.look(attention_mask)
        elif attention_mask is not None and not compact and bool((attention_mask != 0).all()):
            attention_mask = None
        if step is not None and step.fresh:
            cache._unsloth_prompt_padded = attention_mask is not None
        streams = inputs_embeds.unsqueeze(2).expand(-1, -1, self.config.num_residual_streams, -1)
        states = [] if output_hidden_states else None
        for layer in self.layers:
            if states is not None:
                states.append(self.streams_read(streams))
            streams = layer(streams, attention_mask, cache if step is None else step)
        hidden = self.norm(self.streams_read(streams))
        if states is not None:
            states.append(hidden)
        if cache is not None and step is None:
            cache.seen += t
        return BaseModelOutputWithPast(
            last_hidden_state = hidden,
            hidden_states = None if states is None else tuple(states),
            **{_CACHE_NAME: cache},
        )

    def _forward_documents(
        self,
        segments,
        inputs_embeds,
        output_hidden_states = None,
    ):
        from unsloth.utils.packing import _ranks_run_collectives, relayout_groups, report_relayout

        b, t, d = inputs_embeds.shape
        flat = inputs_embeds.reshape(b * t, d)
        lengths = [length for _, _, length in segments]
        where, parts = [], []
        groups = relayout_groups(lengths, b * t)
        # Padded tokens even when compact: attention still holds them.
        report_relayout(self, lengths, groups)
        compact = (
            self.training
            and os.environ.get("UNSLOTH_NEMOCHONK_COMPACT", "1") != "0"
            and not _ranks_run_collectives()
        )
        for group in groups:
            index = torch.full(
                (len(group), max(lengths[g] for g in group)), -1, device = "cpu", dtype = torch.long
            )
            for j, g in enumerate(group):
                row, start, length = segments[g]
                index[j, :length] = torch.arange(
                    row * t + start, row * t + start + length, device = "cpu"
                )
            if compact and 8 * sum(lengths[g] for g in group) <= 7 * index.numel():
                slots = (index.view(-1) >= 0).nonzero().flatten()
                source = index.view(-1).index_select(0, slots).to(flat.device)
                layout = (index.to(flat.device) >= 0, slots.to(flat.device))
                out = self.forward(
                    inputs_embeds = flat.index_select(0, source)[None],
                    attention_mask = layout,
                    use_cache = False,
                    output_hidden_states = output_hidden_states,
                )
                where.append(source)
                parts.append([x[0] for x in (out.last_hidden_state, *(out.hidden_states or ()))])
                continue
            index = index.to(flat.device)
            valid = index >= 0
            out = self.forward(
                inputs_embeds = flat[index.clamp(min = 0)],
                attention_mask = valid.long(),
                use_cache = False,
                output_hidden_states = output_hidden_states,
            )
            where.append(index[valid])
            parts.append([x[valid] for x in (out.last_hidden_state, *(out.hidden_states or ()))])
        where = (torch.cat(where),)
        full = [
            x.new_zeros(b * t, d).index_put(where, x).view(b, t, d)
            for x in map(torch.cat, zip(*parts))
        ]
        return BaseModelOutputWithPast(
            last_hidden_state = full[0], hidden_states = tuple(full[1:]) or None
        )


class NemoChonkForCausalLM(NemoChonkPreTrainedModel, GenerationMixin):
    _tied_weights_keys = []

    __UNSLOTH_SUPPORTS_RETURN_HIDDEN_STATES__ = True

    def __init__(self, config):
        super().__init__(config)
        self.model = NemoChonkModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias = False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = value

    def get_decoder(self):
        return self.model

    def forward(
        self,
        input_ids = None,
        attention_mask = None,
        position_ids = None,
        past_key_values = None,
        inputs_embeds = None,
        labels = None,
        use_cache = None,
        output_hidden_states = None,
        logits_to_keep = 0,
        **kwargs,
    ):
        if any(kwargs.get(name) is not None for name in ("pixel_values", "image_sizes", "images")):
            raise NotImplementedError(
                "Unsloth: NemoChonk is text only here: its vision tower is not loaded, so images would be ignored. "
                "Remove the images from the batch."
            )
        kwargs.pop("num_logits_to_keep", None)
        kwargs.pop("cache_position", None)
        kwargs.pop("return_dict", None)
        out = self.model(
            input_ids = input_ids,
            attention_mask = attention_mask,
            position_ids = position_ids,
            past_key_values = _own_cache(past_key_values, kwargs),
            inputs_embeds = inputs_embeds,
            use_cache = False if labels is not None and use_cache is None else use_cache,
            output_hidden_states = output_hidden_states,
        )
        hidden = out.last_hidden_state
        stage = _pipeline_stage(self) if labels is not None else None
        if stage is not None:
            from unsloth.models.pp_native import PP_FUSED_CE_STATS, _fused_stage_loss

            loss = _fused_stage_loss(
                self, hidden, labels, kwargs.get("num_items_in_batch"), stage.loss_scaler
            )
            if loss is not None:
                return CausalLMOutputWithPast(loss = loss)
            PP_FUSED_CE_STATS["own"] += 1
        if labels is None:
            if isinstance(logits_to_keep, int):
                hidden = hidden[:, -logits_to_keep:] if logits_to_keep > 0 else hidden
            else:
                hidden = hidden[:, logits_to_keep]
            if os.environ.get("UNSLOTH_RETURN_HIDDEN_STATES", "0") == "1":
                return CausalLMOutputWithPast(
                    loss = None,
                    logits = hidden,
                    hidden_states = out.hidden_states,
                    **{_CACHE_NAME: output_cache(out)},
                )
        logits = self.lm_head(hidden)
        loss = None
        if labels is not None:
            loss = self.loss_function(
                logits = logits, labels = labels, vocab_size = self.vocab_size, **kwargs
            )
        return CausalLMOutputWithPast(
            loss = loss,
            logits = logits,
            hidden_states = out.hidden_states,
            **{_CACHE_NAME: output_cache(out)},
        )

    def prepare_inputs_for_generation(
        self,
        input_ids,
        past_key_values = None,
        attention_mask = None,
        inputs_embeds = None,
        cache = None,  # generate() only passes names found in this signature
        **kwargs,
    ):
        input_ids, attention_mask, inputs_embeds = _inputs_to_model_card(
            self, input_ids, attention_mask, inputs_embeds
        )
        cache = _own_cache(cache if past_key_values is None else past_key_values, kwargs)
        if is_static(cache):
            seen = 0
            if not fresh(cache):
                # Its own count is on the card; generate says how many tokens are new.
                count = kwargs.get("next_sequence_length")
                seen = int(cache.get_seq_length()) if count is None else input_ids.shape[1] - count
                attention_mask = full_width(cache, attention_mask)
                inputs_embeds = None  # the prompt is in the cache, also when seen is 0
        else:
            seen = cache.get_seq_length() if cache is not None else 0
        # After an inputs_embeds prompt, input_ids holds only the generated tokens.
        new = input_ids[:, seen if input_ids.shape[1] > seen else -1 :]
        # A copy: a slice keeps the stride of all tokens so far, which differs between steps.
        inputs = {"input_ids": new.clone(memory_format = torch.contiguous_format)}
        if inputs_embeds is not None and seen == 0:
            inputs = {"inputs_embeds": inputs_embeds}
        return {
            **inputs,
            _CACHE_NAME: cache,
            "attention_mask": attention_mask,
            "use_cache": kwargs.get("use_cache", True),
            "logits_to_keep": 1,
        }
