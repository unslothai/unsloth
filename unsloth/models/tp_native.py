# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Tensor parallelism (column / row sharding of attention and MLP) for any dense decoder, on DTensor.

    model = FastLanguageModel.get_peft_model(model, ...)  # LoRA first: same init as 1 GPU
    apply_tensor_parallel(model, init_device_mesh("cuda", (tp,), mesh_dim_names = ("tp",))["tp"])

LoRA / QLoRA or full finetuning (trainable base weights as Shard DTensors) on dense decoders; QAT with
weight-only fake quantization whose scales stay inside a shard (models/tp_native._check_qat).
Custom loop (torchrun --nproc_per_node tp):

    params = [p for p in model.parameters() if p.requires_grad]  # DTensors (keep plain ones in their own group)
    optimizer = torch.optim.AdamW(params, lr = 2e-4)
    loss = model(input_ids = ids, labels = ids).loss  # same batch on every tp rank
    loss.backward()
    tp_clip_grad_norm_(params, 1.0)
    optimizer.step(); optimizer.zero_grad()
    save_tp_adapter(model, "out")  # collective: the standard 1-GPU PEFT adapter, written by rank 0

Sharded loading (16-bit safetensors checkpoints): each rank reads only its slices of the attention / MLP
projections, so the load-time peak per rank is the replicated parts plus 1 / tp of the rest:

    model, tokenizer = load_tensor_parallel("unsloth/Qwen3-8B", mesh["tp"], dtype = torch.float16)
    # = with sharded_loading(mesh["tp"]): FastLanguageModel.from_pretrained(..., load_in_4bit = False)
    model = FastLanguageModel.get_peft_model(model, ...)  # full-size LoRA, same init as 1 GPU
    apply_tensor_parallel(model, mesh["tp"])  # required before the first forward

Data parallel x tensor parallel (native FSDP2 over the dp dimension, torch 2.7+): every tp rank of a dp replica
reads the same batch, dp replicas read different ones:

    mesh = init_device_mesh("cuda", (dp, tp), mesh_dim_names = ("dp", "tp"))
    apply_tensor_parallel(model, mesh["tp"])
    shard_model(model, FSDP2Config(mesh = mesh["dp"]))  # frozen tp shards replicated over dp, LoRA sharded
    ... tp_clip_grad_norm_(params, 1.0) (or native_clip_grad_norm_); save_tp_adapter(model, "out")

The HF / TRL Trainer trains a tensor parallel model (tp only, or dp x tp after shard_model above): no DDP over
the tp ranks, batches sharded over dp only, tp-aware clipping and float16 scaler. Trainer checkpoints are per
rank (unsloth_tp/rank*.pt: local shards of the trainable weights and optimizer state, resumed on the same
layout) next to the 1-GPU adapter; bitsandbytes Adam / AdamW step the local shards; evaluate / predict gather over dp only;
trainer.save_model() writes the 1-GPU adapter (full finetuning: the whole 1-GPU model, gathered to rank 0).

Unmodified scripts: UNSLOTH_TP_SIZE=k torchrun ... applies all of the above from the environment
(models/tp_env.py), with UNSLOTH_FSDP2=1 (native FSDP2) or DDP-style gradient averaging for the dp dimension.
"""

from __future__ import annotations

import ast
import contextlib
import contextvars
import copy
import dataclasses
import functools
import inspect
import math
import re
import textwrap
import types
import weakref
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _resume_torch_load(path, **kwargs):
    from ..import_fixes import refuse_pickle_checkpoint_on_old_torch
    refuse_pickle_checkpoint_on_old_torch(path)
    return torch.load(path, weights_only = True, **kwargs)


def _load_portable_optimizer(
    model,
    optimizer,
    checkpoint,
    *,
    trainer = None,
):
    """Reshards the 1-GPU optimizer.pt into this rank's optimizer, read memory-mapped (an eager read costs
    ranks x file size of host RAM). Host-resident state is copied out of the mapping after: a later save
    rewrites the file, and Windows refuses to replace a mapped one."""
    import os

    from .fsdp2_native import _inner_optimizer, _load_full_optimizer_state
    from .portable_resume import PORTABLE_OPTIMIZER, portable_load_optimizer

    state = _load_full_optimizer_state(os.path.join(checkpoint, PORTABLE_OPTIMIZER))
    read = _storage_spans(state)
    try:
        inner = _inner_optimizer(optimizer)
        if trainer is not None and getattr(inner, "_embedding_numels", ()):
            from .portable_resume import _is_named, _remap_embedding_bits
            from ..optimizers.adamw_4bit import AdamW4bitFromTrainer
            if isinstance(inner, AdamW4bitFromTrainer) and not _is_named(state):
                state = _remap_embedding_bits(trainer, inner, state, portable = True)
        portable_load_optimizer(model, optimizer, state)
    finally:
        del state
        _copy_out_of(_inner_optimizer(optimizer), read)


def _storage_spans(obj):
    """(start, end) addresses of every CPU tensor storage in a nested dict / list / tuple."""
    from ._async_checkpoint import _inner_tensors

    spans, stack = set(), [obj]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
        elif torch.is_tensor(item) and item.device.type == "cpu":
            parts = _inner_tensors(item)
            if parts is not None:
                stack.extend(parts[0].values())
                continue
            storage = item.untyped_storage()
            if storage.nbytes():
                spans.add((storage.data_ptr(), storage.data_ptr() + storage.nbytes()))
    return sorted(spans)


def _copy_out_of(optimizer, spans):
    """Copies in place every optimizer state tensor still inside `spans`; the tensor objects are kept, an
    offloader may hold them."""
    import bisect
    from ._async_checkpoint import _inner_tensors

    if not spans:
        return
    starts = [s for s, _ in spans]

    def copy_out(t):
        local = t._local_tensor if _is_dtensor(t) else t
        if not torch.is_tensor(local) or local.device.type != "cpu":
            return
        parts = _inner_tensors(local)
        if parts is not None:
            for part in parts[0].values():
                copy_out(part)
            return
        ptr = local.untyped_storage().data_ptr()
        i = bisect.bisect_right(starts, ptr) - 1
        if i >= 0 and ptr < spans[i][1]:
            with torch.no_grad():
                local.set_(local.clone())

    for entry in list(optimizer.state.values()):
        if not isinstance(entry, dict):
            continue
        for value in entry.values():
            for t in value if isinstance(value, (list, tuple)) else (value,):
                copy_out(t)


__all__ = [
    "TPConfig",
    "TPPlan",
    "apply_tensor_parallel",
    "check_tp_dp_composition",
    "derive_tp_plan",
    "is_tensor_parallel",
    "load_tensor_parallel",
    "sharded_loading",
    "shard_slice",
    "tp_clip_grad_norm_",
    "tp_full_state_dict",
    "tp_trainer_setup",
    "save_tp_adapter",
    "vocab_parallel_cross_entropy",
    "is_vocab_parallel_head",
]

_TP_FLAG = "_unsloth_tp"
_ACCELERATOR_TYPES = ("cuda", "xpu")
COLWISE = "colwise"
ROWWISE = "rowwise"
HEAD_NORM = "replicated_with_grad_allreduce"
ELEMENTWISE = "elementwise_replicated"  # scalar-parameter activations inside an MLP
# Attention child that reads only the block input and whose output every head uses alike (e.g.
# Qwen4Exp's QSA indexer): kept whole on every rank; trainable params get grads summed over tp.
INPUT_REPLICATED = "replicated_block_input"
# A key / value projection when num_key_value_heads < tp: kept whole on every rank (Replicate DTensors, 4-bit:
# the rows of this rank's key / value head), each rank computing the one key / value head its query heads use.
KV_REPLICATED = "kv_replicated"

# transformers TP styles (4.5x and 5.x names) -> what this module does with them.
_STYLES = {
    "colwise": COLWISE,
    "local_colwise": COLWISE,
    "colwise_rep": COLWISE,
    "colwise_gather_output": COLWISE,
    "unit_colwise": COLWISE,  # transformers 5.27+: whole heads, repeated over ranks when there are fewer
    "packed_colwise": COLWISE,
    "local_packed_colwise": COLWISE,
    "rowwise": ROWWISE,
    "local_rowwise": ROWWISE,
    "rowwise_rep": ROWWISE,
    "rowwise_split_input": ROWWISE,
    "replicated_with_grad_allreduce": HEAD_NORM,
}
# Outside the decoder regions (embeddings, lm_head, final norm): replicated in v1.
_REPLICATED_STYLES = {
    "embedding_rowwise",
    "embedding_colwise",  # transformers 5.22+ (Qwen4Exp PLE n-gram table): replicated like any embedding
    "gather",
    "sequence_parallel",
    "all_reduce",
    "replicate",
    "isolated",
}
_MOE_STYLES = {
    "grouped_gemm",
    "ep_router",
    "megamoe_router",
    "moe_tp_experts",
    "megamoe_experts",
    "moe_identity_expert",
    "packed_rowwise",
    "local_packed_rowwise",
}
_MLA_STYLES = {"mla_kv_a_proj"}

_ATTN_NAMES = ("self_attn", "attention", "attn", "self_attention")
# Gated DeltaNet linear attention (Qwen3-Next / Qwen3.5 / Qwen3.5-MoE / Qwen4Exp): per-head recurrent state, so it
# shards by heads like attention (_linear_attention_region). Any other layout under these names stays replicated.
_LINEAR_ATTN_NAMES = ("linear_attn",)
_GDN_SIZES = ("num_k_heads", "num_v_heads", "head_k_dim", "head_v_dim")
# The sizes a Gated DeltaNet forward reshapes / splits with: set to this rank's local values.
_GDN_LOCAL_ATTRS = ("num_k_heads", "num_v_heads", "key_dim", "value_dim", "conv_dim")
_GDN_HEAD_PARAMS = ("A_log", "dt_bias")  # [num_v_heads] each
# A forward reading the global head counts off the config would reshape to every head.
_GDN_GLOBAL_READS = re.compile(r"config\.linear_(num_key_heads|num_value_heads)\b")
_ATTN_INPUT_SIDE = ("indexer",)
_MLP_NAMES = ("mlp", "feed_forward", "ffn")
_Q, _K, _V = ("q_proj", "query"), ("k_proj", "key"), ("v_proj", "value")
_FUSED_QKV = ("qkv_proj",)  # [q, k, v] along the output dim (Phi3)
_ATTN_ROW = ("o_proj", "out_proj", "dense")
_MLP_COL = ("gate_proj", "up_proj", "w1", "w3", "fc1", "c_fc", "fc_in", "dense_h_to_4h")
_MLP_PACKED = ("gate_up_proj",)  # [gate, up] along the output dim
_MLP_ROW = ("down_proj", "w2", "fc2", "fc_out", "dense_4h_to_h", "c_proj")
_HEAD_NORMS = (
    "q_norm",
    "k_norm",
    "query_norm",
    "key_norm",
    "q_layernorm",
    "k_layernorm",
    "query_layernorm",
    "key_layernorm",
)
_MLA_NAMES = ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "kv_a_layernorm")
# Multi-head latent attention proper: per-head keys / values expanded from a shared latent (kv_b_proj).
_MLA_KV_NAMES = ("kv_a_proj_with_mqa", "kv_b_proj", "kv_a_layernorm")
# Latent-query MQA (DeepSeek-V4.1): query heads, sinks and whole o_a_proj groups shard; the single key / value
# head and everything else reads the block input, so it is replicated (gradients summed over tp).
_LATENT_MQA_REPLICATED = ("q_a_proj", "q_a_norm", "kv_proj", "kv_norm", "compressor", "indexer")
_LATENT_MQA_COL = ("q_b_proj", "o_a_proj")
_LATENT_MQA_ROW = ("o_b_proj",)
# Multi-head latent attention (DeepSeek-V2 / V3 and its descendants): queries and keys / values are expanded per head
# out of small latents, so the expansions and the output shard by heads and the latents are computed whole on every
# rank (their gradients are partial sums over the local heads, summed over tp).
_MLA_REPLICATED = (
    "q_a_proj",
    "q_a_layernorm",
    "q_a_norm",
    "kv_a_proj_with_mqa",
    "kv_a_layernorm",
    "kv_a_norm",
)
_MLA_COL = ("q_proj", "q_b_proj", "kv_b_proj")
_MLA_ROW = ("o_proj",)
_HEAD_PARAMS = (
    "sinks",
)  # per-head parameters owned by the attention module itself (shard with the heads)
# An attention forward reading these sizes off the config would reshape to the global head count.
_GLOBAL_HEAD_READS = re.compile(r"config\.(num_attention_heads|num_key_value_heads)\b")
_GLOBAL_WIDTH_READS = re.compile(
    r"(config|self)\.(hidden_size|embed_dim|all_head_size|n_embd|d_model|split_size)\b"
)
# MLP reductions over features (norm, softmax) see only 1/tp of the intermediate dimension.
_FEATURE_REDUCTIONS = re.compile(
    r"(?:\btorch\.|\bF\.|\bfunctional\.|\.)(mean|std|var|var_mean|std_mean|sum|nansum|prod|amax|amin|"
    r"argmax|argmin|topk|kthvalue|sort|argsort|softmax|log_softmax|logsumexp|cumsum|cumprod|norm|normalize|"
    r"layer_norm|rms_norm|group_norm)\s*\("
)
_GLOBAL_INTERMEDIATE_READS = re.compile(r"(config|self)\.(intermediate_size|ffn_dim|n_inner)\b")
# A fused qkv_proj is [q, k, v] blocks only when the forward slices it by the (local) head counts (Phi3).
_LOCAL_QKV_SLICE = re.compile(r"(num_key_value_heads|num_kv_heads)\s*\*\s*self\.head_dim")


@dataclasses.dataclass
class TPConfig:
    # {"layers.*.self_attn.q_proj": "colwise", ...}; None = the model's TP plan, else structural discovery.
    plan: Optional[dict] = None
    # Broadcast trainable parameters from tp rank 0 first (every rank must start from the same adapter).
    # False: the caller guarantees it, e.g. a loaded adapter or the same seed before get_peft_model on every
    # rank (random LoRA inits draw full-size factors, so per-rank seeds give per-rank factors).
    sync_trainable: bool = True
    # Host-serve a frozen untied input embedding >= this GPU fraction (0 = never); env UNSLOTH_TP_EMBED_ON_CPU forces.
    host_input_embedding: float = 0.15
    # Shard the untied lm_head by vocab rows and compute the loss vocab-parallel (env UNSLOTH_TP_VOCAB_PARALLEL=1
    # also turns it on): (tp - 1) / tp of the head per rank saved, and 1 / tp of its logits / matmuls per rank.
    vocab_parallel_head: bool = False
    # apply_expert_parallel splits the routed experts over ep x tp ranks: leave them whole.
    expert_parallel: int = 0


@dataclasses.dataclass
class _Proj:
    name: str
    module: nn.Module
    style: str  # COLWISE / ROWWISE / KV_REPLICATED
    parts: tuple  # output (colwise) part sizes; one part unless fused / packed
    from_plan: bool = False


@dataclasses.dataclass
class _Region:
    path: str
    module: nn.Module
    kind: str  # "attention" / "mlp"
    projs: list
    norms: list  # per-head norms inside the region: replicated, gradients summed over tp
    replicated: list = dataclasses.field(
        default_factory = list
    )  # INPUT_REPLICATED children, kept whole
    heads: int = 0
    kv_heads: int = 0
    head_dim: int = 0
    kv_replicated: bool = False  # num_key_value_heads < tp: k / v projections replicated
    kv_spread: bool = False  # num_key_value_heads not a multiple of tp: replicated, one key / value head per query head
    head_params: list = dataclasses.field(
        default_factory = list
    )  # names of per-head parameters of the region module itself (attention sinks): sharded by heads
    latent: bool = (
        False  # latent-query MQA (DeepSeek-V4.1): one replicated key / value head, grouped output
    )
    # (child module, parameter name, parts[, dim]) sharded on dim (default 0) outside projections
    # (Gated DeltaNet conv1d, Inkling 2 clip scales): DTensors, local slice in the region.
    child_params: list = dataclasses.field(default_factory = list)
    # (RMSNorm over every head's features, their number): computed from each rank's heads.
    wide_norms: list = dataclasses.field(default_factory = list)
    # Read whole per local head (Inkling 2 position bias): replicated, grads summed over tp.
    replicated_params: list = dataclasses.field(default_factory = list)
    # (child module, {attribute: local value}): sizes a child's forward reshapes with (tp_replica restores them).
    local_attrs: list = dataclasses.field(default_factory = list)
    # Tensor keyword inputs besides the first (Inkling 2's key_hidden_states / value_hidden_states): every one
    # feeds this rank's heads only, so each gets the copy-to-tp (gradient all-reduce) the first input gets.
    extra_inputs: tuple = ()


@dataclasses.dataclass
class TPPlan:
    tp_size: int
    regions: list
    source: str  # "user" / "transformers" / "structural"
    replicated_layers: int = (
        0  # decoder layers with no region (e.g. short convolutions): run replicated
    )
    # MoE blocks: routed experts sharded by index where exact (moe_sharded), else replicated with outputs averaged.
    moe_blocks: list = dataclasses.field(default_factory = list)
    moe_sharded: list = dataclasses.field(default_factory = list)
    expert_parallel: int = 0
    moe_expert_parallel: list = dataclasses.field(default_factory = list)

    @property
    def replicated_moe(self):
        return len(self.moe_blocks)

    @property
    def sharded_moe(self):
        return len(self.moe_sharded)

    def styles(self):
        """{projection path: style} (the plan in transformers form, local paths)."""
        return {f"{r.path}.{p.name}": p.style for r in self.regions for p in r.projs}


def _unwrap(model):
    inner = model
    if hasattr(inner, "get_base_model"):
        inner = inner.get_base_model()
    return inner


def _text_config(model):
    config = getattr(_unwrap(model), "config", None)
    if config is None:
        return None
    get = getattr(config, "get_text_config", None)
    return get() if callable(get) else config


def _hf_plan(model):
    inner = _unwrap(model)
    plan = {}
    text = _text_config(model)
    for source in (getattr(text, "base_model_tp_plan", None), getattr(inner, "_tp_plan", None)):
        if isinstance(source, dict):
            plan.update(source)
    return plan


def _pattern(key):
    return re.compile(r"(^|\.)" + re.escape(key).replace(r"\*", r"\d+") + r"$")


def _style_for(path, compiled):
    for key, regex, style in compiled:
        if regex.search(path):
            return key, style
    return None, None


def _weight(module):
    base = getattr(module, "_modules", {}).get("base_layer", module)
    params = getattr(base, "_parameters", {})
    if "weight" in params:
        return params["weight"], base
    if "weight_packed" in params and (
        getattr(type(base), "_unsloth_mxfp4_packed_linear", False) or _is_nvfp4_linear(base)
    ):
        # Packed MXFP4 / NVFP4 / GGUF blocks: `.weight` decodes the whole matrix (or hands out the packed codes
        # with a whole-matrix quant state). Tensor parallel reads only the logical shape and dtype here, so a meta
        # stand-in; the packed codes and their scales are sharded by _shard_packed4 / _shard_gguf.
        dtype = (
            getattr(base, "compute_dtype", None)
            or base.__dict__.get("_unsloth_nvfp4_dtype")
            or torch.get_default_dtype()
        )
        return torch.empty((base.out_features, base.in_features), dtype = dtype, device = "meta"), base
    return getattr(base, "weight", None), base


def _has_params(module):
    return next(module.parameters(), None) is not None


def _decoder_layers(model):
    """The ModuleList of decoder layers (len == text config num_hidden_layers)."""
    inner = _unwrap(model)
    decoder = inner
    get_decoder = getattr(inner, "get_decoder", None)
    if callable(get_decoder):
        try:
            decoder = get_decoder() or inner
        except Exception:
            decoder = inner
    text = _text_config(model)
    n = getattr(text, "num_hidden_layers", None)
    # A decoder-only use of an encoder-decoder config (BartForCausalLM): num_hidden_layers is the encoder's.
    counts = {n, getattr(text, "decoder_layers", None)} - {None}
    prefix = ""
    for name, module in inner.named_modules():
        if module is decoder:
            prefix = name
            break
    for name, module in decoder.named_modules():
        if (
            isinstance(module, nn.ModuleList)
            and len(module)
            and (n is None or len(module) in counts)
        ):
            path = ".".join(x for x in (prefix, name) if x)
            return path, module
    raise ValueError(
        "Unsloth: tensor parallelism found no decoder layer list "
        f"({type(inner).__name__}: no ModuleList of num_hidden_layers = {n} layers)."
    )


_ATTENTION_DROPOUT_KEYS = ("attention_dropout", "attn_pdrop")


def _attention_dropout(model):
    text = _text_config(model)
    for key in _ATTENTION_DROPOUT_KEYS:
        value = getattr(text, key, None)
        if isinstance(value, (int, float)) and value > 0:
            return key, value
    return None


def _refuse_dropout(model, layers):
    """Dropout runs on tensor parallel ranks with the masks one process draws (_TPDropoutMode); attention
    dropout inside a fused kernel (SDPA / flash attention) draws its own mask and cannot be split per head."""
    found = _attention_dropout(model)
    if found is None:
        return
    key, value = found
    implementation = getattr(_text_config(model), "_attn_implementation", None)
    if implementation not in (None, "eager"):
        raise ValueError(
            f"Unsloth: tensor parallelism supports attention dropout ({key} = {value}) with the eager attention "
            f"only: '{implementation}' draws the dropout mask inside a fused kernel, which cannot be split over "
            "the tp ranks' heads. Load with attn_implementation = 'eager', or set it to 0."
        )


def _region_dropout_p(module, model):
    """Whether a region can draw dropout in training (other than lora_dropout, which the projection handles)."""
    if (
        module.__dict__.get("_unsloth_tp_kind") == "attention"
        and _attention_dropout(model) is not None
    ):
        return True
    for name, sub in module.named_modules():
        if "lora_dropout" in name:
            continue
        if isinstance(sub, nn.modules.dropout._DropoutNd) and sub.p > 0:
            return True
        value = sub.__dict__.get("attention_dropout", sub.__dict__.get("dropout"))
        if isinstance(value, float) and value > 0:
            return True
    return False


def _is_moe_block(module):
    """A mixture-of-experts block (by structure: an `experts` child or an experts / sparse-MoE class)."""
    for name, sub in module.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        cls = type(sub).__name__
        if leaf == "experts" or "Experts" in cls or "SparseMoe" in cls or "MoE" in cls:
            return True
    return False


def _is_latent_mqa(module, text = None):
    """An attention module with a latent query and one key / value head (DeepSeek-V4.1), no MLA key / value
    expansion: tensor parallel by query heads and output groups."""
    names = set(module._modules)
    if not {"q_a_proj", "q_b_proj", "kv_proj"} <= names or names & set(_MLA_KV_NAMES):
        return False
    if text is not None and (getattr(text, "kv_lora_rank", None) or 0):
        return False
    kv_heads = getattr(text, "num_key_value_heads", 1) if text is not None else 1
    return kv_heads in (None, 1)


def _is_mla(module):
    """Multi-head latent attention: per-head keys / values expanded from one shared latent."""
    names = set(module._modules)
    return {"kv_a_proj_with_mqa", "kv_b_proj", "o_proj"} <= names


def _refuse_latent(layers, text):
    """Latent projections outside the two layouts tensor parallelism shards (_is_mla, _is_latent_mqa)."""
    known = [
        name + "."
        for name, module in layers.named_modules()
        if name.rsplit(".", 1)[-1] in _ATTN_NAMES
        and (_is_mla(module) or _is_latent_mqa(module, text))
    ]
    for name, _ in layers.named_modules():
        if name.rsplit(".", 1)[-1] in _MLA_NAMES and not any(name.startswith(p) for p in known):
            raise ValueError(
                f"Unsloth: tensor parallelism does not know this latent attention layout ({name}). Use native "
                "FSDP2 (UNSLOTH_FSDP2=1) instead."
            )


def _classify(
    region_path,
    name,
    child,
    kind,
    compiled,
    latent = False,
    mla = False,
):
    """(style, parts kind) for one child of an attention / MLP region, from the plan or its name."""
    if latent and name in _LATENT_MQA_REPLICATED:
        # Reads the block input (identical on every tp rank); its output feeds every local head alike.
        return INPUT_REPLICATED, None
    if mla:
        # By name, whatever the transformers plan says: it leaves out projections (or marks them replicated).
        if name in _MLA_COL:
            return COLWISE, None
        if name in _MLA_ROW:
            return ROWWISE, None
        if name in _MLA_REPLICATED + _ATTN_INPUT_SIDE:
            return INPUT_REPLICATED, None
        return None, None
    key, style = _style_for(f"{region_path}.{name}", compiled) if compiled else (None, None)
    if style is not None:
        if style in _MOE_STYLES:
            raise ValueError(
                f"Unsloth: tensor parallelism v1 does not support the MoE style '{style}' ({key})."
            )
        if style in _MLA_STYLES:
            raise ValueError(
                f"Unsloth: tensor parallelism v1 does not support the MLA style '{style}' ({key})."
            )
        if style in _REPLICATED_STYLES:
            raise ValueError(
                f"Unsloth: '{key}': '{style}' inside a decoder {kind} is not supported by tensor parallelism v1."
            )
        if style not in _STYLES:
            raise ValueError(f"Unsloth: unknown tensor parallel style '{style}' for '{key}'.")
        raw, style = style, _STYLES[style]
        # A fused qkv is [q, kv, kv] (GQA: unequal parts) whatever the plan calls it; "packed" means equal halves.
        if style == COLWISE and kind == "attention" and name in _FUSED_QKV:
            return COLWISE, "qkv:plan"
        if style == COLWISE and (raw.endswith("packed_colwise") or name in _MLP_PACKED):
            if kind == "attention":
                raise ValueError(
                    f"Unsloth: '{key}': '{raw}' on the attention projection '{name}' has no known layout "
                    "(tensor parallelism v1 knows fused qkv_proj); pass plan = {...} with 'colwise'."
                )
            return COLWISE, "packed:plan"
        return style, "plan"
    if kind == "attention":
        if latent and name in _LATENT_MQA_COL:
            return COLWISE, None
        if latent and name in _LATENT_MQA_ROW:
            return ROWWISE, None
        if name in _Q + _K + _V:
            return COLWISE, None
        if name in _FUSED_QKV:
            return COLWISE, "qkv"
        if name in _ATTN_ROW:
            return ROWWISE, None
        if name in _HEAD_NORMS:
            return HEAD_NORM, None
        if name in _ATTN_INPUT_SIDE:
            return INPUT_REPLICATED, None
    else:
        if name in _MLP_COL:
            return COLWISE, None
        if name in _MLP_PACKED:
            return COLWISE, "packed"
        if name in _MLP_ROW:
            return ROWWISE, None
        if _elementwise_scalars(child):
            return ELEMENTWISE, None
    return None, None


def _elementwise_scalars(module):
    """Scalar-only activation (Apertus xIELU) is elementwise: replicated, grads summed over tp."""
    if isinstance(module, nn.Linear) or "lora_A" in module._modules or list(module.children()):
        return False
    if any(p.numel() != 1 for p in module.parameters()):
        return False
    try:
        source = inspect.getsource(type(module))
    except (OSError, TypeError):
        return False
    return not _FEATURE_REDUCTIONS.search(_drop_init(source))


def _config_value(config, name):
    """config.<name>, or None when the config does not hold one global value: transformers' heterogeneous
    configs (Gemma 4) raise AmbiguousGlobalPerLayerAttributeError, not AttributeError, for a per-layer attribute."""
    try:
        return getattr(config, name, None)
    except Exception:
        return None


def _attention_sizes(module, projs, text):
    """(heads, kv_heads, head_dim) of one attention module, from its own projections."""
    heads_cfg = _config_value(text, "num_attention_heads")
    if _is_mla(module):  # one key / value head per query head, expanded from the latent
        return _mla_sizes(module, projs, heads_cfg)
    kv_cfg = _config_value(text, "num_key_value_heads") or heads_cfg
    head_dim = getattr(module, "head_dim", None)
    if not isinstance(head_dim, int):
        head_dim = _config_value(text, "head_dim") or (text.hidden_size // heads_cfg)
    by_name = {p.name: p for p in projs}
    q = next((by_name[n] for n in _Q if n in by_name), None)
    k = next((by_name[n] for n in _K if n in by_name), None)
    if q is not None and k is not None:
        heads = _logical_shape(*_weight(q.module))[0] // head_dim
        kv_heads = _logical_shape(*_weight(k.module))[0] // head_dim
        if heads_cfg and heads == 2 * heads_cfg and kv_heads == kv_cfg:
            # Gated attention (Qwen3-Next / Qwen3.5 / Qwen4Exp): q_proj emits [q, gate] per head, 2 * head_dim
            # contiguous per head, so a column split on head boundaries keeps both halves on the same rank.
            heads = heads_cfg
    else:
        heads, kv_heads = heads_cfg, kv_cfg
    return heads, kv_heads, head_dim


def _mla_sizes(module, projs, heads):
    """(heads, heads, query width of one head): every expansion must hold whole heads, contiguous per head."""
    widths = {}
    for proj in projs:
        out_features, in_features = _logical_shape(*_weight(proj.module))
        size = in_features if proj.style == ROWWISE else out_features
        if not heads or size % heads:
            raise ValueError(
                f"Unsloth: latent attention projection '{proj.name}' holds {size} features, not a multiple of "
                f"num_attention_heads = {heads}; tensor parallelism shards it by heads only."
            )
        widths[proj.name] = size // heads
    return heads, heads, widths.get("q_b_proj") or widths["q_proj"]


def _check_divisible(what, value, tp, path):
    if value % tp != 0:
        raise ValueError(
            f"Unsloth: tensor parallel size {tp} does not divide {what} = {value} ({path}). "
            f"Choose a tp size that divides it."
        )


def derive_tp_plan(
    model,
    tp_size,
    plan = None,
) -> TPPlan:
    """The regions to shard, validated for tp_size; ValueError for anything v1 cannot shard."""
    tp_size = int(tp_size)
    if tp_size < 1:
        raise ValueError(f"Unsloth: tensor parallel size must be >= 1, got {tp_size}.")
    user = bool(plan)
    plan = dict(plan) if plan else _hf_plan(model)
    # "local_params" marks the owner of a bare sharded parameter (attention sinks), which has its own entry.
    compiled = [(k, _pattern(k), v) for k, v in plan.items() if v != "local_params"]
    layers_path, layers = _decoder_layers(model)
    _refuse_latent(layers, _text_config(model))
    _refuse_dropout(model, layers)
    # MoE blocks run replicated, not sharded; an expert style inside a sharded region is refused in _classify.
    for key, _, style in compiled:
        if style not in (
            *_STYLES,
            *_REPLICATED_STYLES,
            *_MOE_STYLES,
            *_MLA_STYLES,
        ):
            raise ValueError(f"Unsloth: unknown tensor parallel style '{style}' for '{key}'.")
    text = _text_config(model)
    regions, replicated, seen, moe = [], 0, {}, []
    for index, layer in enumerate(layers):
        found = 0
        for child_name, child in layer.named_children():
            kind = (
                "attention"
                if child_name in _ATTN_NAMES
                else ("mlp" if child_name in _MLP_NAMES else None)
            )
            if not _has_params(child):
                continue
            if kind is None and child_name in _LINEAR_ATTN_NAMES and _gdn_layout(child):
                kind = "linear_attention"
            if kind not in ("attention", "linear_attention") and _is_moe_block(child):
                # Replicated: identical input and weights on every tp rank, so identical outputs and grads.
                if id(child) not in seen:
                    moe.append(child)
                seen[id(child)] = None
                found += kind is not None
                continue
            if kind is None:
                continue
            path = f"{layers_path}.{index}.{child_name}"
            found += 1
            if id(child) in seen:
                continue  # a block shared by several layers (Zamba2, ALBERT style): sharded once
            seen[id(child)] = path
            if kind == "linear_attention":
                regions.append(_linear_attention_region(path, child, compiled, user, tp_size))
                continue
            if kind == "attention" and _is_inkling2_attention(child):
                regions.append(_inkling2_attention_region(path, child, compiled, user, tp_size))
                continue
            regions.append(_region(path, child, kind, compiled, text, tp_size))
        # A pipeline parallel pass-through (a layer another stage owns) is not a replicated layer.
        replicated += found == 0 and "_pp_index" not in layer.__dict__
    if not regions:
        raise ValueError(
            "Unsloth: tensor parallelism found no attention / MLP modules to shard in the decoder layers."
        )
    _check_kv_shared_sources(regions)
    if user:
        source = "user"
    else:
        source = (
            "transformers" if any(p.from_plan for r in regions for p in r.projs) else "structural"
        )
    return TPPlan(
        tp_size = tp_size,
        regions = regions,
        source = source,
        replicated_layers = replicated,
        moe_blocks = moe,
    )


def _check_kv_shared_sources(regions):
    """A KV-shared attention reads the keys / values its source layer (the last earlier layer of its type that
    stores them) computed on this rank: both must hold the same local key / value heads."""
    sources = {}
    for region in regions:
        if (
            region.kind == "attention"
            and getattr(region.module, "store_full_length_kv", False) is True
        ):
            sources[getattr(region.module, "layer_type", None)] = region
    for region in regions:
        if (
            region.kind != "attention"
            or getattr(region.module, "is_kv_shared_layer", False) is not True
        ):
            continue
        source = sources.get(getattr(region.module, "layer_type", None))
        if source is None or (source.kv_heads, source.kv_replicated) != (
            region.kv_heads,
            region.kv_replicated,
        ):
            raise ValueError(
                f"Unsloth: tensor parallelism cannot shard the KV-shared attention '{region.path}': its source "
                f"layer {'is missing' if source is None else repr(source.path)} does not hold the same local key / "
                "value heads."
            )


def _region(path, module, kind, compiled, text, tp):
    projs, norms, replicated, head_params = [], [], [], []
    latent = kind == "attention" and _is_latent_mqa(module, text)
    mla = kind == "attention" and _is_mla(module)
    for name, param in module.named_parameters(recurse = False):
        key, style = _style_for(f"{path}.{name}", compiled) if compiled else (None, None)
        # By heads only when the plan says so, or for attention sinks (one per head: gpt-oss, MiMo-V2-Flash,
        # DeepSeek-V4.1): another direct parameter has no known layout and stays refused.
        per_head = kind == "attention" and (
            (style is not None and _STYLES.get(style) == COLWISE)
            or (style is None and name in _HEAD_PARAMS)
        )
        if per_head and param.ndim == 1:
            head_params.append(name)  # sizes checked once the head count is known
            continue
        raise ValueError(
            f"Unsloth: tensor parallelism cannot shard '{path}': it owns the parameter '{name}' directly "
            "(not inside a projection), which v1 has no rule for."
        )
    for name, child in module.named_children():
        if not _has_params(child):
            continue
        style, packing = _classify(path, name, child, kind, compiled, latent = latent, mla = mla)
        if style is None:
            raise ValueError(
                f"Unsloth: tensor parallelism has no rule for '{path}.{name}' ({type(child).__name__}); "
                "every module with parameters inside a sharded attention / MLP must be in the plan. Pass "
                "plan = {...} to apply_tensor_parallel."
            )
        if style in (HEAD_NORM, ELEMENTWISE):
            norms.append((name, child))
            continue
        if style == INPUT_REPLICATED:
            replicated.append((name, child))
            continue
        weight, _ = _weight(child)
        if weight is None or getattr(weight, "ndim", 0) != 2:
            raise ValueError(
                f"Unsloth: tensor parallelism expects a Linear at '{path}.{name}' "
                f"(got {type(child).__name__})."
            )
        from_plan = packing is not None and packing.endswith("plan")
        packing = packing.split(":")[0] if packing and packing != "plan" else None
        projs.append(_Proj(name, child, style, packing, from_plan))
    if not any(p.style == COLWISE for p in projs) or not any(p.style == ROWWISE for p in projs):
        raise ValueError(
            f"Unsloth: '{path}' needs column and row sharded projections for tensor parallelism; found "
            f"{[(p.name, p.style) for p in projs]}."
        )
    region = _Region(
        path,
        module,
        kind,
        projs,
        norms,
        replicated = replicated,
        head_params = head_params,
        latent = latent,
    )
    if kind == "attention":
        heads, kv_heads, head_dim = _attention_sizes(module, projs, text)
        region.heads, region.kv_heads, region.head_dim = heads, kv_heads, head_dim
        _check_divisible("num_attention_heads", heads, tp, path)
        if latent:
            _check_latent_mqa(region, path, tp)
        elif kv_heads < tp or kv_heads % tp:
            _replicate_kv_heads(region, path, tp)
        for name in head_params:
            numel = module._parameters[name].numel()
            if numel % heads or not numel:
                raise ValueError(
                    f"Unsloth: '{path}.{name}' has {numel} entries, not a multiple of the {heads} heads; tensor "
                    "parallelism v1 shards a module's own parameters by heads only."
                )
        for name, norm in list(norms):
            weight = norm._parameters.get("weight")
            numel = (
                weight.numel() if weight is not None else sum(p.numel() for p in norm.parameters())
            )
            wide = heads if "q" in name.split("_")[0] else kv_heads
            if numel == wide * head_dim and _is_rms_norm(norm) and not region.kv_replicated:
                # One norm over every head (OLMo 2 / 3, OLMoE, MiniMax-M2): its weight shards with the heads, its
                # mean square is summed over tp (_WideRMSNorm).
                norms.remove((name, norm))
                region.child_params.append((norm, "weight", (numel,)))
                region.wide_norms.append((norm, numel))
                continue
            if numel != head_dim:
                raise ValueError(
                    f"Unsloth: '{path}.{name}' normalizes {numel} features, not one head ({head_dim}): a norm "
                    "across all heads needs the full projection, which tensor parallelism v1 does not gather."
                )
        _check_attention_source(module, path)
    else:
        if any(not _elementwise_scalars(norm) for _, norm in norms):
            raise ValueError(f"Unsloth: unexpected per-head norm in MLP '{path}'.")
        _check_mlp_source(module, path)
    for proj in projs:
        weight, base = _weight(proj.module)
        out_features, in_features = _logical_shape(weight, base)
        if proj.style == KV_REPLICATED:
            proj.parts = (out_features,)
            continue
        if proj.style == ROWWISE:
            _check_divisible(f"{proj.name} in_features", in_features, tp, path)
            proj.parts = (out_features,)
            continue
        if proj.parts == "qkv":
            _check_fused_qkv_source(module, path, proj.name)
            q, kv = region.heads * region.head_dim, region.kv_heads * region.head_dim
            if q + 2 * kv != out_features:
                raise ValueError(
                    f"Unsloth: fused '{path}.{proj.name}' has {out_features} outputs, not q + 2 kv = "
                    f"{q + 2 * kv}; its layout is unknown to tensor parallelism v1."
                )
            proj.parts = (q, kv, kv)
        elif proj.parts == "grouped":
            proj.parts = (out_features,)
            _weight(proj.module)[1].__dict__["_unsloth_tp_grouped"] = True
        elif proj.parts == "packed":
            if out_features % 2:
                raise ValueError(f"Unsloth: packed '{path}.{proj.name}' has an odd output size.")
            proj.parts = (out_features // 2, out_features // 2)
        else:
            proj.parts = (out_features,)
        for size in proj.parts:
            what = "intermediate_size" if kind == "mlp" else f"{proj.name} out_features"
            _check_divisible(what, size, tp, path)
    return region


def _is_rms_norm(norm):
    """x * rsqrt(mean(x^2) + eps) * weight in float32, the RMSNorm every transformers model copies."""
    if set(norm._parameters) != {"weight"} or norm._modules:
        return False
    if type(getattr(norm, "variance_epsilon", None)) is not float:
        return False
    if not type(norm).__name__.endswith("RMSNorm"):
        return False
    forward = _unwrap_forward(norm.forward)
    for _ in range(4):
        try:
            source = " ".join(inspect.getsource(forward).split()).replace(" = ", "=")
        except (OSError, TypeError):
            return False
        if "pow(2).mean(-1, keepdim=True)" in source and "rsqrt" in source:
            return True
        # A fused kernel over the model's forward (unsloth_zoo) keeps that forward as `original`.
        names = getattr(getattr(forward, "__code__", None), "co_freevars", ())
        if "original" not in names:
            target = _delegate_target(forward, inspect.getsource(forward))
            if target is None:
                return False
            forward = _unwrap_forward(target)
            continue
        forward = _unwrap_forward(forward.__closure__[names.index("original")].cell_contents)
    return False


class _SumOverTP(torch.autograd.Function):
    """All-reduce forward and backward: a statistic every rank's heads feed and every rank's heads read."""

    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        return _all_reduce(x, group)

    @staticmethod
    def backward(ctx, grad):
        return _all_reduce(grad, ctx.group), None


def _wide_rms_norm_forward(self, hidden_states):
    """RMSNorm over all heads from this rank's heads: the mean square of the whole row, this rank's weights."""
    wide = self.__dict__["_unsloth_tp_wide_norm"]
    if wide["region"]().__dict__.get("_unsloth_tp_gathered"):
        return type(self).forward(self, hidden_states)  # tp_replica: whole rows, whole weight
    dtype = hidden_states.dtype
    hidden_states = hidden_states.to(torch.float32)
    total = _SumOverTP.apply(hidden_states.pow(2).sum(-1, keepdim = True), wide["group"])
    hidden_states = hidden_states * torch.rsqrt(total / wide["features"] + self.variance_epsilon)
    return (self.weight * hidden_states).to(dtype)


def _check_latent_mqa(region, path, tp):
    """Latent-query MQA: the single kv head is replicated; query heads split evenly and o_a_proj
    keeps whole groups per rank, matching its query heads since groups are consecutive heads."""
    by_name = {p.name: p for p in region.projs}
    q = by_name.get("q_b_proj")
    if q is None or _logical_shape(*_weight(q.module))[0] != region.heads * region.head_dim:
        raise ValueError(
            f"Unsloth: latent-query attention '{path}' needs q_b_proj with num_attention_heads * head_dim = "
            f"{region.heads * region.head_dim} outputs."
        )
    o_a = by_name.get("o_a_proj")
    if o_a is not None:
        groups = getattr(_weight(o_a.module)[1], "n_groups", None)
        if not isinstance(groups, int) or groups < 1:
            raise ValueError(f"Unsloth: '{path}.o_a_proj' is not a grouped linear (no n_groups).")
        _check_divisible("o_groups", groups, tp, path)
        if region.heads % groups:
            raise ValueError(
                f"Unsloth: '{path}': {region.heads} heads do not split into {groups} output groups."
            )
        o_a.parts = "grouped"
    region.kv_replicated = True


def _replicate_kv_heads(region, path, tp):
    """num_key_value_heads < tp: every rank keeps the key / value projections whole and computes the one key /
    value head its query heads read (rank r: head r // (tp / num_key_value_heads)). Their gradients are partial
    sums over tp (each rank backpropagates its own query heads only), reduced like any replicated factor.
    num_key_value_heads not a multiple of tp, and tp not a multiple of it ("spread"): a rank's query heads read
    several key / value heads unevenly, so it computes one key / value head per local query head (rows picked
    from the replicated projections, num_key_value_groups 1), exactly the heads the one-GPU repeat_kv gives."""
    kv_heads = region.kv_heads
    if kv_heads < 1 or region.heads % kv_heads:
        raise ValueError(
            f"Unsloth: num_attention_heads = {region.heads} is not a multiple of num_key_value_heads = "
            f"{kv_heads} ({path}); tensor parallelism does not know which key / value head a query head reads."
        )
    spread = tp % kv_heads != 0
    if spread:
        why = f"tensor parallel size {tp} does not divide num_key_value_heads = {kv_heads} ({path})"
        hint = "Use a tp size that divides it."
    else:
        why = f"tensor parallel size {tp} is larger than num_key_value_heads = {kv_heads} ({path})"
        hint = f"Use tp <= {kv_heads}."
    names = {p.name for p in region.projs}
    fused = names.intersection(_FUSED_QKV)
    if fused:
        raise ValueError(
            f"Unsloth: {why} and the key / value heads are fused into '{sorted(fused)[0]}'; replicating them "
            f"needs separate key / value projections. {hint}"
        )
    kv = [p for p in region.projs if p.name in _K + _V]
    if spread and not kv:
        raise ValueError(
            f"Unsloth: {why} and the layer has no key / value projections of its own (a KV-shared layer). {hint}"
        )
    region.kv_spread = spread
    if not kv and getattr(region.module, "is_kv_shared_layer", False) is True:
        # Gemma 4 / Gemma 3n KV-shared layer: no key / value projections, it reads the keys and values of an
        # earlier layer of its type, whose replicated projections give each rank the head its query heads read.
        region.kv_replicated = True
        return
    # Values computed from the keys (Gemma 4 attention_k_eq_v: v_proj = None, value_states = key_states).
    values_from_keys = any(
        n in region.module.__dict__ and region.module.__dict__[n] is None for n in _V
    ) or any(n in region.module._modules and region.module._modules[n] is None for n in _V)
    if not any(p.name in _K for p in kv) or not (any(p.name in _V for p in kv) or values_from_keys):
        raise ValueError(
            f"Unsloth: {why}, and no separate key and value projections ({_K + _V}) were found to replicate."
        )
    for proj in kv:
        proj.style = KV_REPLICATED
    region.kv_replicated = True


def _gdn_layout(module):
    """The input projection layout of a Gated DeltaNet tensor parallelism shards by heads, else None (the layer
    stays replicated): "split" (in_proj_qkv / _z / _b / _a: Qwen3.5, Qwen3.5-MoE, Qwen4Exp) or "grouped"
    (in_proj_qkvz / in_proj_ba interleaved per key head: Qwen3-Next)."""
    names = set(module._modules)
    if not all(type(getattr(module, n, None)) is int for n in _GDN_SIZES):
        return None
    if not {"conv1d", "norm", "out_proj"} <= names:
        return None
    if not all(isinstance(module._parameters.get(n), torch.Tensor) for n in _GDN_HEAD_PARAMS):
        return None
    if {"in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"} <= names:
        return "split"
    if {"in_proj_qkvz", "in_proj_ba"} <= names:
        return "grouped"
    return None


def _gdn_parts(module, layout):
    """({input projection: column parts}, conv1d channel parts). Each part is per head with the key heads first
    in every group, so the rank-th 1 / tp of each part is whole heads: rank r keeps key heads r * Hk / tp ..
    (r + 1) * Hk / tp - 1 and exactly the value heads that read them (value head j reads key head j // (Hv / Hk))."""
    k = module.num_k_heads * module.head_k_dim
    v = module.num_v_heads * module.head_v_dim
    # conv1d runs over [q, k, v] of every head (also after Qwen3-Next's regrouping).
    conv = (k, k, v)
    if layout == "split":
        heads = (module.num_v_heads,)
        return {
            "in_proj_qkv": conv,
            "in_proj_z": (v,),
            "in_proj_b": heads,
            "in_proj_a": heads,
        }, conv
    # [q,k,v,z] and [b,a] are contiguous per key head; 1/tp slices are whole key head groups.
    return {"in_proj_qkvz": (2 * k + 2 * v,), "in_proj_ba": (2 * module.num_v_heads,)}, conv


def _check_gdn_source(module, path):
    source = _region_source(module, path, "it uses this rank's head count")
    read = _GDN_GLOBAL_READS.search(source)
    if read:
        raise ValueError(
            f"Unsloth: the Gated DeltaNet forward of '{path}' ({type(module).__name__}) reshapes with "
            f"{read.group(0)}, the global head count; tensor parallelism needs it to follow the local heads."
        )


def _linear_attention_region(path, module, compiled, user, tp):
    """A Gated DeltaNet sharded by heads: the input projections (and conv1d channels, A_log, dt_bias) column
    parallel per head, out_proj row parallel, one all-reduce after it. The recurrent state is per value head,
    the gated norm per head (replicated), so each rank runs the fla / torch kernels on its local heads only."""
    layout = _gdn_layout(module)
    hk, hv = module.num_k_heads, module.num_v_heads
    if hk < 1 or hv % hk:
        raise ValueError(
            f"Unsloth: Gated DeltaNet '{path}' has {hv} value heads, not a multiple of its {hk} key heads; "
            "tensor parallelism cannot group them."
        )
    for what, value in (("linear_num_key_heads", hk), ("linear_num_value_heads", hv)):
        if value % tp:
            raise ValueError(
                f"Unsloth: tensor parallel size {tp} does not divide {what} = {value} ({path}): Gated DeltaNet "
                "linear attention layers shard by heads. Choose a tp size that divides it."
            )
    proj_parts, conv_parts = _gdn_parts(module, layout)
    for name, param in module.named_parameters(recurse = False):
        if name not in _GDN_HEAD_PARAMS or param.ndim != 1 or param.numel() != hv:
            raise ValueError(
                f"Unsloth: tensor parallelism cannot shard the Gated DeltaNet '{path}': its parameter '{name}' "
                f"{tuple(param.shape)} is not one of {_GDN_HEAD_PARAMS} with one entry per value head ({hv})."
            )
    projs, norms, child_params = [], [], []
    for name, child in module.named_children():
        if not _has_params(child):
            continue
        if name in proj_parts:
            style = COLWISE
        elif name == "out_proj":
            style = ROWWISE
        elif name == "norm":
            style = HEAD_NORM
        elif name == "conv1d":
            style = "conv"
        else:
            raise ValueError(
                f"Unsloth: tensor parallelism has no rule for '{path}.{name}' ({type(child).__name__}) inside a "
                "Gated DeltaNet."
            )
        key, planned = _style_for(f"{path}.{name}", compiled) if user and compiled else (None, None)
        if planned is not None and _STYLES.get(planned) != style:
            raise ValueError(
                f"Unsloth: '{key}': '{planned}' does not match how tensor parallelism shards a Gated DeltaNet "
                f"('{name}' is {style}: input projections column parallel by heads, out_proj row parallel)."
            )
        if style == HEAD_NORM:
            numel = sum(p.numel() for p in child.parameters())
            if numel != module.head_v_dim:
                raise ValueError(
                    f"Unsloth: '{path}.{name}' normalizes {numel} features, not one value head "
                    f"({module.head_v_dim}); tensor parallelism shards Gated DeltaNet by heads."
                )
            norms.append((name, child))
            continue
        if style == "conv":
            weight = child._parameters.get("weight")
            if (
                not isinstance(child, nn.Conv1d)
                or weight is None
                or list(child._modules)
                or tuple(weight.shape[:2]) != (sum(conv_parts), 1)
            ):
                raise ValueError(
                    f"Unsloth: tensor parallelism expects a depthwise nn.Conv1d over {sum(conv_parts)} channels at "
                    f"'{path}.{name}' (got {type(child).__name__}; LoRA on conv1d is not supported)."
                )
            child_params.append((child, "weight", conv_parts))
            if child._parameters.get("bias") is not None:
                child_params.append((child, "bias", conv_parts))
            continue
        weight, _ = _weight(child)
        if weight is None or getattr(weight, "ndim", 0) != 2:
            raise ValueError(
                f"Unsloth: tensor parallelism expects a Linear at '{path}.{name}' (got {type(child).__name__})."
            )
        out_features, in_features = _logical_shape(*_weight(child))
        if style == ROWWISE:
            if in_features != hv * module.head_v_dim:
                raise ValueError(
                    f"Unsloth: '{path}.{name}' reads {in_features} features, not num_v_heads * head_v_dim = "
                    f"{hv * module.head_v_dim}."
                )
            parts = (out_features,)
        else:
            parts = proj_parts[name]
            if out_features != sum(parts):
                raise ValueError(
                    f"Unsloth: Gated DeltaNet '{path}.{name}' has {out_features} outputs, not {sum(parts)}; its "
                    "head layout is unknown to tensor parallelism."
                )
        projs.append(_Proj(name, child, style, parts))
    missing = (set(proj_parts) | {"out_proj"}) - {p.name for p in projs}
    if missing or not child_params:
        raise ValueError(
            f"Unsloth: Gated DeltaNet '{path}' has no parameters in {sorted(missing) or ['conv1d']}; tensor "
            "parallelism cannot shard it by heads."
        )
    _check_gdn_source(module, path)
    return _Region(
        path,
        module,
        "linear_attention",
        projs,
        norms,
        heads = hv,
        kv_heads = hk,
        head_dim = module.head_v_dim,
        head_params = list(_GDN_HEAD_PARAMS),
        child_params = child_params,
    )


def _set_local_linear_heads(module, region, tp):
    """The sizes the Gated DeltaNet forward splits / reshapes with, local (tp_replica puts them back)."""
    module.__dict__["_unsloth_tp_saved_attrs"] = {
        name: module.__dict__.get(name, _MISSING) for name in _GDN_LOCAL_ATTRS
    }
    hk, hv = region.kv_heads // tp, region.heads // tp
    key_dim, value_dim = hk * module.head_k_dim, hv * module.head_v_dim
    local = {
        "num_k_heads": hk,
        "num_v_heads": hv,
        "key_dim": key_dim,
        "value_dim": value_dim,
        "conv_dim": 2 * key_dim + value_dim,
    }
    for name, value in local.items():
        if name in _GDN_SIZES or isinstance(module.__dict__.get(name), int):
            module.__dict__[name] = value
    module._unsloth_tp_heads = hv
    module._unsloth_tp_kv_heads = hk
    # Without causal_conv1d, transformers 4.57 - 5.16 call self.conv1d(mixed_qkv): the depthwise conv's channel
    # / group counts must be the local ones too (tp_replica puts them back with the whole weight).
    channels = local["conv_dim"]
    for owner, *_ in region.child_params:
        if isinstance(owner, nn.Conv1d) and "_unsloth_tp_saved_attrs" not in owner.__dict__:
            names = ("in_channels", "out_channels", "groups")
            owner.__dict__["_unsloth_tp_saved_attrs"] = {
                n: owner.__dict__.get(n, _MISSING) for n in names
            }
            for n in names:
                owner.__dict__[n] = channels


# Inkling 2 (Inkling-2-Small / Inkling-2-Mini) attention: every projection is a wrapper around its Linear.
_INKLING2_ATTENTION_CHILDREN = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "sink_proj",
    "relative_position_bias",
)


def _is_inkling2_attention(module):
    cls = type(module).__name__
    if not (cls.startswith("Inkling2") and cls.endswith("Attention")):
        return False
    children = module._modules
    return all(
        isinstance(children.get(n), nn.Module) for n in _INKLING2_ATTENTION_CHILDREN
    ) and all(
        isinstance(children[n]._modules.get("linear"), nn.Module)
        for n in ("q_proj", "k_proj", "v_proj", "o_proj")
    )


def _inkling2_attention_region(path, module, compiled, user, tp):
    """An Inkling 2 attention sharded by heads (query and key / value heads alike, so the GQA grouping stays):

    - column parallel by heads: q_proj.linear, k_proj.linear, v_proj.linear, the output gate o_proj.gate_proj,
      sink_proj (one sink logit per head), relative_position_bias.linear (d_rel states per head), and the
      dynamic short convolutions' weight_proj (kernel taps per key / value head);
    - per-head parameters sharded with their heads: the query / relative state clip scales [heads, dim], the key /
      value short convolution channels (conv1d.weight, or the dynamic convolution's static_weight [taps, channels]);
    - row parallel: o_proj.linear, one all-reduce after it;
    - replicated (gradient summed over tp): relative_position_bias.proj, the bias-vs-distance profiles every head
      mixes. The key / value norms (L2 clip, unweighted RMS norm) are per head and hold no parameters.
    Each rank runs the eager or flex attention on its local heads; position bias and sinks follow the heads."""
    if user and compiled:
        hit = [key for key, regex, _ in compiled if regex.search(path) or key.startswith(path)]
        for name, _ in module.named_modules():
            hit += [key for key, regex, _ in compiled if name and regex.search(f"{path}.{name}")]
        if hit:
            raise ValueError(
                f"Unsloth: tensor parallelism shards the Inkling 2 attention '{path}' by heads with a fixed rule; "
                f"drop {sorted(set(hit))[:3]} from the plan."
            )
    heads, kv_heads, head_dim = module.num_heads, module.num_key_value_heads, module.head_dim
    if (
        not all(isinstance(x, int) and x > 0 for x in (heads, kv_heads, head_dim))
        or heads % kv_heads
    ):
        raise ValueError(f"Unsloth: Inkling 2 attention '{path}' has no usable head sizes.")
    _check_divisible("num_attention_heads", heads, tp, path)
    if kv_heads % tp:
        raise ValueError(
            f"Unsloth: tensor parallel size {tp} does not divide num_key_value_heads = {kv_heads} ({path}): "
            "Inkling 2 shards its key / value short convolutions with the key / value heads, so they cannot be "
            "replicated. Choose a tp size that divides it."
        )
    q, k, v, o = module.q_proj, module.k_proj, module.v_proj, module.o_proj
    bias = module.relative_position_bias
    hidden = _logical_shape(*_weight(q.linear))[1]
    projs, child_params, local_attrs, covered = [], [], [], {}

    def take(name, child):
        covered[name] = child

    def linear(name, child, style, out_features):
        weight, base = _weight(child)
        if (
            weight is None
            or getattr(weight, "ndim", 0) != 2
            or not isinstance(base, nn.Linear)
            and not (_is_params4bit(weight))
        ):
            raise ValueError(
                f"Unsloth: tensor parallelism expects a Linear at '{path}.{name}' (got {type(child).__name__})."
            )
        out_f, in_f = _logical_shape(weight, base)
        expected = (out_features, hidden) if style == COLWISE else (hidden, out_features)
        if (out_f, in_f) != expected:
            raise ValueError(
                f"Unsloth: Inkling 2 '{path}.{name}' is {out_f} x {in_f}, not {expected[0]} x {expected[1]}; its "
                "head layout is unknown to tensor parallelism."
            )
        _check_divisible(
            f"{name} {'out' if style == COLWISE else 'in'}_features", out_features, tp, path
        )
        projs.append(_Proj(name, child, style, (out_f,)))
        take(name, child)

    def per_head(
        name,
        owner,
        param_name,
        size,
        dim = 0,
    ):
        param = owner._parameters.get(param_name)
        if param is None or param.ndim <= dim or param.shape[dim] != size:
            raise ValueError(
                f"Unsloth: Inkling 2 '{path}.{name}.{param_name}' is "
                f"{None if param is None else tuple(param.shape)}, not {size} along dim {dim}."
            )
        child_params.append((owner, param_name, (size,), dim))

    linear("q_proj.linear", q.linear, COLWISE, heads * head_dim)
    per_head("q_proj.norm", q.norm, "scale", heads)
    take("q_proj.norm", q.norm)
    for name, kvp in (("k_proj", k), ("v_proj", v)):
        channels = kv_heads * head_dim
        linear(f"{name}.linear", kvp.linear, COLWISE, channels)
        sconv = kvp._modules.get("sconv")
        if type(sconv).__name__.endswith("DynamicShortConvolution"):
            taps = sconv.conv_kernel_size
            if sconv.num_heads != kv_heads:
                raise ValueError(
                    f"Unsloth: Inkling 2 '{path}.{name}.sconv' has {sconv.num_heads} heads, not {kv_heads}."
                )
            per_head(f"{name}.sconv", sconv, "static_weight", channels, dim = 1)
            weight_proj = sconv._modules.get("weight_proj")
            if weight_proj is None:
                raise ValueError(f"Unsloth: Inkling 2 '{path}.{name}.sconv' has no weight_proj.")
            # [batch, seq, heads * taps] viewed [.., heads, 1, taps]: head-major rows.
            linear(f"{name}.sconv.weight_proj", weight_proj, COLWISE, kv_heads * taps)
            local_attrs.append((sconv, {"num_heads": kv_heads // tp}))
            take(f"{name}.sconv", sconv)
        elif type(sconv).__name__.endswith("ShortConvolution"):
            conv = sconv._modules.get("conv1d")
            if type(conv) is not nn.Conv1d or tuple(conv.weight.shape[:2]) != (channels, 1):
                raise ValueError(
                    f"Unsloth: tensor parallelism expects a depthwise nn.Conv1d over {channels} channels at "
                    f"'{path}.{name}.sconv.conv1d' (got {type(conv).__name__}; LoRA on it is not supported)."
                )
            per_head(f"{name}.sconv.conv1d", conv, "weight", channels)
            if conv._parameters.get("bias") is not None:
                per_head(f"{name}.sconv.conv1d", conv, "bias", channels)
            local = channels // tp
            local_attrs.append(
                (conv, {"in_channels": local, "out_channels": local, "groups": local})
            )
            take(f"{name}.sconv", sconv)
        else:
            raise ValueError(
                f"Unsloth: tensor parallelism has no rule for '{path}.{name}.sconv' ({type(sconv).__name__})."
            )
        take(f"{name}.norm", kvp._modules.get("norm"))
    linear("o_proj.gate_proj", o.gate_proj, COLWISE, heads * head_dim)
    linear("o_proj.linear", o.linear, ROWWISE, heads * head_dim)
    linear("sink_proj", module.sink_proj, COLWISE, heads)
    if bias.num_heads != heads:
        raise ValueError(
            f"Unsloth: Inkling 2 '{path}.relative_position_bias' has {bias.num_heads} heads, not {heads}."
        )
    d_rel = bias.proj.shape[0]
    linear("relative_position_bias.linear", bias.linear, COLWISE, heads * d_rel)
    per_head("relative_position_bias.norm", bias.norm, "scale", heads)
    take("relative_position_bias.norm", bias.norm)
    local_attrs.append((bias, {"num_heads": heads // tp}))
    # Every parameter must be one of the above: anything else (LoRA on a convolution or a sink, a new
    # transformers parameter) would silently run whole on one rank's heads.
    roots = tuple(sorted(covered, key = len, reverse = True))
    for name, _ in module.named_parameters():
        if name == "relative_position_bias.proj":
            continue
        if not any(name.startswith(root + ".") for root in roots):
            raise ValueError(
                f"Unsloth: tensor parallelism has no rule for the Inkling 2 parameter '{path}.{name}'."
            )
    _check_attention_source(module, path)
    return _Region(
        path,
        module,
        "attention",
        projs,
        [],
        heads = heads,
        kv_heads = kv_heads,
        head_dim = head_dim,
        child_params = child_params,
        replicated_params = [(bias, "proj")],
        local_attrs = local_attrs,
        extra_inputs = ("key_hidden_states", "value_hidden_states"),
    )


def _logical_shape(weight, base):
    full = getattr(weight, "_unsloth_tp_full_shape", None)  # a sharded_loading slice
    if full is not None:
        return tuple(full)
    state = getattr(weight, "quant_state", None)
    if state is not None and getattr(state, "shape", None) is not None:
        return tuple(state.shape)
    return tuple(weight.shape)


def _zoo_tiled(module):
    forward = module.__dict__.get("forward")
    return bool(getattr(getattr(forward, "__func__", None), "_unsloth_tiled_forward", False))


def _zoo_tiled_inner(module):
    inner = module.__dict__.get("_unsloth_forward")
    if inner is None:
        inner = type(module).forward
    return functools.partial(inner, module) if isinstance(inner, types.FunctionType) else inner


def _unwrap_forward(forward):
    for _ in range(4):
        forward = getattr(forward, "__func__", forward)
        forward = inspect.unwrap(forward)
        # torch.compile'd forwards (unsloth_zoo temporary patches) keep the original here.
        inner = getattr(forward, "_torchdynamo_orig_callable", None)
        if inner is None:
            break
        forward = inner
    return forward


def _delegate_target(forward, source):
    try:
        tree = ast.parse(textwrap.dedent(source))
    except SyntaxError:
        return None
    if len(tree.body) != 1 or not isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        return None
    body = tree.body[0].body
    if (
        body
        and isinstance(body[0], ast.Expr)
        and isinstance(getattr(body[0], "value", None), ast.Constant)
    ):
        body = body[1:]
    if len(body) != 1 or not isinstance(body[0], ast.Return):
        return None
    call = body[0].value
    if not (
        isinstance(call, ast.Call)
        and isinstance(call.func, ast.Name)
        and call.args
        and isinstance(call.args[0], ast.Name)
        and call.args[0].id == "self"
    ):
        return None
    # Only pure forwarding of the forward's own parameters: computation in an argument would vanish from the source.
    a = tree.body[0].args
    params = {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs}
    params.update(x.arg for x in (a.vararg, a.kwarg) if x is not None)
    values = [x.value if isinstance(x, ast.Starred) else x for x in call.args[1:]]
    values += [k.value for k in call.keywords]
    if not all(isinstance(v, ast.Name) and v.id in params for v in values):
        return None
    code = getattr(forward, "__code__", None)
    if code is not None and call.func.id in code.co_varnames + code.co_freevars:
        return None  # a local or closure name, not the module-level function of that name
    target = (getattr(forward, "__globals__", None) or {}).get(call.func.id)
    return target if callable(target) and not isinstance(target, type) else None


def _forward_source(module):
    forward = module.forward
    if _zoo_tiled(module):
        forward = _zoo_tiled_inner(module)
        while isinstance(forward, functools.partial):
            forward = forward.func
    forward = _unwrap_forward(forward)
    source = inspect.getsource(forward)
    # Compiled CUDA forwards only delegate; read the function that holds the math.
    for _ in range(4):
        target = _delegate_target(forward, source)
        if target is None:
            break
        target = _unwrap_forward(target)
        try:
            source = inspect.getsource(target)
        except (OSError, TypeError):
            break
        forward = target
    return source


def _drop_init(source):
    """A class source without its __init__ (sizes read there are construction, not forward math)."""
    return re.sub(r"\n(\s+)def __init__\(.*?(?=\n\1def |\Z)", "\n", source, flags = re.S)


def _region_source(module, path, what):
    """The forward of a region module plus the methods of its own class that forward calls (self._helper)."""
    try:
        source = _forward_source(module)
    except (OSError, TypeError):
        raise ValueError(
            f"Unsloth: tensor parallelism cannot read the forward of '{path}' ({type(module).__name__}) to "
            f"check {what}."
        )
    seen = set()
    for name in re.findall(r"\bself\.(\w+)\s*\(", source):
        if name in seen or name in module._modules or name == "forward":
            continue
        seen.add(name)
        method = getattr(type(module), name, None)
        if not inspect.isfunction(method):
            continue
        try:
            source += "\n" + inspect.getsource(inspect.unwrap(method))
        except (OSError, TypeError):
            pass
    return source


def _input_width_names(source, module):
    """Variables a forward reads the full input width into (`bsz, len, dim = hidden_states.size()`)."""
    names = set()
    for x in {_input_name(module), "hidden_states"}:
        x = re.escape(x)
        for m in re.finditer(
            r"\b\w+\s*,\s*\w+\s*,\s*(\w+)\s*=\s*" + x + r"\.(?:size\(\)|shape\b)", source
        ):
            names.add(m.group(1))
        for m in re.finditer(
            r"\b(\w+)\s*=\s*" + x + r"\.(?:shape\[(?:-1|2)\]|size\((?:-1|2)\))", source
        ):
            names.add(m.group(1))
    names.discard("_")
    return sorted(n for n in names if len(re.findall(r"\b" + re.escape(n) + r"\b", source)) > 1)


def _check_attention_source(module, path):
    source = _region_source(module, path, "it uses this rank's head count")
    if "_unsloth_tp_heads" in source:
        return  # an Unsloth forward written for tensor parallelism
    read = _GLOBAL_WIDTH_READS.search(source)
    if read:
        raise ValueError(
            f"Unsloth: the attention forward of '{path}' ({type(module).__name__}) reshapes with "
            f"{read.group(0)}, the global width; tensor parallelism v1 needs it to follow the local heads."
        )
    width = _input_width_names(source, module)
    if width:
        raise ValueError(
            f"Unsloth: the attention forward of '{path}' ({type(module).__name__}) keeps the input width "
            f"({', '.join(width)}) for its output shape; tensor parallelism v1 needs it to follow the local heads."
        )


def _check_mlp_source(module, path):
    source = _region_source(module, path, "it is elementwise over the intermediate features")
    if "_unsloth_tp" in source:
        return
    reduction = _FEATURE_REDUCTIONS.search(source)
    if reduction:
        raise ValueError(
            f"Unsloth: the MLP forward of '{path}' ({type(module).__name__}) reduces over its features "
            f"({reduction.group(0).strip()}...); with tensor parallelism each rank holds 1 / tp of them, so v1 "
            "cannot shard it."
        )
    read = _GLOBAL_INTERMEDIATE_READS.search(source)
    if read:
        raise ValueError(
            f"Unsloth: the MLP forward of '{path}' ({type(module).__name__}) reads {read.group(0)}, the global "
            "size; tensor parallelism v1 needs it to follow the local shard."
        )


def _check_fused_qkv_source(module, path, name):
    try:
        source = _forward_source(module)
    except (OSError, TypeError):
        source = ""
    if "_unsloth_tp_heads" in source or _LOCAL_QKV_SLICE.search(source):
        return
    raise ValueError(
        f"Unsloth: the attention forward of '{path}' ({type(module).__name__}) does not slice the fused "
        f"'{name}' by the key / value head count ([q, k, v] blocks); its layout is unknown to tensor "
        "parallelism v1."
    )


def shard_slice(tensor, dim, parts, rank, tp):
    """This rank's slice of `tensor` along `dim`: the rank-th 1/tp of every part, concatenated (a copy)."""
    pieces, offset = [], 0
    for size in parts:
        step = size // tp
        pieces.append(tensor.narrow(dim, offset + rank * step, step))
        offset += size
    return torch.cat(pieces, dim = dim)


def _unpermute(tensor, dim, parts, tp):
    """Inverse of concatenating every rank's shard_slice: the original part order."""
    if len(parts) == 1:
        return tensor
    local = sum(parts) // tp
    chunks = tensor.split(local, dim = dim)  # one per rank
    pieces = []
    for i, size in enumerate(parts):
        step = size // tp
        start = sum(p // tp for p in parts[:i])
        pieces.extend(chunk.narrow(dim, start, step) for chunk in chunks)
    return torch.cat(pieces, dim = dim)


def _dtensor_api():
    from torch.distributed.tensor import DTensor, Partial, Replicate, Shard
    return DTensor, Partial, Replicate, Shard


def _is_dtensor(t):
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        return False
    return isinstance(t, DTensor)


def _local_complete(t):
    """A local view whose gradient is already complete (e.g. row bias): never summed over tp again."""
    DTensor, _, Replicate, _ = _dtensor_api()
    if not isinstance(t, DTensor):
        return t
    if t.requires_grad and any(p.is_replicate() for p in t.placements):
        return t.to_local(grad_placements = [Replicate()])
    return t.to_local()


def _local(t):
    """A local view of a DTensor for local compute; replicated trainable tensors return Partial grads."""
    DTensor, Partial, _, _ = _dtensor_api()
    if not isinstance(t, DTensor):
        return t
    if t.requires_grad and any(p.is_replicate() for p in t.placements):
        return t.to_local(grad_placements = [Partial()])
    return t.to_local()


def _tp_lora_parameters(proj, bias = False):
    """get_lora_parameters(_bias) on local shards; row bias is None (the region adds it after the reduce)."""
    weight, base = _weight(proj)
    local = _local_base(base)
    packed4 = base.__dict__.get("_unsloth_tp_packed4") is not None
    if local is not None:
        W, W_quant = _local_base_operands(local)
    elif packed4:
        W, W_quant = _packed4_local(base)  # QAT on a packed base is refused by _check_packed4
    else:
        W = _local(weight)
        if not bias:  # as kernels/utils.py get_lora_parameters (get_lora_parameters_bias does not fake quantize)
            W = _fake_quantized(base, W)
        W_quant = getattr(W, "quant_state", None)
    fp8_scale = _fp8_local_scale(base)
    if fp8_scale is not None:  # the local float8 shard's own scales (kernels/fp8.py fp8_linear)
        W_quant = fp8_scale
        block = getattr(fp8_scale, "block_size", None)
        if block is not None and getattr(W, "block_size", None) is None:
            W.block_size = block
    b = None
    rows = proj.__dict__.get("_unsloth_tp_kv_rows")
    if rows is not None and not (
        local is not None or packed4 or _is_params4bit(W)
    ):  # those hold their rows
        W = _kv_rows(W, rows)
    if (
        bias
        and proj.__dict__.get("_unsloth_tp_style") in (COLWISE, KV_REPLICATED)
        and base.bias is not None
    ):
        b = _local(base.bias)
        if rows is not None:
            b = _kv_rows(b, rows)
    lora_A = proj._modules.get("lora_A")
    adapter = None
    if lora_A is not None and not (
        getattr(proj, "disable_adapters", True) or getattr(proj, "merged", False)
    ):
        adapters = _active_adapter(proj)
        if len(adapters) > 1:
            raise ValueError("Unsloth: LoRA parameter extraction requires a single active adapter.")
        if adapters and adapters[0] in lora_A:
            adapter = adapters[0]
    if adapter is None:
        out = (W, W_quant, None, None, None)
    else:
        B = _local(proj.lora_B[adapter].weight)
        out = (
            W,
            W_quant,
            _local(lora_A[adapter].weight),
            B if rows is None else _kv_rows(B, rows),
            proj.scaling[adapter],
        )
    return out + (b,) if bias else out


def _replicate_grad(grad):
    # The Partial gradient of a replicated factor becomes its tp sum here (one all-reduce per backward).
    if _is_dtensor(grad) and any(p.is_partial() for p in grad.placements):
        _, _, Replicate, _ = _dtensor_api()
        return grad.redistribute(grad.device_mesh, [Replicate()])
    return grad


def _is_params4bit(t):
    return any(cls.__name__ == "Params4bit" for cls in type(t).__mro__)


_FP8_DTYPES = {
    getattr(torch, n)
    for n in ("float8_e4m3fn", "float8_e5m2", "float8_e4m3fnuz", "float8_e5m2fnuz")
    if hasattr(torch, n)
}
_FP8_BYTE_DTYPES = _FP8_DTYPES | (
    {torch.float8_e8m0fnu} if hasattr(torch, "float8_e8m0fnu") else set()
)
_FP8_SCALE_NAMES = ("weight_scale_inv", "weight_scale")
_FP8_TP_WEIGHT_DTYPES = (torch.float8_e4m3fn,)
_FP8_TP_SCALE_DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def _fp8_block_tag(block):
    return None if block is None or tuple(block) == (128, 128) else list(block)


def _tag_fp8_gathered(module, name, tensor):
    """Gathered whole float8 tensors keep their module's block size, so dequantize does not assume 128 x 128."""
    scheme = module.__dict__.get("_unsloth_tp_fp8")
    if scheme is None or name not in ("weight", scheme[0]):
        return
    tag = _fp8_block_tag(scheme[2])
    if tag is not None:
        tensor.block_size = tag


def _fp8_scheme(path, base, weight):
    """(scale name, kind, block) of a frozen float8 checkpoint weight: kind "block" (FP8Linear's
    weight_scale_inv grid of block[0] x block[1] tiles), "row" (one scale per output row, (out, 1)) or
    "tensor" (one scale). Anything else is refused: its scales could not be cut with the weight."""
    for name in _FP8_SCALE_NAMES:
        scale = getattr(base, name, None)
        if scale is not None:
            break
    else:
        raise ValueError(
            f"Unsloth: tensor parallelism cannot shard the fp8 weight of '{path}' ({type(base).__name__}): "
            f"it has no {' / '.join(_FP8_SCALE_NAMES)}."
        )
    if weight.dtype not in _FP8_TP_WEIGHT_DTYPES:
        raise ValueError(
            f"Unsloth: tensor parallelism shards float8_e4m3fn fp8 weights only; '{path}' is {weight.dtype}, "
            "which the fused LoRA kernels and the merged export cannot read. Load it in 16-bit or 4-bit."
        )
    if not isinstance(scale, torch.Tensor) or scale.dtype not in _FP8_TP_SCALE_DTYPES:
        raise ValueError(
            f"Unsloth: tensor parallelism cannot shard '{path}.{name}' ({type(scale).__name__}, "
            f"{getattr(scale, 'dtype', None)}): fp8 scales must be float32 / bfloat16 / float16 (UE8M0 "
            "scales are not supported)."
        )
    out_features, in_features = _logical_shape(weight, base)
    if scale.numel() == 1:
        return name, "tensor", None
    if name == "weight_scale" and tuple(scale.shape) == (out_features, 1):
        return name, "row", None
    if name == "weight_scale_inv":
        block = tuple(int(b) for b in (getattr(base, "block_size", None) or (128, 128)))
        grid = (-(-out_features // block[0]), -(-in_features // block[1]))
        if scale.ndim == 2 and tuple(scale.shape) == grid:
            return name, "block", block
    raise ValueError(
        f"Unsloth: tensor parallelism cannot shard '{path}.{name}' of shape {tuple(scale.shape)} for a "
        f"{out_features} x {in_features} float8 weight: only per-tensor, per-row (out, 1) and block "
        "(weight_scale_inv with block_size) scales are supported."
    )


def _check_fp8(
    path,
    proj,
    weight,
    base,
    tp,
    head_dim = None,
):
    """Block alignment of a float8 projection, run before anything is sharded: every rank's rows (column
    parallel; `head_dim` rows per head where key / value heads are replicated) or columns (row parallel) must
    start and end on a scale block, so each rank holds whole blocks and the scales are cut exactly where the
    weight is."""
    if weight.dtype not in _FP8_DTYPES:
        return
    name, kind, block = _fp8_scheme(path, base, weight)
    if proj.style == KV_REPLICATED and kind == "block" and (head_dim or 0) % block[0]:
        raise ValueError(
            f"Unsloth: float8 '{path}': one key / value head has {head_dim} rows, not a multiple of the scale "
            f"block {block[0]}, so tp = {tp} ranks cannot each take their head; use tp <= num_key_value_heads or "
            "a 16-bit / 4-bit load."
        )
    if base.__dict__.get("_unsloth_tp_grouped"):
        raise ValueError(
            f"Unsloth: tensor parallelism does not shard a float8 grouped linear ('{path}')."
        )
    if not isinstance(base._parameters.get(name), nn.Parameter):
        raise ValueError(
            f"Unsloth: tensor parallelism shards float8 scales held as parameters; '{path}.{name}' is not one."
        )
    if _preloaded(weight) is not None:
        raise ValueError(
            f"Unsloth: '{path}' is a float8 weight sharded by sharded_loading, whose scales stay whole; load "
            "the float8 checkpoint in full (UNSLOTH_TP_SHARDED_LOAD=0) before apply_tensor_parallel."
        )
    for what, t in (("weight", weight), (name, base._parameters[name])):
        if t.requires_grad:
            raise ValueError(
                f"Unsloth: tensor parallelism cannot train the fp8 base '{path}.{what}' (its kernels return no "
                "weight gradient); freeze it (LoRA via get_peft_model) before apply_tensor_parallel."
            )
    if kind != "block" or tp <= 1 or proj.style == KV_REPLICATED:
        return
    out_features, in_features = _logical_shape(weight, base)
    if proj.style == COLWISE:
        bad = [p for p in proj.parts if p % tp or (p // tp) % block[0]]
        if bad:
            raise ValueError(
                f"Unsloth: float8 '{path}': output rows {list(proj.parts)} / tp = {tp} are not multiples of the "
                f"scale block {block[0]}; column sharding would split weight_scale_inv blocks."
            )
    elif in_features % tp or (in_features // tp) % block[1]:
        raise ValueError(
            f"Unsloth: float8 '{path}': in_features / tp = {in_features / tp:g} is not a multiple of the "
            f"scale block {block[1]}; row sharding would split weight_scale_inv blocks."
        )


def _shard_fp8_scale(base, weight, style, parts, mesh, rank, tp):
    """Cut a float8 projection's scales with its weight (whole blocks per rank, checked by _check_fp8);
    replicated key / value heads keep them whole, the forward takes this rank's rows (_head_rows)."""
    name, kind, block = _fp8_scheme("", base, weight)
    scale = base._parameters[name]  # a Parameter (checked by _check_fp8)
    if kind == "row" and style == COLWISE:
        _set_dtensor(base, name, scale, mesh, "shard", parts, 0, rank, tp)
    elif kind == "block" and tp > 1 and style == COLWISE:
        _set_dtensor(
            base, name, scale, mesh, "shard", tuple(p // block[0] for p in parts), 0, rank, tp
        )
    elif kind == "block" and tp > 1 and style == ROWWISE:
        _set_dtensor(base, name, scale, mesh, "shard", (scale.shape[1],), 1, rank, tp)
    else:  # per row (row parallel), per tensor, or tp = 1 (tail blocks unchecked): every rank needs all of it
        _set_dtensor(base, name, scale, mesh, "replicate")
    base.__dict__["_unsloth_tp_fp8"] = (name, kind, block)


def _fp8_local_scale(base):
    """This rank's scale of a sharded float8 projection (tagged with its block size), else None."""
    scheme = base.__dict__.get("_unsloth_tp_fp8")
    if scheme is None:
        return None
    name, kind, block = scheme
    scale = _local(getattr(base, name))
    if kind != "tensor":
        scale = _head_rows(base, name, scale, 1 if block is None else block[0])
    # Tagged even at 128 x 128: an untagged one-column shard grid can read as per-channel scales.
    if block is not None and getattr(scale, "block_size", None) is None:
        scale.block_size = list(block)
    return scale


def _fp8_gemm(x, W, scale):
    from ..kernels.fp8 import fp8_linear
    return fp8_linear(x, W, scale)


def _fp8_local_linear(base, x, W, bias):
    """The float8 base GEMM on this rank's shard: the kernel the one-GPU FP8Linear / FbgemmFp8Linear forward
    calls, on whole scale blocks. The bias is added in the kernel output's dtype, as that forward does."""
    scale = _fp8_local_scale(base)
    block = base.__dict__["_unsloth_tp_fp8"][2]
    if block is not None and getattr(W, "block_size", None) is None:
        W.block_size = list(block)
    out = _fp8_gemm(x, W, scale)
    return out if bias is None else out + bias.to(out.dtype)


def _is_nvfp4_linear(base):
    """Unsloth's packed NVFP4 layer (pre-quantized NVFP4 checkpoints and load_in_4bit = "nvfp4" / "mxfp4"),
    matched by name: importing loader_utils here would pull in the whole loader."""
    return any(
        c.__name__ == "_UnslothNVFP4Linear" and c.__module__.startswith("unsloth.")
        for c in type(base).__mro__
    )


# Packed 4-bit bases tensor parallel shards: (codes per scale, scale dtypes, whole-tensor companions replicated).
# Two 4-bit codes per byte in weight_packed [out, in / 2]; one scale per block of a row in weight_scale.
_PACKED4 = {
    "mxfp4": (32, (torch.uint8,), ()),  # Mxfp4PackedLinear: e8m0 exponent bytes
    # _UnslothNVFP4Linear: fp8 group scales over a per-tensor global scale; on-the-fly MXFP4 writes this layout
    # with power-of-two group scales (bfloat16 when their span exceeds e4m3).
    "nvfp4": (
        16,
        (torch.float8_e4m3fn, torch.bfloat16, torch.float16, torch.float32),
        ("weight_global_scale", "input_global_scale"),
    ),
}


def _packed4_kind(base):
    """ "mxfp4" / "nvfp4" for a packed 4-bit base tensor parallel can shard, else None (GGUF blocks and other
    packed-MXFP4 classes without a quant state for the fused LoRA kernels are refused by _refuse_base)."""
    cls = type(base)
    if getattr(cls, "_unsloth_gguf_packed_linear", False):
        return None
    if "weight_packed" not in getattr(base, "_parameters", {}):
        return None
    if getattr(cls, "_unsloth_mxfp4_packed_linear", False):
        return "mxfp4" if getattr(cls, "mxfp4_quant_state", None) is not None else None
    return "nvfp4" if _is_nvfp4_linear(base) else None


def _packed4_scheme(path, base, kind):
    """(block, replicated companion names) of a packed 4-bit base after checking its codes and scales are the
    whole-row layout _shard_packed4 cuts: weight_packed [out, in / 2] uint8, weight_scale [out, in / block]."""
    block, scale_dtypes, companions = _PACKED4[kind]
    what = "MXFP4" if kind == "mxfp4" else "NVFP4"
    out_features, in_features = int(base.out_features), int(base.in_features)
    packed = base._parameters.get("weight_packed")
    scale = base._parameters.get("weight_scale")
    for name, t in (("weight_packed", packed), ("weight_scale", scale)):
        if not isinstance(t, nn.Parameter) or _is_dtensor(t):
            raise ValueError(
                f"Unsloth: tensor parallelism shards packed {what} tensors held as plain parameters; "
                f"'{path}.{name}' is {type(t).__name__}."
            )
    if in_features % block:
        raise ValueError(
            f"Unsloth: packed {what} '{path}': in_features {in_features} is not a multiple of its "
            f"{block}-element scale block."
        )
    if packed.dtype != torch.uint8 or tuple(packed.shape) != (out_features, in_features // 2):
        raise ValueError(
            f"Unsloth: tensor parallelism cannot shard packed {what} '{path}.weight_packed' "
            f"({packed.dtype}, {tuple(packed.shape)}): expected uint8 ({out_features}, {in_features // 2}), "
            "two 4-bit codes per byte along the input dim."
        )
    if scale.dtype not in scale_dtypes or tuple(scale.shape) != (
        out_features,
        in_features // block,
    ):
        raise ValueError(
            f"Unsloth: tensor parallelism cannot shard packed {what} '{path}.weight_scale' "
            f"({scale.dtype}, {tuple(scale.shape)}): expected one {'/'.join(str(d).split('.')[-1] for d in scale_dtypes)} "
            f"scale per {block} inputs of a row, ({out_features}, {in_features // block})."
        )
    for name in companions:
        t = base._parameters.get(name)
        if t is None and name == "weight_global_scale":
            raise ValueError(f"Unsloth: packed {what} '{path}' has no weight_global_scale.")
        if t is not None and (not isinstance(t, nn.Parameter) or t.numel() != 1):
            raise ValueError(
                f"Unsloth: tensor parallelism replicates one {name} per packed {what} layer; '{path}.{name}' "
                f"is {type(t).__name__} {tuple(getattr(t, 'shape', ()))}."
            )
    extra = sorted(
        n
        for n, t in base._parameters.items()
        if t is not None and n not in ("weight_packed", "weight_scale", "bias", *companions)
    )
    if extra:
        raise ValueError(
            f"Unsloth: tensor parallelism cannot shard packed {what} '{path}': it also holds {extra} "
            "(zero points, activation scales or a dense weight) that are not cut with the codes."
        )
    return block, companions


def _check_packed4(path, proj, base, tp):
    """Block alignment of a packed MXFP4 / NVFP4 projection, run before anything is sharded. Column parallel
    cuts whole rows (codes and scales of a row stay together); row parallel cuts the input dim, so every rank's
    columns must start and end on a scale block (block is even: no byte holding two codes is split)."""
    kind = _packed4_kind(base)
    if kind is None:
        return
    block, _ = _packed4_scheme(path, base, kind)
    what = "MXFP4" if kind == "mxfp4" else "NVFP4"
    if base.__dict__.get("_unsloth_tp_grouped"):
        raise ValueError(
            f"Unsloth: tensor parallelism does not shard a packed {what} grouped linear ('{path}')."
        )
    if getattr(base, "weight_fake_quantizer", None) is not None:
        raise ValueError(
            f"Unsloth: tensor parallelism does not shard a packed {what} base under QAT ('{path}'); start QAT from 16-bit weights."
        )
    for name, t in base._parameters.items():
        if t is None or name == "bias":
            continue
        if _preloaded(t) is not None:
            raise ValueError(
                f"Unsloth: '{path}.{name}' was sliced by sharded_loading; load the packed {what} checkpoint in "
                "full (UNSLOTH_TP_SHARDED_LOAD=0) before apply_tensor_parallel."
            )
        if t.requires_grad:
            raise ValueError(
                f"Unsloth: tensor parallelism cannot train the packed {what} base '{path}.{name}'; freeze it "
                "(LoRA via get_peft_model) before apply_tensor_parallel."
            )
    if tp <= 1 or proj.style == KV_REPLICATED:  # whole rows
        return
    in_features = int(base.in_features)
    if proj.style == COLWISE:
        bad = [p for p in proj.parts if p % tp]
        if bad:
            raise ValueError(
                f"Unsloth: packed {what} '{path}': output rows {list(proj.parts)} do not split over tp = {tp}."
            )
    elif in_features % tp or (in_features // tp) % block:
        raise ValueError(
            f"Unsloth: packed {what} '{path}': in_features / tp = {in_features / tp:g} is not a multiple of "
            f"the {block}-element scale block; row sharding would split scale blocks (and 2-code bytes)."
        )


def _shard_packed4(base, style, parts, mesh, rank, tp):
    """Cut a packed MXFP4 / NVFP4 projection's codes and scales together (checked by _check_packed4): rows for
    column parallel; for row parallel `in / tp / 2` code bytes and `in / tp / block` scales per rank."""
    kind = _packed4_kind(base)
    block, companions = _packed4_scheme("", base, kind)
    for name in ("weight_packed", "weight_scale"):
        t = base._parameters[name]
        if style == KV_REPLICATED:
            _set_dtensor(base, name, t, mesh, "replicate")
        elif style == COLWISE:
            _set_dtensor(base, name, t, mesh, "shard", parts, 0, rank, tp)
        else:
            _set_dtensor(base, name, t, mesh, "shard", (t.shape[1],), 1, rank, tp)
    for name in companions:
        if base._parameters.get(name) is not None:
            _set_dtensor(base, name, base._parameters[name], mesh, "replicate")
    # Mxfp4PackedLinear caches a quant state holding the whole codes: drop it, or they stay resident.
    base.__dict__.pop("_unsloth_packed_state", None)
    base.__dict__["_unsloth_tp_packed4"] = (kind, block)


def _frozen_local(t):
    """The stored local shard of a frozen DTensor: to_local() returns a new view per call, which misses caches
    keyed on the scale tensor (the sm100 NVFP4 GEMM's swizzled scales)."""
    return t._local_tensor if _is_dtensor(t) else t


def _head_rows(
    base,
    name,
    t,
    block = 1,
):
    """`t` (scale or codes `name` of a base), or its rows of this rank's replicated key / value heads. Kept while
    `t` is the same tensor: kernel caches are keyed on the scale tensor, and picked rows are a copy. `block`: weight
    rows per row of `t`."""
    rows = base.__dict__.get("_unsloth_tp_head_rows")
    if rows is None:
        return t
    held = base.__dict__.setdefault("_unsloth_tp_head_cache", {}).get(name)
    if held is not None and held[0].data_ptr() == t.data_ptr() and held[0].device == t.device:
        return held[1]
    if block > 1:
        rows = (
            tuple(r // block for r in rows)
            if isinstance(rows, tuple)
            else rows.view(-1, block)[:, 0] // block
        )
    mine = _kv_rows(t, rows)
    base.__dict__["_unsloth_tp_head_cache"][name] = (t, mine)
    return mine


def _packed4_operands(base):
    return tuple(
        _head_rows(base, name, _frozen_local(base._parameters[name]))
        for name in ("weight_packed", "weight_scale")
    )


def _packed4_local(base):
    """(codes, quant state) of this rank's packed shard, what kernels.utils hands the fused LoRA kernels on one
    GPU (Mxfp4PackedState / NVFP4QuantState over the local codes and scales)."""
    kind, _ = base.__dict__["_unsloth_tp_packed4"]
    P, S = _packed4_operands(base)
    if kind == "mxfp4":
        from .mxfp4_compressed_linear import Mxfp4PackedState
        return P, Mxfp4PackedState(P, S, base.compute_dtype)
    from ..kernels.nvfp4 import NVFP4QuantState

    state = NVFP4QuantState(
        S,
        _frozen_local(base.weight_global_scale),
        (P.shape[0], P.shape[1] * 2),
        base.__dict__.get("_unsloth_nvfp4_dtype", torch.bfloat16),
    )
    P.quant_state = state  # as the one-GPU `weight` property hands it out
    return P, state


def _packed4_local_linear(base, x, bias):
    """The packed base GEMM on this rank's shard, the kernel the one-GPU Mxfp4PackedLinear / NVFP4 forward runs."""
    kind, _ = base.__dict__["_unsloth_tp_packed4"]
    P, S = _packed4_operands(base)
    if kind == "mxfp4":
        from .mxfp4_compressed_linear import (
            _Mxfp4PackedLinearFunction,
            _compute_dtype,
            _packed_linear,
        )
        if torch.is_grad_enabled() and (
            x.requires_grad or (bias is not None and bias.requires_grad)
        ):
            return _Mxfp4PackedLinearFunction.apply(x, P, S, bias)
        return _packed_linear(x, P, S, bias, _compute_dtype(x))
    from ..kernels.nvfp4 import nvfp4_linear

    out = nvfp4_linear(x, P, S, _frozen_local(base.weight_global_scale))
    return out if bias is None else out + bias.to(out.dtype)


# A base whose kernels hang on the module (packed GGUF blocks, the fp8 / int8 LoRA base): each rank keeps a plain
# module of the same class over its own shard in base.__dict__, which runs the one-GPU kernels unchanged. It shares
# the shard's storage and is no submodule: state dicts, optimizers and moves see the sharded parameter only.
_LOCAL_BASE = "_unsloth_tp_local_base"


def _local_base(base):
    """This rank's stand-in for `base`, rebuilt when its shard moved (a device or dtype change), else None."""
    held = base.__dict__.get(_LOCAL_BASE)
    if held is None:
        return None
    local, source, build = held
    if not torch.compiler.is_compiling():
        shard = _frozen_local(base._parameters[build.unsloth_name])
        if shard is not source and shard.data_ptr() != source.data_ptr():
            local = build(base, shard)
            base.__dict__[_LOCAL_BASE] = (local, shard, build)
    return local


def _apply_with_local_base(base, fn, *args, **kwargs):
    """A move takes the stand-in and the picked head rows along at once: until the next forward they would keep the old
    device's memory."""
    base.__dict__.pop("_unsloth_tp_head_cache", None)
    inner = base.__dict__.get("_unsloth_tp_own_apply")
    if inner is None:
        out = type(base)._apply(base, fn, *args, **kwargs)
    else:
        out = inner(fn, *args, **kwargs)
    _local_base(base)
    return out


def _follow_moves(base):
    own = base.__dict__.get(
        "_apply"
    )  # a routed FP8 layer keeps its codes' dtype in an `_apply` of its own
    if getattr(own, "__func__", None) is _apply_with_local_base:
        return
    if own is not None:
        base.__dict__["_unsloth_tp_own_apply"] = own
    base.__dict__["_apply"] = types.MethodType(_apply_with_local_base, base)


def _set_head_rows(base, rows):
    base.__dict__["_unsloth_tp_head_rows"] = rows
    _follow_moves(base)


def follow_swapped_shards(layer):
    """offload_layers took over `layer`: its stand-ins read the shard it swaps, in 16-bit or packed blocks (as on one
    GPU, no fp8 / int8 codes stay behind). Returns the stand-ins."""
    from ..kernels.fp8_lora import detach_fp8_lora_base

    out = []
    for base in layer.modules():
        held = base.__dict__.get(_LOCAL_BASE)
        if held is None:
            continue
        local, _, build = held
        detach_fp8_lora_base(local)
        if "_unsloth_tp_kv_replicated" not in base.__dict__:  # else its own copy of one head's rows
            shard = _frozen_local(base._parameters[build.unsloth_name])
            shard.__dict__.update(local._parameters[build.unsloth_name].__dict__)
            local._parameters[build.unsloth_name] = shard
            local.__dict__.pop("_unsloth_packed_state", None)
            base.__dict__[_LOCAL_BASE] = (local, shard, build)
        out.append(local)
    return out


def _set_local_base(base, name, build):
    build.unsloth_name = name
    shard = _frozen_local(base._parameters[name])
    base.__dict__[_LOCAL_BASE] = (build(base, shard), shard, build)
    _follow_moves(base)


def _local_base_operands(local):
    """(weight, quant state) of a stand-in, as kernels.utils.get_lora_parameters reads a one-GPU base."""
    from ..kernels.utils import _fp8_lora_state, _packed_base

    packed = _packed_base(local)
    if packed is not None:
        return packed
    W = local._parameters["weight"]
    return W, _fp8_lora_state(local, W)


def _is_float8_linear(base):
    """torchao's Float8Linear (float8_training full finetuning) or a subclass of it."""
    return any(
        c.__name__ == "Float8Linear" and c.__module__.startswith("torchao.")
        for c in type(base).__mro__
    )


def _float8_local_linear(base, x, W, bias):
    """torchao's fp8 GEMMs (forward, input and weight gradient) on this rank's shard, which autograd reaches
    through W. The dynamic scales are those of the shard: a finer grid than the whole weight's one scale."""
    from torchao.float8.float8_linear import Float8Linear

    view = types.SimpleNamespace(
        weight = W, bias = bias, linear_mm_config = base.linear_mm_config, config = base.config
    )
    return Float8Linear.forward(view, x)


def lora_base_stand_in(proj):
    """The plain nn.Linear over this rank's 16-bit shard of a sharded LoRA projection, where fp8 / int8 LoRA
    (float8_training.enable_fp8_lora) attaches its kernels; None for a base it cannot take."""
    base = proj._modules.get("base_layer")
    if base is None or proj.__dict__.get("_unsloth_tp_style") not in (COLWISE, ROWWISE):
        return None
    if type(base) is not nn.Linear or getattr(base, "weight_fake_quantizer", None) is not None:
        return None
    if base.__dict__.get("_unsloth_tp_grouped"):
        return None
    weight = base._parameters.get("weight")
    if not _is_dtensor(weight) or weight.requires_grad:
        return None
    if base.__dict__.get(_LOCAL_BASE) is None:

        def build(base, shard):
            old = base.__dict__.get(_LOCAL_BASE)
            if old is None:
                local = nn.Linear(shard.shape[1], shard.shape[0], bias = False, device = "meta")
            else:
                local = old[0]
            local.weight = nn.Parameter(shard, requires_grad = False)
            state = local.__dict__.get("_unsloth_fp8_lora")
            if state is not None:  # the shard moved: quantized again where it is now
                state._key = None
                state.refresh(local.weight)
            return local

        _set_local_base(base, "weight", build)
    return _local_base(base)


def _is_gguf_linear(base):
    return getattr(type(base), "_unsloth_gguf_packed_linear", False) is True


def _check_gguf(path, base, style, tp):
    """Block alignment of packed GGUF blocks, run before anything is sharded. Column parallel cuts whole rows; row
    parallel cuts the input dim, so every rank's columns must start and end on a GGUF block."""
    from .gguf_packed import _ref

    packed = base._parameters.get("weight_packed")
    kind = base.ggml_type_name
    if type(packed) not in (nn.Parameter, torch.Tensor) or packed.dim() != 2 or packed.is_meta:
        raise ValueError(
            f"Unsloth: tensor parallelism cannot shard the packed GGUF blocks of '{path}' "
            f"({type(packed).__name__}); load the GGUF in full before apply_tensor_parallel."
        )
    if packed.requires_grad:
        raise ValueError(f"Unsloth: tensor parallelism cannot train packed GGUF blocks ('{path}').")
    if getattr(base, "weight_fake_quantizer", None) is not None:
        raise ValueError(
            f"Unsloth: tensor parallelism does not shard a packed GGUF base under QAT ('{path}'); start QAT from 16-bit weights."
        )
    if base.__dict__.get("_unsloth_tp_grouped"):
        raise ValueError(
            f"Unsloth: tensor parallelism does not shard a packed GGUF grouped linear ('{path}')."
        )
    if style is None or tp <= 1:
        return
    in_features = int(base.in_features)
    if style in (COLWISE, KV_REPLICATED):
        return  # whole rows
    if base.input_permutation is not None:
        return  # its blocks mix the heads of all ranks: _shard_projection cuts this one in 16-bit
    block = _ref.GGML_BLOCK[base.ggml_type][0]
    if in_features % tp or (in_features // tp) % block:
        raise ValueError(
            f"Unsloth: packed GGUF '{path}' ({kind}): in_features / tp = {in_features / tp:g} is not a multiple of "
            f"its {block}-element block; row sharding would split blocks. Load the GGUF without gguf_packed "
            "(dequantized to 16-bit) for this tp size."
        )


def _shard_gguf(base, style, parts, mesh, rank, tp):
    """Cut packed GGUF blocks (checked by _check_gguf): whole rows for column parallel, whole blocks of every row
    for row parallel. The rank's blocks run in a stand-in UnslothGGUFLinear, with the one-GPU kernels."""
    from .gguf_packed import UnslothGGUFLinear, _drop_gguf_int8

    _drop_gguf_int8([base])  # int8 codes of the whole weight go, its blocks come back from host RAM
    packed = base._parameters["weight_packed"]
    dim = 0 if style == COLWISE else 1
    if _preloaded(packed) is not None:
        if dim == 0 and len(parts) > 1:
            packed._unsloth_tp_parts = (0, tuple(parts))
        _wrap_preloaded(base, "weight_packed", packed, mesh, dim)
    else:
        cut = parts if dim == 0 else (packed.shape[1],)
        _set_dtensor(base, "weight_packed", packed, mesh, "shard", cut, dim, rank, tp)
    if dim == 0:
        shape = (sum(parts) // tp, base.in_features)
    else:
        shape = (base.out_features, base.in_features // tp)
    base.__dict__.pop("_unsloth_packed_state", None)
    for key in ("_unsloth_gguf_int8_ok", "_unsloth_gguf_int8_auto_refused"):
        base.__dict__.pop(key, None)

    def build(base, shard):
        return UnslothGGUFLinear.from_packed(
            shard,
            base.ggml_type,
            shape[1],
            shape[0],
            input_permutation = base.input_permutation,
            compute_dtype = base.compute_dtype,
        )

    _set_local_base(base, "weight_packed", build)


def _gguf_kv_rows(base, rows, mesh):
    """Fewer key / value heads than ranks: every rank keeps the (small) blocks whole and runs its head's rows."""
    from .gguf_packed import UnslothGGUFLinear, _drop_gguf_int8

    _drop_gguf_int8([base])
    base.__dict__["_unsloth_tp_kv_replicated"] = True
    _set_dtensor(base, "weight_packed", base._parameters["weight_packed"], mesh, "replicate")
    base.__dict__.pop("_unsloth_packed_state", None)

    def build(base, blocks):
        blocks = _kv_rows(
            blocks, rows
        ).clone()  # a view would keep the whole blocks when offload_layers takes them
        return UnslothGGUFLinear.from_packed(
            blocks,
            base.ggml_type,
            base.in_features,
            blocks.shape[0],
            input_permutation = base.input_permutation,
            compute_dtype = base.compute_dtype,
        )

    _set_local_base(base, "weight_packed", build)


def _refuse_base(
    path,
    proj_module,
    weight,
    base,
    style = None,
    tp = 1,
):
    cls = type(base).__name__
    if _is_gguf_linear(base):
        # First: UnslothGGUFLinear has no dense weight and carries the MXFP4 packed-linear flag too.
        _check_gguf(path, base, style, tp)
        return
    if weight is None:
        raise ValueError(f"Unsloth: '{path}' ({cls}) has no dense weight (GPTQ / AWQ?).")
    if getattr(base, "qweight", None) is not None or cls.startswith(("QuantLinear", "WQLinear")):
        raise ValueError(
            f"Unsloth: tensor parallelism v1 does not support GPTQ / AWQ weights ({path})."
        )
    if cls == "Linear8bitLt" or type(weight).__name__ == "Int8Params":
        raise ValueError(
            f"Unsloth: tensor parallelism v1 does not support bitsandbytes 8-bit weights ({path}); use "
            'load_in_8bit = "int8" (Unsloth\'s own int8 base), 4-bit or 16-bit.'
        )
    if any(c.__name__ == "Int8TrainingLinear" for c in type(base).__mro__):
        raise ValueError(
            f"Unsloth: tensor parallelism v1 does not run INT8 full finetuning ({path}: its int8 kernels need the "
            "whole weight). Use float8_training = True, or INT8 with LoRA."
        )
    packed4 = _packed4_kind(base)
    if packed4 is not None:
        _packed4_scheme(path, base, packed4)
    elif getattr(type(base), "_unsloth_mxfp4_packed_linear", False) or (
        "weight_packed" in getattr(base, "_parameters", {})
    ):
        raise ValueError(
            f"Unsloth: tensor parallelism v1 does not support the packed weights of '{path}' ({cls}); "
            "Mxfp4PackedLinear and Unsloth's NVFP4 layer are sharded."
        )
    elif weight.dtype in _FP8_DTYPES:
        _fp8_scheme(path, base, weight)
    elif getattr(base, "weight_scale", None) is not None:
        raise ValueError(
            f"Unsloth: tensor parallelism v1 does not support '{path}' ({cls}): it carries a weight_scale "
            f"but its weight is {weight.dtype}, not float8."
        )
    for module in proj_module.modules():
        forward_qat = any("FakeQuantized" in c.__name__ for c in type(module).__mro__)
        if (
            forward_qat
            or getattr(module, "weight_fake_quantizer", None) is not None
            or getattr(module, "activation_fake_quantizer", None) is not None
        ):
            _check_qat(path, module, base, style, tp)
    if (
        not _is_params4bit(weight)
        and _preloaded(weight) is None
        and type(weight) not in (nn.Parameter, torch.Tensor)
    ):
        raise ValueError(
            f"Unsloth: tensor parallelism v1 cannot shard '{path}' weights of type {type(weight).__name__}."
        )
    if not _is_params4bit(weight) and not weight.is_floating_point():
        raise ValueError(
            f"Unsloth: tensor parallelism v1 cannot shard {weight.dtype} weights ({path})."
        )
    # A trainable base weight (full finetuning) is a Shard DTensor like the LoRA B / A shards: its local
    # gradient is already complete, and a replicated row bias gets the whole gradient on every rank.


def _qat_split_problem(fq, style, local_in):
    """None when fq's scales never reduce across the sharded dim; else why not."""
    cls = type(fq).__name__
    config = getattr(fq, "config", None)
    if next(fq.parameters(), None) is not None or next(fq.buffers(), None) is not None:
        return f"{cls} keeps learned / static quantization parameters for the whole weight"
    if cls == "Int4WeightFakeQuantizer":
        group = getattr(config, "group_size", None)
        if style == COLWISE:
            return None  # per-row fp8 scale and per-group int4 scales: rows are whole on every rank
        if getattr(config, "activation_dtype", None) != torch.bfloat16:
            return "its per-row float8 weight scale spans the in_features row projections shard"
        if not isinstance(group, int) or local_in % group:
            return f"in_features / tp = {local_in} is not a multiple of its group size {group}"
        return None
    if cls == "IntxFakeQuantizer":
        if getattr(config, "range_learning", False) or not getattr(config, "is_dynamic", True):
            return "range learning / static scales cover the whole weight"
        granularity = getattr(config, "granularity", None)
        kind = type(granularity).__name__
        if kind == "PerGroup":
            if style == COLWISE or local_in % granularity.group_size == 0:
                return None
            return f"in_features / tp = {local_in} is not a multiple of its group size {granularity.group_size}"
        if kind == "PerRow" or (kind == "PerAxis" and getattr(granularity, "axis", None) == 0):
            if style == COLWISE:
                return None
            return f"its per-row ({kind}) scale spans the in_features row projections shard"
        return f"granularity {kind} reduces across the sharded dimension"
    return f"{cls} is not a weight fake quantizer tensor parallelism knows the numerics of"


def _check_qat(path, module, base, style, tp):
    """QAT under tensor parallelism: dynamic weight-only fake quantization whose scales stay inside a shard
    (int4 / int8 per-group, per-row on column projections) runs on the local shard, exactly as on one GPU;
    anything that would need the whole weight or a whole activation row is refused."""
    if getattr(module, "activation_fake_quantizer", None) is not None:
        raise ValueError(
            f"Unsloth: tensor parallelism does not support QAT fake quantization of activations ({path}: "
            f"{type(module).__name__}): its per-token scales need the whole input row, which row parallel "
            "projections hold 1 / tp of. Use a weight-only qat_scheme ('int4', 'int8', 'cactus')."
        )
    fq = getattr(module, "weight_fake_quantizer", None)
    if module is not base or fq is None or type(module).__name__ != "FakeQuantizedLinear":
        raise ValueError(
            f"Unsloth: tensor parallelism does not support QAT fake quantization in {type(module).__name__} "
            f"({path}): only torchao FakeQuantizedLinear base weights with a weight fake quantizer."
        )
    if style is None:
        return
    if style == KV_REPLICATED:
        style = COLWISE  # whole rows and whole in_features on every rank: column-like for the fake quantizer
    weight = base._parameters.get("weight")
    in_features = _logical_shape(weight, base)[1] if weight is not None else 0
    problem = _qat_split_problem(fq, style, in_features // max(int(tp), 1))
    if problem is not None:
        raise ValueError(
            f"Unsloth: tensor parallelism cannot shard the QAT weight fake quantization of '{path}' "
            f"({type(fq).__name__}) exactly: {problem}."
        )


def _fake_quantized(base, W):
    """The local shard through the base layer's QAT weight fake quantizer (as FakeQuantizedLinear.forward)."""
    fq = base._modules.get("weight_fake_quantizer")
    return W if fq is None else fq(W)


def _active_adapter(proj):
    """Active adapter names, resolved like kernels/utils.py get_lora_parameters; empty stays empty."""
    adapters = getattr(proj, "active_adapters", None)
    if adapters is None:
        adapters = getattr(proj, "active_adapter", "default")
    if adapters is None:
        return []
    if isinstance(adapters, str):
        return [adapters]
    return list(adapters)


def _refuse_adapter(path, proj):
    if "original_module" in proj._modules or "modules_to_save" in proj._modules:
        raise ValueError(
            f"Unsloth: tensor parallelism v1 cannot shard '{path}': it is a PEFT modules_to_save / trainable "
            "copy (a full trainable projection). Keep modules_to_save outside the attention / MLP projections."
        )
    if "lora_A" not in proj._modules:
        if "base_layer" in proj._modules:
            raise ValueError(
                f"Unsloth: tensor parallelism v1 supports LoRA adapters only ({path}: {type(proj).__name__})."
            )
        return
    names = list(proj.lora_A.keys())
    if len(names) > 1:
        raise ValueError(
            f"Unsloth: tensor parallelism v1 supports one LoRA adapter per layer ({path} has {names})."
        )
    magnitude = getattr(proj, "lora_magnitude_vector", None)
    if magnitude is not None and len(magnitude):
        raise ValueError(
            f"Unsloth: tensor parallelism v1 does not support DoRA ({path}). Use plain LoRA (use_dora = False), or "
            "train DoRA with DDP or FSDP2."
        )
    variants = proj.__dict__.get("lora_variant")
    if variants:
        raise ValueError(f"Unsloth: tensor parallelism v1 does not support LoRA variants ({path}).")
    for name in names:
        dropout = proj.lora_dropout[name] if "lora_dropout" in proj._modules else None
        if getattr(dropout, "p", 0) > 0 and type(dropout) is not nn.Dropout:
            raise ValueError(
                f"Unsloth: tensor parallelism supports nn.Dropout as lora_dropout only ({path}: "
                f"{type(dropout).__name__})."
            )
        if proj.lora_B[name].bias is not None:
            raise ValueError(f"Unsloth: tensor parallelism v1 does not support lora_bias ({path}).")
        if type(proj.lora_A[name]) is not nn.Linear:
            raise ValueError(
                f"Unsloth: tensor parallelism v1 supports Linear LoRA factors only ({path})."
            )


def _as_param(tensor, like):
    param = nn.Parameter(tensor, requires_grad = like.requires_grad)
    return param


def _set_dtensor(
    module,
    name,
    full,
    mesh,
    placement,
    parts = None,
    shard_dim = None,
    rank = 0,
    tp = 1,
):
    """Replace module.<name> by a DTensor parameter (Shard with parts permuted per rank, or Replicate)."""
    DTensor, _, Replicate, Shard = _dtensor_api()
    if placement == "shard":
        local = shard_slice(full.detach(), shard_dim, parts, rank, tp)
        shape = list(full.shape)
        dt = DTensor.from_local(
            local,
            mesh,
            [Shard(shard_dim)],
            run_check = False,
            shape = torch.Size(shape),
            stride = torch.empty(shape, device = "meta").stride(),
        )
    else:
        dt = DTensor.from_local(full.detach(), mesh, [Replicate()], run_check = False)
    param = _as_param(dt, full)
    if placement == "shard" and len(parts) > 1:
        param._unsloth_tp_parts = (shard_dim, tuple(parts))
        _tag_layout(module, name, shard_dim, parts, tp)
    module._parameters[name] = param
    if param.requires_grad and placement != "shard":
        param.register_hook(_replicate_grad)
    return param


def _check_params4bit(path, weight, style, tp):
    """The 4-bit blocksize refusals, run before anything is sharded."""
    state = weight.quant_state
    blocksize = state.blocksize
    in_features = state.shape[1]
    if in_features % blocksize or blocksize % 2:
        raise ValueError(
            f"Unsloth: 4-bit '{path}': in_features = {in_features} is not a multiple of the quantization "
            f"blocksize {blocksize}; its blocks span rows, which tensor parallelism v1 cannot split."
        )
    if style == ROWWISE and (in_features // tp) % blocksize:
        raise ValueError(
            f"Unsloth: 4-bit '{path}': in_features / tp = {in_features // tp} is not a multiple of the "
            f"quantization blocksize {blocksize}; row sharding would split blocks."
        )


def quant_state_copy(state, device):
    """A bitsandbytes QuantState on `device`; `state` itself (QuantState.to moves in place) is left as is."""
    out = copy.copy(state)
    if getattr(state, "state2", None) is not None:
        out.state2 = copy.copy(state.state2)
    out.to(device)
    return out


def _shard_params4bit(
    path,
    base,
    weight,
    style,
    parts,
    rank,
    tp,
    local_codes = None,
    head_rows = None,
):
    """This rank's 4-bit shard (bitwise slice of the 1-GPU weight); double-quant absmax kept as float32.
    `local_codes`: this rank's packed codes already read (sharded_loading); `weight` then only carries the
    whole QuantState and the storage dtype. `head_rows`: the rows of every rank's key / value heads, equally many
    per rank, where a head is read by more than one rank (_spread_kv_rows)."""
    import bitsandbytes as bnb

    _check_params4bit(path, weight, style, tp)
    state = weight.quant_state
    blocksize = state.blocksize
    out_features, in_features = state.shape
    codes = local_codes
    if codes is None:
        codes = weight.data.reshape(-1).view(torch.uint8).view(out_features, in_features // 2)
    absmax = state.absmax
    if state.nested:
        absmax = bnb.functional.dequantize_blockwise(state.absmax, state.state2) + state.offset
    absmax = absmax.float().view(out_features, in_features // blocksize)
    if head_rows is not None:
        mine = head_rows[rank].to(codes.device)
        codes, absmax = codes.index_select(0, mine), absmax.index_select(0, mine)
        shape = (mine.numel(), in_features)
    elif style == COLWISE:
        if local_codes is None:
            codes = shard_slice(codes, 0, parts, rank, tp)
        absmax = shard_slice(absmax, 0, parts, rank, tp)
        shape = (sum(parts) // tp, in_features)
    else:
        if local_codes is None:
            codes = shard_slice(codes, 1, (in_features // 2,), rank, tp)
        absmax = shard_slice(absmax, 1, (in_features // blocksize,), rank, tp)
        shape = (out_features, in_features // tp)
    storage = weight.data.dtype
    packed = codes.contiguous().view(storage).reshape(-1, 1)
    local_state = bnb.functional.QuantState(
        absmax = absmax.contiguous(),
        shape = torch.Size(shape),
        code = state.code,
        blocksize = blocksize,
        quant_type = state.quant_type,
        dtype = state.dtype,
    )
    new = bnb.nn.Params4bit(
        packed,
        requires_grad = False,
        quant_state = local_state,
        blocksize = blocksize,
        compress_statistics = False,
        quant_type = state.quant_type,
        quant_storage = storage,
        module = base,
        bnb_quantized = True,
    )
    new._unsloth_tp_layout = (style, tuple(parts), rank, tp)
    if head_rows is not None:
        new._unsloth_tp_head_rows = head_rows
    # The 1-GPU QuantState (absmax still double quantized), on the CPU: tp_replica rebuilds the 1-GPU weight.
    new._unsloth_tp_quant_state = quant_state_copy(state, "cpu")
    base._parameters["weight"] = new
    if "quant_state" in base.__dict__:
        base.quant_state = local_state
    return new


def _all_reduce(tensor, group):
    import torch.distributed._functional_collectives as funcol

    out = funcol.all_reduce(tensor.contiguous(), "sum", group)
    wait = getattr(out, "wait", None)
    return wait() if callable(wait) else out


class _CopyToTP(torch.autograd.Function):
    """Identity forward, all-reduce backward: the region input every rank reads in full."""

    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return _all_reduce(grad, ctx.group), None


class _ReduceFromTP(torch.autograd.Function):
    """All-reduce forward, identity backward: the row projection's partial sums."""

    @staticmethod
    def forward(ctx, x, group):
        return _all_reduce(x, group)

    @staticmethod
    def backward(ctx, grad):
        return grad, None


class _BroadcastFromTP(torch.autograd.Function):
    """Broadcast forward from the group's first rank, identity backward: a replicated block's output made bitwise
    equal on every tp rank (CUDA scatter / index_add kernels are not deterministic), its gradient already the same
    everywhere. In the output's own dtype: one copy of its bytes, not a float32 all-reduce of them."""

    @staticmethod
    def forward(ctx, x, group):
        import torch.distributed._functional_collectives as funcol

        out = funcol.broadcast(x.contiguous(), 0, group)  # src: the rank within the group
        wait = getattr(out, "wait", None)
        return wait() if callable(wait) else out

    @staticmethod
    def backward(ctx, grad):
        return grad, None


def _moe_post_hook(module, args, output):
    if module.__dict__.get("_unsloth_tp_gathered"):
        return None  # tp_replica: one rank may run alone
    group = module._unsloth_tp_group

    def sync(y):
        return _BroadcastFromTP.apply(y, group) if y.is_floating_point() else y

    if isinstance(output, torch.Tensor):
        return sync(output)
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return type(output)((sync(output[0]), *output[1:]))
    raise RuntimeError(
        f"Unsloth: tensor parallel replicated mixture-of-experts block {type(module).__name__} returned "
        f"{type(output)}."
    )


# Rank r keeps ceil(E / tp) contiguous experts on the same tokens; one sum all-reduce replaces the mean (no all-to-all).
# Uneven E is padded with zero experts the router never selects; inexact blocks keep the replicated path.
_MOE_SHARD_ENV = "UNSLOTH_TP_MOE_SHARD"
_EXPERT_CALL = ("hidden_states", "top_k_index", "top_k_weights")
# Same args under other names: gpt-oss router_indices/routing_weights, Mxfp4StackedExperts topk_idx/topk_weight.
_EXPERT_CALL_ALIASES = {
    "router_indices": "top_k_index",
    "routing_weights": "top_k_weights",
    "topk_idx": "top_k_index",
    "topk_weight": "top_k_weights",
}
_EXPERT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)
# Frozen block-FP8 expert codes (transformers FP8Experts; e8m0 scale grids): sliced by expert, never computed on here.
_EXPERT_CODE_DTYPES = tuple(
    getattr(torch, n)
    for n in (
        "float8_e4m3fn",
        "float8_e5m2",
        "float8_e4m3fnuz",
        "float8_e5m2fnuz",
        "float8_e8m0fnu",
    )
    if hasattr(torch, n)
)


def moe_shard_enabled():
    import os
    return os.environ.get(_MOE_SHARD_ENV, "1").strip().lower() not in ("0", "false", "off", "no")


def moe_blocks_with_experts(model):
    """Every module with an `experts` child (the block whose experts call takes the routed tokens)."""
    return [m for m in model.modules() if isinstance(m._modules.get("experts"), nn.Module)]


def _experts_chain(block):
    outer = block._modules.get("experts")
    if not isinstance(outer, nn.Module):
        return []
    chain = [outer]
    while isinstance(chain[-1]._modules.get("base_layer"), nn.Module):
        chain.append(chain[-1]._modules["base_layer"])
    return chain


def _plain_float(t):
    return type(t) in (nn.Parameter, torch.Tensor) and t.dtype in _EXPERT_DTYPES


def _plain_expert(t):
    """A plain expert stack cut by a dim-0 slice: 16 / 32-bit, or block-FP8 codes / their scale grids."""
    return (
        type(t) in (nn.Parameter, torch.Tensor) and t.dtype in _EXPERT_DTYPES + _EXPERT_CODE_DTYPES
    )


def _is_packed_expert(t):
    """unsloth_zoo's frozen packed expert stack (NVFP4 / MXFP8 / MXFP4 / block-FP8 codes with their scales)."""
    packed = _loaded_zoo_module("packed_experts")
    check = getattr(packed, "is_packed_expert_param", None)
    return callable(check) and isinstance(t, torch.Tensor) and bool(check(t))


def _packed_expert_problem(p, E, tp):
    """Why the packed stack `p` cannot be cut by expert index over tp, or None. Its codes and every companion
    tensor (block scales, per-expert global scales) are expert-major; a companion with one leading row is shared,
    and an empty one (a GGUF stack without the file's per-expert scale) has nothing to cut."""
    if p.requires_grad:
        return "a trainable packed expert stack"
    if p.dim() < 3 or p.shape[0] != E or not callable(getattr(p, "_init_kwargs", None)):
        return f"a packed expert stack {tuple(p.shape)} not stacked by expert"
    if tp is not None and (E % tp or E // tp < min_local_experts()):
        return f"packed experts: {E} experts do not split into at least {min_local_experts()} per rank over {tp}"
    for key, value in p._init_kwargs().items():
        if (
            isinstance(value, torch.Tensor)
            and value.dim()
            and value.numel()
            and value.shape[0] not in (E, 1)
        ):
            return f"packed experts: {key} {tuple(value.shape)} is not stacked by expert"
    return None


def _packed_expert_slice(p, lo, hi):
    """Experts [lo, hi) of the packed stack `p` (codes and expert-major companions, bitwise), the same class."""
    E = p.shape[0]
    kwargs = dict(p._init_kwargs())
    for key, value in kwargs.items():
        if isinstance(value, torch.Tensor) and value.dim() and value.shape[0] == E:
            kwargs[key] = value[lo:hi].clone()
    new = type(p)(p.data[lo:hi].clone(), requires_grad = False, **kwargs)
    if hasattr(p, "_is_hf_initialized"):
        new._is_hf_initialized = p._is_hf_initialized
    return new


def _shard_expert_packed(owner, name, lo, hi, E, mesh, tp):
    p = owner._parameters[name]
    preload = getattr(p, _EXPERT_PRELOAD, None)
    if preload is not None:
        if preload != (E, tp, tuple(mesh.mesh.tolist())):
            raise ValueError(
                f"Unsloth: the packed experts '{name}' were sharded at load as {preload} (experts, ranks, rank "
                f"ids), not over this mesh; pass the same ep mesh to both."
            )
        new = p
        new.__dict__.pop(_EXPERT_PRELOAD, None)
    else:
        new = _packed_expert_slice(p, lo, hi)
    new._original_shape = torch.Size((hi - lo,) + tuple(p._original_shape)[1:])
    owner._parameters[name] = new
    return new


# A bitsandbytes 4-bit expert stack (zoo moe_utils_bnb4bit: packed [n, 1] bytes, expert-major, logical shape in
# _original_shape) sharded by expert index: rank r keeps the bytes and absmax blocks of experts [lo, hi).
EXPERT_STACK = "expert_stack"
_EXPERT_PRELOAD = "_unsloth_tp_expert_preload"


def _expert_stack_shape(p):
    shape = getattr(p, "_original_shape", None)
    state = getattr(p, "quant_state", None)
    if shape is None and state is not None:
        shape = state.shape
    return None if shape is None else tuple(shape)


def expert_stacks(leaf):
    """The routed expert stacks of an experts module: each parameter whose (logical) dim 0 is num_experts."""
    E = leaf.__dict__.get("num_experts")
    out = []
    for name, p in leaf._parameters.items():
        if p is None:
            continue
        shape = _expert_stack_shape(p) if _is_params4bit(p) else tuple(p.shape)
        preload = getattr(p, _EXPERT_PRELOAD, None)  # cut by expert_parallel_loading: a local stack
        if preload is not None or (shape and shape[0] == E):
            out.append(name)
    return tuple(out)


def _expert_params4bit_problem(p, E, tp):
    """Why the 4-bit expert stack `p` cannot be cut by expert index over tp, or None."""
    state = getattr(p, "quant_state", None)
    shape = _expert_stack_shape(p)
    # Packed [n, 1] bytes, or [E, n / E, 1] from zoo's per-expert pre-quantized stack loader.
    if (
        state is None
        or not getattr(p, "bnb_quantized", False)
        or p.dim() not in (2, 3)
        or p.shape[-1] != 1
        or (p.dim() == 3 and p.shape[0] != E)
    ):
        return "a 4-bit expert stack without its packed bytes / QuantState"
    if shape is None or len(shape) != 3 or tuple(state.shape) != shape:
        return f"a 4-bit expert stack of logical shape {shape} (not one 3-D QuantState)"
    if shape[0] != E:
        return f"a 4-bit expert stack {shape} not stacked by expert"
    if tp is not None and (E % tp or E // tp < 2):
        return f"4-bit experts: {E} experts do not split into at least 2 per rank over tp {tp}"
    # Whole blocks per row (bitsandbytes' CPU dequantize reads rows shorter than a block otherwise), so whole
    # blocks and packed storage elements per expert.
    if shape[-1] % state.blocksize or math.prod(shape[1:]) % (2 * p.element_size()):
        return "4-bit experts whose quantization blocks / packed storage span experts"
    return None


def _expert_params4bit_slice(
    p,
    lo,
    hi,
    module = None,
):
    """Experts [lo, hi) of the 4-bit stack `p`: their packed bytes (bitwise the 1-GPU codes) and float32 absmax
    blocks (double quantization undone, as bitsandbytes dequantizes it), as a new Params4bit."""
    import bitsandbytes as bnb

    state = p.quant_state
    shape = _expert_stack_shape(p)
    per = math.prod(shape[1:])
    flat = p.data.reshape(-1)
    per_element, per_block = per // (2 * flat.element_size()), per // state.blocksize
    absmax = state.absmax
    if state.nested:
        absmax = bnb.functional.dequantize_blockwise(state.absmax, state.state2) + state.offset
    absmax = absmax.float().reshape(-1)[lo * per_block : hi * per_block].clone()
    local_shape = torch.Size((hi - lo,) + shape[1:])
    local_state = bnb.functional.QuantState(
        absmax = absmax,
        shape = local_shape,
        code = state.code,
        blocksize = state.blocksize,
        quant_type = state.quant_type,
        dtype = state.dtype,
    )
    data = flat[lo * per_element : hi * per_element].clone()
    data = data.view(hi - lo, *p.shape[1:]) if p.dim() == 3 else data.unsqueeze(-1)
    new = torch.Tensor._make_subclass(type(p), data, False)
    for attr, value in p.__dict__.items():
        new.__dict__[attr] = value
    new.quant_state = local_state
    new.compress_statistics = False
    new.bnb_quantized = True
    new.module = module if module is not None else getattr(p, "module", None)
    new._original_shape = local_shape
    return new


def _preload_expert_params4bit(owner, p, rank, tp, ranks):
    """sharded_loading: this rank's experts of a just-quantized stack, its logical shape still the whole one (PEFT
    sizes expert LoRA from it); apply_tensor_parallel finishes the shard. None when it cannot be cut. The caller
    installs it (both stacks of a block or neither)."""
    E = owner.__dict__.get("num_experts")  # the owner's count, not the tensor's own leading dim
    if (
        not isinstance(E, int)
        or isinstance(E, bool)
        or E < 2
        or _expert_params4bit_problem(p, E, tp) is not None
    ):
        return None
    per_rank = E // tp
    new = _expert_params4bit_slice(p, rank * per_rank, (rank + 1) * per_rank, owner)
    new._original_shape = torch.Size(_expert_stack_shape(p))
    setattr(new, _EXPERT_PRELOAD, (E, tp, tuple(ranks)))
    return new


def _preload_expert_plain(owner, p, rank, tp, ranks):
    """This rank's experts of a just-loaded 16-bit stack, or None; PEFT still sizes LoRA from the whole stack."""
    E = owner.__dict__.get("num_experts")
    if (
        not isinstance(E, int)
        or isinstance(E, bool)
        or E % tp
        or E // tp < min_local_experts()
        or p.dim() < 2
        or p.shape[0] != E
    ):
        return None
    per_rank = E // tp
    new = nn.Parameter(
        p.detach()[rank * per_rank : (rank + 1) * per_rank].clone(), requires_grad = p.requires_grad
    )
    if hasattr(p, "_is_hf_initialized"):  # or transformers re-initializes the shard
        new._is_hf_initialized = p._is_hf_initialized
    setattr(new, _EXPERT_PRELOAD, (E, tp, tuple(ranks)))
    _patch_param_wrapper_preloaded_shape()
    return new


class _WholeStackShape:
    def __init__(self, param, shape):
        self._param, self.shape = param, torch.Size(shape)

    def dim(self):
        return len(self.shape)

    @property
    def ndim(self):
        return len(self.shape)

    def __getattr__(self, name):
        return getattr(self._param, name)


def _patch_param_wrapper_preloaded_shape():
    try:
        from peft.tuners.lora.layer import ParamWrapper
    except Exception:
        return
    original = ParamWrapper.get_param
    if getattr(original, "_unsloth_ep_preload", False):
        return

    def get_param(self):
        param = original(self)
        preload = getattr(param, _EXPERT_PRELOAD, None)
        if (
            preload is None
            or _is_params4bit(param)
            or not isinstance(param, torch.Tensor)
            or _is_packed_expert(param)  # its _original_shape already holds the whole stack
        ):
            return param
        return _WholeStackShape(param, (preload[0],) + tuple(param.shape[1:]))

    get_param._unsloth_ep_preload = True
    ParamWrapper.get_param = get_param


_ONE_EXPERT_SHARD_ENV = "UNSLOTH_EP_ONE_EXPERT_SHARD"


def min_local_experts():
    import os
    import sys

    if os.environ.get(_ONE_EXPERT_SHARD_ENV, "1").strip().lower() in ("0", "false", "off", "no"):
        return 2
    zoo = sys.modules.get("unsloth_zoo.temporary_patches.moe_utils")
    if zoo is not None and not hasattr(zoo, "_is_one_expert_stack"):
        return 2
    return 1


def _is_one_expert_stack(module):
    try:
        param = module.get_param()
        shape = tuple(getattr(param, "ds_shape", None) or param.shape)
    except Exception:
        return False
    return len(shape) == 3 and shape[0] == 1


def _patch_param_wrapper_one_expert_delta():
    try:
        from peft.tuners.lora.layer import ParamWrapper
    except Exception:
        return
    original = ParamWrapper.get_delta_weight
    if getattr(original, "_unsloth_one_expert", False):
        return

    def get_delta_weight(self, adapter_name, *args, **kwargs):
        delta = original(self, adapter_name, *args, **kwargs)
        if getattr(self, "num_experts", None) != 1 or delta.dim() != 2:
            return delta
        param = self.get_param()
        shape = tuple(getattr(param, "ds_shape", None) or param.shape)
        if len(shape) != 3 or shape[0] != 1:
            return delta
        # Linear's [out, in] delta becomes PEFT's E > 1 layout [1, in, out], or [1, out, in] once swapped
        delta = (
            delta.unsqueeze(0)
            if getattr(self, "_did_swap_in_out_features", False)
            else delta.t().unsqueeze(0)
        )
        if tuple(delta.shape) != shape:
            raise RuntimeError(
                f"Unsloth: a one-expert shard of {self.parameter_name} {shape} got a LoRA delta of shape "
                f"{tuple(delta.shape)}. Set {_ONE_EXPERT_SHARD_ENV}=0 to keep 2 experts per rank."
            )
        return delta

    get_delta_weight._unsloth_one_expert = True
    ParamWrapper.get_delta_weight = get_delta_weight


def _shard_expert_params4bit(owner, name, lo, hi, E, mesh, rank, tp):
    p = owner._parameters[name]
    preload = getattr(p, _EXPERT_PRELOAD, None)
    if preload is not None:
        if preload != (E, tp, tuple(mesh.mesh.tolist())):
            raise ValueError(
                f"Unsloth: the 4-bit experts '{name}' were sharded by sharded_loading as {preload} (experts, "
                f"tp, ranks), not over this tp mesh; pass the same tp mesh to both."
            )
        new = p
        new._original_shape = torch.Size((hi - lo,) + _expert_stack_shape(p)[1:])
        new.__dict__.pop(_EXPERT_PRELOAD, None)
    else:
        new = _expert_params4bit_slice(p, lo, hi, owner)
    new._unsloth_tp_layout = (EXPERT_STACK, (E,), rank, tp)
    owner._parameters[name] = new
    return new


def expert_shard_problem(
    block,
    tp = None,
    packed = True,
):
    """Why `block`'s routed experts cannot be sharded by index over tp exactly, or None when they can. `packed`
    (expert parallel callers): accept zoo's frozen packed stacks (expert parallel slices them; tensor parallel
    cannot regather them) and expert LoRA factors trained swapped against vanilla PEFT's (zoo
    moe_lora_factor_swap: Llama 4, Qwen3-VL-MoE on transformers 5.x). Cutting lora_A rows [E*R] and lora_B
    columns [R*E] by expert does not depend on which stack side they factor, and the expert parallel save writes
    vanilla factors from the gathered ones; tensor parallel's save is not proven on them."""
    chain = _experts_chain(block)
    if not chain:
        return "no `experts` child"
    leaf, wrappers = chain[-1], chain[:-1]
    if isinstance(leaf, (nn.ModuleList, nn.ModuleDict)):
        # transformers 4.x per-expert modules: the block loops them itself (no experts call), so stay replicated
        return "unfused per-expert modules (transformers 4.x layout)"
    E = leaf.__dict__.get("num_experts")
    if not isinstance(E, int) or isinstance(E, bool) or E < 2:
        return "the experts module has no integer num_experts"
    try:
        names = tuple(inspect.signature(type(leaf).forward).parameters)[1:]
    except (TypeError, ValueError):
        names = ()
    if tuple(_EXPERT_CALL_ALIASES.get(n, n) for n in names) != _EXPERT_CALL:
        return f"its experts forward takes {names}, not {_EXPERT_CALL}"
    if not packed and getattr(type(leaf), "_unsloth_expert_lora_factors_swapped", False):
        return "swapped expert LoRA factors"
    lists = sorted(
        name
        for name, child in leaf.named_children()
        if isinstance(child, nn.ModuleList) and len(child) == E and _has_params(child)
    )
    if lists:
        # unsloth_zoo's GptOssExpertsBnb4bit (every load_in_4bit gpt-oss): one Linear4bit per expert, no stack
        return (
            f"per-expert Linear lists ({' / '.join(lists)}): one Linear per expert, not a fused expert stack "
            "(unsloth_zoo's GptOssExpertsBnb4bit, the load_in_4bit gpt-oss layout)"
        )
    if any(_has_params(child) for child in leaf.children()) or any(
        b is not None for b in leaf._buffers.values()
    ):
        return "expert submodules / buffers"
    # Merged QAT-LoRA masters are full [E, ...] tensors, not sliced by expert: the stacks stay replicated.
    if leaf.__dict__.get("_unsloth_qat_lora_merged_stacks"):
        return "merged QAT-LoRA expert masters"
    stacks = expert_stacks(leaf)
    if not stacks:
        return f"no fused expert stack of {E} experts"
    codes = False
    for name, p in leaf._parameters.items():
        if p is None:
            continue
        if _is_params4bit(p):
            preload = getattr(p, _EXPERT_PRELOAD, None)
            if preload is not None:
                local = (preload[0] // preload[1],) + _expert_stack_shape(p)[1:]
                if (
                    preload[0] != E
                    or (tp is not None and preload[1] != tp)
                    or tuple(p.quant_state.shape) != local
                ):
                    return f"{name} was sharded by sharded_loading as {preload}, not for {E} experts over tp {tp}"
                if local[0] < 2:
                    # _shard_moe_experts keeps 2 4-bit experts per rank
                    return f"{name}: 4-bit experts cut to 1 per rank ({preload[0]} over {preload[1]}), not 2"
                continue
            problem = _expert_params4bit_problem(p, E, tp)
            if problem is not None:
                return f"{name}: {problem}"
            continue
        if _is_packed_expert(p):
            if not packed:
                return f"{name} is {type(p).__name__} (packed experts are sharded under expert parallel only)"
            preload = getattr(p, _EXPERT_PRELOAD, None)
            if preload is not None:
                if (
                    preload[0] != E
                    or (tp is not None and preload[1] != tp)
                    or p.shape[0] * preload[1] != E
                    or tuple(p._original_shape)[0] != E
                ):
                    return f"{name} was sharded at load as {preload}, not for {E} experts over {tp}"
                continue
            problem = _packed_expert_problem(p, E, tp)
            if problem is not None:
                return f"{name}: {problem}"
            continue
        codes = codes or p.dtype in _EXPERT_CODE_DTYPES
        preload = getattr(p, _EXPERT_PRELOAD, None)
        if preload is not None and _plain_expert(p):
            if (
                preload[0] != E
                or (tp is not None and preload[1] != tp)
                or p.dim() < 2
                or p.shape[0] * preload[1] != E
            ):
                return f"{name} was sharded by expert_parallel_loading as {preload}, not for {E} experts over {tp}"
            continue
        if not _plain_expert(p) or _preloaded(p) is not None:
            return f"{name} is {type(p).__name__} {p.dtype} (quantized, packed or distributed)"
        if p.dim() < 2 or name not in stacks:
            return f"{name} {tuple(p.shape)} is not stacked by expert"
    if codes and tp is not None and (E % tp or E // tp < min_local_experts()):
        return f"FP8 experts: {E} experts do not split into at least {min_local_experts()} per rank over {tp}"
    for wrapper in wrappers:
        if type(wrapper).__name__ != "ParamWrapper" or not isinstance(
            getattr(wrapper, "lora_A", None), nn.ModuleDict
        ):
            return f"{type(wrapper).__name__} wraps the experts"
        if getattr(wrapper, "parameter_name", None) not in leaf._parameters:
            return "a PEFT wrapper of a non-expert parameter"
        if getattr(wrapper, "num_experts", None) != E or getattr(wrapper, "merged_adapters", None):
            return "merged expert LoRA or a different num_experts"
        own = [n for n, _ in wrapper.named_parameters() if not n.startswith("base_layer.")]
        if any(not n.startswith(("lora_A.", "lora_B.")) for n in own):
            return "expert LoRA beyond lora_A / lora_B (DoRA, embeddings)"
        if any(
            not isinstance(d, nn.Identity) for d in getattr(wrapper, "lora_dropout", {}).values()
        ):
            return "expert lora_dropout"
        for adapter, A in wrapper.lora_A.items():
            B = wrapper.lora_B[adapter] if adapter in wrapper.lora_B else None
            if (
                not isinstance(A, nn.Linear)
                or not isinstance(B, nn.Linear)
                or A.bias is not None
                or B.bias is not None
            ):
                return "expert LoRA bias or non-Linear factors"
            if not (_plain_float(A.weight) and _plain_float(B.weight)):
                return "quantized expert LoRA factors"
            rows = A.weight.shape[0]
            if rows % E or B.weight.shape[1] != rows:
                return f"expert LoRA factors {tuple(A.weight.shape)} / {tuple(B.weight.shape)} do not stack {E} experts"
    return None


def _loaded_zoo_module(name):
    """Never import unsloth_zoo here: its import patches transformers process-wide (empty training logits)."""
    import sys
    return sys.modules.get("unsloth_zoo." + name)


def _lora_b_layout(wrapper = None, adapter = None):
    """Per wrapper: one still on PEFT's forward stays rank-major whatever zoo's process mode is."""
    moe_utils = _loaded_zoo_module("temporary_patches.moe_utils")
    per_wrapper = getattr(moe_utils, "moe_lora_b_layout_for_wrapper", None)
    if callable(per_wrapper) and wrapper is not None:
        return per_wrapper(wrapper, adapter)
    layout = getattr(moe_utils, "moe_lora_b_layout", None)
    if callable(layout):
        return layout()
    return "rank_major"


def _trim_expert_pad(full, dim, groups, experts, padded, per):
    """Drop the zero experts an uneven split padded in: dim is (groups, padded, per), keep (groups, experts, per)."""
    if padded == experts:
        return full
    return (
        full.unflatten(dim, (groups, padded, per)).narrow(dim + 1, 0, experts).flatten(dim, dim + 2)
    )


def _padded_expert_slice(t, dim, groups, per, experts, padded, rank, tp):
    """shard_slice of `t` zero padded from `experts` to `padded` per group, without building the padded stack."""
    count = padded // tp
    start = min(rank * count, experts)
    live = min(count, experts - start)
    src = t.unflatten(dim, (groups, experts, per))
    shape = list(src.shape)
    shape[dim + 1] = count
    local = t.new_empty(shape)
    if live:
        local.narrow(dim + 1, 0, live).copy_(src.narrow(dim + 1, start, live))
    if live < count:
        local.narrow(dim + 1, live, count - live).zero_()
    return local.flatten(dim, dim + 2)


def _shard_expert_param(owner, name, dim, groups, per, E, E_pad, mesh, rank, tp):
    full = owner._parameters[name]
    preload = getattr(full, _EXPERT_PRELOAD, None)
    if preload is not None and not _is_params4bit(full):
        if (
            preload != (E, tp, tuple(mesh.mesh.tolist()))
            or E_pad != E
            or (dim, groups, per) != (0, 1, 1)
        ):
            raise ValueError(
                f"Unsloth: the experts '{name}' were sharded by expert_parallel_loading as {preload} (experts, "
                f"ranks, rank ids), not over this mesh; pass the same ep mesh to both."
            )
        DTensor, _, _, Shard = _dtensor_api()
        shape = torch.Size((E,) + tuple(full.shape[1:]))
        dt = DTensor.from_local(
            full.detach(),
            mesh,
            [Shard(0)],
            run_check = False,
            shape = shape,
            stride = torch.empty(shape, device = "meta").stride(),
        )
        param = _as_param(dt, full)
        owner._parameters[name] = param
        pad = (1, E, E, 1)
        param._unsloth_tp_parts = (0, (E,), pad)
        owner.__dict__.setdefault("_unsloth_tp_layouts", {})[name] = (0, (E,), tp, pad)
        return param
    parts = (E_pad * per,) * groups
    if E_pad == E:
        param = _set_dtensor(owner, name, full, mesh, "shard", parts, dim, rank, tp)
    else:
        local = _padded_expert_slice(full.detach(), dim, groups, per, E, E_pad, rank, tp)
        shape = list(full.shape)
        shape[dim] = sum(parts)
        DTensor, _, _, Shard = _dtensor_api()
        dt = DTensor.from_local(
            local,
            mesh,
            [Shard(dim)],
            run_check = False,
            shape = torch.Size(shape),
            stride = torch.empty(shape, device = "meta").stride(),
        )
        param = _as_param(dt, full)
        owner._parameters[name] = param
    pad = (groups, E, E_pad, per)
    param._unsloth_tp_parts = (dim, parts, pad)
    owner.__dict__.setdefault("_unsloth_tp_layouts", {})[name] = (dim, parts, tp, pad)
    return param


# Experts set this True if routing_weights are dense [tokens, E] by expert ID, False if [tokens, top_k] in slot order.
_ROUTING_BY_EXPERT_ATTR = "_unsloth_routing_weights_by_expert"


def _routing_weights_by_expert(leaf):
    """None when widths decide; gpt-oss experts on transformers 4.x and zoo's are dense, taking E from the width."""
    declared = getattr(leaf, _ROUTING_BY_EXPERT_ATTR, None)
    if declared is not None:
        return bool(declared)
    cls = type(leaf)
    if not cls.__name__.startswith("GptOssExperts"):
        return None
    if cls.__module__.startswith("unsloth_zoo."):
        return True
    import transformers

    return True if int(transformers.__version__.split(".")[0]) < 5 else None


def _dense_routing(shard, index, weights):
    if weights.dim() != 2 or weights.shape[-1] != shard.experts:
        return False
    declared = getattr(shard, "by_expert", None)
    if declared is not None:
        return declared
    return index.shape[-1] != shard.experts


class _ExpertShard:
    """This rank owns global experts [lo, hi) as local 0 .. hi - lo."""

    def __init__(self, block, leaf, lo, hi, per_rank, experts, group):
        self.block, self.leaf, self.group = block, leaf, group
        self.lo, self.hi, self.per_rank, self.experts = lo, hi, per_rank, experts
        self.by_expert = _routing_weights_by_expert(leaf)
        self.swaps = []
        self.full_attrs = []  # (module, attribute, one-GPU value): tp_replica restores these
        self.frozen = {}


def _qat_quantize_stack():
    from .qat_expert_stacks import _quantize_stack
    return _quantize_stack


@contextlib.contextmanager
def _expert_locals(shard):
    saved, quantized = [], []
    try:
        for owner, name in shard.swaps:
            current = owner._parameters.get(name)
            if not _is_dtensor(current):
                continue
            if current.requires_grad:
                local = current.to_local()  # differentiable: the grad lands on the Shard DTensor
            else:
                cached = shard.frozen.get(id(current))
                if cached is None or cached[0] is not current:
                    cached = (current, nn.Parameter(current.to_local(), requires_grad = False))
                    shard.frozen[id(current)] = cached
                local = cached[1]
                held = current._local_tensor
                if local.data_ptr() != held.data_ptr() or local.shape != held.shape:
                    local.data = held  # offload_layers fetched the weight into another slot since
            owner._parameters[name] = local
            saved.append((owner, name, current))
            # Full-finetuning QAT: fake quantize local experts per expert (exact); the pre-hook skips DTensor stacks.
            hooks = owner.__dict__.get("_unsloth_qat_expert_hooks")
            if hooks and name in hooks:
                q, t = hooks[name]
                owner.__dict__[name] = _qat_quantize_stack()(local, q, t)
                quantized.append((owner, name))
        yield
    finally:
        for owner, name in quantized:
            owner.__dict__.pop(name, None)
        for owner, name, current in reversed(saved):
            owner._parameters[name] = current


def _moe_checkpoint_routing():
    return getattr(_loaded_zoo_module("gradient_checkpointing"), "moe_checkpoint_routing", None)


def _expert_call_args(args, kwargs):
    if len(args) > 3:
        return None
    values, kwargs = list(args), dict(kwargs)
    if not values and "x" in kwargs:  # PEFT ParamWrapper.forward(x, *args, **kwargs)
        values.append(kwargs.pop("x"))
    kwargs = {_EXPERT_CALL_ALIASES.get(k, k): v for k, v in kwargs.items()}
    for name in _EXPERT_CALL[len(values) :]:
        if name not in kwargs:
            return None
        values.append(kwargs.pop(name))
    return None if kwargs else values


def _experts_copy(x, group):
    return _CopyToTP.apply(x, group)


def _experts_reduce(y, group):
    return _ReduceFromTP.apply(y, group)


# Eager CUDA index_put_ accumulate sorts and sums in opmath (bitwise repeatable); CPU index_put_ uses storage-dtype
# atomics while index_add_ is serial, so other devices keep index_*. Inductor makes both atomic scatters.
def _rows_gather(x, index):
    """x.index_select(0, index); on CUDA x[index], whose backward is the sorted accumulate."""
    if x.device.type != "cuda":
        return x.index_select(0, index)
    return x[index]


def _rows_add_(out, index, src):
    """out.index_add_(0, index, src); on CUDA a sorted index_put_ accumulate, without atomics."""
    if src.device.type != "cuda":
        return out.index_add_(0, index, src)
    return out.index_put_((index,), src, accumulate = True)


def _rows_sum(rows, index, src):
    """index_add(0, index, src) into zeros (see _rows_add_)."""
    return _rows_add_(src.new_zeros((rows, *src.shape[1:])), index, src)


def _slot_weights(shard, index, weights):
    """Gather dense [tokens, E] weights into slot order; an id of E masks its slot (clamped, owned by no rank)."""
    return weights.gather(1, index.clamp(max = shard.experts - 1))


# Per-layer row counts recompile it; a checkpoint recompute then runs a later layer's graph (CheckpointError).
@torch.compiler.disable
def _sharded_experts(shard, prior, hidden, index, weights):
    dense = weights.dim() == 2
    if dense:
        slots = index
        if index.dim() != 2:
            rows = weights.shape[0]
            width = (
                -1 if rows else (index.shape[-1] if index.dim() > 1 else 1)
            )  # -1 is ambiguous when rows is 0
            slots = index.reshape(rows, width)
        dense = _dense_routing(shard, slots, weights)
        index = slots
    if dense:
        # Checkpoint replay holds [tokens, top_k] until backward, so narrow to slot order before routing.
        weights = _slot_weights(shard, index, weights)
    routing = _moe_checkpoint_routing()
    if routing is not None:
        # Gradient checkpointing replay must select the first pass's (token, slot) pairs.
        index, weights = routing(shard.leaf, index, weights)
    shape, group = hidden.shape, shard.group
    x = hidden.reshape(-1, shape[-1])
    tokens = x.shape[0]
    if tokens == 0:
        # No rows to route: one zero row routed nowhere (dropped below) keeps every grad defined.
        width = index.shape[-1] if index.dim() > 1 else 1
        x = torch.cat([x, x.new_zeros((1, x.shape[-1]))])
        index = index.new_full((1, width), -1)
        weights = weights.new_zeros((1, weights.shape[-1] if weights.dim() > 1 else width))
    rows = x.shape[0]
    index = index.reshape(rows, -1)
    lo, hi = shard.lo, shard.hi
    local = (index >= lo) & (index < hi)
    token, slot = local.nonzero(as_tuple = True)
    empty = token.numel() == 0
    if empty:  # nothing routed here (or only padding experts): one zero-weight row keeps every grad defined
        token = slot = index.new_zeros(1)
    x = _experts_copy(x, group)  # the experts' share of the input gradient is a partial sum over tp
    if weights.requires_grad:
        weights = _experts_copy(weights, group)
    xc = _rows_gather(x, token)
    ic = index.new_zeros((1, 1)) if empty else (index[token, slot] - lo).unsqueeze(1)
    wc = weights.reshape(rows, -1)[token, slot].unsqueeze(1)
    if empty:
        wc = wc * 0
    if dense:
        # Dense experts read E from the weights' width: widen to the local experts.
        wc = wc.new_zeros((wc.shape[0], shard.per_rank)).scatter(1, ic, wc)
    with _expert_locals(shard):
        yc = prior(xc, ic, wc)
    y = _rows_sum(rows, token, yc)
    y = _experts_reduce(y, group)[:tokens]
    return y.reshape(*shape[:-1], y.shape[-1])


def _tp_experts_forward(shard, prior):
    def forward(*args, **kwargs):
        if shard.block.__dict__.get("_unsloth_tp_gathered"):
            return prior(*args, **kwargs)
        call = _expert_call_args(args, kwargs)
        if call is None:
            raise RuntimeError(
                f"Unsloth: tensor parallel sharded experts of {type(shard.block).__name__} were called with "
                f"{len(args)} positional / {sorted(kwargs)} keyword arguments, not {_EXPERT_CALL}. Set "
                f"{_MOE_SHARD_ENV}=0 to keep the experts replicated."
            )
        return _sharded_experts(shard, prior, *call)

    forward._unsloth_tp_experts = True
    return forward


def moe_experts_per_rank(leaf, tp):
    """Experts each rank keeps of `leaf`'s stack: what routing divides expert ids by."""
    # 4-bit stacks keep 2 per rank: a 1-expert bitsandbytes shard is [n, 1] storage PEFT and zoo read as Linear.
    # Packed stacks keep 3-D [1, N, K] in _original_shape, so they can cut to one expert.
    quantized = any(p is not None and _is_params4bit(p) for p in leaf._parameters.values())
    return max(2 if quantized else min_local_experts(), -(-leaf.num_experts // tp))


def _shard_moe_experts(
    block,
    mesh,
    rank,
    tp,
    make_forward = None,
):
    chain = _experts_chain(block)
    leaf, wrappers = chain[-1], chain[:-1]
    E = leaf.num_experts
    per_rank = moe_experts_per_rank(leaf, tp)
    if per_rank == 1:
        _patch_param_wrapper_one_expert_delta()
    E_pad = per_rank * tp
    lo = min(rank * per_rank, E)
    hi = min(lo + per_rank, E)
    shard = _ExpertShard(block, leaf, lo, hi, per_rank, E, mesh.get_group())
    for name in list(leaf._parameters):
        if leaf._parameters[name] is None:
            continue
        if _is_params4bit(leaf._parameters[name]):
            # Frozen, so a plain local Params4bit (E % tp == 0: no padding experts); tp_replica regathers it.
            _shard_expert_params4bit(leaf, name, lo, hi, E, mesh, rank, tp)
            continue
        if _is_packed_expert(leaf._parameters[name]):
            # Frozen packed codes and scales, cut by expert (E % tp == 0); only expert parallel gets here.
            _shard_expert_packed(leaf, name, lo, hi, E, mesh, tp)
            continue
        _shard_expert_param(leaf, name, 0, 1, 1, E, E_pad, mesh, rank, tp)
        shard.swaps.append((leaf, name))
    for wrapper in wrappers:
        for adapter, A in wrapper.lora_A.items():
            B = wrapper.lora_B[adapter]
            b_layout = _lora_b_layout(wrapper, adapter)
            r = A.weight.shape[0] // E
            _shard_expert_param(A, "weight", 0, 1, r, E, E_pad, mesh, rank, tp)
            if b_layout == "rank_major":  # column j is expert j % E
                _shard_expert_param(B, "weight", 1, r, 1, E, E_pad, mesh, rank, tp)
            else:  # grouped_by_expert: r columns per expert
                _shard_expert_param(B, "weight", 1, 1, r, E, E_pad, mesh, rank, tp)
            shard.swaps += [(A, "weight"), (B, "weight")]
            for module, key, full, local in (
                (A, "out_features", r * E, r * per_rank),
                (B, "in_features", r * E, r * per_rank),
            ):
                if isinstance(getattr(module, key, None), int):
                    shard.full_attrs.append((module, key, full))
                    setattr(module, key, local)
    for module in chain:
        if isinstance(module.__dict__.get("num_experts"), int):
            shard.full_attrs.append((module, "num_experts", E))
            module.num_experts = per_rank
    guard = leaf.__dict__.pop("_unsloth_tp_load_guard", None)
    if guard is not None:
        guard.remove()
    outer = chain[0]
    prior = outer.__dict__.get("forward", outer.forward)
    outer.__dict__["_unsloth_tp_experts_prior_forward"] = outer.__dict__.get("forward", _MISSING)
    outer.forward = (make_forward or _tp_experts_forward)(shard, prior)
    block.__dict__["_unsloth_tp_expert_shard"] = shard
    return shard


class _DropoutState:
    """One training forward of a region: where the tensor parallel layout of its activations stands."""

    def __init__(self, module):
        self.kind = module._unsloth_tp_kind
        self.rank, self.tp = module._unsloth_tp_coord
        self.local_heads = module.__dict__.get("_unsloth_tp_heads")
        self.local_width = module._unsloth_tp_local_width  # row projections' local in_features
        self.row_bias = any(_weight(p)[1].bias is not None for p in module._unsloth_tp_row_projs)
        self.phase = 0  # 0: replicated input, 1: column sharded, 2: row partial sums
        self.bypass = 0
        self.path = type(module).__name__


def _full_mask(shape, dim, rank, tp, p, like):
    """The rank-th 1 / tp of the boolean keep mask one process draws for the whole tensor (same RNG draws)."""
    full = list(shape)
    full[dim] *= tp
    with torch._C.DisableTorchFunction():
        mask = F.dropout(torch.ones(full, dtype = like.dtype, device = like.device), p, True) != 0
    return mask.narrow(dim, rank * shape[dim], shape[dim]).contiguous()


class _NativeDropoutScale(torch.autograd.Function):
    """x * mask * scale rounded once from accumulator precision, as ATen's fused native_dropout kernel: its
    forward scale is 1 / (accscalar)(1 - p), its backward native_dropout_backward(grad, mask, 1 / (1 - p))."""

    @staticmethod
    def forward(ctx, x, mask, p):
        acc = torch.float64 if x.dtype == torch.float64 else torch.float32
        ctx.save_for_backward(mask)
        ctx.scale = 1.0 / (1.0 - p)
        scale = 1.0 / torch.tensor(1.0 - p, dtype = acc).item()
        return torch.ops.aten.native_dropout_backward(x, mask, scale)

    @staticmethod
    def backward(ctx, grad):
        (mask,) = ctx.saved_tensors
        return torch.ops.aten.native_dropout_backward(grad, mask, ctx.scale), None, None


def _apply_mask(
    x,
    mask,
    p,
    inplace = False,
):
    """x after dropout with this boolean keep mask, rounded as F.dropout rounds on x's device: ATen's fused
    native_dropout on CUDA / XPU / lazy / privateuse1 (scale applied in accumulator precision), else a noise
    tensor in x's dtype holding the rounded 1 / (1 - p) (Dropout.cpp _dropout_impl)."""
    if x.device.type in ("cuda", "xpu", "lazy", "privateuseone") and 0 < p < 1 and x.numel() > 0:
        y = _NativeDropoutScale.apply(x, mask, p)
        return x.copy_(y) if inplace else y
    noise = mask.to(x.dtype)
    if p < 1:
        noise.div_(1 - p)
    return x.mul_(noise) if inplace else x * noise


def _tp_dropout(
    state,
    input,
    p = 0.5,
    training = True,
    inplace = False,
):
    if not training or p == 0 or state.bypass or state.phase == 0:
        # Replicated activations: every rank draws the same mask as one process (same RNG, same shape).
        return F.dropout(input, p, training, inplace)
    if state.phase == 2:
        if state.row_bias:
            raise RuntimeError(
                f"Unsloth: dropout on the row projection output inside {state.path} runs before its bias, which "
                "tensor parallelism adds after the reduce; set that dropout to 0."
            )
        return F.dropout(
            input, p, training, inplace
        )  # linear in the partial sums: same mask everywhere
    if state.kind == "attention" and input.dim() >= 3 and input.shape[1] == state.local_heads:
        dim = 1  # [batch, local heads, ...]: attention probabilities
    elif state.kind == "mlp" and input.shape[-1] == state.local_width:
        dim = input.dim() - 1  # [..., intermediate / tp]
    else:
        raise RuntimeError(
            f"Unsloth: tensor parallelism cannot tell how the dropout input {tuple(input.shape)} inside "
            f"{state.path} is sharded; set that dropout to 0."
        )
    return _apply_mask(
        input, _full_mask(input.shape, dim, state.rank, state.tp, p, input), p, inplace
    )


_TORCH_SDPA = torch._C._nn.scaled_dot_product_attention


def _dropout_mode_class():
    from torch.overrides import TorchFunctionMode
    class _TPDropoutMode(TorchFunctionMode):
        def __init__(self, state):
            super().__init__()
            self.state = state

        def __torch_function__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            kwargs = kwargs or {}
            if func is F.dropout:
                return _tp_dropout(self.state, *args, **kwargs)
            if func is torch.dropout:
                return _tp_dropout(self.state, *args, **kwargs)
            # torch hands modes the builtin even when F.scaled_dot_product_attention is wrapped.
            if (func is F.scaled_dot_product_attention or func is _TORCH_SDPA) and (
                kwargs.get("dropout_p", args[4] if len(args) > 4 else 0.0) or 0.0
            ) > 0:
                raise RuntimeError(
                    f"Unsloth: {self.state.path} passes dropout_p > 0 to scaled_dot_product_attention, which "
                    "draws the mask inside the kernel and cannot be split over the tp ranks' heads; use the eager "
                    "attention or set the attention dropout to 0."
                )
            if (
                func in _UNSPLIT_DROPOUTS
                and (args[2] if len(args) > 2 else kwargs.get("training", True))
                and (args[1] if len(args) > 1 else kwargs.get("p", 0.5)) > 0
            ):
                raise RuntimeError(
                    f"Unsloth: tensor parallelism supports plain dropout only; {func.__name__} inside "
                    f"{self.state.path} is not supported."
                )
            return func(*args, **kwargs)

    return _TPDropoutMode


_UNSPLIT_DROPOUTS = (
    F.dropout1d,
    F.dropout2d,
    F.dropout3d,
    F.alpha_dropout,
    F.feature_alpha_dropout,
)


def _dropout_region_forward(module, forward):
    """The region forward under _TPDropoutMode in training: masks that slice / match one process's masks."""
    mode_class = _dropout_mode_class()

    def forward_with_tp_dropout(*args, **kwargs):
        if module.__dict__.get("_unsloth_tp_gathered") or not module.training:
            # Not is_grad_enabled: reentrant recompute and first pass must draw the same masks.
            return forward(*args, **kwargs)
        state = _DropoutState(module)
        module.__dict__["_unsloth_tp_dropout"] = state
        try:
            with mode_class(state):
                return forward(*args, **kwargs)
        finally:
            module.__dict__.pop("_unsloth_tp_dropout", None)

    forward_with_tp_dropout.__wrapped__ = forward
    return forward_with_tp_dropout


def _lora_dropout(self, adapter, x):
    """lora_dropout on this projection's input: replicated (column) or this rank's in_features (row)."""
    drop = self.lora_dropout[adapter]
    p = getattr(drop, "p", 0)
    if not (isinstance(drop, nn.Dropout) and drop.training and p > 0):
        return drop(x)
    state = self.__dict__.get("_unsloth_tp_state_of")
    state = state() if state is not None else None
    if state is not None:
        state.bypass += 1
    try:
        if _weight(self)[1].__dict__.get("_unsloth_tp_grouped"):
            # A grouped linear's input [..., G / tp, in_g] holds only this rank's groups: its slice of the mask
            # one process draws for [..., G, in_g].
            rank, tp = self._unsloth_tp_coord
            return _apply_mask(x, _full_mask(x.shape, x.dim() - 2, rank, tp, p, x), p)
        if self._unsloth_tp_style in (
            COLWISE,
            KV_REPLICATED,
        ):  # whole (replicated) input on every rank
            return F.dropout(x, p, True)
        rank, tp = self._unsloth_tp_coord
        return _apply_mask(x, _full_mask(x.shape, x.dim() - 1, rank, tp, p, x), p)
    finally:
        if state is not None:
            state.bypass -= 1


def copy_to_tp(x, group):
    return _CopyToTP.apply(x, group)


def reduce_from_tp(x, group):
    return _ReduceFromTP.apply(x, group)


def _input_name(module):
    """The name of the region forward's first argument (hidden_states, x, ...), for keyword calls."""
    try:
        params = list(inspect.signature(module.forward).parameters.values())
    except (TypeError, ValueError):
        return "hidden_states"
    if params and params[0].kind in (params[0].POSITIONAL_ONLY, params[0].POSITIONAL_OR_KEYWORD):
        return params[0].name
    return "hidden_states"


def _head_param_views(module, install):
    """Install or remove local-head views of per-head parameters (attention sinks): an instance
    attribute shadows the DTensor Parameter, and its grad flows back to the shard."""
    for name in module.__dict__.get("_unsloth_tp_head_params", ()):
        module.__dict__.pop(name, None)
        if install:
            module.__dict__[name] = _local(module._parameters[name])
    for owner, name in module.__dict__.get("_unsloth_tp_child_params", ()):
        owner.__dict__.pop(name, None)  # Gated DeltaNet conv1d channels, read as self.conv1d.weight
        if install:
            owner.__dict__[name] = _local(owner._parameters[name])


def _region_pre_hook(module, args, kwargs):
    if module.__dict__.get("_unsloth_tp_gathered"):
        _head_param_views(module, install = False)
        return None  # tp_replica: whole weights in place, the region runs as on one GPU
    _head_param_views(module, install = True)
    group = module._unsloth_tp_group
    extra = module.__dict__.get("_unsloth_tp_extra_inputs", ())
    for name in (module.__dict__.get("_unsloth_tp_input", "hidden_states"), "hidden_states"):
        if isinstance(kwargs.get(name), torch.Tensor):
            kwargs = dict(kwargs)
            kwargs[name] = copy_to_tp(kwargs[name], group)
            return args, _copy_extra_inputs(kwargs, extra, group)
    if args and isinstance(args[0], torch.Tensor):
        args = (copy_to_tp(args[0], group),) + tuple(args[1:])
        if extra and len(args) > 1:
            raise RuntimeError(
                f"Unsloth: tensor parallel region {type(module).__name__} takes {extra} by keyword only."
            )
        return args, _copy_extra_inputs(kwargs, extra, group)
    raise RuntimeError(
        f"Unsloth: tensor parallel region {type(module).__name__} got no tensor input "
        f"({module.__dict__.get('_unsloth_tp_input', 'hidden_states')})."
    )


def _copy_extra_inputs(kwargs, names, group):
    """copy_to_tp on each further tensor input; one copy per distinct tensor (q / k / v often share one)."""
    if not names:
        return kwargs
    kwargs, copies = dict(kwargs), {}
    for name in names:
        x = kwargs.get(name)
        if isinstance(x, torch.Tensor):
            if id(x) not in copies:
                copies[id(x)] = (x, copy_to_tp(x, group))
            kwargs[name] = copies[id(x)][1]
    return kwargs


def _region_finish(module, y):
    y = reduce_from_tp(y, module._unsloth_tp_group)
    for proj in module._unsloth_tp_row_projs:
        bias = _weight(proj)[1].bias
        if bias is not None:
            y = y + _local_complete(bias).to(y.dtype)
    return y


def _region_views_cleanup_hook(module, args, output):
    _head_param_views(module, install = False)


def _region_post_hook(module, args, output):
    _head_param_views(module, install = False)
    if module.__dict__.get("_unsloth_tp_gathered"):
        return None
    if isinstance(output, torch.Tensor):
        return _region_finish(module, output)
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return type(output)((_region_finish(module, output[0]), *output[1:]))
    raise RuntimeError(
        f"Unsloth: tensor parallel region {type(module).__name__} returned {type(output)}."
    )


def _tp_projection_forward(self, x, *args, **kwargs):
    state_of = self.__dict__.get("_unsloth_tp_state_of")
    state = state_of() if state_of is not None else None
    if state is not None and self._unsloth_tp_style == COLWISE:
        state.phase = max(state.phase, 1)
    out = _tp_projection_compute(self, x)
    if state is not None and self._unsloth_tp_style == ROWWISE:
        state.phase = 2
    return out


class _FrozenUpcastLinear(torch.autograd.Function):
    """F.linear with a frozen weight of another dtype upcast per call; saves the stored weight, not the copy."""

    @staticmethod
    def forward(ctx, x, weight, bias):
        ctx.save_for_backward(weight)
        return F.linear(x, weight.to(x.dtype), bias)

    @staticmethod
    def backward(ctx, grad):
        (weight,) = ctx.saved_tensors
        return grad @ weight.to(grad.dtype), None, None


def _mixed_dtype_linear(x, W, bias):
    """The CPU route keeps frozen projections of a bfloat16 checkpoint in bfloat16 for float32 training (zoo's
    Bf16StoredLinear upcasts them per call); the sharded forward replaces that module forward, so it upcasts the
    same way instead of failing on a float32 x bfloat16 matmul."""
    bias = None if bias is None else bias.to(x.dtype)
    if W.requires_grad or (bias is not None and bias.requires_grad):
        return F.linear(x, W.to(x.dtype), bias)
    return _FrozenUpcastLinear.apply(x, W, bias)


def _tp_projection_compute(self, x):
    weight, base = _weight(self)
    W = _fake_quantized(base, _local(weight))
    bias = (
        base.bias if self._unsloth_tp_style != ROWWISE else None
    )  # row bias: once, after the reduce
    bias = None if bias is None else _local(bias)
    rows = self.__dict__.get("_unsloth_tp_kv_rows")  # KV_REPLICATED: this rank's key / value head
    if rows is not None:
        if not _is_params4bit(W):  # a 4-bit weight already holds only these rows
            W = _kv_rows(W, rows)
        if bias is not None:
            bias = _kv_rows(bias, rows)
    input_dtype = x.dtype
    if base.__dict__.get("_unsloth_tp_grouped"):
        return _tp_grouped_compute(self, base, x, W, bias)
    local = _local_base(base)
    if local is not None:
        local.training = self.training
        out = local(x)
        if bias is not None:
            out = out + bias.to(out.dtype)
    elif base.__dict__.get("_unsloth_tp_packed4") is not None:
        out = _packed4_local_linear(base, x, bias)
    elif _is_params4bit(W):
        import bitsandbytes as bnb

        compute = getattr(base, "compute_dtype", None) or x.dtype
        out = bnb.matmul_4bit(x.to(compute), W.t(), bias = None, quant_state = W.quant_state)
        if bias is not None:
            out = out + bias.to(out.dtype)
        out = out.to(input_dtype)
    elif base.__dict__.get("_unsloth_tp_fp8") is not None:
        out = _fp8_local_linear(base, x, W, bias)
    elif _is_float8_linear(base):
        out = _float8_local_linear(base, x, W, bias)
    elif W.dtype != x.dtype and W.is_floating_point() and not torch.is_autocast_enabled():
        out = _mixed_dtype_linear(x, W, bias)
    else:
        out = F.linear(x, W, bias)
    lora_A = self._modules.get("lora_A")
    if lora_A is None or getattr(self, "disable_adapters", True) or getattr(self, "merged", False):
        return out
    mode = self.__dict__.get("_unsloth_tp_lora_mode", _MISSING)
    if mode is _MISSING:  # a projection not sharded by apply_tensor_parallel (tests)
        mode = _one_gpu_lora_mode(self)
    if torch.is_autocast_enabled():  # the generated forward's own (CUDA) query
        mode = None
    out_dtype = out.dtype
    active = _active_adapter(self) or ()
    for adapter in active:
        if adapter not in lora_A:
            continue
        A = _local(lora_A[adapter].weight)
        B = _local(self.lora_B[adapter].weight)
        if rows is not None:
            B = _kv_rows(B, rows)
        scaling = self.scaling[adapter]
        if mode is not None:
            step = mode
            if (
                step == "lora_guarded"
            ):  # zoo's guard: cast only for a variant or several active adapters
                variant = adapter in (getattr(self, "lora_variant", None) or {})
                step = "lora" if variant or len(active) > 1 else "base"
            if (
                step == "lora"
            ):  # the generated forward keeps result in the LoRA dtype until the loop ends
                out, x = out.to(A.dtype), x.to(A.dtype)
            out = _tp_lora_update(self, adapter, out, x, A, B, scaling, step)
            continue
        x_lora = x if torch.is_autocast_enabled() else x.to(A.dtype)
        x_lora = _lora_dropout(self, adapter, x_lora)
        out = out + (F.linear(F.linear(x_lora, A), B) * scaling).to(out.dtype)
    return out.to(out_dtype)


# Inductor miscompiles addmm in torch 2.8/2.9 compiled blocks; fixed in 2.10 (unsloth#3271).
_TP_LORA_NO_COMPILED_ADDMM = tuple(int(v) for v in torch.__version__.split(".")[:2]) < (2, 10)


def _one_gpu_lora_forward(proj):
    """The generated forward the one-GPU run calls for this layer. When families built under different
    UNSLOTH_FORCE_FLOAT32 values share a process, zoo's _install_lora_forward_variant puts an `unsloth_forward`
    dispatcher on the class whose `_unsloth_variants` maps each flag to its generated forward; resolved here as the
    dispatcher does (the layer's stamp, its base layer's, else the forward installed last, whose flag the
    dispatcher carries), so the variant's own flag and cast line are read, not the dispatcher's."""
    forward = getattr(type(proj), "forward", None)
    variants = getattr(forward, "_unsloth_variants", None)
    if not isinstance(variants, dict) or not variants:
        return forward
    stamp = getattr(proj, "_unsloth_force_float32", None)
    if stamp is None:
        stamp = getattr(proj._modules.get("base_layer"), "_unsloth_force_float32", None)
    default = variants.get(getattr(forward, "_unsloth_force_float32", None))
    variant = variants.get(stamp, default)
    return variant if callable(variant) else None


def _one_gpu_lora_mode(proj):
    """How the one-GPU run computes this layer's low-rank product outside autocast: Unsloth's compiled LoRA
    forward (unsloth_zoo compiler `lora_forward`) in float16 when the layer was built under forced float32
    ("float16", Gemma 3 / 4 on float16 GPUs). Otherwise zoo's _patch_lora_input_cast decides: where PEFT's forward
    branches on autocast itself (bitsandbytes) only x goes to the LoRA dtype and the product runs in the base
    output's dtype ("output"); elsewhere (dense Linear) the generated forward casts result and x to the LoRA dtype,
    so the product runs in the LoRA weights' dtype, either always ("lora") or, in newer zoo, only for a LoRA variant
    or several active adapters, a single vanilla adapter keeping x and the base output's dtype ("lora_guarded",
    resolved per adapter at call time). Read from the generated forward's own cast line. None when the class
    keeps PEFT's forward, which casts x to the LoRA weights' dtype (the float32 product), or the generated cast
    cannot be told. Read once at shard time."""
    forward = _one_gpu_lora_forward(proj)
    if getattr(forward, "__name__", "") != "unsloth_forward":
        return None
    flag = getattr(forward, "_unsloth_force_float32", "0")
    if str(flag) != "0":  # zoo builds the forced template for every UNSLOTH_FORCE_FLOAT32 but "0"
        return "float16"
    # zoo's _patch_lora_input_cast: a PEFT forward already branching on autocast keeps its own x cast.
    try:
        original = inspect.getsource(forward._unsloth_original_forward)
    except (AttributeError, OSError, TypeError):
        return None
    if "torch.is_autocast_enabled()" in original:
        return "output"
    return _generated_lora_cast_mode(_generated_lora_source(forward, original))


# The guard zoo's _patch_lora_input_cast writes before `result, x = result.to(lora_A.weight.dtype), ...`.
_LORA_CAST_LINE = re.compile(
    r"^\s*if (.+?): result, x = result\.to\(lora_A\.weight\.dtype\), x\.to\(lora_A\.weight\.dtype\)\s*$",
    re.MULTILINE,
)
_LORA_CAST_GUARDS = {
    "not torch.is_autocast_enabled()": "lora",
    "not torch.is_autocast_enabled() and (active_adapter in getattr(self, 'lora_variant', {}) "
    "or len(self.active_adapters) > 1)": "lora_guarded",
}


def _generated_lora_source(forward, original):
    """The generated forward's source (zoo writes it to unsloth_compiled_cache), else zoo's own rewrite of the
    original PEFT source; None when neither is readable."""
    try:
        return inspect.getsource(forward)
    except (OSError, TypeError):
        pass
    try:
        from unsloth_zoo import compiler as zoo_compiler

        source = textwrap.dedent(original)
        source = zoo_compiler._patch_lora_update(source)
        return zoo_compiler._patch_lora_input_cast(source, force_float32 = False)
    except Exception:
        return None


def _generated_lora_cast_mode(source):
    if not source:
        return None
    guards = set()
    for found in _LORA_CAST_LINE.finditer(source):
        try:
            guards.add(ast.unparse(ast.parse(found.group(1).strip(), mode = "eval")))
        except SyntaxError:
            return None
    known = {ast.unparse(ast.parse(k, mode = "eval")): v for k, v in _LORA_CAST_GUARDS.items()}
    modes = {known.get(g) for g in guards}
    if len(modes) != 1 or None in modes:  # no cast, an unknown guard, or several: never a guess
        return None
    return modes.pop()


def _tp_lora_update(proj, adapter, out, x, A, B, scaling, mode):
    """out + scaling * B(A(x)) rounded as the one-GPU compiled LoRA forward (`mode` from _one_gpu_lora_mode):
    the generated input casts, dropout, x @ A, then one addmm in the result's dtype, restored to out's dtype.
    The float32 product used before gave the tp ranks LoRA gradients the one-GPU run never computes (under
    forced float32 the one-GPU float16 product flushes the small loss-scaled gradients of Gemma-4's upper
    layers), so Gemma-4 tp=2 trained off the one-GPU curve."""
    result = out
    if mode == "float16":  # COMPILED_LORA_FORWARD_forced_float32: x as the layer received it
        xA = _lora_dropout(proj, adapter, x.to(torch.float16)) @ A.to(torch.float16).t()
    else:  # COMPILED_LORA_FORWARD after the generated cast: dropout before the cast to the result's dtype
        if mode == "output":  # PEFT's own x cast; "lora" arrives cast, "base" keeps x as received
            cast = getattr(proj, "_cast_input_dtype", None)
            x = cast(x, A.dtype) if cast is not None else x.to(A.dtype)
        xA = _lora_dropout(proj, adapter, x).to(result.dtype) @ A.to(result.dtype).t()
    dtype = result.dtype
    xA, Bt = xA.to(dtype), B.to(dtype).t()
    if _TP_LORA_NO_COMPILED_ADDMM and torch.compiler.is_compiling():
        return (result + scaling * (xA @ Bt)).to(out.dtype)
    shape = result.shape
    flat = torch.addmm(
        result.reshape(-1, shape[-1]),
        xA.reshape(-1, xA.shape[-1]),
        Bt,
        alpha = scaling,
    )
    return flat.view(shape).to(out.dtype)


def _tp_grouped_compute(self, base, x, W, bias):
    """Block-diagonal grouped linear (DeepSeek-V4.1 o_a_proj, input [..., G, in_g]) sharded by whole
    groups: each rank gets G/tp groups; lora_A replicated, lora_B sharded."""
    if _is_params4bit(W):
        raise RuntimeError(
            "Unsloth: tensor parallelism does not shard a 4-bit grouped linear; keep o_a_proj in 16-bit "
            "(llm_int8_skip_modules)."
        )
    groups = x.shape[-2]
    in_g = W.shape[-1]
    out = torch.einsum("...gi,goi->...go", x, W.view(groups, -1, in_g).to(x.dtype))
    if bias is not None:
        out = out + bias.view(groups, -1).to(out.dtype)
    lora_A = self._modules.get("lora_A")
    if lora_A is None or getattr(self, "disable_adapters", True) or getattr(self, "merged", False):
        return out
    if not getattr(self, "_unsloth_grouped_lora", False):
        raise RuntimeError(
            "Unsloth: LoRA on a grouped linear needs Unsloth's grouped LoRA layer "
            "(unsloth.models.grouped_linear_lora.register_grouped_linear_lora before get_peft_model)."
        )
    for adapter in _active_adapter(self) or ():
        if adapter not in lora_A:
            continue
        A = _local(lora_A[adapter].weight)
        B = _local(self.lora_B[adapter].weight)
        scaling = self.scaling[adapter]
        x_lora = x if torch.is_autocast_enabled() else x.to(A.dtype)
        x_lora = _lora_dropout(self, adapter, x_lora)
        low_rank = F.linear(x_lora, A)
        delta = torch.einsum("...gr,gor->...go", low_rank, B.view(groups, -1, B.shape[-1]))
        out = out + (delta * scaling).to(out.dtype)
    return out


def _decoder_of(inner):
    get_decoder = getattr(inner, "get_decoder", None)
    if not callable(get_decoder):
        return None
    try:
        decoder = get_decoder()
    except Exception:
        return None
    return decoder if isinstance(decoder, nn.Module) else None


_MISSING = object()


def _tp_chain(model):
    """`model` and every wrapper level below it (PeftModel -> LoraModel -> CausalLM -> decoder)."""
    chain, m = [], model
    while isinstance(m, nn.Module) and all(m is not c for c in chain) and len(chain) < 8:
        chain.append(m)
        modules = m.__dict__.get("_modules") or {}
        m = modules.get("base_model") or modules.get("model")
    inner = _unwrap(model)
    for extra in (inner, _decoder_of(inner)):
        if isinstance(extra, nn.Module) and all(extra is not c for c in chain):
            chain.append(extra)
    return chain


def _tp_export_active():
    from . import tp_replica
    return bool(tp_replica._ACTIVE)


def _refuse_peft_unload(model):
    from .peft_unload_guard import refuse_peft_unload
    refuse_peft_unload(
        model,
        "tensor parallel",
        _tp_export_active,
        advice = ", or generate with `model.generate(...)` on the tensor parallel model directly",
    )


def is_tensor_parallel(model) -> bool:
    """True when apply_tensor_parallel sharded `model`, a wrapper level below it, or any module inside it."""
    if not isinstance(model, nn.Module):
        return getattr(model, _TP_FLAG, None) is not None
    try:
        chain = _tp_chain(model)
    except Exception:
        chain = [model]
    if any(m.__dict__.get(_TP_FLAG) is not None for m in chain):
        return True
    return any(m.__dict__.get("_unsloth_tp_style") is not None for m in model.modules())


def _default_mesh(model):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    if not dist.is_initialized():
        raise RuntimeError(
            "Unsloth: apply_tensor_parallel needs an initialized process group (torchrun) or a tp_mesh."
        )
    device = _compute_device(model, torch.device("cpu"))
    return init_device_mesh(device.type, (dist.get_world_size(),), mesh_dim_names = ("tp",))


def _host_served_params(model):
    """ids of parameters of lookup tables served from (or loaded into) host memory."""
    ids = set()
    for module in model.modules():
        if getattr(module, "_unsloth_offload_hooks_installed", False) or getattr(
            module, "_unsloth_fsdp2_cpu_lookup", False
        ):
            ids.update(id(p) for p in module.parameters())
    for module in _host_loaded_modules(model):
        ids.update(id(p) for p in module.parameters())
    return ids


# Also set on the weight: post-load patching installs a new Embedding module over the same weight.
_HOST_LOADED = "_unsloth_tp_host_loaded"
_HOST_PINNED = "_unsloth_tp_host_pinned"
_HOST_MODEL = "_unsloth_tp_host_load_model"


def _input_embedding_host_loaded(model, embed):
    """Marked, or unhooked on the CPU in a host-loaded model (rebuilding the weight drops marks)."""
    if _is_host_loaded(embed):
        return True
    weight = embed.__dict__.get("_parameters", {}).get("weight")
    if weight is None or weight.device.type != "cpu":
        return False
    if getattr(embed, "_unsloth_offload_hooks_installed", False) or getattr(
        embed, "_unsloth_fsdp2_cpu_lookup", False
    ):
        return False
    return any(level.__dict__.get(_HOST_MODEL, False) for level in _tp_chain(model))


def _is_host_loaded(module):
    weight = module.__dict__.get("_parameters", {}).get("weight")
    if weight is None or weight.device.type != "cpu":
        return False
    return bool(
        module.__dict__.get(_HOST_LOADED, False) or weight.__dict__.get(_HOST_LOADED, False)
    )


def _host_load_embedding(model, mesh, device):
    """Input embedding apply_tensor_parallel would serve from host, judged on the meta model, or None.
    Per rank is safe: apply_tensor_parallel agrees over the tp group and returns unserved tables to the GPU."""
    import torch.distributed as dist

    from .fsdp2_perf import _env_tristate

    forced = _env_tristate("UNSLOTH_TP_EMBED_ON_CPU")
    fraction = TPConfig.host_input_embedding
    if forced is False or (forced is None and (not fraction or fraction <= 0)):
        return None
    if device.type not in _ACCELERATOR_TYPES or mesh.device_type != device.type:
        return None
    if dist.is_initialized() and mesh.size() != dist.get_world_size():
        return None
    try:
        embed = model.get_input_embeddings()
        head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    except Exception:
        return None
    if not isinstance(embed, nn.Embedding):
        return None
    params = list(embed.parameters())
    if len(params) != 1 or params[0] is not embed.weight:
        return None
    weight = embed.weight
    if type(weight) is not nn.Parameter or not weight.is_floating_point():
        return None
    if head is not None and any(p is weight for p in head.parameters()):
        return None  # tied: lm_head reads the same table
    owners = sum(1 for m in model.modules() for p in m.parameters(recurse = False) if p is weight)
    if owners != 1:
        return None
    if forced is None:
        total = getattr(torch, device.type).get_device_properties(device).total_memory
        if weight.numel() * weight.element_size() < fraction * total:
            return None
    return embed


def _mark_host_loaded(model, embed):
    embed.__dict__[_HOST_LOADED] = True
    embed.weight.__dict__[_HOST_LOADED] = True
    model.__dict__[_HOST_MODEL] = True
    try:
        from .vision import _pin_device_to_decoder
        if _pin_device_to_decoder(model):
            model.__dict__[_HOST_PINNED] = True
    except Exception:
        pass


def _host_loaded_modules(model):
    marked = [m for m in model.modules() if _is_host_loaded(m)]
    try:
        embed = model.get_input_embeddings()
    except Exception:
        embed = None
    if (
        isinstance(embed, nn.Module)
        and all(embed is not m for m in marked)
        and _input_embedding_host_loaded(model, embed)
    ):
        marked.append(embed)
    return marked


def _host_table_home(model):
    """First accelerator parameter's device (skip meta: storage-free meta params exist), else first non-CPU."""
    skip = _host_served_params(model)
    fallback = None
    for param in model.parameters():
        if id(param) in skip:
            continue
        device = param.to_local().device if _is_dtensor(param) else param.device
        if device.type not in ("cpu", "meta"):
            return device
        if fallback is None and device.type != "cpu":
            fallback = device
    return fallback


def cast_host_read_tables(
    model,
    do_forced_float32 = False,
    correct_dtype = None,
):
    """Cast host-read embeddings in place before the zoo dtype pass, whose module.to() on host holds both copies."""
    converted = 0
    for module in _host_loaded_modules(model):
        weight = module.weight
        if hasattr(weight, "_pre_set_compute_dtype"):
            continue  # the pass casts it to its own pin
        if do_forced_float32:
            target = getattr(module, "_pre_set_compute_dtype", torch.float16)
        elif correct_dtype == torch.float16 and weight.dtype == torch.bfloat16:
            if any(
                hasattr(m, "_pre_set_compute_dtype") and any(c is module for c in m.modules())
                for m in model.modules()
            ):
                continue  # a module pin decides
            target = torch.float16
        else:
            continue
        if (
            target == weight.dtype
            or not weight.dtype.is_floating_point
            or weight.element_size() != torch.empty(0, dtype = target).element_size()
            or not weight.data.is_contiguous()
        ):
            continue
        src = weight.data.view(-1)
        dst = src.view(target)
        step = max(1, _READ_SLICE_BYTES // src.element_size())
        with torch.no_grad():
            for start in range(0, src.numel(), step):
                dst[start : start + step].copy_(src[start : start + step].to(target))
        weight.data = weight.data.view(target)
        converted += 1
    return converted


def _return_host_loaded(model, served):
    """Move host-read tables apply_tensor_parallel does not serve from host back to the GPU."""
    marked = _host_loaded_modules(model)
    device = _host_table_home(model) if marked else None
    try:
        outer = model.get_input_embeddings()
    except Exception:
        outer = None
    moved = 0
    for module in marked:
        if module is served:
            continue
        module.__dict__.pop(_HOST_LOADED, None)
        module.weight.__dict__.pop(_HOST_LOADED, None)
        if getattr(module, "_unsloth_offload_hooks_installed", False) or getattr(
            module, "_unsloth_fsdp2_cpu_lookup", False
        ):
            continue
        # trainable_token_indices: the PEFT wrapper made its own host tensors too.
        target = module
        if (
            isinstance(outer, nn.Module)
            and outer is not module
            and any(m is module for m in outer.modules())
        ):
            target = outer
        if device is not None and device.type != "cpu":
            if any(t.device.type == "cpu" for t in (*target.parameters(), *target.buffers())):
                target.to(device)
                moved += 1
    offloaded = any(
        getattr(m, "_unsloth_offload_hooks_installed", False)
        and any(p.device.type == "cpu" for p in m.parameters())
        for m in model.modules()
    )
    if served is None and not offloaded:
        for level in _tp_chain(model):
            level.__dict__.pop(_HOST_MODEL, None)
            if level.__dict__.pop(_HOST_PINNED, False):
                level._unsloth_embedding_offloaded = False
    return moved


def _compute_device(model, default = None):
    """First parameter's device, skipping host-served tables (embed_tokens is often first)."""
    skip = _host_served_params(model)
    for param in model.parameters():
        if id(param) in skip:
            continue
        return param.to_local().device if _is_dtensor(param) else param.device
    return default


def _host_input_embedding(model, tp_mesh, fraction):
    """Frozen, untied input embedding of at least `fraction` of the GPU to serve from host, or None.
    tp must span the whole world (dp / pp wrap or split the model later). Collective: ranks decide alike."""
    import torch.distributed as dist

    from .fsdp2_perf import _env_tristate

    forced = _env_tristate("UNSLOTH_TP_EMBED_ON_CPU")
    if forced is False or (forced is None and (not fraction or fraction <= 0)):
        return None
    if dist.is_initialized() and tp_mesh.size() != dist.get_world_size():
        return None
    pick = _host_embedding_candidate(model, forced, fraction)
    if tp_mesh.device_type in _ACCELERATOR_TYPES and tp_mesh.size() > 1:
        backend = getattr(torch, tp_mesh.device_type)
        flag = torch.tensor(
            [int(pick is not None)],
            device = torch.device(tp_mesh.device_type, backend.current_device()),
        )
        dist.all_reduce(flag, op = dist.ReduceOp.MIN, group = tp_mesh.get_group())
        if not flag.item():
            return None
    return pick


def _host_embedding_candidate(model, forced, fraction):
    try:
        embed = model.get_input_embeddings()
        head = model.get_output_embeddings() if hasattr(model, "get_output_embeddings") else None
    except Exception:
        return None
    if not isinstance(embed, nn.Embedding) or any(
        getattr(embed, flag, False)
        for flag in ("_unsloth_offload_hooks_installed", "_unsloth_fsdp2_cpu_lookup")
    ):
        return None
    params = list(embed.parameters())
    if len(params) != 1 or params[0] is not embed.weight:
        return None
    weight = embed.weight
    host_loaded = _input_embedding_host_loaded(model, embed)
    if (
        weight.requires_grad
        or type(weight) is not nn.Parameter
        or not weight.is_floating_point()
        or weight.device.type
        not in ((*_ACCELERATOR_TYPES, "cpu") if forced or host_loaded else _ACCELERATOR_TYPES)
        or getattr(weight, "_unsloth_tp_full_shape", None) is not None
    ):
        return None
    if head is not None and any(
        p is weight or p.data_ptr() == weight.data_ptr() for p in head.parameters()
    ):
        return None  # tied: lm_head reads the same table
    owners = sum(1 for m in model.modules() for p in m.parameters(recurse = False) if p is weight)
    if owners != 1:
        return None
    if forced is None:
        device = _host_table_home(model) if host_loaded else weight.device
        if device is None or device.type not in _ACCELERATOR_TYPES:
            return None
        total = getattr(torch, device.type).get_device_properties(device).total_memory
        if weight.numel() * weight.element_size() < fraction * total:
            return None
    return embed


def _serve_embedding_from_host(model, embed, rank):
    """Table on CPU, only looked-up rows go to the GPU, as native FSDP2 does (#18028)."""
    from .fsdp2_native import _offload_lookup_table, _serve_lookups_from_cpu

    nbytes = embed.weight.numel() * embed.weight.element_size()
    if embed.weight.device.type == "cpu" and not _input_embedding_host_loaded(model, embed):
        # UNSLOTH_TP_EMBED_ON_CPU = 1 on a CPU mesh (a host-loaded table is hooked like a GPU one)
        _serve_lookups_from_cpu(embed)
    else:
        with contextlib.redirect_stdout(None) if rank != 0 else contextlib.nullcontext():
            _offload_lookup_table(model, embed)
    _print_rank0(
        f"Unsloth: tensor parallel serves the frozen input embedding ({nbytes / 2**30:.2f} GiB) from CPU "
        "memory instead of replicating it on every GPU (UNSLOTH_TP_EMBED_ON_CPU=0 keeps it on the GPU)."
    )


def _replica_generate(level, prior):
    """generate on a tensor parallel level: every rank gathers a whole replica first (tp_replica)."""

    def generate(*args, **kwargs):
        from .tp_replica import tp_generate
        return tp_generate(level, prior, args, kwargs)

    generate._unsloth_tp_generate = True
    return generate


def _cache_in_use(past):
    if past is None:
        return False
    length = getattr(past, "get_seq_length", None)
    if callable(length):
        try:
            return int(length()) > 0
        except Exception:
            return True
    try:
        return len(past) > 0
    except TypeError:
        return True


def _replica_in(module):
    """A whole replica is gathered (tp_replica: generate / for_inference): the forward runs as on one GPU. A
    wrapper installed over forward_without_cache after apply_tensor_parallel (the GRPO hidden states forward)
    keeps calling it, so the check lives here and not only in the forward swap of tp_replica."""
    root = module.__dict__.get("_unsloth_tp_root")
    if root is None:
        return False
    from .tp_replica import replica_active

    return replica_active(root)


def _refuse_cached_forward(module):
    """Refuse a filled KV cache (instance attribute: LoraModel calls self.model.forward directly)."""
    forward = module.forward
    try:
        names = list(inspect.signature(forward).parameters)
    except (TypeError, ValueError):
        names = []
    # transformers 5.24 renamed past_key_values to cache.
    name = next((n for n in ("cache", "past_key_values") if n in names), None)
    index = names.index(name) if name is not None else None

    def forward_without_cache(*args, **kwargs):
        past = next(
            (
                kwargs[n]
                for n in ("cache", "past_key_values", "past_key_value")
                if kwargs.get(n) is not None
            ),
            None,
        )
        if past is None and index is not None and len(args) > index:
            past = args[index]
        if (
            _cache_in_use(past)
            and not _replica_in(module)
            and "_unsloth_pp_driver" not in module.__dict__  # its stages keep their shards' caches
        ):
            raise RuntimeError(
                "Unsloth: cached decoding (past_key_values) is not supported on a tensor parallel model in "
                "v1; save the adapter (save_tp_adapter) and generate on one GPU."
            )
        return forward(*args, **kwargs)

    forward_without_cache.__wrapped__ = forward
    module.__dict__["forward"] = forward_without_cache


def _mark_tokenizers(chain):
    """The tokenizer Unsloth keeps on the model saves once per tensor parallel world (save.py)."""
    for level in chain:
        tokenizer = level.__dict__.get("_saved_temp_tokenizer")
        if tokenizer is not None and hasattr(tokenizer, "__dict__"):
            from .tp_replica import mark_world_save
            mark_world_save(tokenizer)


def _has_lora_dropout(model):
    return any(
        "lora_dropout" in name and isinstance(m, nn.Dropout) and m.p > 0
        for name, m in model.named_modules()
    )


def _global_rank0(group):
    import torch.distributed as dist
    return dist.get_global_rank(group, 0)


def _sync_rng(group, dist_rank0):
    import torch.distributed as dist

    from ..parallel_env import _local_accelerator

    accelerator = _local_accelerator(torch)
    backend = getattr(torch, accelerator) if accelerator is not None else None
    states = [torch.get_rng_state()]
    if backend is not None and backend.is_initialized():
        states.append(backend.get_rng_state())
    dist.broadcast_object_list(states, src = dist_rank0, group = group)
    torch.set_rng_state(states[0])
    if len(states) > 1 and backend is not None:
        backend.set_rng_state(states[1].cpu())


_HOST_SLICE_BYTES = 256 << 20


def _collective(tensor, group, op):
    """op(tensor) in place. NCCL carries no CPU tensors: a weight the loader keeps in host RAM (Qwen4's n-gram
    table, trained in full finetuning) or its gradient visits the GPU in slices."""
    device = _flag_device(group)
    if tensor.device.type != "cpu" or device.type == "cpu":
        op(tensor)
    else:
        _collective_in_slices(tensor, device, op)


def _collective_in_slices(tensor, device, op):
    dense = tensor if tensor.is_contiguous() else tensor.contiguous()
    for part in dense.view(-1).split(max(1, _HOST_SLICE_BYTES // tensor.element_size())):
        staged = part.to(device, copy = True)
        op(staged)
        part.copy_(staged)
    if dense is not tensor:
        tensor.copy_(dense)


def _sync_trainable(
    model,
    group,
    src,
    skip = (),
):
    """Every tp rank starts from rank `src`'s trainable weights. skip: ids of the ones only some ranks hold."""
    import torch.distributed as dist
    with torch.no_grad():
        for param in model.parameters():
            if id(param) in skip:
                continue
            # sharded_loading slices differ per rank (read from the same checkpoint)
            if (
                param.requires_grad
                and _preloaded(param) is None
                and getattr(param, _EXPERT_PRELOAD, None) is None
            ):
                _collective(param.data, group, lambda t: dist.broadcast(t, src = src, group = group))


def _set_local_heads(module, region, tp):
    heads = region.heads // tp
    if region.kv_spread:
        kv_heads = heads  # one key / value head per local query head
    else:
        kv_heads = 1 if region.kv_replicated else region.kv_heads // tp
    # What tp_replica puts back while a whole replica is gathered.
    module.__dict__["_unsloth_tp_saved_attrs"] = {
        name: module.__dict__.get(name, _MISSING)
        for name in (
            "num_heads",
            "num_key_value_heads",
            "num_attention_heads",
            "num_kv_heads",
            "num_key_value_groups",
            "config",
        )
    }
    module._unsloth_tp_heads = heads
    module._unsloth_tp_kv_heads = kv_heads
    for name, value, always in (
        ("num_heads", heads, True),
        ("num_key_value_heads", kv_heads, True),
        ("num_attention_heads", heads, False),
        ("num_kv_heads", kv_heads, False),
    ):
        if always or isinstance(module.__dict__.get(name), int):
            module.__dict__[name] = value
    if isinstance(getattr(module, "num_key_value_groups", None), int):
        # repeat_kv / GQA grouping: local query heads per local key / value head (changes when KV is replicated).
        module.__dict__["num_key_value_groups"] = heads // kv_heads
    config = module.__dict__.get("config")
    if config is None:
        return
    try:
        source = _forward_source(module)
    except (OSError, TypeError):
        source = ""
    if _GLOBAL_HEAD_READS.search(source) and "_unsloth_tp_heads" not in source:
        # Per-module config copy with local counts (Phi3 fused qkv); the shared config is left alone.
        local = copy.copy(config)
        local.num_attention_heads = heads
        if _config_value(config, "num_key_value_heads") is not None:
            local.num_key_value_heads = kv_heads
        module.__dict__["config"] = local


# Vocab-parallel output head (opt in: TPConfig(vocab_parallel_head = True) or UNSLOTH_TP_VOCAB_PARALLEL=1). The
# untied lm_head's rows (and a LoRA lora_B's rows) shard over tp; lora_A stays replicated with its gradient summed.
# lm_head(x) returns the whole logits (all-gather), so every caller stays correct; the loss path of
# models/llama.py calls vocab_parallel_cross_entropy instead and never builds the whole-vocabulary logits.
_VOCAB_PARALLEL_ENV = "UNSLOTH_TP_VOCAB_PARALLEL"
_VOCAB_PARALLEL = "_unsloth_vocab_parallel"
# Bytes of float32 logits per rank per chunk of the vocab-parallel cross entropy.
_VOCAB_CHUNK_BYTES = 256 * 2**20
# Engagement counters, read by tests: whole-logit gathers and vocab-parallel cross entropy calls.
VOCAB_PARALLEL_CALLS = {
    "gather": 0,
    "cross_entropy": 0,
    "rows": 0,
    "label_checks": 0,
    "log_probs": 0,
    "log_prob_rows": 0,
    "weight_gather": 0,
}
# Live vocab-parallel heads: lets an RL scorer handed only a (cast) weight find its module, and so its LoRA.
_VOCAB_HEADS = weakref.WeakSet()
# cast weight -> head, so a scorer's cached fp32 copy is matched once.
_VOCAB_CASTS = {}
_VOCAB_ORDER = [0]
_VOCAB_LOGPROB_ENV = "UNSLOTH_TP_VOCAB_PARALLEL_LOGPROBS"
_VOCAB_CE_COMPACT_ENV = "UNSLOTH_TP_VOCAB_CE_COMPACT"
_VOCAB_CE_CHECK_LABELS_ENV = "UNSLOTH_TP_VOCAB_CE_CHECK_LABELS"


def _vocab_parallel_requested(config):
    import os
    env = os.environ.get(_VOCAB_PARALLEL_ENV, "").strip().lower()
    return bool(config.vocab_parallel_head) or env in ("1", "true", "yes", "on")


def _all_reduce_max(tensor, group):
    import torch.distributed._functional_collectives as funcol

    out = funcol.all_reduce(tensor.contiguous(), "max", group)
    wait = getattr(out, "wait", None)
    return wait() if callable(wait) else out


class _GatherVocabFromTP(torch.autograd.Function):
    """All-gather the per-rank vocab slices along the last dim; backward keeps this rank's slice (every rank
    computes the same loss from the same whole logits, so no reduction)."""

    @staticmethod
    def forward(ctx, y, group, rank, tp):
        import torch.distributed._functional_collectives as funcol

        ctx.rank, ctx.width = rank, y.shape[-1]
        flat = y.reshape(-1, ctx.width).contiguous()
        out = funcol.all_gather_tensor(flat, 0, group)
        wait = getattr(out, "wait", None)
        out = wait() if callable(wait) else out
        out = (
            out.view(tp, flat.shape[0], ctx.width)
            .permute(1, 0, 2)
            .reshape(*y.shape[:-1], tp * ctx.width)
        )
        return out

    @staticmethod
    def backward(ctx, grad):
        return grad.narrow(-1, ctx.rank * ctx.width, ctx.width).contiguous(), None, None, None


def is_vocab_parallel_head(module) -> bool:
    return bool(module is not None and module.__dict__.get(_VOCAB_PARALLEL))


def _vocab_head_refusal(model, head, embed, tp, chain):
    """Why the output head cannot shard by vocab rows, or None."""
    if any(level.__dict__.get("_unsloth_pp") is not None for level in chain):
        return "pipeline parallelism (the head lives on the last stage only)"
    if not isinstance(head, nn.Module):
        return "the model has no output embedding (get_output_embeddings)"
    if "original_module" in head._modules or "modules_to_save" in head._modules:
        return "a PEFT modules_to_save copy of lm_head"
    weight, base = _weight(head)
    if not isinstance(base, nn.Linear) or weight is None or weight.ndim != 2:
        return f"lm_head is {type(base).__name__}, not a dense nn.Linear"
    if (
        _is_dtensor(weight)
        or _is_params4bit(weight)
        or not weight.is_floating_point()
        or weight.dtype in _FP8_DTYPES
        or getattr(type(base), "_unsloth_mxfp4_packed_linear", False)
        # _weight stands a meta tensor in for packed NVFP4 (its uint8 codes live in weight_packed).
        or _is_nvfp4_linear(base)
        or weight.is_meta
    ):
        return "a quantized or already distributed lm_head"
    if base.bias is not None:
        return "an lm_head bias"
    if any(
        getattr(m, n, None) is not None
        for m in head.modules()
        for n in ("activation_fake_quantizer", "weight_fake_quantizer")
    ):
        return "QAT fake quantization on lm_head"
    if embed is not None and any(
        p is weight or p.data_ptr() == weight.data_ptr() for p in embed.parameters()
    ):
        return "tied input / output embeddings (the input embedding would have to shard too)"
    vocab = _logical_shape(weight, base)[0]
    if vocab % tp:
        return f"vocab size {vocab} is not divisible by tp = {tp}"
    if "lora_A" in head._modules:
        try:
            _refuse_adapter("lm_head", head)
        except ValueError as e:
            return str(e)
        if getattr(head, "merged", False):
            return "merged LoRA weights on lm_head"
    elif "base_layer" in head._modules:
        return f"a {type(head).__name__} adapter on lm_head"
    inner = _unwrap(model)
    try:
        source = inspect.getsource(inspect.unwrap(type(inner).forward))
    except (OSError, TypeError):
        source = ""
    if "lm_head.weight" in source and _VOCAB_PARALLEL not in source:
        # A fused loss reading the whole weight directly (unsloth_zoo compiled forwards) would see one shard.
        return f"{type(inner).__name__}.forward reads lm_head.weight directly"
    return None


def _vocab_head_check(model, tp, chain):
    """The output head to shard by vocab rows; raises with the reason when it cannot."""
    inner = _unwrap(model)
    head = inner.get_output_embeddings() if hasattr(inner, "get_output_embeddings") else None
    embed = inner.get_input_embeddings() if hasattr(inner, "get_input_embeddings") else None
    reason = _vocab_head_refusal(model, head, embed, tp, chain)
    if reason is not None:
        raise ValueError(
            f"Unsloth: vocab-parallel lm_head ({_VOCAB_PARALLEL_ENV}=1 / TPConfig.vocab_parallel_head) cannot "
            f"shard this model's output head: {reason}. Leave it off to keep lm_head replicated."
        )
    return head


def _shard_vocab_head(model, tp_mesh, rank, tp, chain):
    """Shard the untied lm_head by vocab rows in place."""
    head = _vocab_head_check(model, tp, chain)
    weight, base = _weight(head)
    vocab = _logical_shape(weight, base)[0]
    if _preloaded(weight) is not None:
        _wrap_preloaded(base, "weight", weight, tp_mesh, 0)
    else:
        _set_dtensor(base, "weight", weight, tp_mesh, "shard", (vocab,), 0, rank, tp)
    lora_A = head._modules.get("lora_A")
    for adapter in lora_A.keys() if lora_A is not None else ():
        A, B = lora_A[adapter], head.lora_B[adapter]
        _set_dtensor(A, "weight", A.weight, tp_mesh, "replicate")
        _set_dtensor(B, "weight", B.weight, tp_mesh, "shard", (vocab,), 0, rank, tp)
    head.__dict__["_unsloth_tp_prior_forward"] = head.__dict__.get("forward", _MISSING)
    head.__dict__["_unsloth_tp_group"] = tp_mesh.get_group()
    head.__dict__["_unsloth_tp_coord"] = (rank, tp)
    head.__dict__["_unsloth_vocab_rows"] = (rank * (vocab // tp), vocab // tp, vocab)
    head.__dict__[_VOCAB_PARALLEL] = True
    head.forward = types.MethodType(_vocab_head_forward, head)
    _VOCAB_ORDER[0] += 1
    head.__dict__["_unsloth_vocab_order"] = _VOCAB_ORDER[0]
    _VOCAB_HEADS.add(head)
    install_vocab_parallel_rl_scorers()
    return head


def _check_vocab_rows(local, rows):
    if rows is not None and local.shape[0] != rows[1]:
        raise RuntimeError(
            f"Unsloth: the vocab-parallel lm_head holds {local.shape[0]} of this rank's {rows[1]} vocab rows here; "
            "under FSDP2 x tensor parallel call it (and vocab_parallel_cross_entropy) inside the model's forward."
        )


def _fp32_out_projection(x, W):
    """Float32 logits of a frozen half shard without a float32 copy of it (the zoo's fp32-out GEMM), else None."""
    try:
        from unsloth_zoo.fused_losses.chunked_logprob import fp32_out_linear, fp32_out_linear_ok
    except Exception:
        return None
    if not fp32_out_linear_ok(W):
        return None
    return fp32_out_linear(x.reshape(-1, x.shape[-1]), W).reshape(*x.shape[:-1], W.shape[0])


def _vocab_head_local(
    head,
    x,
    dtype = None,
):
    if dtype is not None and torch.is_autocast_enabled(x.device.type):
        with torch.autocast(device_type = x.device.type, enabled = False):
            return _vocab_head_local(head, x, dtype)
    weight, base = _weight(head)
    W = _local(weight)
    rows = head.__dict__.get("_unsloth_vocab_rows")
    _check_vocab_rows(W, rows)
    y = None
    if dtype == torch.float32 and W.dtype in (torch.float16, torch.bfloat16):
        y = _fp32_out_projection(x, W)
    if y is None:
        if dtype is not None and W.dtype != dtype:
            W = W.to(dtype)
        y = F.linear(x.to(W.dtype), W)
    if "lora_A" in head._modules and not getattr(head, "disable_adapters", False):
        for adapter in head.active_adapters:
            if adapter not in head.lora_A.keys():
                continue
            A = _local(head.lora_A[adapter].weight)
            B = _local(head.lora_B[adapter].weight)
            _check_vocab_rows(B, rows)
            if dtype is not None:
                A, B = A.to(dtype), B.to(dtype)
            dropout = head.lora_dropout[adapter]
            z = F.linear(F.linear(dropout(x.to(A.dtype)), A), B)
            y = y + (z * head.scaling[adapter]).to(y.dtype)
    return y


def _vocab_head_forward(self, x, *args, **kwargs):
    weight, _ = _weight(self)
    if not _is_dtensor(weight):
        # tp_replica swapped in the whole weight (generate / save): the one-GPU forward.
        prior = self.__dict__.get("_unsloth_tp_prior_forward", _MISSING)
        if prior is _MISSING:
            return type(self).forward(self, x, *args, **kwargs)
        return prior(x, *args, **kwargs)
    group = self.__dict__["_unsloth_tp_group"]
    rank, tp = self.__dict__["_unsloth_tp_coord"]
    VOCAB_PARALLEL_CALLS["gather"] += 1
    y = _vocab_head_local(self, copy_to_tp(x, group))
    return _GatherVocabFromTP.apply(y, group, rank, tp)


def _vocab_ce_compact():
    import os
    return os.environ.get(_VOCAB_CE_COMPACT_ENV, "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _check_vocab_labels(labels, vocab):
    """Reject labels outside [0, vocab) except -100, like F.cross_entropy; no rank owns them, so loss would gain lse.
    Device assert on CUDA or when compiling (no host sync); on CPU all ranks see the same labels, so all raise."""
    import os

    if os.environ.get(_VOCAB_CE_CHECK_LABELS_ENV, "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return
    VOCAB_PARALLEL_CALLS["label_checks"] += 1
    bad = (labels != -100) & ((labels < 0) | (labels >= vocab))
    if labels.is_cuda or torch.compiler.is_compiling():
        torch._assert_async(
            torch.logical_not(bad.any()),
            f"Unsloth: vocab-parallel cross entropy label out of bounds for a vocabulary of {vocab}",
        )
    elif bool(bad.any()):
        raise IndexError(
            f"Unsloth: vocab-parallel cross entropy label {int(labels[bad][0])} is out of bounds for a vocabulary "
            f"of {vocab} (ignore_index = -100)."
        )


class _VocabCELocal(torch.autograd.Function):
    """Row sum of exp(logits - m) and the target logit share one dense gradient; autograd would add a second tile."""

    @staticmethod
    def forward(ctx, logits, m, index):
        mass = (logits - m.unsqueeze(-1)).exp_()
        ctx.save_for_backward(mass, index)
        return mass.sum(-1), logits.gather(-1, index).squeeze(-1)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad_sum, grad_picked):
        mass, index = ctx.saved_tensors
        # A fresh tile: the saved mass stays intact for a retained graph.
        grad = mass * grad_sum.unsqueeze(-1)
        grad.scatter_add_(-1, index, grad_picked.unsqueeze(-1))
        return grad, None, None


def _vocab_ce_chunk(head, x, labels, softcap, scale, group, lo, width, max_cache):
    """Checkpoint the projection and local statistics, retaining only the global row maxima for replay."""
    logits = _vocab_head_local(head, x).float()
    if scale:
        logits = logits * scale
    if softcap:
        logits = softcap * torch.tanh(logits / softcap)
    with torch.no_grad():
        if max_cache:
            m = max_cache[0]
        else:
            m = _all_reduce_max(logits.amax(-1), group)
            if max_cache is not None:
                max_cache.append(m)
    valid = labels != -100
    local = labels - lo
    owned = valid & (local >= 0) & (local < width)
    mass, picked = _VocabCELocal.apply(logits, m, torch.where(owned, local, 0).unsqueeze(-1))
    return m, mass, torch.where(owned, picked, 0.0), valid


def vocab_parallel_active(head) -> bool:
    """A vocab-parallel lm_head that still holds its shard (tp_replica may have swapped in the whole weight)."""
    return bool(getattr(head, "_unsloth_vocab_parallel", False)) and _is_dtensor(_weight(head)[0])


def _torch_checkpoint():
    """torch's own checkpoint, also once unsloth_zoo's smart gradient checkpointing has replaced
    torch.utils.checkpoint.checkpoint with its forced-reentrant, CPU-offloading version: chunk loops nested
    in a checkpointed layer need non-reentrant recompute (one replay per backward, closed-over grads)."""
    import torch.utils.checkpoint as module

    for func in (
        getattr(module, "_unsloth_pristine_checkpoint", None),
        module.checkpoint,
        getattr(module, "_old_checkpoint", None),
    ):
        if getattr(func, "__module__", None) == module.__name__:
            return func
    return module.checkpoint


def vocab_parallel_cross_entropy(
    head,
    hidden_states,
    labels,
    n_items = None,
    logit_softcapping = 0,
    logit_scale_multiply = 0,
    logit_scale_divide = 0,
    shift = True,
    chunk_tokens = None,
    recompute = True,
):
    """Vocab-parallel CE, no full logits: max, log-sum-exp, target logit all-reduced over tp; chunks
    recomputed in backward (one 1/tp chunk per rank); returns sum over valid tokens / n_items
    (mean if None), same on all tp ranks; hidden_states [..., hidden], labels [...]; shift=True shifts
    labels here. recompute=False keeps local logits: one fp32 tile per chunk, two with softcapping."""
    checkpoint = _torch_checkpoint()

    group = head.__dict__["_unsloth_tp_group"]
    lo, width, vocab = head.__dict__["_unsloth_vocab_rows"]
    VOCAB_PARALLEL_CALLS["cross_entropy"] += 1
    labels = labels.to(hidden_states.device)
    if shift:
        shifted = torch.full_like(labels, -100)
        shifted[..., :-1] = labels[..., 1:]
        labels = shifted
    x = hidden_states.reshape(-1, hidden_states.shape[-1])
    labels = labels.reshape(-1)
    _check_vocab_labels(labels, vocab)
    if n_items is None:
        n_items = (labels != -100).sum().clamp_min(1)
    if (
        _vocab_ce_compact()
        and not torch.compiler.is_compiling()
        and not (x.device.type == "cuda" and torch.cuda.is_current_stream_capturing())
    ):
        # Ranks share labels, so they drop the same rows; all-ignored keeps 1 masked row for collectives and grads.
        # nonzero syncs with the host, which CUDA graph capture forbids: captured calls keep every row.
        keep = (labels != -100).nonzero().squeeze(-1)
        if keep.numel() == 0:
            keep = keep.new_zeros(1)
        if keep.numel() < labels.numel():
            x, labels = x.index_select(0, keep), labels.index_select(0, keep)
    VOCAB_PARALLEL_CALLS["rows"] += int(labels.numel())
    x = copy_to_tp(x, group)
    scale = logit_scale_multiply or 0
    if logit_scale_divide:
        scale = (scale or 1.0) / logit_scale_divide
    if chunk_tokens is None:
        chunk_tokens = max(1, _VOCAB_CHUNK_BYTES // (4 * width))
    total = None
    for start in range(0, x.shape[0], chunk_tokens):
        xs, ls = x[start : start + chunk_tokens], labels[start : start + chunk_tokens]
        if recompute:
            m, mass, picked, valid = checkpoint(
                _vocab_ce_chunk,
                head,
                xs,
                ls,
                logit_softcapping or 0,
                scale,
                group,
                lo,
                width,
                None if torch.compiler.is_compiling() else [],
                use_reentrant = False,
            )
        else:
            m, mass, picked, valid = _vocab_ce_chunk(
                head, xs, ls, logit_softcapping or 0, scale, group, lo, width, None
            )
        # Keep the small SUM reductions outside checkpoint replay. Only local logits need recomputing.
        if _vocab_ce_compact():
            sum_exp, target = reduce_from_tp(torch.stack((mass, picked)), group).unbind(0)
        else:
            sum_exp = reduce_from_tp(mass, group)
            target = reduce_from_tp(picked, group)
        lse = m + torch.log(sum_exp)
        part = torch.where(valid, lse - target, 0.0).sum()
        total = part if total is None else total + part
    if torch.is_tensor(n_items):
        n_items = n_items.to(total.device)
        # n_items 0 (no labelled tokens): divide by 1 like the one-process losses, not 0 / 0 = NaN.
        n_items = torch.where(n_items == 0, torch.ones_like(n_items), n_items)
    elif n_items == 0:
        n_items = 1
    return total / n_items


def _all_reduce_sum(tensor, group):
    import torch.distributed._functional_collectives as funcol

    out = funcol.all_reduce(tensor.contiguous(), "sum", group)
    wait = getattr(out, "wait", None)
    return wait() if callable(wait) else out


_VOCAB_STATS = ("entropy", "mean_logits", "log_sum_sq_probs", "is_top1")


def _vocab_logp_grad(z, m, log_s, logp, local_target, owned, grad_logp):
    """First-order d logp / d z in one fresh tile (saved z stays intact for a checkpoint replay)."""
    grad = z - m.unsqueeze(-1)
    grad.sub_(log_s.unsqueeze(-1)).exp_().mul_(-grad_logp.unsqueeze(-1))
    index = local_target.unsqueeze(-1)
    kept = grad.gather(-1, index).squeeze(-1)
    grad.scatter_(-1, index, torch.where(owned, grad_logp * -torch.expm1(logp), kept).unsqueeze(-1))
    # Masked rows (zero upstream grad) may have nonfinite logits: 0 * NaN would reach the head and hidden grads.
    return grad.masked_fill_((grad_logp == 0).unsqueeze(-1), 0.0)


class _VocabParallelSoftmaxStats(torch.autograd.Function):
    """Softmax stats over tp-sharded logits; backward needs no collective (outputs, upstream grads replicated)."""

    @staticmethod
    def forward(ctx, z, raw_target, owned, group, vocab, want):
        # raw_target: target id - this rank's first id (may fall outside the slice).
        local_target = torch.where(owned, raw_target, 0)
        # Row stats are replicated and immutable: replay skips the TP collectives.
        replay = want.get("_replay")
        if replay:
            m, log_s, entropy, logp, mean, lssp, top1 = (t.detach() for t in replay)
        else:
            global_max = _all_reduce_max(z.amax(-1), group)
            m = torch.where(torch.isfinite(global_max), global_max, torch.zeros_like(global_max))
            d = z - m.unsqueeze(-1)
            e = torch.exp(d)
            index = local_target.unsqueeze(-1)
            d_target = torch.where(owned, d.gather(-1, index).squeeze(-1), 0.0)
            # sum max ties apart (1 each): log1p(n_max - 1 + tail) keeps the tail that 1 + tail rounds away.
            at_max = d == 0
            parts = [torch.where(at_max, 0.0, e).sum(-1), at_max.sum(-1).to(z.dtype), d_target]
            if want["entropy"]:
                # entropy from shifted logits, log S - sum(e d) / S: no lse - E[z] cancellation.
                parts.append(torch.where(e > 0, e * d, 0.0).sum(-1))
            if want["mean_logits"]:
                parts.append(z.sum(-1))
            if want["log_sum_sq_probs"]:
                parts.append((e * e).sum(-1))
            if want["is_top1"]:
                top_max, top_target = at_max, d_target == 0
                if want.get("top1_dtype") is not None:
                    # argmax on logits rounded to the head's half dtype, as the model's own logits are.
                    # Rounding is monotone: rounded global max = max of rounded logits, so no second all-reduce.
                    zr = z.to(want["top1_dtype"])
                    mr = global_max.to(want["top1_dtype"])
                    top_max = zr == mr.unsqueeze(-1)
                    top_target = zr.gather(-1, index).squeeze(-1) == mr
                parts.append((owned & top_target).to(z.dtype))
                # argmax takes the lowest id among tied maxima: count maxima before the target.
                cols = torch.arange(z.shape[-1], device = z.device)
                parts.append((top_max & (cols < raw_target.unsqueeze(-1))).sum(-1).to(z.dtype))
            stats = _all_reduce_sum(torch.stack(parts), group)
            total = stats[0] + stats[1]
            log_s = torch.log1p(stats[0] + (stats[1] - 1))
            logp = stats[2] - log_s
            k = 3
            zeros = torch.zeros_like(logp)
            entropy = mean = lssp = zeros
            top1 = torch.zeros_like(logp, dtype = torch.bool)
            if want["entropy"]:
                entropy = log_s - stats[k] / total
                k += 1
            if want["mean_logits"]:
                mean = stats[k] / vocab
                k += 1
            if want["log_sum_sq_probs"]:
                lssp = torch.log(stats[k]) - 2 * log_s
                k += 1
            if want["is_top1"]:
                top1 = (stats[k] > 0) & (stats[k + 1] == 0)
            if replay is not None:
                # Clone differentiable outputs so caller in-place writes can't reach the replay cache.
                replay.extend(
                    (
                        m,
                        log_s,
                        entropy.clone(),
                        logp.clone(),
                        mean.detach(),
                        lssp.detach(),
                        top1.detach(),
                    )
                )
        ctx.save_for_backward(z, m, log_s, entropy, logp, local_target, owned)
        ctx.mark_non_differentiable(mean, lssp, top1)
        ctx.set_materialize_grads(False)
        return logp, entropy, mean, lssp, top1

    @staticmethod
    def backward(ctx, grad_logp, grad_entropy, *_):
        if not ctx.needs_input_grad[0] or (grad_logp is None and grad_entropy is None):
            return None, None, None, None, None, None
        z, m, log_s, entropy, logp, local_target, owned = ctx.saved_tensors
        if grad_entropy is None and not torch.is_grad_enabled():
            return (
                _vocab_logp_grad(z, m, log_s, logp, local_target, owned, grad_logp),
                None,
                None,
                None,
                None,
                None,
            )
        index = local_target.unsqueeze(-1)
        if torch.is_grad_enabled():
            # Double backward: keep ops out of place so autograd can differentiate them.
            # (z - m) - log_s: m + log_s would round log_s away on a confident row.
            log_p = (z - m.unsqueeze(-1)) - log_s.unsqueeze(-1)
            p = torch.exp(log_p)
            grad = torch.zeros_like(z)
            if grad_logp is not None:
                grad = grad - p * grad_logp.unsqueeze(-1)
            if grad_entropy is not None:
                plogp = torch.where(p > 0, p * (log_p + entropy.unsqueeze(-1)), 0.0)
                grad = grad - plogp * grad_entropy.unsqueeze(-1)
        else:
            log_p = z - m.unsqueeze(-1)
            log_p.sub_(log_s.unsqueeze(-1))
            p = torch.exp(log_p)
            plogp = log_p.add_(entropy.unsqueeze(-1)).mul_(p)
            plogp.masked_fill_((p > 0).logical_not_(), 0.0).mul_(grad_entropy.unsqueeze(-1))
            # 0 - x (not -x) keeps the sign of zero.
            if grad_logp is None:
                grad = torch.sub(plogp.new_zeros(()), plogp, out = plogp)
            else:
                grad = torch.sub(p.new_zeros(()), p.mul_(grad_logp.unsqueeze(-1)), out = p)
                grad.sub_(plogp)
            del log_p, p, plogp
        target_grad = torch.zeros_like(logp)
        if grad_logp is not None:
            # 1 - p_t as -expm1(log p_t): 1 - p_t rounds to 0 for a confident target.
            target_grad = target_grad + grad_logp * -torch.expm1(logp)
        if grad_entropy is not None:
            p_t = torch.exp(logp)
            target_grad = target_grad - grad_entropy * torch.where(
                p_t > 0, p_t * (logp + entropy), 0.0
            )
        # write the owned target column whole, not as 1 + (-p_t), which rounds.
        kept = grad.gather(-1, index).squeeze(-1)
        grad.scatter_(-1, index, torch.where(owned, target_grad, kept).unsqueeze(-1))
        if not torch.is_grad_enabled():
            idle = (grad_entropy == 0) if grad_logp is None else (grad_logp == 0)
            if grad_logp is not None and grad_entropy is not None:
                idle = idle & (grad_entropy == 0)
            grad.masked_fill_(idle.unsqueeze(-1), 0.0)
        return grad, None, None, None, None, None


def _vocab_stats_tile(
    head,
    x,
    targets,
    transforms,
    dtype,
    group,
    lo,
    width,
    vocab,
    want,
    keep = None,
):
    multiply, divide, softcap, temperature = transforms
    if keep is not None:
        # A NaN hidden row would reach the head weight grad through 0 * NaN in grad_out^T @ x.
        x = x.masked_fill(~keep.unsqueeze(-1), 0)
    z = _vocab_head_local(head, x, dtype).float()
    if multiply:
        z = z * multiply
    if divide:
        z = z / divide
    if softcap:
        z = softcap * torch.tanh(z / softcap)
    if temperature != 1.0:
        z = z / temperature
    local = targets - lo
    owned = (local >= 0) & (local < width)
    return _VocabParallelSoftmaxStats.apply(z, local, owned, group, vocab, want)


def vocab_parallel_log_probs_and_entropy(
    head,
    hidden_states,
    targets,
    temperature = 1.0,
    logit_scale_multiply = 0.0,
    logit_scale_divide = 0.0,
    logit_softcapping = 0.0,
    return_entropy = False,
    entropy_requires_grad = True,
    tile_rows = None,
    dtype = None,
    return_stats = (),
    top1_dtype = None,
    keep = None,
):
    """Per-token log p(target) and entropy for a vocab-parallel head, tiled over rows (never whole-vocab logits).
    ``keep``: rows scored as zero hidden states (callers mask their outputs)."""
    group = head.__dict__["_unsloth_tp_group"]
    lo, width, vocab = head.__dict__["_unsloth_vocab_rows"]
    lead = targets.shape
    x = hidden_states.reshape(-1, hidden_states.shape[-1])
    t = targets.reshape(-1).to(device = x.device, dtype = torch.long)
    if keep is not None:
        keep = keep.reshape(-1).to(device = x.device, dtype = torch.bool)
    want = {name: name in return_stats for name in _VOCAB_STATS}
    want["entropy"] = bool(return_entropy) or "entropy" in return_stats
    want["top1_dtype"] = top1_dtype
    VOCAB_PARALLEL_CALLS["log_probs"] += 1
    VOCAB_PARALLEL_CALLS["log_prob_rows"] += int(t.numel())
    transforms = (
        float(logit_scale_multiply or 0.0),
        float(logit_scale_divide or 0.0),
        float(logit_softcapping or 0.0),
        float(temperature),
    )
    grad_on = torch.is_grad_enabled() and (
        x.requires_grad or any(p.requires_grad for p in head.parameters())
    )
    if grad_on:
        x = copy_to_tp(x, group)
    if tile_rows is None:
        tile_rows = max(1, _VOCAB_CHUNK_BYTES // (4 * width))
    checkpoint = _torch_checkpoint()
    if x.shape[0] == 0:
        empty = x.new_zeros(lead, dtype = torch.float32)
        pieces = [(empty.reshape(-1),) * 4 + (empty.reshape(-1).bool(),)]
    else:
        pieces = []
    for start in range(0, x.shape[0], tile_rows):
        args = (
            head,
            x[start : start + tile_rows],
            t[start : start + tile_rows],
            transforms,
            dtype,
            group,
            lo,
            width,
            vocab,
            # Fresh replay cache per checkpoint, incl. a retained graph's later backward; no cache under torch.compile.
            dict(want, _replay = []) if grad_on and not torch.compiler.is_compiling() else want,
            None if keep is None else keep[start : start + tile_rows],
        )
        if grad_on:
            pieces.append(checkpoint(_vocab_stats_tile, *args, use_reentrant = False))
        else:
            pieces.append(_vocab_stats_tile(*args))
    logp, entropy, mean, lssp, top1 = (
        torch.cat(column) if len(column) > 1 else column[0] for column in zip(*pieces)
    )
    if want["entropy"] and not entropy_requires_grad:
        entropy = entropy.detach()
    named = {
        "logps": logp,
        "entropy": entropy,
        "mean_logits": mean,
        "log_sum_sq_probs": lssp,
        "is_top1": top1,
    }
    if return_stats:
        names = ("logps",) + tuple(n for n in _VOCAB_STATS if want[n])
        return {name: named[name].reshape(lead) for name in names}
    if return_entropy:
        return logp.reshape(lead), entropy.reshape(lead)
    return logp.reshape(lead)


def _same_values(
    own,
    weight,
    rows = 4096,
):
    # a dtype cast of the weight keeps its values; an unrelated same-layout DTensor does not.
    a, b = _local(own), _local(weight)
    with torch.no_grad():
        return all(
            torch.equal(a[i : i + rows].to(b.dtype), b[i : i + rows])
            for i in range(0, a.shape[0], rows)
        )


def _head_lora_active(head):
    if "lora_A" not in head._modules or getattr(head, "disable_adapters", False):
        return False
    return any(name in head.lora_A for name in head.active_adapters)


def vocab_parallel_head_for(weight):
    if weight is None or not _is_dtensor(weight):
        return None
    heads = sorted(
        (h for h in list(_VOCAB_HEADS) if vocab_parallel_active(h)),
        key = lambda h: h.__dict__.get("_unsloth_vocab_order", 0),
    )
    for head in heads:
        if _weight(head)[0] is weight:
            return head
    # keyed by id with an `is` check: weakref keys compare tensors by value.
    cached = _VOCAB_CASTS.get(id(weight))
    if cached is not None and cached[0]() is weight:
        cached_head = cached[1]()
        if cached_head is not None and vocab_parallel_active(cached_head):
            return cached_head
    layout = [
        h
        for h in heads
        if tuple(_weight(h)[0].shape) == tuple(weight.shape)
        and _weight(h)[0].device_mesh == weight.device_mesh
        and tuple(_weight(h)[0].placements) == tuple(weight.placements)
    ]
    if not layout:
        return None
    # A cast (fp32 scorer copy) carries its head's values on every rank. No collective here: the live-head
    # registry is process local (garbage collection can differ per rank). Heads with equal values and no active
    # LoRA score identically, so the newest is taken; equal values with LoRA cannot be told apart.
    matches = [h for h in layout if _same_values(_weight(h)[0], weight)]
    if not matches:
        return None
    if len(matches) > 1:
        # Only the policy head is pre-cast by the zoo (its fp32 copy); a frozen same-checkpoint copy has no adapter.
        adapted = [h for h in matches if _head_lora_active(h)]
        if len(adapted) > 1:
            raise RuntimeError(
                "Unsloth: a cast lm_head weight matches several vocab-parallel heads with LoRA adapters; pass the "
                "head's own weight to the scorer."
            )
        matches = adapted or matches[-1:]
    key = id(weight)
    _VOCAB_CASTS[key] = (
        weakref.ref(weight, lambda _, key = key: _VOCAB_CASTS.pop(key, None)),
        weakref.ref(matches[0]),
    )
    return matches[0]


def _gather_vocab_rows(weight, group):
    import torch.distributed._functional_collectives as funcol

    # all_gather_tensor warns on newer torch, so prefer all_gather_single when present.
    gather = getattr(funcol, "all_gather_single", None) or funcol.all_gather_tensor
    out = gather(weight.contiguous(), 0, group)
    wait = getattr(out, "wait", None)
    return wait() if callable(wait) else out


def vocab_parallel_full_weight(
    head,
    dtype = None,
    weight = None,
):
    """Whole effective weight (LoRA merged, all-gathered): the fallback for options the vocab-parallel path lacks.
    ``weight``: the head's weight as the scorer got it (a cast or detached copy), so gradients reach that tensor."""
    if weight is None:
        weight = _weight(head)[0]
    group = head.__dict__["_unsloth_tp_group"]
    rank, tp = head.__dict__["_unsloth_tp_coord"]
    W = _local(weight)
    if dtype is not None:
        W = W.to(dtype)
    if _head_lora_active(head):
        # merged in float32: a small B @ A rounds away against a half base weight.
        W = W.float()
        for adapter in head.active_adapters:
            if adapter not in head.lora_A.keys():
                continue
            A = _local(head.lora_A[adapter].weight).float()
            B = _local(head.lora_B[adapter].weight).float()
            W = W + (B @ A) * head.scaling[adapter]
    VOCAB_PARALLEL_CALLS["weight_gather"] += 1
    if not torch.is_grad_enabled():
        return _gather_vocab_rows(W, group)
    # Column-major weight suits backward GEMMs (row-major measured slower).
    return _GatherVocabFromTP.apply(W.t(), group, rank, tp).t()


def _vocab_logprobs_enabled():
    import os
    return os.environ.get(_VOCAB_LOGPROB_ENV, "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _vocab_scorer_dtype(
    head,
    weight,
    fp32 = False,
):
    if fp32 is True:
        return torch.float32
    if _weight(head)[0].dtype == torch.float32:
        return None
    if weight.dtype == torch.float32:
        return torch.float32
    return None


def vocab_parallel_masked_logprobs(
    hidden,
    weight,
    targets,
    *,
    bias = None,
    mask = None,
    temperature = 1.0,
    logit_scale_multiply = 0.0,
    logit_scale_divide = 0.0,
    logit_softcapping = 0.0,
    return_entropy = False,
    return_mean_logits = False,
    return_log_sum_sq_probs = False,
    return_is_top1 = False,
    entropy_requires_grad = True,
    is_top1_half_logits = False,
    head = None,
    **_,
):
    head = head if head is not None else vocab_parallel_head_for(weight)
    head_dtype = _weight(head)[0].dtype
    top1_dtype = (
        head_dtype
        if is_top1_half_logits and head_dtype in (torch.float16, torch.bfloat16)
        else None
    )
    vocab = head.__dict__["_unsloth_vocab_rows"][2]
    if bias is not None:
        raise ValueError("Unsloth: a vocab-parallel lm_head has no bias.")
    targets = targets.to(hidden.device)
    keep = (targets >= 0) & (targets < vocab)
    if mask is not None:
        keep = keep & mask.to(device = hidden.device, dtype = torch.bool)
    stats = tuple(
        name
        for name, on in (
            ("entropy", return_entropy),
            ("mean_logits", return_mean_logits),
            ("log_sum_sq_probs", return_log_sum_sq_probs),
            ("is_top1", return_is_top1),
        )
        if on
    )
    rows = None
    if (
        hidden.device.type == "cpu"
        and not torch.compiler.is_compiling()
        and _vocab_ce_compact()
        and hidden.shape[:-1] == keep.shape
    ):
        # TP ranks share the mask, so they drop the same rows; never compact to zero rows (collectives need them).
        flat = keep.reshape(-1)
        kept = int(flat.sum())
        if 0 < kept < flat.numel():
            rows = flat.nonzero().squeeze(-1)
    if rows is not None:
        out = vocab_parallel_log_probs_and_entropy(
            head,
            hidden.reshape(-1, hidden.shape[-1]).index_select(0, rows),
            targets.reshape(-1).index_select(0, rows),
            temperature = temperature,
            logit_scale_multiply = logit_scale_multiply,
            logit_scale_divide = logit_scale_divide,
            logit_softcapping = logit_softcapping,
            entropy_requires_grad = entropy_requires_grad is not False,
            dtype = _vocab_scorer_dtype(head, weight),
            return_stats = stats or ("logps",),
            top1_dtype = top1_dtype,
        )
        result = [
            out[name].reshape(-1).new_zeros(keep.shape).masked_scatter(keep, out[name].reshape(-1))
            for name in ("logps",) + stats
        ]
        return result[0] if len(result) == 1 else tuple(result)
    out = vocab_parallel_log_probs_and_entropy(
        head,
        hidden,
        torch.where(keep, targets, 0),
        temperature = temperature,
        logit_scale_multiply = logit_scale_multiply,
        logit_scale_divide = logit_scale_divide,
        logit_softcapping = logit_softcapping,
        entropy_requires_grad = entropy_requires_grad is not False,
        dtype = _vocab_scorer_dtype(head, weight),
        return_stats = stats or ("logps",),
        top1_dtype = top1_dtype,
        keep = keep,
    )
    result = [torch.where(keep, out["logps"], 0.0)]
    for name in stats:
        value = out[name]
        result.append(torch.where(keep, value, False if value.dtype == torch.bool else 0.0))
    return result[0] if len(result) == 1 else tuple(result)


# kwargs the vocab-parallel path honours: None = any value, "none" = only None, else only the default shown.
_VOCAB_SCORER_KWARGS = {
    "chunks": None,
    "logit_scale_multiply": None,
    "logit_scale_divide": None,
    "logit_softcapping": None,
    "temperature": None,
    "max_rows_per_chunk": None,
    "fp32_lm_head": None,
    "fp32_lm_head_cuda": None,
    "fused_linear": None,
    "return_entropy": None,
    "entropy_requires_grad": None,
    "lm_head_bias": "none",
    "support_top_k": 0,
    "support_top_p": 1.0,
    "support_min_p": 0.0,
    "support_triton_sampler": None,
    "support_excluded_ids": "none",
}
_VOCAB_SCORER_POSITIONAL = (
    "chunks",
    "logit_scale_multiply",
    "logit_scale_divide",
    "logit_softcapping",
    "temperature",
    "max_rows_per_chunk",
)


def _vocab_row_cap(head, cap):
    """Tile rows under the scorer's ``max_rows_per_chunk`` (kwarg, else UNSLOTH_GRPO_MAX_ROWS_PER_CHUNK; 0 = none)."""
    import os

    if cap is None:
        try:
            cap = int(os.environ.get("UNSLOTH_GRPO_MAX_ROWS_PER_CHUNK", "0").strip())
        except ValueError:
            cap = 0
    width = head.__dict__["_unsloth_vocab_rows"][1]
    rows = max(1, _VOCAB_CHUNK_BYTES // (4 * width))
    return min(rows, int(cap)) if cap and int(cap) > 0 else rows


def _vocab_fp32_head(head, options):
    """The scorer's fp32 lm_head flag as the zoo resolves it (an explicit kwarg, else its default for this head),
    so old- and current-policy passes project alike whether or not the caller pre-cast the weight."""
    fp32 = options.get("fp32_lm_head")
    if fp32 is not None:
        return fp32 is True
    try:
        from unsloth_zoo.rl_replacements import grpo_fp32_lm_head_default
    except Exception:
        return None
    try:
        return bool(grpo_fp32_lm_head_default(_local(_weight(head)[0])))
    except Exception:
        return None


def _vocab_rl_scorer(original):
    if getattr(original, "_unsloth_vocab_parallel", False):
        return original

    @functools.wraps(original)
    def scorer(hidden_states, lm_head, index, *args, **kwargs):
        head = vocab_parallel_head_for(lm_head) if hidden_states is not None else None
        if head is None:
            return original(hidden_states, lm_head, index, *args, **kwargs)
        options = dict(zip(_VOCAB_SCORER_POSITIONAL, args))
        options.update(kwargs)
        native = _vocab_logprobs_enabled() and len(args) <= len(_VOCAB_SCORER_POSITIONAL)
        for name, value in options.items():
            allowed = _VOCAB_SCORER_KWARGS.get(name, "missing")
            if allowed is None:
                continue
            if allowed == "missing" or (
                value is not None if allowed == "none" else value != allowed
            ):
                native = False
        if not native:
            weight = vocab_parallel_full_weight(head, lm_head.dtype, lm_head)
            return original(hidden_states, weight, index, *args, **kwargs)
        return vocab_parallel_log_probs_and_entropy(
            head,
            hidden_states,
            index,
            temperature = options.get("temperature", 1.0),
            logit_scale_multiply = options.get("logit_scale_multiply", 0.0),
            logit_scale_divide = options.get("logit_scale_divide", 0.0),
            logit_softcapping = options.get("logit_softcapping", 0.0),
            return_entropy = bool(options.get("return_entropy", False)),
            entropy_requires_grad = options.get("entropy_requires_grad", True) is not False,
            dtype = _vocab_scorer_dtype(head, lm_head, _vocab_fp32_head(head, options)),
            tile_rows = _vocab_row_cap(head, options.get("max_rows_per_chunk")),
        )

    scorer._unsloth_vocab_parallel = True
    return scorer


def _vocab_rl_weight_fallback(original):
    if getattr(original, "_unsloth_vocab_parallel", False):
        return original

    @functools.wraps(original)
    def scorer(hidden_states, lm_head, *args, **kwargs):
        head = vocab_parallel_head_for(lm_head)
        if head is not None:
            lm_head = vocab_parallel_full_weight(head, lm_head.dtype, lm_head)
        return original(hidden_states, lm_head, *args, **kwargs)

    scorer._unsloth_vocab_parallel = True
    return scorer


def _vocab_rl_refuse(original):
    """False for a vocab-parallel head's weight: the fused GRPO loss and logit-keeping scorers need the whole weight."""
    if getattr(original, "_unsloth_vocab_parallel", False):
        return original

    @functools.wraps(original)
    def predicate(*args, **kwargs):
        if vocab_parallel_head_for(kwargs.get("lm_head")) is not None:
            return False
        return original(*args, **kwargs)

    predicate._unsloth_vocab_parallel = True
    return predicate


def _vocab_rl_admit(original):
    if getattr(original, "_unsloth_vocab_parallel", False):
        return original

    @functools.wraps(original)
    def predicate(weight, *args, **kwargs):
        if vocab_parallel_head_for(weight) is not None:
            return True
        return original(weight, *args, **kwargs)

    predicate._unsloth_vocab_parallel = True
    return predicate


def _vocab_kernel_wrapper(original, native):
    if getattr(original, "_unsloth_vocab_parallel", False):
        return original

    signature = inspect.signature(original)
    weight_name = list(signature.parameters)[1]

    # native takes the original's parameter names, so keyword calls bind the same way.
    @functools.wraps(original)
    def kernel(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        weight = bound.arguments[weight_name]
        head = vocab_parallel_head_for(weight)
        if head is None:
            return original(*args, **kwargs)
        if _vocab_logprobs_enabled():
            return native(*args, **kwargs)
        bound.arguments[weight_name] = vocab_parallel_full_weight(head, weight.dtype, weight)
        return original(*bound.args, **bound.kwargs)

    kernel._unsloth_vocab_parallel = True
    return kernel


def _vocab_fused_linear_logprobs(hidden, weight, targets, **kwargs):
    if kwargs.get("score_ids") is not None or kwargs.get("return_score_tail"):
        import unsloth_zoo.fused_losses.fused_linear as module

        original = getattr(
            module.fused_linear_logprobs, "__wrapped__", module.fused_linear_logprobs
        )
        full = vocab_parallel_full_weight(vocab_parallel_head_for(weight), weight.dtype, weight)
        return original(hidden, full, targets, **kwargs)
    return vocab_parallel_masked_logprobs(hidden, weight, targets, **kwargs)


def _vocab_token_logps(
    hidden_states,
    lm_head_weight,
    lm_head_bias,
    labels,
    mask,
    logit_scale_multiply = 0.0,
    logit_scale_divide = 0.0,
    logit_softcapping = 0.0,
    chunk_size = None,
    return_mean_logits = False,
    return_log_sum_sq_probs = False,
):
    out = vocab_parallel_masked_logprobs(
        hidden_states,
        lm_head_weight,
        labels,
        bias = lm_head_bias,
        mask = mask,
        logit_scale_multiply = logit_scale_multiply,
        logit_scale_divide = logit_scale_divide,
        logit_softcapping = logit_softcapping,
        return_mean_logits = True,
        return_log_sum_sq_probs = return_log_sum_sq_probs,
    )
    result = {"per_token_logps": out[0]}
    if return_mean_logits:
        result["mean_logits"] = out[1].detach()
    if return_log_sum_sq_probs:
        result["log_sum_sq_probs"] = out[2].detach()
    return result


def _vocab_mean_logits(
    hidden_states,
    lm_head_weight,
    lm_head_bias = None,
    logit_scale_multiply = 0.0,
    logit_scale_divide = 0.0,
    logit_softcapping = 0.0,
    chunk_size = None,
):
    with torch.no_grad():
        targets = torch.zeros(
            hidden_states.shape[:-1], dtype = torch.long, device = hidden_states.device
        )
        return vocab_parallel_masked_logprobs(
            hidden_states,
            lm_head_weight,
            targets,
            bias = lm_head_bias,
            logit_scale_multiply = logit_scale_multiply,
            logit_scale_divide = logit_scale_divide,
            logit_softcapping = logit_softcapping,
            return_mean_logits = True,
        )[1]


_VOCAB_RL_INSTALLED = []


def install_vocab_parallel_rl_scorers():
    if _VOCAB_RL_INSTALLED:
        return
    import importlib

    table = (
        (
            "unsloth_zoo.rl_replacements",
            "chunked_hidden_states_selective_log_softmax",
            _vocab_rl_scorer,
        ),
        (
            "unsloth_zoo.rl_replacements",
            "chunked_hidden_states_selective_log_softmax_recompute",
            _vocab_rl_scorer,
        ),
        ("unsloth_zoo.rl_replacements", "grpo_chunked_hidden_states_logprobs", _vocab_rl_scorer),
        ("unsloth_zoo.rl_replacements", "grpo_fused_route_ok", _vocab_rl_refuse),
        ("unsloth_zoo.rl_replacements", "grpo_scorer_keeps_logits", _vocab_rl_refuse),
        ("unsloth_zoo.score_centering", "grpo_topk_head_logprobs", _vocab_rl_weight_fallback),
        (
            "unsloth_zoo.fused_losses.fused_linear",
            "fused_linear_logprobs",
            lambda f: _vocab_kernel_wrapper(f, _vocab_fused_linear_logprobs),
        ),
        (
            "unsloth_zoo.fused_losses.preference_loss",
            "fused_linear_token_logps",
            lambda f: _vocab_kernel_wrapper(f, _vocab_token_logps),
        ),
        (
            "unsloth_zoo.fused_losses.preference_loss",
            "linear_mean_logits",
            lambda f: _vocab_kernel_wrapper(f, _vocab_mean_logits),
        ),
        ("unsloth_zoo.fused_losses.preference_loss", "_use_fused_linear", _vocab_rl_admit),
    )
    for module_name, name, wrap in table:
        try:
            module = importlib.import_module(module_name)
        except Exception:
            continue
        original = getattr(module, name, None)
        if callable(original):
            setattr(module, name, wrap(original))
    _VOCAB_RL_INSTALLED.append(True)


def _unsloth_imported():
    """Whether `import unsloth` ran; importing _utils without it would run the device detection the package sets up."""
    import sys
    return getattr(sys.modules.get(__name__.split(".")[0]), "__version__", None) is not None


def apply_tensor_parallel(
    model,
    tp_mesh = None,
    plan = None,
    config: Optional[TPConfig] = None,
) -> nn.Module:
    if is_tensor_parallel(model):
        return model
    if any(level.__dict__.get("_unsloth_ep") is not None for level in _tp_chain(model)):
        raise NotImplementedError(
            "Unsloth: apply_tensor_parallel cannot shard an expert parallel model (apply_expert_parallel): its "
            "experts are already split by index over the ranks. Apply tensor parallel first, with "
            "TPConfig(expert_parallel = <ep x tp>)."
        )
    from .layout_offload import refuse_swapped

    refuse_swapped(model, "tensor parallel")
    from .fsdp2_save import install_dcp_frozen_table_state_dict

    install_dcp_frozen_table_state_dict()  # Trainer / DCP checkpoints never hold a frozen lookup table
    from .adafactor_sharded import install_sharded_adafactor

    install_sharded_adafactor()
    config = config or TPConfig()
    if plan is None:
        plan = config.plan
    if tp_mesh is None:
        tp_mesh = _default_mesh(model)
    if tp_mesh.ndim != 1:
        raise ValueError("Unsloth: apply_tensor_parallel takes a 1-D tp mesh (pass mesh['tp']).")
    tp = tp_mesh.size()
    rank = tp_mesh.get_local_rank()
    group = tp_mesh.get_group()
    if (
        any(_is_dtensor(p) for p in model.parameters())
        or (getattr(model, "tp_size", None) or 1) > 1
    ):
        raise ValueError(
            "Unsloth: this model is already distributed (DTensor parameters or a transformers tp_plan); "
            "load it without tp_plan before apply_tensor_parallel."
        )
    if any(level.__dict__.get("_unsloth_pp") is not None for level in _tp_chain(model)):
        # pp x tp is checked before anything is sharded.
        _check_pp_tp_composition(model, tp_mesh)
    from .tp_vllm import adopt_vllm_tp_views, prepare_vllm_tp_views

    vllm_views = prepare_vllm_tp_views(model, tp_mesh)
    tp_plan = derive_tp_plan(model, tp, plan)
    if tp > 1 and tp_mesh.device_type == "cpu" and _unsloth_imported():
        # CPU loads and explicit meshes get no import-time Trainer patch; otherwise Accelerate wraps tp ranks in DDP.
        from transformers import Trainer
        if not getattr(Trainer, "_unsloth_init_wrapped_for_accelerate_gas", False):
            from ._utils import patch_gradient_accumulation_fix
            patch_gradient_accumulation_fix(Trainer)
    head = None
    if tp > 1 and _vocab_parallel_requested(config):
        head = _vocab_head_check(model, tp, _tp_chain(model))
    if vllm_views:
        adopt_vllm_tp_views(model, tp_plan, tp_mesh, vocab_head = head)
    covered = set()
    for region in tp_plan.regions:
        for proj in region.projs:
            path = f"{region.path}.{proj.name}"
            weight, base = _weight(proj.module)
            _refuse_base(path, proj.module, weight, base, proj.style, tp)
            _check_fp8(path, proj, weight, base, tp, region.head_dim)
            _check_packed4(path, proj, base, tp)
            _refuse_adapter(path, proj.module)
            _check_preloaded(path, proj, weight, base, tp_mesh)
            # A packed base's weight is a fresh meta stand-in (its id is reused): its codes are the identity.
            packed = _packed4_kind(base) is not None or _is_gguf_linear(base)
            owned = base._parameters["weight_packed"] if packed else weight
            if id(owned) in covered:
                raise ValueError(
                    f"Unsloth: '{path}' shares its weight with another sharded projection; tensor "
                    "parallelism v1 shards every projection once."
                )
            covered.update((id(owned), id(base.bias)))
            if _is_params4bit(weight) and _preloaded(weight) is None:
                _check_params4bit(path, weight, proj.style, tp)
        for name, norm in region.norms:
            for p in norm.parameters():
                if type(p) not in (nn.Parameter, torch.Tensor):
                    raise ValueError(
                        f"Unsloth: cannot replicate {region.path}.{name} ({type(p).__name__})."
                    )
    # Experts are decided, 4-bit preloads checked first; refusal leaves the model as loaded.
    shard_experts = moe_shard_enabled() and tp > 1
    mesh_ranks = tuple(tp_mesh.mesh.tolist())
    moe_decisions, covered_experts, covered_by_ep, listed = [], set(), set(), set()
    tp_plan.expert_parallel = config.expert_parallel
    if config.expert_parallel > 1:
        tp_plan.moe_expert_parallel, covered_by_ep, listed = _left_to_expert_parallel(
            model, tp_plan.moe_blocks, config.expert_parallel
        )
    taken = {id(block) for block in tp_plan.moe_expert_parallel}
    for block in tp_plan.moe_blocks:
        if id(block) in taken:
            continue
        if tp <= 1:
            problem = f"tp={tp}"
        elif not shard_experts:
            problem = f"{_MOE_SHARD_ENV}=0"
        else:
            problem = expert_shard_problem(block, tp, packed = False)
        preloaded = [p for p in block.parameters() if getattr(p, _EXPERT_PRELOAD, None) is not None]
        if preloaded and problem is not None:
            raise ValueError(
                f"Unsloth: sharded_loading kept only this rank's 4-bit experts of {type(block).__name__}, but "
                f"they cannot be sharded now ({problem}); load the model in full (outside sharded_loading, or "
                "UNSLOTH_TP_SHARDED_LOAD=0 under UNSLOTH_TP_SIZE) to replicate them."
            )
        for p in preloaded:
            want = (_experts_chain(block)[-1].num_experts, tp, mesh_ranks)
            if tuple(getattr(p, _EXPERT_PRELOAD)) != want:
                raise ValueError(
                    f"Unsloth: 4-bit experts of {type(block).__name__} were sharded by sharded_loading as "
                    f"{getattr(p, _EXPERT_PRELOAD)} (experts, tp, ranks), not {want}; pass the same tp mesh to both."
                )
            covered_experts.add(id(p))
        moe_decisions.append((block, problem is None))
    if head is not None:
        covered.add(id(_weight(head)[0]))
    stray = [
        n
        for n, p in model.named_parameters()
        if (_preloaded(p) is not None and id(p) not in covered)
        or (
            getattr(p, _EXPERT_PRELOAD, None) is not None
            and id(p) not in covered_experts
            and id(p) not in covered_by_ep
        )
    ]
    if stray:
        raise ValueError(
            f"Unsloth: {stray[:3]} were sharded by sharded_loading but are not in this tensor parallel plan; "
            "pass the same plan to sharded_loading and apply_tensor_parallel."
        )
    if tp > 1 and (
        covered_experts or (covered and any(_preloaded(p) is not None for p in model.parameters()))
    ):
        _refuse_weight_dependent_lora_init(model)
    chain = _tp_chain(model)
    host_embed = None
    if not any(level.__dict__.get("_unsloth_pp") is not None for level in chain):
        host_embed = _host_input_embedding(model, tp_mesh, config.host_input_embedding)
    _return_host_loaded(model, host_embed)
    if host_embed is not None:
        _serve_embedding_from_host(model, host_embed, rank)
    if config.sync_trainable and tp > 1:
        import torch.distributed as dist
        _sync_trainable(model, group, dist.get_global_rank(group, 0), skip = listed)
    hooked_norms = (
        set()
    )  # a norm weight shared by several regions gets one tp sum, not one per region
    dropout_regions = 0
    for region in tp_plan.regions:
        # Row projections' in_features, read before sharding: a sharded Params4bit's quant_state is already local.
        local_width = next(
            (
                _logical_shape(*_weight(p.module))[1] // tp
                for p in region.projs
                if p.style == ROWWISE
            ),
            None,
        )
        for proj in region.projs:
            _shard_projection(region, proj, tp_mesh, rank, tp)
        for name in region.head_params:
            param = region.module._parameters[name]
            _set_dtensor(
                region.module, name, param, tp_mesh, "shard", (param.numel(),), 0, rank, tp
            )
        region.module.__dict__["_unsloth_tp_head_params"] = tuple(region.head_params)
        for owner, name, parts, *dim in region.child_params:
            dim = dim[0] if dim else 0
            _set_dtensor(
                owner, name, owner._parameters[name], tp_mesh, "shard", parts, dim, rank, tp
            )
        if region.child_params:
            region.module.__dict__["_unsloth_tp_child_params"] = tuple(
                (owner, name) for owner, name, *_ in region.child_params
            )
        shared = [p for _, norm in [*region.norms, *region.replicated] for p in norm.parameters()]
        shared += [owner._parameters[name] for owner, name in region.replicated_params]
        for p in shared:
            if p.requires_grad and id(p) not in hooked_norms:
                hooked_norms.add(id(p))
                # Each rank normalizes its own heads with the shared weight: the grad is a partial sum.
                p.register_hook(lambda g, group = group: _all_reduce(g, group))
        for norm, features in region.wide_norms:
            norm.__dict__["_unsloth_tp_wide_norm"] = {
                "group": group,
                "features": features,
                "region": weakref.ref(region.module),
            }
            norm.forward = types.MethodType(_wide_rms_norm_forward, norm)
        for owner, local in region.local_attrs:
            saved = owner.__dict__.setdefault("_unsloth_tp_saved_attrs", {})
            for key, value in local.items():
                saved.setdefault(key, owner.__dict__.get(key, _MISSING))
                owner.__dict__[key] = value
        module = region.module
        module._unsloth_tp_group = group
        module._unsloth_tp_row_projs = [p.module for p in region.projs if p.style == ROWWISE]
        module._unsloth_tp_input = _input_name(module)
        if region.extra_inputs:
            module._unsloth_tp_extra_inputs = tuple(region.extra_inputs)
        if region.kind == "attention":
            _set_local_heads(module, region, tp)
        elif region.kind == "linear_attention":
            _set_local_linear_heads(module, region, tp)
        module._unsloth_tp_kind = region.kind
        module._unsloth_tp_coord = (rank, tp)
        module._unsloth_tp_local_width = local_width

        def state_of(module = module):
            return module.__dict__.get("_unsloth_tp_dropout")

        for proj in region.projs:
            proj.module.__dict__["_unsloth_tp_state_of"] = state_of
            proj.module._unsloth_tp_coord = (rank, tp)
        if _region_dropout_p(module, model):
            dropout_regions += 1
            if _zoo_tiled(module):
                # Zoo replays the inner forward per tile in backward: wrap that so each tile's masks use dropout mode.
                inner = _zoo_tiled_inner(module)
                module.__dict__["_unsloth_forward"] = functools.partial(
                    _dropout_region_forward(module, inner)
                )
            else:
                module.__dict__["forward"] = _dropout_region_forward(module, module.forward)
        module.register_forward_pre_hook(_region_pre_hook, with_kwargs = True)
        module.register_forward_hook(_region_post_hook)
        if region.head_params or region.child_params:
            # Drops the views on a raising forward too (a checkpoint early stop ends the recompute inside it).
            module.register_forward_hook(_region_views_cleanup_hook, always_call = True)
    if tp > 1 and (dropout_regions or _has_lora_dropout(model)):
        # Dropout masks are drawn from the ranks' own RNG in lockstep: start every tp rank from rank 0's state.
        _sync_rng(group, dist_rank0 = _global_rank0(group))
    tp_plan.moe_sharded = []
    for block, can_shard in moe_decisions:
        block._unsloth_tp_group = group
        block._unsloth_tp_size = tp
        if can_shard:
            _shard_moe_experts(block, tp_mesh, rank, tp)
            tp_plan.moe_sharded.append(block)
        else:
            block.register_forward_hook(_moe_post_hook)
    vocab_head = None
    if tp > 1 and _vocab_parallel_requested(config):
        vocab_head = _shard_vocab_head(model, tp_mesh, rank, tp, chain)
    # Unsloth decode paths bypass the regions: mark and guard every wrapper level.
    info = {"size": tp, "rank": rank, "regions": len(tp_plan.regions), "source": tp_plan.source}
    inner = _unwrap(model)
    decoder = _decoder_of(inner)
    for level in chain:
        level.__dict__[_TP_FLAG] = info
        level.__dict__["_unsloth_tp_mesh"] = tp_mesh
        level.__dict__["_unsloth_tp_plan"] = tp_plan
        level.__dict__["_unsloth_tp_root"] = model
        if callable(getattr(level, "generate", None)):
            level.__dict__["generate"] = _replica_generate(level, level.__dict__.get("generate"))
        if level is inner or level is decoder:
            _refuse_cached_forward(level)
    _mark_tokenizers(chain)
    _refuse_peft_unload(model)
    if rank == 0:
        print(
            f"Unsloth: tensor parallel over {tp} ranks: {len(tp_plan.regions)} attention / MLP regions "
            f"({tp_plan.source} plan), "
            + ("input embedding on CPU, " if host_embed is not None else "embeddings / ")
            + ("norms replicated" if vocab_head is not None else "lm_head / norms replicated")
            + (
                f", lm_head sharded by vocab rows ({_weight(vocab_head)[0].shape[0] // tp} per rank)"
                if vocab_head is not None
                else ""
            )
            + _linear_attention_note(tp_plan)
            + (
                f", {tp_plan.replicated_layers} layers replicated"
                if tp_plan.replicated_layers
                else ""
            )
            + _kv_replicated_note(tp_plan)
            + _moe_note(tp_plan)
            + "."
        )
    return model


def _expert_parallel_takes(block, ranks):
    """apply_expert_parallel will split this block's routed experts over `ranks` (as its own plan decides)."""
    from . import ep_expert_lists as lists
    return (
        expert_shard_problem(block, ranks) is None
        or lists.list_shard_problem(block, ranks) is None
        or lists.fused_list_problem(block, ranks) is None
    )


def _left_to_expert_parallel(model, blocks, ranks):
    """(Blocks whose experts apply_expert_parallel splits, their parameter ids, and ids of those in per-expert modules,
    where a rank may hold only its own.) Gemma 4's experts are the layer's child: its block is the experts (or wrapper)."""
    owned, listed = set(), set()
    for owner in moe_blocks_with_experts(model):
        if _expert_parallel_takes(owner, ranks):
            ids = {id(p) for p in owner._modules["experts"].parameters()}
            owned |= ids
            if expert_shard_problem(owner, ranks) is not None:
                listed |= ids
    taken = []
    for block in blocks:
        ids = {id(p) for p in block.parameters()}
        if _expert_parallel_takes(block, ranks) or (ids and ids <= owned):
            taken.append(block)
            owned |= ids
    return taken, owned, listed


def _moe_note(tp_plan):
    note = ""
    if tp_plan.sharded_moe:
        shard = tp_plan.moe_sharded[0].__dict__["_unsloth_tp_expert_shard"]
        note += (
            f", {tp_plan.sharded_moe} mixture-of-experts blocks with routed experts sharded by index "
            f"({shard.per_rank} of {shard.experts} per rank; {_MOE_SHARD_ENV}=0 replicates them)"
        )
    if tp_plan.moe_expert_parallel:
        note += f", {len(tp_plan.moe_expert_parallel)} mixture-of-experts blocks left to expert parallel"
    replicated = len(tp_plan.moe_blocks) - tp_plan.sharded_moe - len(tp_plan.moe_expert_parallel)
    if replicated:
        note += f", {replicated} mixture-of-experts blocks replicated (experts not sharded)"
    return note


def _linear_attention_note(tp_plan):
    count = sum(r.kind == "linear_attention" for r in tp_plan.regions)
    return f" (of which {count} Gated DeltaNet linear attention, sharded by heads)" if count else ""


def _kv_replicated_note(tp_plan):
    regions = [r for r in tp_plan.regions if r.kv_replicated]
    if not regions:
        return ""
    kv = sorted({r.kv_heads for r in regions})
    return (
        f", key / value heads replicated in {len(regions)} attention regions (num_key_value_heads = "
        f"{'/'.join(map(str, kv))}, tp {tp_plan.tp_size})"
    )


def _spread_kv_rows(region, rank, tp):
    """Rows of the whole key / value projection holding, in order, the head each local query head reads."""
    local, group, d = region.heads // tp, region.heads // region.kv_heads, region.head_dim
    heads = [(rank * local + q) // group for q in range(local)]
    return torch.tensor([h * d + i for h in heads for i in range(d)], dtype = torch.long)


def _kv_rows(t, rows):
    """t's rows of this rank's key / value heads: a (start, length) narrow, or picked rows (spread)."""
    if isinstance(rows, tuple):
        return t.narrow(0, *rows)
    if rows.device != t.device:
        rows = rows.to(t.device)
    return t.index_select(0, rows)


def _shard_kv_replicated(region, proj, mesh, rank, tp):
    """KV_REPLICATED: weight / bias / LoRA kept whole (Replicate); the forward narrows to this rank's head."""
    module = proj.module
    weight, base = _weight(module)
    path = f"{region.path}.{proj.name}"
    if _preloaded(weight) is not None or _preloaded(base.bias) is not None:
        raise ValueError(
            f"Unsloth: '{path}' was sliced by sharded_loading, but its key / value heads are replicated "
            "(num_key_value_heads < tp); pass the same plan and tp mesh to both."
        )
    out_features = proj.parts[0]
    kv_heads = region.kv_heads
    packed = _packed4_kind(base) is not None
    if out_features != kv_heads * region.head_dim:
        raise ValueError(
            f"Unsloth: '{path}' has {out_features} outputs, not num_key_value_heads * head_dim = "
            f"{kv_heads * region.head_dim}; its key / value heads cannot be replicated."
        )
    if region.kv_spread:
        gguf = _is_gguf_linear(base)
        rows = _spread_kv_rows(region, rank, tp)
        held = base._parameters["weight_packed"] if gguf or packed else weight
        if held.device.type != "meta":
            rows = rows.to(held.device)  # no host-to-device copy per forward
        if _is_params4bit(weight):
            every = [_spread_kv_rows(region, r, tp) for r in range(tp)]
            _shard_params4bit(
                path, base, weight, KV_REPLICATED, (out_features,), rank, tp, head_rows = every
            )
        elif packed:
            _shard_packed4(base, KV_REPLICATED, (out_features,), mesh, rank, tp)
            _set_head_rows(base, rows)
        elif not gguf:
            _set_dtensor(base, "weight", weight, mesh, "replicate")
            if weight.dtype in _FP8_DTYPES:
                _shard_fp8_scale(base, weight, KV_REPLICATED, (out_features,), mesh, rank, tp)
                _set_head_rows(base, rows)
        if base.bias is not None:
            _set_dtensor(base, "bias", base.bias, mesh, "replicate")
        lora_A = module._modules.get("lora_A")
        if lora_A is not None:
            for adapter in lora_A.keys():
                A, B = lora_A[adapter], module.lora_B[adapter]
                _set_dtensor(A, "weight", A.weight, mesh, "replicate")
                _set_dtensor(B, "weight", B.weight, mesh, "replicate")
        if gguf:
            _gguf_kv_rows(base, rows, mesh)
        module.__dict__["_unsloth_tp_kv_rows"] = rows
        return
    head = rank // (tp // kv_heads)
    if _is_params4bit(weight):
        # The rows of this rank's head (bitwise a slice of the 1-GPU codes); tp_replica regathers the whole.
        _shard_params4bit(path, base, weight, COLWISE, (out_features,), head, kv_heads)
        base.weight._unsloth_tp_layout = (KV_REPLICATED, (out_features,), rank, tp)
    elif _is_gguf_linear(base):
        _gguf_kv_rows(base, (head * region.head_dim, region.head_dim), mesh)
    elif packed:
        _shard_packed4(base, KV_REPLICATED, (out_features,), mesh, rank, tp)
        _set_head_rows(base, (head * region.head_dim, region.head_dim))
    else:
        _set_dtensor(base, "weight", weight, mesh, "replicate")
        if weight.dtype in _FP8_DTYPES:
            _shard_fp8_scale(base, weight, KV_REPLICATED, (out_features,), mesh, rank, tp)
            _set_head_rows(base, (head * region.head_dim, region.head_dim))
    if base.bias is not None:
        _set_dtensor(base, "bias", base.bias, mesh, "replicate")
    lora_A = module._modules.get("lora_A")
    if lora_A is not None:
        for adapter in lora_A.keys():
            A, B = lora_A[adapter], module.lora_B[adapter]
            _set_dtensor(A, "weight", A.weight, mesh, "replicate")
            _set_dtensor(B, "weight", B.weight, mesh, "replicate")
    module.__dict__["_unsloth_tp_kv_rows"] = (head * region.head_dim, region.head_dim)


def _shard_projection(region, proj, mesh, rank, tp):
    module = proj.module
    weight, base = _weight(module)
    if "_unsloth_fp8_lora" in base.__dict__:
        # fp8 / int8 codes of the whole weight: enable_fp8_lora makes the shard's own once every layer is cut.
        from ..kernels.fp8_lora import detach_fp8_lora_base
        detach_fp8_lora_base(base)
    if (
        proj.style == ROWWISE
        and _is_gguf_linear(base)
        and base.input_permutation is not None
        and tp > 1
    ):
        # Stored columns interleave the value heads (Qwen3.5 linear attention out_proj), so no block belongs to one
        # rank: this projection alone is dequantized, transformers' own rule for it.
        from .gguf_packed import _densify_in_place
        _densify_in_place(base, stash_packed = False)
        weight, base = _weight(module)
    col = proj.style == COLWISE
    parts = proj.parts
    in_parts = (_logical_shape(weight, base)[1],)
    if proj.style == KV_REPLICATED:
        _shard_kv_replicated(region, proj, mesh, rank, tp)
    elif _preloaded(weight) is not None and _is_params4bit(weight):
        pass
    elif _preloaded(weight) is not None:
        _wrap_preloaded(base, "weight", weight, mesh, 0 if col else 1)
    elif _is_params4bit(weight):
        _shard_params4bit(f"{region.path}.{proj.name}", base, weight, proj.style, parts, rank, tp)
    elif _is_gguf_linear(base):
        _shard_gguf(base, proj.style, parts, mesh, rank, tp)
    elif _packed4_kind(base) is not None:
        _shard_packed4(base, proj.style, parts, mesh, rank, tp)
    else:
        _set_dtensor(
            base,
            "weight",
            weight,
            mesh,
            "shard",
            parts if col else in_parts,
            0 if col else 1,
            rank,
            tp,
        )
        if weight.dtype in _FP8_DTYPES:
            _shard_fp8_scale(base, weight, proj.style, parts, mesh, rank, tp)
    if base.bias is not None and proj.style != KV_REPLICATED:
        if col:
            if _preloaded(base.bias) is not None:
                _wrap_preloaded(base, "bias", base.bias, mesh, 0)
            else:
                _set_dtensor(base, "bias", base.bias, mesh, "shard", parts, 0, rank, tp)
        else:
            # sharded_loading keeps row biases as plain full tensors: replicated here as in v1
            _set_dtensor(base, "bias", base.bias, mesh, "replicate")
    guard = base.__dict__.pop("_unsloth_tp_load_guard", None)
    if guard is not None:
        guard.remove()
    lora_A = module._modules.get("lora_A")
    if lora_A is not None and proj.style != KV_REPLICATED:
        for adapter in lora_A.keys():
            A, B = lora_A[adapter], module.lora_B[adapter]
            if col:
                _set_dtensor(A, "weight", A.weight, mesh, "replicate")
                _set_dtensor(B, "weight", B.weight, mesh, "shard", parts, 0, rank, tp)
            else:
                _set_dtensor(A, "weight", A.weight, mesh, "shard", in_parts, 1, rank, tp)
                _set_dtensor(B, "weight", B.weight, mesh, "replicate")
    module.__dict__["_unsloth_tp_prior_forward"] = module.__dict__.get("forward", _MISSING)
    module._unsloth_tp_style = proj.style
    module._unsloth_tp_local = (
        _tp_lora_parameters  # read by kernels/utils.py get_lora_parameters(_bias)
    )
    module.__dict__["_unsloth_tp_lora_mode"] = _one_gpu_lora_mode(module)
    module.forward = types.MethodType(_tp_projection_forward, module)


def _check_pp_tp_composition(model, tp_mesh):
    from .pp_native import check_mesh_composition, pipeline_stage_of

    stage = pipeline_stage_of(model)
    if stage is None or stage.model is not model:
        raise ValueError(
            "Unsloth: tensor parallelism does not compose with Unsloth pipeline parallelism "
            "(apply_pipeline_parallel) here: pass the model apply_pipeline_parallel was given."
        )
    if stage.ctx.moe is not None:
        from .pp_native import _PP_MOE_COMPOSED
        raise ValueError(_PP_MOE_COMPOSED)
    if stage.dp_mesh is not None:
        raise ValueError(
            "Unsloth: apply_tensor_parallel must come before shard_model on a pipeline parallel model "
            "(pp, then tp inside each stage, then FSDP2 over dp)."
        )
    import torch.distributed as dist

    meshes = {"pp": stage.mesh, "tp": tp_mesh}
    world = dist.get_world_size() if dist.is_initialized() else 1
    if stage.mesh.size() * tp_mesh.size() == world:
        try:
            check_mesh_composition(meshes, "pipeline parallel x tensor parallel")
        except ValueError as exc:
            raise ValueError(
                "Unsloth: tensor parallelism does not compose with Unsloth pipeline parallelism on these "
                f"meshes. {exc}"
            ) from None
    else:
        # pp x dp x tp: the dp dimension comes with shard_model; here only orthogonality and divisibility.
        pp_ranks, tp_ranks = set(stage.mesh.mesh.tolist()), set(tp_mesh.mesh.tolist())
        if (
            tp_mesh.ndim != 1
            or pp_ranks & tp_ranks != {dist.get_rank()}
            or world % (stage.mesh.size() * tp_mesh.size())
        ):
            raise ValueError(
                "Unsloth: tensor parallelism does not compose with Unsloth pipeline parallelism on these "
                f"meshes: the tp mesh (ranks {sorted(tp_ranks)}) must be the tensor parallel dimension of the "
                f"mesh whose pp dimension (ranks {sorted(pp_ranks)}) apply_pipeline_parallel used: pass "
                "mesh['tp'] of init_device_mesh(..., (pp, tp)) or (pp, dp, tp)."
            )
    return stage


def _pp_size(model):
    for level in _tp_chain(model):
        info = level.__dict__.get("_unsloth_pp")
        if info is not None:
            return int(info.get("size", 1))
    return 1


def check_tp_dp_composition(model, dp_mesh):
    """shard_model(model, FSDP2Config(mesh = dp_mesh)) on a model sharded by apply_tensor_parallel: valid when
    dp_mesh and the tp mesh are the two dimensions of one (dp, tp) mesh covering the world. Marks the model."""
    import torch.distributed as dist

    chain = _tp_chain(model)
    tp_mesh = next(
        (m.__dict__["_unsloth_tp_mesh"] for m in chain if "_unsloth_tp_mesh" in m.__dict__), None
    )
    if tp_mesh is None:
        raise ValueError(
            "Unsloth: native FSDP2 over a tensor parallel model needs the outermost model (the one "
            "apply_tensor_parallel was given, or a wrapper of it)."
        )
    if dp_mesh.ndim != 1:
        raise ValueError(
            "Unsloth: native FSDP2 over a tensor parallel model takes a 1-D dp mesh (mesh['dp'])."
        )
    dp_ranks, tp_ranks = set(dp_mesh.mesh.tolist()), set(tp_mesh.mesh.tolist())
    me = dist.get_rank()
    # A pipeline parallel model (apply_pipeline_parallel first): every stage is one (dp, tp) slice of the world.
    pp = _pp_size(model)
    if dp_ranks & tp_ranks != {me} or dp_mesh.size() * tp_mesh.size() * pp != dist.get_world_size():
        raise ValueError(
            f"Unsloth: native FSDP2's mesh (ranks {sorted(dp_ranks)}) must be the data parallel dimension of the "
            f"(dp, tp) mesh whose tp dimension (ranks {sorted(tp_ranks)}) apply_tensor_parallel used, covering "
            f"all {dist.get_world_size()} ranks: pass FSDP2Config(mesh = mesh['dp'])."
        )
    try:
        from torch.distributed.device_mesh import _mesh_resources
        same_root = _mesh_resources.get_root_mesh(dp_mesh) is _mesh_resources.get_root_mesh(tp_mesh)
    except Exception:
        same_root = True
    if not same_root:
        raise ValueError(
            "Unsloth: the dp and tp meshes must come from one init_device_mesh(..., (dp, tp), mesh_dim_names = "
            "('dp', 'tp')) (FSDP2 shards the tp DTensors over its dp dimension)."
        )
    plan = next(
        (m.__dict__["_unsloth_tp_plan"] for m in chain if "_unsloth_tp_plan" in m.__dict__), None
    )
    for region in plan.regions if plan is not None else ():
        for name, norm in [*region.norms, *region.replicated]:
            if any(p.requires_grad for p in norm.parameters()):
                # Their tp sum is a hook on the Parameter, and FSDP2 replaces the Parameter objects.
                raise ValueError(
                    f"Unsloth: trainable per-head norms ({region.path}.{name}) are not supported with tensor "
                    "parallel x FSDP2 data parallel; keep them frozen."
                )
        names = {id(p): n for n, p in region.module.named_parameters()}
        for owner, name in region.replicated_params:
            param = owner._parameters.get(name)
            if param is not None and param.requires_grad:
                raise ValueError(
                    f"Unsloth: trainable replicated tensor parallel parameters "
                    f"({region.path}.{names.get(id(param), name)}) are not supported with tensor parallel x "
                    "FSDP2 data parallel (FSDP2 replaces the Parameter, losing the hook that sums its gradient "
                    "over tp); keep them frozen, e.g. train with LoRA instead of full finetuning."
                )
    for level in chain:
        level.__dict__["_unsloth_tp_dp_mesh"] = dp_mesh
    return tp_mesh


# Gradient norms square-sum in slices of this many elements: a whole-tensor .float().square() holds 4x a
# half-precision gradient's bytes (8x through float64), e.g. 3 GiB for a 3B model's embedding gradient.
_SQUARE_SUM_CHUNK = 1 << 24


def _grad_slices(tensor, chunk):
    """Yields views of at most chunk elements, covering each element once and never copying."""
    if tensor.numel() <= chunk:
        yield tensor
        return
    if tensor.is_contiguous():
        yield from tensor.view(-1).split(chunk)
        return
    dim = max(range(tensor.ndim), key = tensor.size)
    length = tensor.size(dim)
    width = max(1, chunk // (tensor.numel() // length))
    for start in range(0, length, width):
        yield from _grad_slices(tensor.narrow(dim, start, min(width, length - start)), chunk)


def _disjoint_strides(tensor):
    """No two indices of tensor address the same element, so its slices can be written separately."""
    span = 1
    for stride, size in sorted(zip(tensor.stride(), tensor.shape)):
        if size > 1:
            if stride < span:
                return False
            span += (size - 1) * stride
    return True


def _square_sum(tensor, dtype = torch.float32):
    """sum(tensor.to(dtype) ** 2) with a transient of at most _SQUARE_SUM_CHUNK elements of dtype.
    A tensor of at most that many elements is reduced in one call, with the same values as before (bitwise);
    a larger one adds its slices' square sums in dtype, in order (deterministic, within dtype rounding).
    Detached: a gradient that requires grad does not make autograd keep every slice alive."""
    tensor = tensor.detach()
    chunk = _SQUARE_SUM_CHUNK
    if tensor.layout != torch.strided:
        # Sparse: as before; its stored values, not numel, bound the transient.
        return tensor.to(dtype).square().sum()
    if tensor.numel() <= chunk:
        part = tensor.to(dtype)
        part = part.square() if part is tensor else part.square_()
        return part.sum()
    total = None
    for part in _grad_slices(tensor, chunk):
        cast = part.to(dtype)
        cast = cast.square() if cast is part else cast.square_()
        sq = cast.sum()
        del cast
        total = sq if total is None else total + sq
    return total


def tp_clip_grad_norm_(
    parameters,
    max_norm,
    mesh = None,
    eps = 1e-6,
):
    """Clip by the global 2-norm: sharded grads summed over tp, replicated ones counted once."""
    import torch.distributed as dist

    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    params = [p for p in parameters if p.grad is not None]
    if not params:
        return torch.tensor(0.0)
    # One tp group can't reduce 2-D grads or grads spread over several meshes.
    meshes = {p.grad.device_mesh for p in params if _is_dtensor(p.grad)}
    if len(meshes) > 1 or any(m.ndim > 1 for m in meshes):
        return _clip_over_world(params, max_norm, eps)
    sharded = replicated = None
    group = mesh.get_group() if mesh is not None else None
    for p in params:
        g = p.grad
        if _is_dtensor(g):
            g = _replicate_grad(g)
            if g is not p.grad:
                p.grad = g
            group = g.device_mesh.get_group() if group is None else group
            sq = _square_sum(g.to_local())
            if any(pl.is_shard() for pl in g.placements):
                sharded = sq if sharded is None else sharded + sq
                continue
        else:
            sq = _square_sum(g)
        replicated = sq if replicated is None else replicated + sq
    device = (
        params[0].grad.device
        if not _is_dtensor(params[0].grad)
        else params[0].grad.to_local().device
    )
    if device.type == "cpu" and group is not None:
        device = _flag_device(group)  # the first weight may be one the loader keeps in host RAM
    total = torch.zeros((), device = device) if replicated is None else replicated.to(device)
    if group is not None:
        shard_sq = torch.zeros((), device = device) if sharded is None else sharded.to(device)
        dist.all_reduce(shard_sq, group = group)
        total = total + shard_sq
    total = total.sqrt()
    _scale_grads_(params, total, max_norm, eps)
    return total


# CUDA only. ROCm's fp16 * fp32 multiply turns -0.0 into +0.0 (gfx1151), so it keeps the fp32 copy.
_DIRECT_SCALE_DEVICES = () if getattr(torch.version, "hip", None) else ("cuda",)


def _scale_grads_(params, total, max_norm, eps):
    """torch's clip: a tensor coefficient clamped at 1 and applied unconditionally (no host sync, no
    data-dependent branch). DTensor grads are scaled through their local shard."""
    _scale_tensors_(
        [p.grad.to_local() if _is_dtensor(p.grad) else p.grad for p in params], total, max_norm, eps
    )


def _scale_tensors_(tensors, total, max_norm, eps):
    with torch.no_grad():
        coef = torch.clamp(max_norm / (total + eps), max = 1.0)
        for local in tensors:
            c = coef.to(device = local.device, dtype = torch.float32)
            if local.dtype in (torch.float16, torch.bfloat16):
                # Coefficient cast to grad dtype (fp16 rounds small values to 0); elementwise slices
                # bound the fp32 copy; strided only if no two indices share an element.
                sliced = local.layout == torch.strided and (
                    local.is_contiguous() or _disjoint_strides(local)
                )
                parts = _grad_slices(local, _SQUARE_SUM_CHUNK) if sliced else (local,)
                direct = sliced and local.ndim > 0 and local.device.type in _DIRECT_SCALE_DEVICES
                for part in parts:
                    if direct:
                        # One-element fp32, not 0-d (a 0-d scalar is cast to the grad dtype first).
                        part.mul_(c.reshape((1,) * part.ndim))
                    else:
                        part.copy_(part.float().mul_(c))
            else:
                local.mul_(c.to(local.dtype))


def _clip_over_world(params, max_norm, eps):
    """tp_clip_grad_norm_ for gradients on a 2-D (dp, tp) mesh (shard_model over the dp mesh): every
    element's square is counted once, divided by the number of ranks holding a replica of it."""
    import math

    import torch.distributed as dist

    total = None
    world = dist.get_world_size()
    for p in params:
        g = _replicate_grad(p.grad)
        if g is not p.grad:
            p.grad = g
        if _is_dtensor(g):
            mesh = g.device_mesh
            if world % mesh.size():
                raise ValueError(
                    f"Unsloth: tp_clip_grad_norm_ got a gradient on {mesh.size()} of {world} ranks."
                )
            # Replicate dims hold copies; Shard and FSDP2's _StridedShard (not is_shard() on newer torch) split.
            # A gradient on the dp mesh only (a parameter outside the tp regions, e.g. modules_to_save) is the
            # same on every tp rank: world / mesh.size() more copies.
            copies = math.prod(
                mesh.size(i) for i, pl in enumerate(g.placements) if pl.is_replicate()
            ) * (world // mesh.size())
            sq = _square_sum(g.to_local()) / copies
        else:
            sq = _square_sum(g) / world  # the same on every rank
        total = sq if total is None else total + sq
    dist.all_reduce(total)
    total = total.sqrt()
    _scale_grads_(params, total, max_norm, eps)
    return total


def _full(
    tensor,
    param = None,
    layout = None,
):
    """The whole tensor (collective over its mesh), fused / packed parts back in their original order."""
    if not _is_dtensor(tensor):
        return tensor
    if tensor.dtype in _FP8_BYTE_DTYPES:
        # Float8 codes travel as bytes: gloo has no float8 collectives.
        DTensor = _dtensor_api()[0]
        codes = DTensor.from_local(
            tensor.to_local().view(torch.uint8),
            tensor.device_mesh,
            tensor.placements,
            run_check = False,
            shape = tensor.shape,
            stride = tensor.stride(),
        )
        full = codes.full_tensor().view(tensor.dtype)
    else:
        full = tensor.full_tensor()
    return _full_layout(full, tensor, param, layout)


def _full_layout(full, tensor, param, layout):
    """A gathered tensor's fused / packed parts back in their original order."""
    if layout is None and param is not None:
        layout = getattr(param, "_unsloth_tp_parts", None)
        layout = None if layout is None else (*layout[:2], tensor.device_mesh.size(), *layout[2:])
    if layout is not None:
        dim, parts, tp = layout[:3]
        full = _unpermute(full, dim, parts, tp)
        if len(layout) > 3:  # sharded experts: (groups, experts, padded experts, rows per expert)
            full = _trim_expert_pad(full, dim, *layout[3])
    return full


def _local_free_bytes(device):
    if device.type in _ACCELERATOR_TYPES:
        return getattr(torch, device.type).mem_get_info(device)[0]
    try:
        import psutil
        free = psutil.virtual_memory().available
        vms = psutil.Process().memory_info().vms
    except Exception:
        return 1 << 62
    try:
        import resource
        soft = resource.getrlimit(resource.RLIMIT_AS)[0]
        if soft != resource.RLIM_INFINITY:
            free = min(free, soft - vms)
    except Exception:
        pass
    return free


def _coalesce_agreed(sharded):
    """Every rank of the gather coalesces or none does: one MIN all_reduce over the kill switch, the bucket
    cap (+/-, so unequal caps disagree) and room for a bucket's buffers (+ 512 MiB), as rank-local env or
    memory would otherwise give ranks different collective sequences."""
    import torch.distributed as dist

    from .coalesced_gather import _bucket_bytes, _enabled

    if not sharded:
        return False
    limit = _bucket_bytes()
    need = min(2 * sum(t.numel() * t.element_size() for t in sharded), limit) + (512 << 20)
    device = sharded[0]._local_tensor.device
    ok = _enabled() and _local_free_bytes(device) >= need
    if not (dist.is_available() and dist.is_initialized()):
        return ok
    # MIN along every axis of every mesh = MIN over exactly the ranks that gather together, never the world.
    meshes = {id(t.device_mesh): t.device_mesh for t in sharded}
    groups = [m.get_group(d) for m in meshes.values() for d in range(m.ndim)]
    groups = [g for g in groups if dist.get_rank(g) >= 0]
    vote = [int(ok), int(limit), -int(limit)]
    for group in groups:
        backend = str(dist.get_backend(group))
        comm = (
            device if any(b in backend for b in ("nccl", "xccl", "hccl")) else torch.device("cpu")
        )
        t = torch.tensor(vote, dtype = torch.int64, device = comm)
        dist.all_reduce(t, op = dist.ReduceOp.MIN, group = group)
        vote = t.tolist()
    return vote[0] == 1 and vote[1] == -vote[2]


def _full_many(entries):
    """[_full(tensor, param, layout) for ...] with the gathers coalesced: one all_gather per (process group,
    device) bucket instead of one per tensor, bitwise the same (bytes move, float8 included).
    UNSLOTH_COALESCED_GATHER=0 (on any rank) or a rank short of memory gathers per tensor everywhere."""
    from .coalesced_gather import coalesced_full_tensors

    entries = list(entries)
    if _coalesce_agreed([t for t, _, _ in entries if _is_dtensor(t)]):
        gathered = coalesced_full_tensors((t for t, _, _ in entries), fallback = _full)
    else:
        gathered = [_full(t) for t, _, _ in entries]
    # In place, so each raw gathered tensor is freed as soon as its reordered copy exists.
    for i, (t, p, l) in enumerate(entries):
        if _is_dtensor(t):
            gathered[i] = _full_layout(gathered[i], t, p, l)
    return gathered


def tp_full_state_dict(model, adapters_only = False):
    """State dict with DTensors gathered (collective); 4-bit shards stay local."""
    state = model.state_dict(keep_vars = True)
    # PEFT picks embedding weights out of the given state dict (save_embedding_layers, resized vocab).
    embeddings = set()
    for get in ("get_input_embeddings", "get_output_embeddings"):
        module = getattr(model, get, lambda: None)()
        weight = getattr(module, "weight", None)
        if weight is not None:
            embeddings.add(id(weight))
    layouts = _param_layouts(model)
    # By name too: a state_dict hook can return a new tensor (compressed-tensors scale reshape); id lookup misses it.
    params = dict(model.named_parameters(remove_duplicate = False))
    entries = {}
    for key, value in state.items():
        if (
            adapters_only
            and "lora_" not in key
            and not getattr(value, "requires_grad", False)
            and id(value) not in embeddings
        ):
            continue
        param = params.get(key)
        if (
            param is None or param.numel() != value.numel()
        ):  # a collapsed per-tensor scale has no parts
            param = value
        entries[key] = (value, param, layouts.get(id(value), layouts.get(id(param))))
    with torch.no_grad():
        fulls = _full_many(entries.values())
    return {key: full.detach() for key, full in zip(entries, fulls)}


def _peft_state_dict(model, **kwargs):
    """What PEFT selects for save_pretrained, DTensors gathered; local tensors by reference (PEFT reruns
    its selection inside save_pretrained and must see the same model)."""
    import inspect

    from peft import get_peft_model_state_dict

    # Wrappers (zoo's expert factor swap) return new tensors the id match cannot find; save_pretrained converts.
    # The unwrap just peeled off the lora_only bias fix; re-apply it so those biases are gathered too.
    from ..import_fixes import peft_lora_only_bias_selector

    get_peft_model_state_dict = peft_lora_only_bias_selector(
        inspect.unwrap(get_peft_model_state_dict)
    )
    raw = model.state_dict(keep_vars = True)
    adapters = kwargs.get("selected_adapters") or list(model.peft_config)
    # PEFT >= 0.22 gathers DTensors into new tensors, so identity matching drops every shard.
    local = {key: value.to_local() if _is_dtensor(value) else value for key, value in raw.items()}
    sharded = {id(local[key]): key for key, value in raw.items() if _is_dtensor(value)}
    wanted, unmapped = set(), 0
    for adapter in adapters:
        selected = get_peft_model_state_dict(
            model,
            state_dict = local,
            adapter_name = adapter,
            save_embedding_layers = kwargs.get("save_embedding_layers", "auto"),
        )
        wanted.update(sharded[id(v)] for v in selected.values() if id(v) in sharded)
        unmapped += sum(_is_dtensor(v) for v in selected.values())
    if unmapped:
        raise RuntimeError(
            "Unsloth: PEFT selected tensor parallel tensors that are not in the model state dict; "
            "save_tp_adapter cannot gather them."
        )
    layouts = _param_layouts(model)
    keys = [key for key, value in raw.items() if not _is_dtensor(value) or key in wanted]
    with torch.no_grad():
        fulls = _full_many((raw[key], raw[key], layouts.get(id(raw[key]))) for key in keys)
    return {key: full.detach() for key, full in zip(keys, fulls)}


def save_tp_adapter(model, save_directory, **kwargs):
    """Write the standard 1-GPU PEFT adapter. Collective (tp mesh = whole world in v1); rank 0 writes."""
    import torch.distributed as dist

    mesh = dp_mesh = None
    for level in _tp_chain(model):
        mesh = mesh or level.__dict__.get("_unsloth_tp_mesh")
        dp_mesh = (
            dp_mesh
            or level.__dict__.get("_unsloth_tp_dp_mesh")
            or level.__dict__.get("_unsloth_tp_ddp_mesh")
        )
    # Under shard_model over the dp mesh every trainable DTensor spans the whole (dp, tp) world; DDP-style dp
    # replicas hold the same adapter, gathered over each tp group.
    ranks = (
        mesh.size() * (dp_mesh.size() if dp_mesh is not None else 1) if mesh is not None else None
    )
    if dist.is_initialized() and mesh is not None and ranks != dist.get_world_size():
        raise ValueError(
            f"Unsloth: save_tp_adapter writes on global rank 0 behind a world barrier, but the tensor parallel "
            f"mesh has {mesh.size()} of {dist.get_world_size()} ranks (data parallel > 1 is outside v1). "
            "Gather with tp_full_state_dict and write from one rank yourself."
        )
    from .frozen_table_provenance import install as _install_table_provenance

    _install_table_provenance()  # the adapter gets frozen_tables.json when the model has frozen tables
    state = _peft_state_dict(model, **kwargs)
    rank = dist.get_rank() if dist.is_initialized() else 0
    kwargs.setdefault("is_main_process", rank == 0)

    def write():
        if kwargs["is_main_process"]:
            model.save_pretrained(save_directory, state_dict = state, **kwargs)

    _agree_write(write)


# Sharded loading (v2): each rank reads only its slices, so peak is never the whole model.

_PRELOADED = "_unsloth_tp_preloaded"
_TP_QUANTIZED_HINT = "Load 4-bit / 8-bit / quantized models in full and call apply_tensor_parallel, or pass load_in_4bit = False."
_HF_DISTRIBUTED_KWARGS = ("tp_plan", "tp_size", "device_mesh", "distributed_config")
_UNSUPPORTED_LOAD_KWARGS = (
    "load_in_4bit",
    "load_in_8bit",
    "quantization_config",
    "tp_plan",
    "tp_size",
    "device_mesh",
    "distributed_config",
    "gguf_file",
    "variant",
    "from_tf",
    "from_flax",
)


_TP_GGUF_HINT = (
    "For UNSLOTH_TP_SIZE set UNSLOTH_TP_SHARDED_LOAD=0 (or load without tensor_parallel_sharded_loading): the GGUF "
    "is then dequantized in full on every rank and sharded at get_peft_model. gguf_packed = True loads this rank's "
    "blocks only."
)


def _is_gguf_packed_load(kwargs):
    return bool(getattr(kwargs.get("quantization_config"), "_unsloth_gguf_packed", False))


_GGUF_HUB_KWARGS = ("subfolder", "revision", "cache_dir", "token", "local_files_only")


def _gguf_file_bytes(name, kwargs):
    import os

    from .gguf_packed import _gguf_local_paths
    try:
        hub = {k: kwargs.get(k) for k in _GGUF_HUB_KWARGS}
        return sum(os.path.getsize(p) for p in _gguf_local_paths(name, kwargs["gguf_file"], hub))
    except Exception:
        return 0


def _gguf_chunked_load(original, cls, name, args, kwargs, state):
    import os

    load = state.get("gguf_chunks")
    if load is None or not _is_gguf_packed_load(kwargs):
        return None
    forced = os.environ.get("UNSLOTH_FSDP2_GGUF_SHARDED_LOAD", "").strip().lower()
    if forced in ("0", "false", "no", "off"):
        return None
    mesh = state["mesh"] if state["mesh"] is not None else _world_mesh()
    if mesh.ndim != 1 or mesh.size() <= 1:
        return None
    if state.get("auto") and forced not in ("1", "true", "yes", "on"):
        try:
            from .fsdp2_native import FSDP2Config
            offload = FSDP2Config.from_env().cpu_offload
        except Exception:
            offload = False
        if offload:
            return None  # shard_model's CPU offload takes whole parameters, not loaded chunks
        device = _load_device(kwargs.get("device_map"), mesh)
        if not _whole_load_exceeds_device(
            name, kwargs, mesh, device, nbytes = _gguf_file_bytes(name, kwargs)
        ):
            return None
    return load(original, cls, name, args, kwargs, mesh, state)


def _gguf_twin_plan(model, tp, plan):
    """Module path -> projection of the tensor parallel plan, from the same architecture on meta tensors: the
    model being loaded holds transformers' GGUF modules, which the plan does not know."""
    with torch.device("meta"):
        twin = type(model)(copy.deepcopy(model.config))
    twin = derive_tp_plan(twin, tp, plan)
    return {f"{region.path}.{proj.name}": proj for region in twin.regions for proj in region.projs}


def _load_gguf_slices(original, cls, name, args, kwargs, mesh, state):
    """A gguf_packed load where each tensor parallel rank keeps its slice of every projection's blocks as they are
    read (rows for column parallel, whole blocks of each row for row parallel): never the whole model on one GPU.
    None when this transformers sets its parameters another way (the load is then whole, sharded afterwards)."""
    try:
        from transformers import core_model_loading as loading
        from transformers.integrations.gguf.utils import GgufLinear
    except Exception:
        return None
    set_param = getattr(loading, "set_param_for_module", None)
    if not callable(set_param):
        return None
    import threading

    from .gguf_packed import _ref

    tp, rank = mesh.size(), mesh.get_local_rank()
    ranks = mesh.mesh.tolist()
    counts = {"loaded_bytes": 0, "kept_bytes": 0, "sharded_tensors": 0}
    # The setter is process wide: cut only this load's model (this thread, this class, the first one set).
    thread, owner, slices = threading.get_ident(), [], {}

    def cut(module, p, proj):
        if proj.style == COLWISE:
            return shard_slice(p.data, 0, proj.parts, rank, tp)
        elems = _ref.GGML_BLOCK[module.ggml_type][0]
        if module.in_features % tp or (module.in_features // tp) % elems:
            return None
        return shard_slice(p.data, 1, (p.shape[1],), rank, tp)

    def set_and_cut(model, target_name, param_value, *rest, **more):
        set_param(model, target_name, param_value, *rest, **more)
        if threading.get_ident() != thread or not isinstance(model, cls):
            return
        if not owner:
            owner.append(model)
            quantizer = rest[1] if len(rest) > 1 else more.get("hf_quantizer")
            if not getattr(quantizer, "_unsloth_weight_scales", None):
                slices.update(
                    _gguf_twin_plan(model, tp, state["plan"])
                )  # else: a weight scale is folded into the whole weight later
        path, _, pname = target_name.rpartition(".")
        if model is not owner[0]:
            return
        module = model.get_submodule(path) if path else model
        p = module._parameters.get(pname)
        if not isinstance(p, torch.Tensor) or p.is_meta:
            return
        whole = p.numel() * p.element_size()
        counts["loaded_bytes"] += whole
        proj = slices.get(path)
        local = None
        if (
            proj is not None
            and pname == "weight"
            and proj.style in (COLWISE, ROWWISE)
            and isinstance(module, GgufLinear)
            and p.dtype == torch.uint8
            and p.dim() == 2
            and getattr(module, "input_permutation", None) is None
        ):
            local = cut(module, p, proj)
        if local is None:
            counts["kept_bytes"] += whole
            return
        new = nn.Parameter(local, requires_grad = False)
        new.__dict__.update(p.__dict__)
        new._unsloth_tp_full_shape = tuple(p.shape)
        new._unsloth_tp_preload_ranks = ranks
        setattr(new, _PRELOADED, (proj.style, tuple(proj.parts), tp))
        module._parameters[pname] = new
        counts["kept_bytes"] += local.numel()
        counts["sharded_tensors"] += 1

    loading.set_param_for_module = set_and_cut
    state["active"] = True
    try:
        loaded = original(cls, name, *args, **kwargs)
    finally:
        loading.set_param_for_module = set_param
        state["active"] = False
    model = loaded[0] if isinstance(loaded, tuple) else loaded
    for module in model.modules():
        if _preloaded(module._parameters.get("weight_packed")) is not None:
            module.__dict__["_unsloth_tp_load_guard"] = module.register_forward_pre_hook(
                _refuse_unapplied_forward
            )
    model.__dict__["_unsloth_tp_load_stats"] = {
        "tp": tp,
        "rank": rank,
        "gguf_packed": True,
        **counts,
    }
    if torch.distributed.get_rank() == 0:
        print(
            f"Unsloth: tensor parallel loads the packed GGUF blocks sharded: each rank keeps "
            f"{counts['kept_bytes'] / 2**30:.2f} of the model's {counts['loaded_bytes'] / 2**30:.2f} GiB."
        )
    state["models"].append(model)
    return loaded


def gguf_sharded_load_message(
    label,
    kwargs,
    hint = None,
):
    """Why a sharded load refuses a gguf_file (dense or gguf_packed = True), and what to do instead."""
    what = "a gguf_file with gguf_packed = True" if _is_gguf_packed_load(kwargs) else "a gguf_file"
    return (
        f"Unsloth: {label} sharded loading reads safetensors checkpoints only, so it cannot load {what} "
        f"({kwargs.get('gguf_file')}): transformers reads a GGUF file whole. {hint or _TP_GGUF_HINT}"
    )


class HFDistributedKwargsError(ValueError):
    """A from_pretrained under one of Unsloth's sharders also asked transformers to distribute the model."""


def refuse_hf_distributed_kwargs(kwargs, label, sharder):
    """HFDistributedKwargsError (a ValueError) when a from_pretrained under one of Unsloth's sharded loaders also
    asks transformers to distribute the model (tp_plan / tp_size / device_mesh / distributed_config, any value
    but None, as transformers reads them: tp_plan = {} is a plan): the two would shard it twice."""
    key = next((k for k in _HF_DISTRIBUTED_KWARGS if kwargs.get(k) is not None), None)
    if key is not None:
        raise HFDistributedKwargsError(
            f"Unsloth: {label} sharded loading cannot be combined with transformers' own {key}; drop it "
            f"({sharder} shards the model)."
        )


def _preloaded(t):
    return None if t is None else getattr(t, _PRELOADED, None)


def _refuse_weight_dependent_lora_init(model):
    """PiSSA / OLoRA / CorDA / EVA / LoftQ / MiCA build the factors (and residual) from the weight; on a sharded_loading
    slice that is this rank's slice only, so the factors come out shard-sized and differ per rank. Orthogonal init
    reads only the full in / out features and the dtype, so like gaussian it gives full-size factors."""
    configs = {}
    for level in _tp_chain(model):
        configs.update(getattr(level, "peft_config", None) or {})
    bad = {
        name: cfg.init_lora_weights
        for name, cfg in configs.items()
        if getattr(cfg, "init_lora_weights", True) not in (True, False, "gaussian", "orthogonal")
    }
    if bad:
        raise ValueError(
            f"Unsloth: init_lora_weights {bad} depends on the base weight, which sharded_loading holds only as "
            "this rank's slice; use init_lora_weights = True / 'gaussian' / 'orthogonal', or load the full model (no "
            "sharded_loading) before get_peft_model and apply_tensor_parallel."
        )


def _check_preloaded(path, proj, weight, base, mesh):
    """A pre-sharded projection must carry exactly the layout apply_tensor_parallel derives now."""
    want = (proj.style, tuple(proj.parts), mesh.size())
    packed = base._parameters.get("weight_packed")
    for what, t in (("weight", weight), ("weight_packed", packed), ("bias", base.bias)):
        layout = _preloaded(t)
        if layout is None:
            continue
        if tuple(layout) != want:
            raise ValueError(
                f"Unsloth: '{path}.{what}' was sharded by sharded_loading as {layout}, but the tensor parallel "
                f"plan now gives {want}; pass the same plan and tp mesh to both."
            )
        ranks = getattr(t, "_unsloth_tp_preload_ranks", None)
        if ranks != mesh.mesh.tolist():
            raise ValueError(
                f"Unsloth: '{path}.{what}' was sharded by sharded_loading over ranks {ranks}, not this tp "
                f"mesh {mesh.mesh.tolist()}."
            )


def _wrap_preloaded(module, name, local, mesh, dim):
    """A sharded_loading slice -> the DTensor parameter v1 would have built from the full tensor."""
    DTensor, _, _, Shard = _dtensor_api()
    shape = torch.Size(local._unsloth_tp_full_shape)
    dt = DTensor.from_local(
        local.detach(),
        mesh,
        [Shard(dim)],
        run_check = False,
        shape = shape,
        stride = torch.empty(shape, device = "meta").stride(),
    )
    param = _as_param(dt, local)
    parts = getattr(local, "_unsloth_tp_parts", None)
    if parts is not None:
        param._unsloth_tp_parts = parts
        _tag_layout(module, name, parts[0], parts[1], mesh.size())
    module._parameters[name] = param
    return param


def _tag_layout(module, name, dim, parts, tp):
    # On the module too: FSDP2 replaces the Parameter objects (and their attributes) when it shards them.
    module.__dict__.setdefault("_unsloth_tp_layouts", {})[name] = (dim, tuple(parts), tp)


def _param_layouts(model):
    """{id(parameter): (dim, parts, tp)} for the permuted (fused / packed) tp parameters of `model`."""
    out = {}
    for module in model.modules():
        for name, layout in (module.__dict__.get("_unsloth_tp_layouts") or {}).items():
            param = module._parameters.get(name)
            if param is not None:
                out[id(param)] = layout
    return out


def _refuse_unapplied_forward(module, args):
    raise RuntimeError(
        "Unsloth: this model was loaded with tensor / expert parallel sharded loading (each rank holds slices of "
        "the attention / MLP weights or only its experts); call apply_tensor_parallel(model, tp_mesh) or "
        "apply_expert_parallel(model, ep_mesh) after get_peft_model and before running it."
    )


def _checkpoint_index(name, kwargs):
    """{tensor name: local safetensors path} of a checkpoint directory or Hub repo."""
    import json
    import os

    sub = kwargs.get("subfolder") or ""

    def keys_of(path):
        from safetensors import safe_open
        with safe_open(path, framework = "pt", device = "cpu") as f:
            return {key: path for key in f.keys()}

    if os.path.isdir(name):
        root = os.path.join(name, sub)
        index = os.path.join(root, "model.safetensors.index.json")
        if os.path.isfile(index):
            with open(index, encoding = "utf-8") as f:
                weight_map = json.load(f)["weight_map"]
            return {k: os.path.join(root, v) for k, v in weight_map.items()}
        single = os.path.join(root, "model.safetensors")
        if os.path.isfile(single):
            return keys_of(single)
        raise ValueError(
            f"Unsloth: tensor parallel sharded loading needs a safetensors checkpoint; none in {root}."
        )
    from huggingface_hub import hf_hub_download

    hub = dict(
        subfolder = sub or None,
        revision = kwargs.get("revision"),
        token = kwargs.get("token"),
        cache_dir = kwargs.get("cache_dir"),
        local_files_only = bool(kwargs.get("local_files_only", False)),
    )
    try:
        index = hf_hub_download(name, "model.safetensors.index.json", **hub)
    except Exception:
        index = None
    if index is None:
        return keys_of(hf_hub_download(name, "model.safetensors", **hub))
    with open(index, encoding = "utf-8") as f:
        weight_map = json.load(f)["weight_map"]
    paths = {v: hf_hub_download(name, v, **hub) for v in sorted(set(weight_map.values()))}
    return {k: paths[v] for k, v in weight_map.items()}


class _SliceReader:
    """safetensors reads of whole tensors or of this rank's slices (only the slice's bytes are read)."""

    def __init__(self, index):
        self.index, self.handles = index, {}
        self.full_bytes = self.slice_bytes = 0
        self.quant = (
            None  # bnb_sharded_load.QuantReads of a pre-quantized bitsandbytes 4-bit checkpoint
        )

    def _open(self, key):
        path = self.index[key]
        if path not in self.handles:
            from safetensors import safe_open

            from ._windows_safetensors import pread_backend_kwargs

            # read once per rank and copied to its device: pread where mmap -> GPU is slow
            self.handles[path] = safe_open(
                path, framework = "pt", device = "cpu", **pread_backend_kwargs()
            )
        return self.handles[path]

    def shape(self, key):
        if isinstance(key, tuple):
            parts = [self.shape(source) for source in key[0]]
            tail = parts[0][1:]
            if any(len(s) < 1 or s[1:] != tail for s in parts) or any(
                [self.shape(source) for source in sources] != parts for sources in key[1:]
            ):
                raise _TensorByTensorUnsupported(
                    f"Unsloth: the checkpoint experts stacked into one tensor ({key[0][0]} ...) differ in shape."
                )
            return (len(key), sum(s[0] for s in parts)) + tail
        from .bnb_sharded_load import stored_shape
        return stored_shape(self._open(key).get_slice(key))

    def full(self, key):
        t = self._open(key).get_tensor(key)
        self.full_bytes += t.numel() * t.element_size()
        return t

    def slice(self, key, dim, parts, rank, tp):
        view = self._open(key).get_slice(key)
        pieces, offset = [], 0
        for size in parts:
            step = size // tp
            start = offset + rank * step
            pieces.append(view[start : start + step] if dim == 0 else view[:, start : start + step])
            offset += size
        t = torch.cat(pieces, dim = dim) if len(pieces) > 1 else pieces[0]
        self.slice_bytes += t.numel() * t.element_size()
        return t

    def rows(self, key, start, stop):
        """Rows [start, stop) of dim 0 (an FSDP2 chunk); only those bytes are read."""
        t = self._open(key).get_slice(key)[start:stop]
        self.slice_bytes += t.numel() * t.element_size()
        return t

    def rows_to(
        self,
        key,
        start,
        stop,
        dtype,
        device,
        sliced = True,
    ):
        """Rows [start, stop) as `dtype` on `device`, read in ~_READ_SLICE_BYTES slices (no whole-table host copy).
        A tuple key: row i is expert i's checkpoint tensors concatenated on dim 0."""
        if isinstance(key, tuple):
            out = torch.empty((stop - start,) + self.shape(key)[1:], dtype = dtype, device = device)
            for row, sources in enumerate(key[start:stop]):
                offset = 0
                for source in sources:
                    part = self.full_to(source, dtype, device, sliced)
                    out[row, offset : offset + part.shape[0]].copy_(part)
                    offset += part.shape[0]
            return out
        view = self._open(key).get_slice(key)
        from .bnb_sharded_load import stored_dtype, stored_shape

        shape = stored_shape(view)
        tail = shape[1:]
        itemsize = stored_dtype(view, key).itemsize
        if view.get_dtype() == "F4":
            view = self._open(key).get_tensor(
                key
            )  # safetensors cannot slice its two-in-one elements
        row_bytes = max(1, math.prod(tail) * itemsize)
        rows = stop - start
        if rows * row_bytes <= _READ_SLICE_BYTES:
            t = view[start:stop]
            nbytes = t.numel() * t.element_size()
            if sliced:
                self.slice_bytes += nbytes
            else:
                self.full_bytes += nbytes
            return t.to(device = device, dtype = dtype)
        out = torch.empty((rows,) + tail, dtype = dtype, device = device)
        step = max(1, _READ_SLICE_BYTES // row_bytes)
        for first in range(0, rows, step):
            last = min(rows, first + step)
            out[first:last].copy_(view[start + first : start + last])
        if sliced:
            self.slice_bytes += rows * row_bytes
        else:
            self.full_bytes += rows * row_bytes
        return out

    def full_to(
        self,
        key,
        dtype,
        device,
        sliced = False,
    ):
        shape = self.shape(key)
        if len(shape) == 0:
            return self.full(key).to(device = device, dtype = dtype)
        return self.rows_to(key, 0, shape[0], dtype, device, sliced = sliced)


_READ_SLICE_BYTES = 64 << 20


def _checkpoint_key(names, model, index):
    prefix = getattr(_unwrap(model), "base_model_prefix", "") or ""
    for name in names:
        candidates = [name]
        if prefix and name.startswith(prefix + "."):
            candidates.append(name[len(prefix) + 1 :])
        elif prefix:
            candidates.append(f"{prefix}.{name}")
        for key in candidates:
            if key in index:
                return key
    return None


def _checkpoint_aliases(
    model,
    index,
    key_mapping = None,
    stacked_experts = False,
):
    """{model key: checkpoint key} for a checkpoint saved under another naming: transformers 5's conversion
    mapping renames (VLMs save `model.layers.*` for `model.language_model.layers.*`) and 4.x
    `_checkpoint_conversion_mapping`. A model key a WeightConverter builds (merged experts, fused or permuted
    weights) maps to None: it is not one checkpoint tensor, so it cannot be read sliced. `key_mapping` is the
    load's own (from_pretrained(key_mapping = ...), e.g. Unsloth's text-only VLM loads).
    stacked_experts: a per-expert stack (see _expert_stack_sources) with experts 0..E-1 maps to a tuple of, per
    expert, its checkpoint keys in source order."""
    legacy = getattr(model, "_checkpoint_conversion_mapping", None) or {}
    renamings = converters = None
    try:
        from transformers.conversion_mapping import get_model_conversion_mapping
        from transformers.core_model_loading import (
            WeightConverter,
            WeightRenaming,
            rename_source_key,
        )

        try:
            transforms = get_model_conversion_mapping(model, key_mapping = key_mapping)
        except TypeError:
            transforms = get_model_conversion_mapping(model)
        renamings = [t for t in transforms if isinstance(t, WeightRenaming)]
        converters = [t for t in transforms if isinstance(t, WeightConverter)]
    except Exception:
        # transformers 4.x: from_pretrained's key_mapping replaces _checkpoint_conversion_mapping.
        legacy = key_mapping or legacy
    if not legacy and not renamings and not converters:
        return {}
    meta = dict.fromkeys(model.state_dict().keys(), True)
    prefix = getattr(model, "base_model_prefix", None) or None
    out = {}
    stacks = {}
    stack_sources = {}
    if stacked_experts and converters:
        stack_sources = _expert_stack_sources(converters)
    for key in index:
        new = key
        for pattern, replacement in legacy.items():
            new, n = re.subn(pattern, replacement, new)
            if n:
                break
        converted = None
        if renamings is not None:
            source = new
            try:
                new, converted = rename_source_key(new, renamings, converters, prefix, meta)
            except Exception:
                converted = None
        if converted is not None:
            out[new] = None
            if converted in stack_sources:
                part, count = stack_sources[converted]
                # The converter's pattern matches the key after the renamings (e.g. Mistral-format names).
                try:
                    renamed = rename_source_key(source, renamings, [], prefix, meta)[0]
                except Exception:
                    renamed = source
                expert = _expert_number(converted, renamed)
                parts = stacks.setdefault(new, [{} for _ in range(count)])
                if parts is not None:
                    if expert is None or len(parts) != count or expert in parts[part]:
                        stacks[new] = None  # keep the refusal
                    else:
                        parts[part][expert] = key
        elif new != key:
            out.setdefault(new, key)
    for name, parts in stacks.items():
        experts = len(parts[0]) if parts else 0
        if experts and all(sorted(p) == list(range(experts)) for p in parts):
            out[name] = tuple(tuple(p[e] for p in parts) for e in range(experts))
    return out


def _expert_stack_sources(converters):
    """{source pattern: (position, source count)} for MergeModulelist(dim=0) of one source, or of several then
    Concatenate(dim=1) (gate + up)."""
    try:
        from transformers.core_model_loading import Concatenate, MergeModulelist
    except ImportError:
        return {}
    out = {}
    for t in converters:
        ops, sources = list(getattr(t, "operations", ()) or ()), list(t.source_patterns)
        if len(t.target_patterns) != 1 or not ops or not sources:
            continue
        if type(ops[0]) is not MergeModulelist or ops[0].dim != 0:
            continue
        if len(ops) == 1 and len(sources) == 1:
            pass
        elif len(ops) == 2 and len(sources) > 1 and type(ops[1]) is Concatenate and ops[1].dim == 1:
            pass
        else:
            continue
        if any(source.count("*") != 1 or source.count("*.") != 1 for source in sources):
            continue
        for position, source in enumerate(sources):
            out[source] = (position, len(sources))
    return out


def _expert_number(pattern, key):
    """The expert index `*` matches in `key`, or None. `pattern` is a regex, as transformers compiles it."""
    try:
        regex = re.compile(pattern.replace("*.", r"(?P<_unsloth_expert>\d+)\.") + r"(?!\w)")
    except re.error:
        return None
    match = regex.search(key)
    return int(match.group("_unsloth_expert")) if match else None


def _buffer_skeleton(model):
    """The model rebuilt with meta parameters and real buffers (RoPE tables), as from_pretrained builds them."""
    from ._meta_init import init_empty_weights_no_alloc

    dtype = next((p.dtype for p in model.parameters() if p.is_floating_point()), torch.float32)
    previous = torch.get_default_dtype()
    with torch.random.fork_rng(devices = []), init_empty_weights_no_alloc():
        torch.set_default_dtype(dtype)
        try:
            return type(model)(copy.deepcopy(model.config))
        finally:
            torch.set_default_dtype(previous)


def _parameter_slots(model):
    """{id(parameter): (parameter, [(module, name)], [qualified names])}: tied parameters are one slot."""
    slots = {}
    for module_name, module in model.named_modules(remove_duplicate = False):
        for pname, p in module._parameters.items():
            if p is not None:
                entry = slots.setdefault(id(p), (p, [], []))
                entry[1].append((module, pname))
                entry[2].append(f"{module_name}.{pname}" if module_name else pname)
    return slots


class _TensorByTensorUnsupported(ValueError):
    """_fill_from_checkpoint cannot read a model tensor as one checkpoint tensor: transformers builds it with a
    weight conversion (merged / unpadded tensors), or the checkpoint stores it as bare bitsandbytes 4-bit bytes
    (a pre-quantized fused expert stack). Raised before any tensor is read."""


def _fill_from_checkpoint(
    model,
    name,
    kwargs,
    device,
    read_local,
    label = "tensor parallel",
    fallback = "full load, then apply_tensor_parallel",
    host = (),
    stacked_experts = False,
    take_in = None,
):
    """Fill a meta model from its safetensors checkpoint. `read_local(old, reader, key)` returns this rank's
    Parameter for a sharded tensor (reading only its bytes) or None, and then the tensor is read whole.
    A bitsandbytes Linear4bit weight (pre-quantized checkpoint) is `reader.quant.module(old)`; read whole it is
    the Params4bit transformers builds. Whole 16-bit tensors are read in row slices (no whole-table host copy);
    those whose id is in `host` go to host memory instead of `device` (4-bit ones through `take_in`, which moves a
    weight just built on `device`). Meta buffers come from the checkpoint
    or a meta-parameter skeleton of the same class (RoPE tables). Returns (reader, sharded numel, whole numel)."""
    from .bnb_sharded_load import QuantReads, quantized_weights

    index = _checkpoint_index(name, kwargs)
    reader = _SliceReader(index)
    quantized = quantized_weights(model)
    if quantized:
        reader.quant = QuantReads(reader, quantized)
    aliases = None
    sharded_numel = full_numel = 0

    def find(names):
        nonlocal aliases
        key = _checkpoint_key(names, model, index)
        if key is not None:
            return key
        if aliases is None:
            aliases = _checkpoint_aliases(
                model, index, (kwargs or {}).get("key_mapping"), stacked_experts = stacked_experts
            )
        for n in names:
            if n in aliases:
                if aliases[n] is None:
                    raise _TensorByTensorUnsupported(
                        f"Unsloth: {label} sharded loading cannot read '{n}': transformers builds it from several "
                        f"checkpoint tensors (a weight conversion); load this model without sharded loading "
                        f"({fallback})."
                    )
                return aliases[n]
        return None

    # Every tensor resolved and checked before the first read (a refusal reads nothing).
    slots = []
    for old, where, names in _parameter_slots(model).values():
        key = find(names)
        if key is None:
            raise ValueError(
                f"Unsloth: {label} sharded loading found no checkpoint tensor for '{names[0]}'; load "
                f"this model without sharded loading ({fallback})."
            )
        quantized_module = quantized.get(id(old))
        stored = reader.shape(key)
        if quantized_module is not None:
            shape = (quantized_module.out_features, quantized_module.in_features)
            nbytes = math.prod(stored) * reader.quant.packed_dtype(key).itemsize
            if len(stored) != 2 or stored[1] != 1 or nbytes * 2 != math.prod(shape):
                raise ValueError(
                    f"Unsloth: {label} sharded loading: checkpoint tensor '{key}' ({stored}) is not the packed "
                    f"4-bit form of a {shape} weight; load this model without sharded loading ({fallback})."
                )
        elif stored != tuple(old.shape):
            if isinstance(key, tuple):
                raise _TensorByTensorUnsupported(
                    f"Unsloth: {label} sharded loading cannot read '{names[0]}' {tuple(old.shape)}: its "
                    f"per-expert checkpoint tensors stack to {stored} (a quantized or reshaped expert layout); "
                    f"load this model without sharded loading ({fallback})."
                )
            if len(stored) == 2 and stored[1] == 1 and f"{key}.absmax" in index:
                raise _TensorByTensorUnsupported(
                    f"Unsloth: {label} sharded loading cannot read '{names[0]}' {tuple(old.shape)}: the "
                    f"checkpoint stores it as bare bitsandbytes 4-bit bytes '{key}' {stored} (a pre-quantized "
                    f"fused expert stack); load this model without sharded loading ({fallback})."
                )
            raise ValueError(
                f"Unsloth: checkpoint tensor '{key}' has shape {stored}, the model expects "
                f"{tuple(old.shape)}."
            )
        slots.append((old, where, key, quantized_module))
    buffers = []
    for module_name, module in model.named_modules():
        for bname, buf in list(module._buffers.items()):
            if buf is None or not buf.is_meta:
                continue
            key = f"{module_name}.{bname}" if module_name else bname
            source = find([key]) if bname not in module._non_persistent_buffers_set else None
            buffers.append((module, bname, buf, key, source))
    for old, where, key, quantized_module in slots:
        new = read_local(old, reader, key)
        if new is None and quantized_module is not None:
            new = reader.quant.whole(key, quantized_module, device)
            full_numel += old.numel()
            if take_in is not None and id(old) in host:
                take_in(new)
        elif new is None:
            target = torch.device("cpu") if id(old) in host else device
            value = reader.full_to(key, old.dtype, target)
            new = nn.Parameter(value, requires_grad = old.requires_grad)
            full_numel += old.numel()
        else:
            sharded_numel += old.numel()
        for module, pname in where:
            module._parameters[pname] = new
    skeleton = None
    for module, bname, buf, key, source in buffers:
        if source is not None:
            value = reader.full(source)
        else:
            skeleton = skeleton if skeleton is not None else _buffer_skeleton(model)
            value = skeleton.get_buffer(key)
            if value.is_meta:
                raise ValueError(f"Unsloth: sharded loading cannot rebuild the buffer '{key}'.")
        module._buffers[bname] = value.to(device = device, dtype = buf.dtype)
    if isinstance(getattr(model, "hf_device_map", None), dict):
        model.hf_device_map = {
            "": device.index if device.type in _ACCELERATOR_TYPES else device.type
        }
    return reader, sharded_numel, full_numel


def _materialize_sharded(
    model,
    name,
    kwargs,
    mesh,
    plan,
    device,
    host_embed = False,
):
    """Fill a meta model from the checkpoint: replicated tensors whole, sharded projections as local slices.
    `host_embed`: read a host-servable input embedding straight into host memory."""
    tp, rank = mesh.size(), mesh.get_local_rank()
    host_module = _host_load_embedding(model, mesh, device) if host_embed else None
    host = {id(host_module.weight)} if host_module is not None else set()
    tp_plan = derive_tp_plan(model, tp, plan)
    shards = {}
    for region in tp_plan.regions:
        for proj in region.projs:
            if proj.style == KV_REPLICATED:
                continue  # read whole: every rank keeps the replicated key / value projections
            weight, base = _weight(proj.module)
            col = proj.style == COLWISE
            shards[id(weight)] = (proj, 0 if col else 1, proj.parts if col else (weight.shape[1],))
            if base.bias is not None and col:
                shards[id(base.bias)] = (proj, 0, proj.parts)

    def read_local(old, reader, key):
        shard = shards.get(id(old))
        if shard is None:
            return None
        proj, dim, parts = shard
        module = reader.quant.module(old) if reader.quant is not None else None
        if module is not None:
            new = _read_params4bit_shard(module, reader, key, proj, rank, tp, device)
            new._unsloth_tp_full_shape = (module.out_features, module.in_features)
            new._unsloth_tp_preload_ranks = mesh.mesh.tolist()
            setattr(new, _PRELOADED, (proj.style, tuple(proj.parts), tp))
            return new
        local = reader.slice(key, dim, parts, rank, tp).to(device = device, dtype = old.dtype)
        # A plain local tensor tagged with its full shape: nn.Linear keeps the full in / out features, so
        # get_peft_model builds full-size LoRA factors with the 1-GPU init (a DTensor would make PEFT size
        # them from the shard). apply_tensor_parallel wraps it into the DTensor.
        new = nn.Parameter(local.contiguous(), requires_grad = old.requires_grad)
        if len(parts) > 1:
            new._unsloth_tp_parts = (dim, tuple(parts))
        new._unsloth_tp_full_shape = tuple(old.shape)
        new._unsloth_tp_preload_ranks = mesh.mesh.tolist()
        setattr(new, _PRELOADED, (proj.style, tuple(proj.parts), tp))
        return new

    reader, sharded_numel, full_numel = _fill_from_checkpoint(
        model, name, kwargs, device, read_local, host = host
    )
    if host_module is not None:
        _mark_host_loaded(model, host_module)
    for region in tp_plan.regions:
        for proj in region.projs:
            base = _weight(proj.module)[1]
            base.__dict__["_unsloth_tp_load_guard"] = base.register_forward_pre_hook(
                _refuse_unapplied_forward
            )
    stats = {
        "tp": tp,
        "rank": rank,
        "sharded_numel": sharded_numel,
        "replicated_numel": full_numel,
        "read_bytes_full": reader.full_bytes,
        "read_bytes_sliced": reader.slice_bytes,
        "regions": len(tp_plan.regions),
        "source": tp_plan.source,
        "host_loaded_embedding": host_module is not None,
    }
    model.__dict__["_unsloth_tp_load_stats"] = stats
    return stats


def _read_params4bit_shard(module, reader, key, proj, rank, tp, device):
    """This rank's 4-bit shard of a pre-quantized projection, as _shard_params4bit cuts the whole weight: the
    column shard's packed rows are read alone, a row shard's columns from the whole packed tensor."""
    state = reader.quant.quant_state(key, device)
    storage = reader.quant.packed_dtype(key)
    carrier = types.SimpleNamespace(quant_state = state, data = torch.empty(0, dtype = storage))
    path = key.removesuffix(".weight")
    _check_params4bit(path, carrier, proj.style, tp)
    out_features, in_features = state.shape
    half = in_features // 2
    if proj.style == COLWISE:
        itemsize = storage.itemsize
        pieces, offset = [], 0
        for size in proj.parts:
            step = size // tp
            start = offset + rank * step
            rows = reader.rows(key, start * half // itemsize, (start + step) * half // itemsize)
            pieces.append(rows.reshape(-1).view(torch.uint8).view(step, half))
            offset += size
        codes = torch.cat(pieces, 0) if len(pieces) > 1 else pieces[0]
    else:
        whole = reader.full(key).reshape(-1).view(torch.uint8).view(out_features, half)
        codes = shard_slice(whole, 1, (half,), rank, tp)
    return _shard_params4bit(
        path, module, carrier, proj.style, proj.parts, rank, tp, local_codes = codes.to(device)
    )


# The _tp_load_quantizing call that owns this context's loads: its setter passes through every other load (a nested
# from_pretrained inside it, another thread's, a stacked sharded_loading's second setter). _NESTED_LOAD: inside a
# sharded load's own transformers call, where every from_pretrained is an ordinary load.
_TP_QUANTIZE_OWNER = contextvars.ContextVar("_unsloth_tp_quantize_owner", default = None)
_NESTED_LOAD = object()


def _held_bytes(t):
    """Bytes a stack holds: a packed stack's codes and companions (block / global scales, MXFP4 scales)."""
    held = getattr(t, "nbytes_packed", None)
    if callable(held):
        return held()
    total = t.numel() * t.element_size()
    scales = getattr(t, "mxfp4_scales", None)
    if isinstance(scales, torch.Tensor):
        total += scales.numel() * scales.element_size()
    return total


def _preload_expert_packed(owner, p, rank, tp, ranks):
    """This rank's experts of a just-set packed stack (zoo's MXFP4 / NVFP4 / MXFP8), or None; its logical shape
    keeps every expert, so PEFT sizes the expert LoRA for the whole stack."""
    E = owner.__dict__.get("num_experts")
    if (
        not isinstance(E, int)
        or isinstance(E, bool)
        or _packed_expert_problem(p, E, tp) is not None
    ):
        return None
    per_rank = E // tp
    new = _packed_expert_slice(p, rank * per_rank, (rank + 1) * per_rank)
    new._original_shape = torch.Size((E,) + tuple(p._original_shape)[1:])
    setattr(new, _EXPERT_PRELOAD, (E, tp, tuple(ranks)))
    return new


def _logical_dim(p):
    if _is_params4bit(p):
        return len(_expert_stack_shape(p) or ())
    return len(getattr(p, "_original_shape", None) or p.shape)


def _cut_expert_stacks(
    module,
    block,
    rank,
    tp,
    ranks,
    experts_only,
    size = None,
):
    """Cut every routed expert stack of a just-loaded experts `module` (of `block`) to this rank's experts:
    (stacks cut, bytes saved, negative). Every stack of a block or none: one cut stack would leave it unshardable."""
    finalize = getattr(module, "finalize_packed", None)
    if experts_only and callable(finalize):
        # no-op until the last raw tensor is set; the cut needs the packed stacks.
        finalize()
    params = {n: p for n, p in module._parameters.items() if p is not None}
    if not params or any(
        p.is_meta or getattr(p, _EXPERT_PRELOAD, None) is not None for p in params.values()
    ):
        return 0, 0
    # Tensor parallel cannot regather packed stacks: only expert parallel accepts them (as apply checks).
    if expert_shard_problem(block, tp, packed = experts_only) is not None:
        return 0, 0
    cuts = {}
    for n, p in params.items():
        if _is_params4bit(p):
            cuts[n] = _preload_expert_params4bit
        elif experts_only and _is_packed_expert(p):
            cuts[n] = _preload_expert_packed
        elif experts_only and _plain_expert(p):
            cuts[n] = _preload_expert_plain
    stacks = {n: params[n] for n in cuts}
    # Only biases visible (a weight stack kept outside _parameters, e.g. transformers' own MXFP4 kernels): cutting
    # them alone would leave the block half sharded.
    if not any(_logical_dim(p) >= 3 for p in stacks.values()):
        return 0, 0
    shards = {n: cuts[n](module, p, rank, tp, ranks) for n, p in stacks.items()}
    if any(new is None for new in shards.values()):
        return 0, 0
    module._parameters.update(shards)
    size = size or _held_bytes
    return len(shards), sum(size(shards[n]) - size(stacks[n]) for n in shards)


def _tp_load_quantizing(original, cls, name, args, kwargs, mesh, state):
    """A bitsandbytes 4-bit quantize-on-load under tensor parallel sharded loading: transformers' own load, each
    4-bit projection weight of the plan and each 4-bit routed expert stack replaced by this rank's shard as soon
    as transformers sets it (bitwise what apply_tensor_parallel cuts from a full load), so a rank holds its
    shards, the replicated tensors and the one tensor being converted. transformers 4.x loads in full."""
    from .fsdp2_load import sharded_load_memory

    try:
        from transformers import core_model_loading as loading
    except Exception:
        loading = None
    set_param = getattr(loading, "set_param_for_module", None)
    experts_only = bool(state.get("experts_only"))
    if not callable(set_param):
        if experts_only:
            return _ep_lists_load_4x(original, cls, name, args, kwargs, mesh, state)
        return original(cls, name, *args, **kwargs)
    tp, rank = mesh.size(), mesh.get_local_rank()
    ranks = mesh.mesh.tolist()
    owner = object()
    plan = {}
    counts = {
        "loaded_bytes": 0,
        "kept_bytes": 0,
        "sharded_weights": 0,
        "sharded_expert_stacks": 0,
        "remote_expert_tensors": 0,
    }

    def plan_for(model):
        # The meta model as transformers built it (Linear4bit already swapped in): the plan apply derives later.
        # Expert parallel (ep_native.expert_parallel_loading): only the routed expert stacks are cut.
        tp_plan = None if experts_only else derive_tp_plan(model, tp, state["plan"])
        projs = {}
        for region in tp_plan.regions if tp_plan is not None else ():
            for proj in region.projs:
                if proj.style != KV_REPLICATED:
                    projs[id(_weight(proj.module)[1])] = (f"{region.path}.{proj.name}", proj)
        experts = {}
        if (moe_shard_enabled() or experts_only) and tp > 1:
            blocks = moe_blocks_with_experts(model) if experts_only else tp_plan.moe_blocks
            for block in blocks:
                chain = _experts_chain(block)
                if chain:
                    experts[id(chain[-1])] = block
        remote = (
            _ep_remote_modules(model, tp, rank, tuple(ranks)) if experts_only and tp > 1 else {}
        )
        plan.update(model = model, projs = projs, experts = experts, remote = remote)

    nbytes = _held_bytes  # a packed stack's companions (scales) count on both sides of every cut

    def shard_experts(module):
        cut, delta = _cut_expert_stacks(
            module, plan["experts"][id(module)], rank, tp, ranks, experts_only
        )
        counts["sharded_expert_stacks"] += cut
        return delta

    def set_and_shard(model, target_name, param_value, *rest, **more):
        set_param(model, target_name, param_value, *rest, **more)
        if _TP_QUANTIZE_OWNER.get() is not owner:
            return
        if "model" not in plan:
            if not isinstance(model, cls):
                return
            plan_for(model)
        elif plan["model"] is not model:
            return
        module_path, _, pname = target_name.rpartition(".")
        try:
            module = model.get_submodule(module_path) if module_path else model
        except AttributeError:
            return
        p = module._parameters.get(pname)
        if not isinstance(p, torch.Tensor) or p.is_meta:
            return
        counts["loaded_bytes"] += nbytes(p)
        if id(module) in plan["remote"]:
            _lists_module().replace_remote(module, pname, plan["remote"][id(module)])
            counts["remote_expert_tensors"] += 1
            return
        counts["kept_bytes"] += nbytes(p)
        if (
            pname == "weight"
            and id(module) in plan["projs"]
            and _is_params4bit(p)
            and _preloaded(p) is None
            and getattr(p, "quant_state", None) is not None
        ):
            path, proj = plan["projs"][id(module)]
            try:
                _check_params4bit(path, p, proj.style, tp)
            except ValueError:
                return  # kept whole: apply_tensor_parallel raises the same refusal
            full = (module.out_features, module.in_features)
            new = _shard_params4bit(path, module, p, proj.style, proj.parts, rank, tp)
            if hasattr(p, "_is_hf_initialized"):  # or transformers re-initializes the shard
                new._is_hf_initialized = p._is_hf_initialized
            new._unsloth_tp_full_shape = full
            new._unsloth_tp_preload_ranks = ranks
            setattr(new, _PRELOADED, (proj.style, tuple(proj.parts), tp))
            counts["sharded_weights"] += 1
            counts["kept_bytes"] += nbytes(new) - nbytes(p)
        elif id(module) in plan["experts"]:
            counts["kept_bytes"] += shard_experts(module)

    loading.set_param_for_module = set_and_shard
    state["active"] = True
    token = _TP_QUANTIZE_OWNER.set(owner)
    # Expert parallel: a loader that reads packed expert stacks itself (Inkling 2's released experts) reads only
    # this rank's experts (ep_packed_load_cut).
    packed = (
        {
            "owner": owner,
            "cls": cls,
            "tp": tp,
            "rank": rank,
            "ranks": tuple(ranks),
            "sharded_expert_stacks": 0,
            "loaded_bytes": 0,
            "kept_bytes": 0,
        }
        if experts_only
        else None
    )
    packed_token = _EP_PACKED_LOAD.set(packed) if packed is not None else None
    try:
        with sharded_load_memory(tp):
            loaded = original(cls, name, *args, **kwargs)
    finally:
        if packed_token is not None:
            _EP_PACKED_LOAD.reset(packed_token)
        loading.set_param_for_module = set_param
        _TP_QUANTIZE_OWNER.reset(token)
        state["active"] = False
    model = loaded[0] if isinstance(loaded, tuple) else loaded
    if packed is not None and packed.get("model") is model:
        for key in ("sharded_expert_stacks", "loaded_bytes", "kept_bytes"):
            counts[key] += packed[key]
    if plan.get("model") is model and plan["remote"]:
        counts["remote_expert_tensors"] += _ep_finish_remote(model, tp, rank, tuple(ranks))
    _guard_preloaded_modules(model)
    model.__dict__["_unsloth_tp_load_stats"] = {
        "tp": tp,
        "rank": rank,
        "quantized_on_load": state.get("on_load", True),
        **counts,
    }
    state["models"].append(model)
    return loaded


# Expert parallel over a pre-quantized packed checkpoint (packed_expert_loader: compressed-tensors / ModelOpt NVFP4,
# MXFP8): transformers' own load, but the packed expert stacks are read for this rank's experts only.
_EP_PACKED_LOAD = contextvars.ContextVar("_unsloth_ep_packed_load", default = None)


def ep_packed_load_cut(model, experts):
    """(lo, hi, mark) when expert parallel loading reads only experts [lo, hi) of the packed `experts` module of
    `model` (the meta model transformers is loading), else None (it loads every expert)."""
    info = _EP_PACKED_LOAD.get()
    if (
        info is None
        or _TP_QUANTIZE_OWNER.get()
        is not info["owner"]  # a nested load inside it is an ordinary load
        or not isinstance(model, info["cls"])
        or info.setdefault("model", model) is not model
    ):
        return None
    tp, rank = info["tp"], info["rank"]
    E = experts.__dict__.get("num_experts")
    if not isinstance(E, int) or isinstance(E, bool) or E % tp or E // tp < min_local_experts():
        return None
    for block in moe_blocks_with_experts(model):
        chain = _experts_chain(block)
        if chain and chain[-1] is experts:
            if expert_shard_problem(block, tp) is not None:
                return None
            per = E // tp
            return rank * per, (rank + 1) * per, (E, tp, info["ranks"])
    return None


def ep_gguf_load_cut(model, experts):
    """ep_packed_load_cut for a gguf_packed load's expert stacks (gguf_packed reads rows [lo, hi) of each), or None
    outside a gguf_packed expert parallel load or when its device map offloads."""
    info = _EP_PACKED_LOAD.get()
    if info is None or not info.get("gguf_cut"):
        return None
    cut = ep_packed_load_cut(model, experts)
    return None if cut is None or _offloads_experts(info, model, experts) else cut


def _offloads_experts(info, model, experts):
    """True when the dict device map offloads any experts module of `model` (accelerate dispatches it whole), so no
    stack is cut: never a mix of cut and whole stacks. An offloaded head or embedding keeps the cut."""
    device_map = info.get("device_map")
    if not isinstance(device_map, dict):
        return False
    verdicts = info.setdefault("offloads_experts", {})
    if id(model) not in verdicts:
        names = {id(module): name for name, module in model.named_modules()}
        targets = [experts]
        for block in moe_blocks_with_experts(model):
            chain = _experts_chain(block)
            if chain:
                targets.append(chain[-1])
        if any(id(module) not in names for module in targets):
            verdicts[id(model)] = True
        else:
            from .packed_expert_loader import _offloads
            verdicts[id(model)] = _offloads(device_map, [names[id(module)] for module in targets])
    return verdicts[id(model)]


def ep_packed_load_count(loaded_bytes, kept_bytes):
    """packed_expert_loader read one packed expert stack for this rank's experts only."""
    info = _EP_PACKED_LOAD.get()
    if info is not None:
        info["sharded_expert_stacks"] += 1
        info["loaded_bytes"] += loaded_bytes
        info["kept_bytes"] += kept_bytes


def _guard_preloaded_modules(model):
    for module in model.modules():
        if "_unsloth_tp_load_guard" in module.__dict__:
            continue
        if _preloaded(module._parameters.get("weight")) is not None or any(
            getattr(p, _EXPERT_PRELOAD, None) for p in module._parameters.values()
        ):
            module.__dict__["_unsloth_tp_load_guard"] = module.register_forward_pre_hook(
                _refuse_unapplied_forward
            )


def _cut_converter_stack(model, target_name):
    """The expert parallel converter cut for one just-set tensor (see _ep_packed_load); a no-op elsewhere."""
    info = _EP_PACKED_LOAD.get()
    if (
        info is None
        or not info.get("converter_cut")
        or _TP_QUANTIZE_OWNER.get() is not info["owner"]
        or not isinstance(model, info["cls"])
        or info.setdefault("model", model) is not model
    ):
        return
    if "experts" not in info:
        info["experts"] = {}
        for block in moe_blocks_with_experts(model):
            chain = _experts_chain(block)
            if chain:
                info["experts"][id(chain[-1])] = block
    module_path = target_name.rpartition(".")[0]
    try:
        module = model.get_submodule(module_path) if module_path else model
    except AttributeError:
        return
    block = info["experts"].get(id(module))
    if block is None or _offloads_experts(info, model, module):
        return
    cut, delta = _cut_expert_stacks(module, block, info["rank"], info["tp"], info["ranks"], True)
    if cut:
        held = sum(_held_bytes(p) for p in module._parameters.values() if p is not None)
        info["sharded_expert_stacks"] += cut
        info["kept_bytes"] += held
        info["loaded_bytes"] += held - delta


def _install_converter_cut_setter():
    """Wrap transformers' set_param_for_module once, for good: it cuts only inside the load that asked for it
    (_EP_PACKED_LOAD), so overlapping loads never install or restore it out of order. False on transformers 4."""
    try:
        from transformers import core_model_loading as loading
    except Exception:
        return False
    current = getattr(loading, "set_param_for_module", None)
    if not callable(current):
        return False
    if getattr(current, "_unsloth_ep_converter_cut", False):
        return True

    def set_param_for_module(model, target_name, *args, **kwargs):
        out = current(model, target_name, *args, **kwargs)
        _cut_converter_stack(model, target_name)
        return out

    set_param_for_module._unsloth_ep_converter_cut = True
    loading.set_param_for_module = set_param_for_module
    return True


def _keeps_experts_on_device(device_map):
    """A device map that leaves every tensor where transformers sets it (no CPU / disk offload dispatch later)."""
    if device_map is None:
        return True
    values = device_map.values() if isinstance(device_map, dict) else [device_map]
    for value in values:
        if (
            isinstance(value, int)
            or isinstance(value, torch.device)
            and value.type not in ("cpu", "meta")
        ):
            continue
        text = str(value)
        if text in ("cpu", "disk", "meta", "auto", "balanced", "balanced_low_0", "sequential"):
            return False
    return True


def _cut_allowed_by_map(device_map):
    """Dict maps are decided per experts module at cut time (_offloads_experts)."""
    if isinstance(device_map, dict):
        return all(
            str(v) not in ("auto", "balanced", "balanced_low_0", "sequential")
            for v in device_map.values()
        )
    return _keeps_experts_on_device(device_map)


def _guard_preloaded_root(model):
    """A model-level guard too: a fused decode path (zoo's one-token gpt-oss decode) reads the expert stacks
    without calling the experts module, past its leaf guard. It removes itself once apply has consumed the marks."""
    if "_unsloth_tp_root_guard" in model.__dict__:
        return

    def refuse(module, args):
        if any(getattr(p, _EXPERT_PRELOAD, None) is not None for p in module.parameters()):
            _refuse_unapplied_forward(module, args)
        handle = module.__dict__.pop("_unsloth_tp_root_guard", None)
        if handle is not None:
            handle.remove()

    model.__dict__["_unsloth_tp_root_guard"] = model.register_forward_pre_hook(refuse, prepend = True)


def _holds_unapplied_shards(model):
    """True while a sharded load's slices are still unapplied: a load guard (removed by apply_tensor_parallel /
    apply_expert_parallel for each module it shards) or a preloaded expert stack apply has not consumed."""
    return any("_unsloth_tp_load_guard" in m.__dict__ for m in model.modules()) or any(
        getattr(p, _EXPERT_PRELOAD, None) is not None for p in model.parameters()
    )


def _guard_preloaded_save(model):
    """save_pretrained of the whole model straight after a tensor / expert parallel sharded load would write only
    this rank's slices or experts (a checkpoint a fresh load rejects): refuse it before anything is written, as
    long as forward is refused too. After apply it delegates (expert parallel's collective save chains onto it)."""
    if "_unsloth_tp_save_guard" in model.__dict__:
        return
    save = getattr(model, "save_pretrained", None)
    if not callable(save):
        return

    @functools.wraps(save)
    def save_pretrained(*args, **kwargs):
        if _holds_unapplied_shards(model):
            raise RuntimeError(
                "Unsloth: this model was loaded with tensor / expert parallel sharded loading and holds only this "
                "rank's slices / experts; call apply_tensor_parallel(model, tp_mesh) or "
                "apply_expert_parallel(model, ep_mesh) before save_pretrained, or save the adapter instead."
            )
        return save(*args, **kwargs)

    model.__dict__["_unsloth_tp_save_guard"] = True
    model.save_pretrained = save_pretrained


def _ep_packed_load(
    original,
    cls,
    name,
    args,
    kwargs,
    mesh,
    state,
    gguf = False,
):
    """transformers' own load of an otherwise quantized checkpoint under expert parallel loading:
    packed_expert_loader reads each packed expert stack for this rank's experts only (ep_packed_load_cut), and a
    routed expert stack transformers' converters build and set (gpt-oss MXFP4 kept packed by unsloth_zoo or
    dequantized) is cut to this rank's experts as soon as it is set (transformers 5), unless the device map
    offloads (its dispatch expects the whole stacks). `gguf`: a gguf_packed load, whose GGUF expert stacks are
    read for this rank's experts only (ep_gguf_load_cut); nothing is cut after it is set."""
    from .fsdp2_load import sharded_load_memory

    owner = object()
    info = {
        "owner": owner,
        "cls": cls,
        "tp": mesh.size(),
        "rank": mesh.get_local_rank(),
        "ranks": tuple(mesh.mesh.tolist()),
        "sharded_expert_stacks": 0,
        "loaded_bytes": 0,
        "kept_bytes": 0,
        "device_map": kwargs.get("device_map"),
        "converter_cut": not gguf
        and _cut_allowed_by_map(kwargs.get("device_map"))
        and _install_converter_cut_setter(),
        "gguf_cut": gguf and _cut_allowed_by_map(kwargs.get("device_map")),
    }
    # As _tp_load_quantizing: an enclosing sharded_loading passes this load through, a nested one is ordinary.
    state["active"] = True
    owner_token = _TP_QUANTIZE_OWNER.set(owner)
    token = _EP_PACKED_LOAD.set(info)
    try:
        with sharded_load_memory(info["tp"]):
            loaded = original(cls, name, *args, **kwargs)
    finally:
        _EP_PACKED_LOAD.reset(token)
        _TP_QUANTIZE_OWNER.reset(owner_token)
        state["active"] = False
    model = loaded[0] if isinstance(loaded, tuple) else loaded
    if info["sharded_expert_stacks"] and info.get("model") is model:
        _guard_preloaded_modules(model)
        _guard_preloaded_root(model)
        model.__dict__["_unsloth_tp_load_stats"] = {
            "tp": info["tp"],
            "rank": info["rank"],
            "quantized_on_load": False,
            "prequantized": True,
            "sharded_weights": 0,
            "sharded_expert_stacks": info["sharded_expert_stacks"],
            "remote_expert_tensors": 0,
            "loaded_bytes": info["loaded_bytes"],
            "kept_bytes": info["kept_bytes"],
        }
        state["models"].append(model)
    return loaded


def _set_param_hook():
    try:
        from transformers import core_model_loading as loading
    except Exception:
        return False
    return callable(getattr(loading, "set_param_for_module", None))


def _lists_module():
    from . import ep_expert_lists
    return ep_expert_lists


def _ep_remote_modules(
    model,
    ep,
    rank,
    ranks = None,
):
    """{id(module): (experts, ep, rank)} for every module inside another rank's per-expert expert."""
    lists = _lists_module()
    remote = {}
    for block in moe_blocks_with_experts(model):
        try:
            others = lists.load_remote_experts(block, ep, rank)
        except Exception:
            others = None
        for expert in others or ():
            lists.keep_remote_on_meta(expert)
            for m in expert.modules():
                remote[id(m)] = (len(others), ep, rank, ranks)
    return remote


def _ep_finish_remote(
    model,
    ep,
    rank,
    ranks = None,
):
    """Make other ranks' expert params tagged meta stand-ins; forward refused until apply_expert_parallel."""
    lists = _lists_module()
    replaced = 0
    for block in moe_blocks_with_experts(model):
        try:
            others = lists.load_remote_experts(block, ep, rank)
        except Exception:
            others = None
        if not others:
            continue
        tag = (len(others), ep, rank, ranks)
        for expert in others:
            for m in expert.modules():
                for pname, p in list(m._parameters.items()):
                    if p is None or lists.is_remote(p):
                        continue
                    if not p.is_meta:
                        replaced += 1
                    lists.replace_remote(m, pname, tag)
        if "_unsloth_tp_load_guard" not in block.__dict__:
            block.__dict__["_unsloth_tp_load_guard"] = block.register_forward_pre_hook(
                _refuse_unapplied_forward
            )
    _drop_remote_device_map(model, ep, rank)
    return replaced


def _drop_remote_device_map(model, ep, rank):
    """A device map that lists other ranks' experts (on meta) is not a multi-device split: accelerate's Trainer
    check would refuse it as device_map="auto". Their entries go; one device left collapses to {"": device}."""
    names = {id(m): n for n, m in model.named_modules()}
    remote = set()
    for block in moe_blocks_with_experts(model):
        try:
            others = _lists_module().load_remote_experts(block, ep, rank)
        except Exception:
            others = None
        remote.update(names[id(e)] for e in others or () if id(e) in names)
    for m in model.modules():
        device_map = m.__dict__.get("hf_device_map")
        if not isinstance(device_map, dict) or len(device_map) < 2:
            continue
        prefix = names.get(id(m), "")
        prefix = prefix + "." if prefix else ""
        kept = {
            k: v
            for k, v in device_map.items()
            if str(v) != "meta" and not any((prefix + k + ".").startswith(r + ".") for r in remote)
        }
        devices = {str(v) for v in kept.values()}
        m.hf_device_map = {"": next(iter(kept.values()))} if len(devices) == 1 else kept


def _submit_in_context(self, fn, *args, **kwargs):
    context = contextvars.copy_context()
    return super(type(self), self).submit(context.run, fn, *args, **kwargs)


def _one_device(device_map):
    """True for a device_map that puts the whole model on one device (None, a device, or a one-device dict)."""
    if device_map is None or isinstance(device_map, (int, torch.device)):
        return True
    if isinstance(device_map, str):
        return device_map not in ("auto", "balanced", "balanced_low_0", "sequential")
    if isinstance(device_map, dict):
        return len({str(v) for v in device_map.values()}) == 1 and not any(
            str(v) == "disk" for v in device_map.values()
        )
    return False


def _ep_lists_load_4x(original, cls, name, args, kwargs, mesh, state):
    """transformers 4.x under expert parallel loading: the checkpoint keys of other ranks' per-expert experts are
    never read (they stay meta stand-ins until apply_expert_parallel drops them); everything else loads in full."""
    from transformers import modeling_utils as mu

    from .fsdp2_load import sharded_load_memory

    inner = mu.__dict__.get("_load_state_dict_into_meta_model")
    if not callable(inner) or not _one_device(kwargs.get("device_map")):
        return original(
            cls, name, *args, **kwargs
        )  # CPU / disk offload places tensors through accelerate's hooks
    ep, rank = mesh.size(), mesh.get_local_rank()
    ranks = tuple(mesh.mesh.tolist())
    owner = object()
    seen = {}
    counts = {
        "loaded_bytes": 0,
        "kept_bytes": 0,
        "remote_expert_tensors": 0,
        "sharded_expert_stacks": 0,
    }

    def prefixes(model):
        if id(model) not in seen:
            names = {id(m): n for n, m in model.named_modules()}
            remote = _ep_remote_modules(model, ep, rank, ranks) if isinstance(model, cls) else {}
            seen[id(model)] = tuple(sorted(names[i] + "." for i in remote if names.get(i)))
        return seen[id(model)]

    def filtered(model, state_dict, *rest, **more):
        if _TP_QUANTIZE_OWNER.get() is owner and isinstance(state_dict, dict):
            skip = prefixes(model)
            if skip:
                dropped = [k for k in state_dict if k.startswith(skip)]
                if dropped:
                    counts["remote_expert_tensors"] += len(dropped)
                    state_dict = {k: v for k, v in state_dict.items() if not k.startswith(skip)}
        return inner(model, state_dict, *rest, **more)

    pool = mu.__dict__.get("ThreadPoolExecutor")
    mu._load_state_dict_into_meta_model = filtered
    if isinstance(pool, type):
        # HF_ENABLE_PARALLEL_LOADING loads shards on pool threads: they get the submitting context (and its owner).
        mu.ThreadPoolExecutor = type("_ContextPool", (pool,), {"submit": _submit_in_context})
    state["active"] = True
    token = _TP_QUANTIZE_OWNER.set(owner)
    try:
        with sharded_load_memory(ep):
            loaded = original(cls, name, *args, **kwargs)
    finally:
        mu._load_state_dict_into_meta_model = inner
        if isinstance(pool, type):
            mu.ThreadPoolExecutor = pool
        _TP_QUANTIZE_OWNER.reset(token)
        state["active"] = False
    model = loaded[0] if isinstance(loaded, tuple) else loaded
    counts["remote_loaded_then_freed"] = _ep_finish_remote(model, ep, rank, ranks)
    for p in model.parameters():
        if not p.is_meta:
            counts["kept_bytes"] += p.numel() * p.element_size()
    model.__dict__["_unsloth_tp_load_stats"] = {
        "tp": ep,
        "rank": rank,
        "quantized_on_load": state.get("on_load", True),
        **counts,
    }
    state["models"].append(model)
    return loaded


def _load_device(device_map, mesh):
    device_type = mesh.device_type
    if device_type not in _ACCELERATOR_TYPES:
        return torch.device(device_type)
    device = None
    if isinstance(device_map, dict) and len(device_map) == 1:
        (value,) = device_map.values()
        if isinstance(value, int) or (isinstance(value, str) and value.startswith(device_type)):
            device = torch.device(value if isinstance(value, str) else f"{device_type}:{value}")
    elif isinstance(device_map, (int, torch.device)) or (
        isinstance(device_map, str) and device_map.startswith(device_type)
    ):
        device = torch.device(
            f"{device_type}:{device_map}" if isinstance(device_map, int) else device_map
        )
    # A bare "cuda" / "xpu" would leave hf_device_map {"": None}, which the Trainer cannot place.
    if device is None or (device.type == device_type and device.index is None):
        return torch.device(device_type, getattr(torch, device_type).current_device())
    return device


def _text_config_quantized(config):
    text = getattr(config, "get_text_config", None)
    return any(
        getattr(c, "quantization_config", None)
        for c in (config, text() if callable(text) else None)
    )


def _compressed_tensors_quantization(config):
    text = getattr(config, "get_text_config", None)
    for c in (config, text() if callable(text) else None):
        qc = getattr(c, "quantization_config", None)
        if qc is None:
            continue
        get = qc.get if isinstance(qc, dict) else lambda k, d = None: getattr(qc, k, d)
        method = get("quant_method", None)
        if str(getattr(method, "value", method)).lower() == "compressed-tensors":
            return True
    return False


def _block_fp8_quantization(config):
    """Whether `config` (a model config or a quantization config) is transformers' fine-grained FP8 (e4m3 codes)."""
    text = getattr(config, "get_text_config", None)
    for c in (config, text() if callable(text) else None):
        qc = getattr(c, "quantization_config", c)
        get = qc.get if isinstance(qc, dict) else lambda k, d = None: getattr(qc, k, d)
        method = get("quant_method", None)
        method = getattr(method, "value", method)
        # transformers < 5.22 leaves DeepSeek-V4's expert_dtype on the model config, not in quantization_config.
        experts = (
            get("expert_dtype", None)
            or getattr(c, "expert_dtype", None)
            or getattr(config, "expert_dtype", None)
        )
        if method == "fp8" and experts in (None, "fp8"):
            return True
    return False


def _whole_load_exceeds_device(
    name,
    kwargs,
    mesh,
    device,
    nbytes = None,
):
    """Collective over `mesh`: whether the checkpoint's files (or `nbytes`, the loaded size when it differs)
    exceed 90% of the free memory of some rank's GPU (a whole load there would not fit)."""
    import os

    if device.type not in _ACCELERATOR_TYPES:
        return False
    if nbytes is None:
        try:
            nbytes = sum(os.path.getsize(p) for p in set(_checkpoint_index(name, kwargs).values()))
        except Exception:
            nbytes = 0
    free = getattr(torch, device.type).mem_get_info(device)[0]
    flag = torch.tensor([int(nbytes > 0.9 * free)], device = device)
    import torch.distributed as dist

    dist.all_reduce(flag, op = dist.ReduceOp.MAX, group = mesh.get_group())
    return bool(flag.item())


def _from_pretrained_sharded(original, cls, name, args, kwargs, state):
    if state[
        "active"
    ]:  # a nested load inside from_pretrained: an ordinary load, past every stacked context
        token = _TP_QUANTIZE_OWNER.set(_NESTED_LOAD)
        try:
            return original(cls, name, *args, **kwargs)
        finally:
            _TP_QUANTIZE_OWNER.reset(token)
    if _TP_QUANTIZE_OWNER.get() is not None:
        # An enclosing sharded_loading's wrapper under a load this (inner) context already dispatched.
        return original(cls, name, *args, **kwargs)
    from .bnb_sharded_load import (
        bnb4_quantization,
        checkpoint_quantization,
        meta_load_kwargs,
        meta_state_dict,
        prequantized_skeleton,
    )

    label = state.get("label", "tensor parallel")
    if state.get("quantize_on_load") is not None:
        # Native FSDP2 / tensor parallel: before the mesh, the checkpoint or any whole-load fallback.
        refuse_hf_distributed_kwargs(
            kwargs,
            label,
            "apply_tensor_parallel"
            if state["quantize_on_load"] is _tp_load_quantizing
            else "shard_model",
        )
    from .onthefly_quant import onthefly_fp4_active

    fp4 = onthefly_fp4_active()
    if fp4 is not None and not state.get("experts_only"):
        # Meta builds never quantize on-the-fly FP4 (they stay 16 bit), so auto takes the whole load.
        if state.get("auto"):
            return original(cls, name, *args, **kwargs)
        how = "unset UNSLOTH_FSDP2_SHARDED_LOAD" if label == "native FSDP2" else "a whole load"
        raise ValueError(
            f"Unsloth: {label} sharded loading cannot quantize load_in_4bit = '{fp4}' on load (each rank would "
            f"train the 16-bit weights). Load without sharded loading ({how}): the {fp4} load quantizes layer "
            "by layer, so each rank holds the 4-bit model; or load a pre-quantized checkpoint."
        )
    if callable(state["mesh"]):
        state["mesh"] = state["mesh"]()
    original_kwargs = kwargs
    # A pre-quantized bitsandbytes 4-bit checkpoint loads sharded; quantizing on load does not.
    resolved = dict(kwargs)
    try:
        config, quantized = checkpoint_quantization(cls, name, resolved)
        other = quantized is None and _text_config_quantized(config)
    except Exception:
        quantized, other = None, False
    asked = kwargs.get("quantization_config")
    if quantized is not None and (
        asked is None or bnb4_quantization(types.SimpleNamespace(quantization_config = asked))
    ):
        kwargs = dict(resolved, config = config)
    else:
        quantized = None
    # Native FSDP2 / tensor parallel: a bitsandbytes 4-bit quantize-on-load keeps each tensor's chunk / shard
    # right after transformers quantizes it (fsdp2_load._load_quantizing, _tp_load_quantizing) instead of the
    # whole model on every rank.
    chunked = state.get("quantize_on_load")
    if (
        chunked is not None
        and other
        and not state.get("experts_only")
        and asked is None
        and state.get("prequantized_chunks") is not None
        and _compressed_tensors_quantization(config)
        and not any(original_kwargs.get(k) for k in ("load_in_4bit", "load_in_8bit"))
    ):
        mesh = state["mesh"] if state["mesh"] is not None else _world_mesh()
        if mesh.ndim == 1 and mesh.size() > 1:
            if not state.get("auto") or _whole_load_exceeds_device(
                name, original_kwargs, mesh, _load_device(original_kwargs.get("device_map"), mesh)
            ):
                return state["prequantized_chunks"](
                    original, cls, name, args, original_kwargs, mesh, state
                )
    if chunked is not None and quantized is None and not other:
        from .fsdp2_load import bnb4_on_load, quantized_load_bytes
        if bnb4_on_load(original_kwargs):
            auto = state.get("auto") or state.get("quantize_on_load_auto")
            mesh = state["mesh"] if state["mesh"] is not None else _world_mesh()
            if mesh.ndim != 1:
                if auto:
                    return original(cls, name, *args, **original_kwargs)
                raise ValueError(
                    state.get("mesh_hint", "Unsloth: sharded loading takes a 1-D mesh.")
                )
            if auto:
                # Only a checkpoint whose 4-bit load does not fit this GPU (the full load stays the default).
                try:
                    nbytes = quantized_load_bytes(
                        _checkpoint_index(name, original_kwargs), original_kwargs
                    )
                except Exception:
                    nbytes = 0
                device = _load_device(original_kwargs.get("device_map"), mesh)
                if not _whole_load_exceeds_device(
                    name, original_kwargs, mesh, device, nbytes = nbytes
                ):
                    return original(cls, name, *args, **original_kwargs)
            return chunked(original, cls, name, args, original_kwargs, mesh, state)
    if state.get("experts_only"):
        # Other quantizations (block FP8 aside) and 2-D meshes load in full; transformers 4.x keeps only this rank's
        # per-expert experts (_ep_lists_load_4x), bitsandbytes quantize-on-load included.
        mesh = state["mesh"] if state["mesh"] is not None else _world_mesh()
        fp8 = (
            other
            and _block_fp8_quantization(config)
            and (asked is None or _block_fp8_quantization(asked))
            and not any(original_kwargs.get(k) for k in ("load_in_4bit", "load_in_8bit"))
        )
        on_load = not fp8 and (
            other
            or (
                quantized is None
                and any(
                    original_kwargs.get(k)
                    for k in ("load_in_4bit", "load_in_8bit", "quantization_config")
                )
            )
        )
        if (
            mesh.ndim == 1
            and not other
            and not original_kwargs.get("load_in_8bit")
            and (
                asked is None or bnb4_quantization(types.SimpleNamespace(quantization_config = asked))
            )
            and not _set_param_hook()
        ):
            state["on_load"] = on_load
            try:
                return _ep_lists_load_4x(original, cls, name, args, original_kwargs, mesh, state)
            finally:
                state.pop("on_load", None)
        if chunked is None or on_load or mesh.ndim != 1:
            gguf = bool(original_kwargs.get("gguf_file")) and _is_gguf_packed_load(original_kwargs)
            if (other and not fp8 or gguf) and mesh.ndim == 1 and mesh.size() > 1:
                # A pre-quantized packed checkpoint: packed_expert_loader reads this rank's experts only; a
                # gguf_packed load reads only this rank's rows of every GGUF expert stack (gguf_packed).
                return _ep_packed_load(
                    original, cls, name, args, original_kwargs, mesh, state, gguf = gguf
                )
            return original(cls, name, *args, **original_kwargs)
        state["on_load"] = False
        try:
            loaded = chunked(original, cls, name, args, original_kwargs, mesh, state)
        finally:
            state.pop("on_load", None)
        stats = (loaded[0] if isinstance(loaded, tuple) else loaded).__dict__.get(
            "_unsloth_tp_load_stats"
        )
        if (quantized is not None or fp8) and isinstance(stats, dict):
            stats["prequantized"] = True
        return loaded
    if state.get("prequantized_only") and quantized is None:
        return original(cls, name, *args, **original_kwargs)
    if state.get("auto"):
        # Only a checkpoint too large for a whole load on this GPU loads sharded (the full load stays the
        # default); quantizing on load (other than the bitsandbytes 4-bit case above) keeps the full load.
        if original_kwargs.get("gguf_file"):
            # A GGUF is read whole (no slices): never the refusal below, whatever safetensors sit beside it.
            # (Same kwargs on every rank: no collective skipped.)
            loaded = _gguf_chunked_load(original, cls, name, args, original_kwargs, state)
            if loaded is not None:
                return loaded
            return original(cls, name, *args, **original_kwargs)
        mesh = state["mesh"] if state["mesh"] is not None else _world_mesh()
        on_load = other or (
            quantized is None
            and any(
                original_kwargs.get(k)
                for k in ("load_in_4bit", "load_in_8bit", "quantization_config")
            )
        )
        if (
            on_load
            or mesh.ndim != 1
            or not _whole_load_exceeds_device(
                name, original_kwargs, mesh, _load_device(original_kwargs.get("device_map"), mesh)
            )
        ):
            return original(cls, name, *args, **original_kwargs)
    config = kwargs.get("config")
    if kwargs.get("gguf_file"):
        loaded = _gguf_chunked_load(original, cls, name, args, original_kwargs, state)
        if loaded is not None:
            return loaded
        # Before the loop: a gguf_packed load also carries a quantization_config, which must not be what is named.
        raise ValueError(gguf_sharded_load_message(label, kwargs, state.get("gguf_hint")))
    for key in _UNSUPPORTED_LOAD_KWARGS:
        if quantized is not None and key in ("load_in_4bit", "quantization_config"):
            continue
        if kwargs.get(key) or (key == "quantization_config" and getattr(config, key, None)):
            raise ValueError(
                f"Unsloth: {label} sharded loading supports 16-bit and pre-quantized bitsandbytes 4-bit "
                f"safetensors checkpoints only (got {key}). {state.get('quantized_hint', _TP_QUANTIZED_HINT)}"
            )
    mesh = state["mesh"] if state["mesh"] is not None else _world_mesh()
    if mesh.ndim != 1:
        raise ValueError(
            state.get(
                "mesh_hint", "Unsloth: sharded_loading takes a 1-D tp mesh (pass mesh['tp'])."
            )
        )
    device = _load_device(kwargs.get("device_map"), mesh)
    state["active"] = True
    try:
        if quantized is not None:
            reader = _SliceReader(_checkpoint_index(name, kwargs))
            loaded = prequantized_skeleton(
                original,
                cls,
                name,
                args,
                kwargs,
                kwargs["config"],
                meta_state_dict(reader),
                files = reader.index.values(),
            )
        else:
            kwargs = meta_load_kwargs(dict(kwargs, device_map = "meta"))
            with torch.random.fork_rng(devices = []):
                loaded = original(cls, name, *args, **kwargs)
    finally:
        state["active"] = False
    # output_loading_info = True returns (model, info); DeepSeek-V4.1 sets it itself to refuse a partial load.
    model = loaded[0] if isinstance(loaded, tuple) else loaded
    text = _text_config(model)
    if quantized is None and (
        getattr(text, "quantization_config", None)
        or getattr(model.config, "quantization_config", None)
    ):
        raise ValueError(
            f"Unsloth: {label} sharded loading supports 16-bit and bitsandbytes 4-bit checkpoints only; this "
            f"checkpoint is quantized otherwise. "
            f"{state.get('prequantized_hint', 'Load it in full and call apply_tensor_parallel.')}"
        )
    materialize = state.get("materialize", _materialize_sharded)
    try:
        materialize(
            model, name, kwargs, mesh, state["plan"], device, **state.get("materialize_kwargs", {})
        )
    except _TensorByTensorUnsupported:
        # A pre-quantized bitsandbytes 4-bit checkpoint whose tensors transformers converts on load (Inkling 2:
        # merged loop queries, the unpadded lm_head, zoo's fused 4-bit expert stacks): transformers' own load,
        # each 4-bit projection / expert stack / FSDP2 chunk kept as it is set (the quantize-on-load path).
        # Pipeline parallel registers its per-stage load. A 16-bit checkpoint with a weight conversion keeps the
        # refusal (those loaders would load it in full).
        fallback = state.get("prequantized_fallback", chunked)
        if fallback is None or quantized is None:
            raise
        del loaded, model, reader
        loaded = fallback(original, cls, name, args, original_kwargs, mesh, state)
        model = loaded[0] if isinstance(loaded, tuple) else loaded
        for key in ("_unsloth_tp_load_stats", "_unsloth_fsdp2_load_stats", "_unsloth_pp_preload"):
            if isinstance(model.__dict__.get(key), dict):
                model.__dict__[key]["prequantized"] = True
        return loaded
    state["models"].append(model)
    return loaded


def _world_mesh():
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    if not dist.is_initialized():
        raise RuntimeError(
            "Unsloth: sharded loading needs an initialized process group (torchrun) or a mesh."
        )
    from ..parallel_env import _local_accelerator

    device_type = _local_accelerator(torch) or "cpu"
    return init_device_mesh(device_type, (dist.get_world_size(),), mesh_dim_names = ("tp",))


@contextlib.contextmanager
def sharded_loading(tp_mesh = None, plan = None):
    """Inside this context every `from_pretrained` of a transformers model (FastLanguageModel's included)
    builds the model on meta, then each rank reads from the safetensors checkpoint the replicated tensors
    whole and only its own slices of the attention / MLP projections (DTensors with the full logical shape,
    so get_peft_model sizes and seeds LoRA exactly as on one GPU). 16-bit and pre-quantized bitsandbytes 4-bit
    checkpoints; a bitsandbytes 4-bit quantize-on-load (transformers 5) keeps this rank's shards of the quantized
    projections and routed expert stacks as transformers quantizes them, and a gguf_packed load keeps this rank's
    blocks of every projection.

        with sharded_loading(mesh["tp"]):
            model, tokenizer = FastLanguageModel.from_pretrained(name, load_in_4bit = False, ...)
        model = FastLanguageModel.get_peft_model(model, ...)
        apply_tensor_parallel(model, mesh["tp"])  # required before the first forward
    """
    with _sharded_from_pretrained(
        {
            "mesh": tp_mesh,
            "plan": plan,
            "quantize_on_load": _tp_load_quantizing,
            "gguf_chunks": _load_gguf_slices,
        }
    ) as state:
        yield state


@contextlib.contextmanager
def _sharded_from_pretrained(state):
    """Swap transformers' PreTrainedModel.from_pretrained for the meta build + checkpoint fill of `state`
    (mesh, plan, materialize(model, name, kwargs, mesh, plan, device), message parts). Shared by tensor
    parallel and native FSDP2 sharded loading."""
    from transformers import PreTrainedModel

    descriptor = PreTrainedModel.__dict__["from_pretrained"]
    original = descriptor.__func__
    state = dict(state, models = [], active = False)

    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        seen = len(state["models"])
        loaded = _from_pretrained_sharded(
            original, cls, pretrained_model_name_or_path, args, kwargs, state
        )
        for model in state["models"][seen:]:
            _guard_preloaded_save(model)  # every sharded load: save refused until apply
        return loaded

    PreTrainedModel.from_pretrained = classmethod(from_pretrained)
    try:
        yield state
    finally:
        PreTrainedModel.from_pretrained = descriptor


def load_tensor_parallel(
    model_name,
    tp_mesh = None,
    loader = None,
    plan = None,
    **kwargs,
):
    """`loader(model_name, **kwargs)` under sharded_loading (default FastLanguageModel.from_pretrained, 16-bit).
    Returns what the loader returns; raises if no model went through the sharded path."""
    if loader is None:
        from unsloth import FastLanguageModel
        loader = FastLanguageModel.from_pretrained
        kwargs.setdefault("load_in_4bit", False)
    with sharded_loading(tp_mesh, plan) as state:
        out = loader(model_name, **kwargs)
    if not state["models"]:
        raise RuntimeError(
            "Unsloth: load_tensor_parallel's loader did not call transformers from_pretrained; nothing was "
            "loaded sharded."
        )
    return out


# Trainer (v2): the HF / TRL Trainer trains a tensor parallel model. accelerate must not wrap the tp ranks in
# DDP, every tp rank of a dp replica must read the same batches (the dataloader is sharded over dp only), and
# gradients are clipped with tp_clip_grad_norm_. Data parallel comes from shard_model over mesh["dp"] (native
# FSDP2, which then wraps the model itself). The loss needs no change: the Trainer's token count gathered over
# the world counts each dp replica's tokens tp times and its loss scale multiplies by dp * tp, so per rank the
# loss is (sum over its tokens) * dp / (dp replicas' tokens), which FSDP2's mean over dp (or nothing, dp = 1)
# turns into the token mean over the dp replicas, as for DDP on dp GPUs.

_TP_DATA = "_unsloth_tp_data"
_SCALE_DIVISOR = "_unsloth_scaler_dp"
_DDP_MESH = "_unsloth_tp_ddp_mesh"
_DP_SYNC = "_unsloth_tp_dp_sync"
_TP_GATHER = "_unsloth_tp_gather_mesh"
_TP_ROLLOUT_COPIES = "_unsloth_tp_rollout_copies"
_UNSUPPORTED_OPTIMIZERS = (
    "8bit",
    "bnb",
    "paged",
    "lomo",
    "galore",
    "apollo",
    "torchao",
    "q_galore",
)
# torchao AdamW8bit / AdamW4bit step DTensors once _tp_localize_bnb prepares them.
_TORCHAO_LOW_BIT_OPTIMIZERS = ("adamw_torch_8bit", "adamw_torch_4bit")


def _tp_meshes(model):
    chain = _tp_chain(model)
    tp = next(
        (m.__dict__["_unsloth_tp_mesh"] for m in chain if "_unsloth_tp_mesh" in m.__dict__), None
    )
    dp = next(
        (m.__dict__["_unsloth_tp_dp_mesh"] for m in chain if "_unsloth_tp_dp_mesh" in m.__dict__),
        None,
    )
    if (
        dp is None
    ):  # UNSLOTH_TP_SIZE with DDP-style data parallel (tp_env): gradients averaged over dp
        dp = next(
            (m.__dict__[_DDP_MESH] for m in chain if m.__dict__.get(_DDP_MESH) is not None), None
        )
    return tp, dp


def _env_data_layout():
    """(data parallel size, rank) of an UNSLOTH_PARALLEL / UNSLOTH_TP_SIZE layout with context parallel, else
    None (the dp mesh is then the data mesh)."""
    import sys

    tp_env = sys.modules.get(__name__.rsplit(".", 1)[0] + ".tp_env")
    layout = getattr(tp_env, "_LAYOUT", None) if tp_env is not None else None
    if layout is None or layout is getattr(tp_env, "_UNSET", None) or getattr(layout, "cp", 1) == 1:
        return None
    data = layout.data_mesh
    return (layout.dp, data.get_local_rank() if data is not None else 0)


def _ddp_mesh(model):
    return next(
        (m.__dict__[_DDP_MESH] for m in _tp_chain(model) if m.__dict__.get(_DDP_MESH) is not None),
        None,
    )


def _env_hint():
    from .tp_env import env_hint
    return env_hint()


def _strategy(value):
    value = getattr(value, "value", value)
    return str(value or "no").lower()


def _optim_name(args):
    optim = getattr(args, "optim", "")
    return str(getattr(optim, "value", optim) or "").strip().lower()


def _keeps_bnb(name, cpu_shards):
    from .fsdp2_native import _BNB_LOCAL_SHARD_OPTIMS, _bnb_local_shards_available
    return name in _BNB_LOCAL_SHARD_OPTIMS and _bnb_local_shards_available(cpu_shards)


def _tp_bnb_optim(args, cpu_shards):
    """bitsandbytes Adam / AdamW (the notebooks' adamw_8bit) step each DTensor's local shard
    (fsdp2_bnb_optim, as under native FSDP2); the other bitsandbytes optims with a torch equivalent switch to it."""
    from .fsdp2_native import _BNB_OPTIMS

    name = _optim_name(args)
    if cpu_shards:
        from .fsdp2_native import _fused_cpu_adamw
        if _fused_cpu_adamw(args, name, label = "tensor parallel"):
            return True
    if _keeps_bnb(name, cpu_shards):
        return False
    target = _BNB_OPTIMS.get(name)
    if target is None:
        return False
    if target == "adamw_torch_fused" and not cpu_shards and not torch.cuda.is_available():
        target = "adamw_torch"
    _print_rank0(
        f"Unsloth: tensor parallel parameters are DTensors, which this bitsandbytes optimizer cannot step "
        f"(UNSLOTH_FSDP2_BNB_LOCAL=0 or no local-shard support). Switching optim = '{name}' to '{target}'."
    )
    try:
        from transformers.training_args import OptimizerNames
        args.optim = OptimizerNames(target)
    except Exception:
        args.optim = target
    return True


def _print_rank0(message):
    import torch.distributed as dist
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(message)


def _refuse_tp_trainer_args(
    args,
    cpu_shards = False,
    pipeline = False,
):
    problems = []
    if getattr(args, "deepspeed", None):
        problems.append("DeepSpeed")
    if getattr(args, "fsdp", None) or getattr(args, "parallelism_config", None) is not None:
        problems.append(
            "accelerate FSDP / ParallelismConfig (use shard_model over mesh['dp'] for data parallel)"
        )
    if (
        not pipeline  # pp_env: the pipeline evaluates, gathering over the dp group only
        and _env_data_layout()
        is not None  # cp x tp: the eval loss is not gathered over the data mesh yet
        and _strategy(getattr(args, "eval_strategy", getattr(args, "evaluation_strategy", "no")))
        != "no"
    ):
        problems.append(
            "evaluation during training with context parallel x tensor parallel (set eval_strategy = 'no')"
        )
    if getattr(args, "load_best_model_at_end", False) and getattr(args, "save_only_model", False):
        problems.append(
            "load_best_model_at_end with save_only_model = True (no per-rank checkpoints)"
        )
    if getattr(args, "push_to_hub", False):
        problems.append("push_to_hub")
    optim = _optim_name(args)
    if (
        any(key in optim for key in _UNSUPPORTED_OPTIMIZERS)
        and optim not in _TORCHAO_LOW_BIT_OPTIMIZERS
        and not _keeps_bnb(optim, cpu_shards)
    ):
        problems.append(f"optim = '{optim}' (use 'adamw_torch' or 'adamw_8bit')")
    config = getattr(args, "accelerator_config", None)
    if getattr(config, "dispatch_batches", None):
        problems.append("accelerator_config.dispatch_batches")
    if problems:
        raise RuntimeError(
            "Unsloth: the Trainer on a tensor parallel model does not support "
            + "; ".join(problems)
            + "."
            + _env_hint()
        )


def _refuse_full_finetuning_fsdp2(model):
    """Full finetuning on tp x native FSDP2 is refused up front: save_model cannot gather yet."""
    if _has_peft_config(model):
        return
    from .tp_replica import _fsdp2_units, tp_root

    if _fsdp2_units(tp_root(model)):
        raise RuntimeError(
            "Unsloth: full finetuning on a tensor parallel x native FSDP2 model cannot save the whole model "
            "yet (Trainer.save_model and Trainer checkpoints). Use tensor parallel alone, or its DDP-style data "
            "parallel (UNSLOTH_TP_SIZE without UNSLOTH_FSDP2), or native FSDP2 alone (UNSLOTH_FSDP2=1 without "
            "UNSLOTH_TP_SIZE)." + _env_hint()
        )


def _tp_repeat_sampler_set_epoch(sampler, epoch):
    """Advance from the last recorded epoch and never rewind: Accelerate < 1.15 sends set_epoch(0) late."""
    previous, state = sampler._unsloth_epoch_state
    epoch = max(int(epoch), previous)
    sampler.generator.set_state(state)
    for _ in range(epoch - previous):
        torch.randperm(sampler.num_samples, generator = sampler.generator)
    sampler._unsloth_epoch_state = (epoch, sampler.generator.get_state())


def _tp_fix_train_sampler(sampler, args, dp_size, dp_rank):
    """Make a Trainer train sampler identical on the tp ranks of one data parallel replica."""
    from transformers import trainer_pt_utils

    if (
        type(sampler).__name__ == "RepeatSampler"
        and type(sampler).__module__.startswith("trl.")
        and not hasattr(sampler, "set_epoch")
        and getattr(sampler, "shuffle", False)
        and getattr(sampler, "seed", None) is not None
        and isinstance(getattr(sampler, "generator", None), torch.Generator)
    ):
        sampler._unsloth_epoch_state = (0, torch.Generator().manual_seed(sampler.seed).get_state())
        # Not a public set_epoch: accelerate would then skip the dataset's own; _tp_forward_set_epoch delivers it.
        sampler._unsloth_tp_set_epoch = functools.partial(_tp_repeat_sampler_set_epoch, sampler)

    rebalance = getattr(trainer_pt_utils, "BatchRebalanceSampler", None)
    if rebalance is not None and type(sampler) is rebalance:
        # Built from the global world size / rank, so tp peers would draw different rows: rebuild over dp.
        grad_accum = sampler.grad_accum
        return rebalance(
            lengths = sampler.lengths,
            effective_batch_size = args.train_batch_size * grad_accum * dp_size,
            dp_size = dp_size,
            grad_accum = grad_accum,
            shuffle = sampler.shuffle,
            seed = sampler.seed,
            rank = dp_rank,
            drop_last = sampler.drop_last,
        )
    if (
        type(sampler) is trainer_pt_utils.LengthGroupedSampler
        and getattr(sampler, "generator", None) is None
    ):
        # Global torch RNG desyncs across tp peers; own generator seeded seed + epoch keeps resume exact.
        sampler.__class__ = _tp_length_grouped_sampler_class(type(sampler))
        sampler.seed = args.data_seed if getattr(args, "data_seed", None) is not None else args.seed
        sampler.epoch = 0
        sampler.generator = torch.Generator().manual_seed(sampler.seed)
    return sampler


_TP_LENGTH_GROUPED = {}


def _tp_length_grouped_sampler_class(base):
    cls = _TP_LENGTH_GROUPED.get(base)
    if cls is None:

        def set_epoch(self, epoch):
            self.epoch = int(epoch)

        def __iter__(self):
            self.generator = torch.Generator().manual_seed(self.seed + self.epoch)
            return base.__iter__(self)

        cls = type(
            "UnslothTensorParallelLengthGroupedSampler",
            (base,),
            {"set_epoch": set_epoch, "__iter__": __iter__, "_unsloth_tp_epoch_seeded": True},
        )
        _TP_LENGTH_GROUPED[base] = cls
    return cls


def _tp_forward_set_epoch(data_loader):
    """BatchSamplerShard has no set_epoch, so on resume the inner sampler would replay epoch 0: forward it."""
    shard = getattr(data_loader, "batch_sampler", None)
    if shard is None or hasattr(shard, "set_epoch"):
        return
    inner = getattr(shard, "batch_sampler", None)
    if inner is None:
        # dp 1: on resume a SkipBatchSampler hides the RepeatSampler from accelerate < 1.7; hook the batch sampler.
        hook = getattr(getattr(shard, "sampler", None), "_unsloth_tp_set_epoch", None)
        if callable(hook):
            _tp_install_batch_set_epoch(shard, hook, through_skip = True)
        return
    from transformers import trainer_pt_utils

    rebalance = getattr(trainer_pt_utils, "BatchRebalanceSampler", None)
    targets, monotone = [], True
    for x in (inner, getattr(inner, "sampler", None)):
        if getattr(type(x), "_unsloth_tp_epoch_seeded", False) or (
            rebalance is not None and type(x) is rebalance
        ):
            targets.append(x.set_epoch)
            monotone = False
        elif callable(getattr(x, "_unsloth_tp_set_epoch", None)):
            targets.append(x._unsloth_tp_set_epoch)
    if not targets:
        return

    def set_epoch(epoch):
        for target in targets:
            target(epoch)

    # Only monotone hooks go through the skip loader: accelerate < 1.15 sends it set_epoch(0) after the real epoch.
    _tp_install_batch_set_epoch(shard, set_epoch, through_skip = monotone)


def _tp_install_batch_set_epoch(batch_sampler, set_epoch, through_skip):
    batch_sampler.set_epoch = set_epoch
    if not through_skip:
        return
    batch_sampler._unsloth_tp_set_epoch_forward = True
    try:
        from accelerate.data_loader import SkipBatchSampler
    except Exception:
        return
    if hasattr(SkipBatchSampler, "set_epoch"):
        return

    # Transformers 5.0-5.16 call set_epoch only on the skipped loader: forward to the marked batch samplers only.
    def _unsloth_skip_set_epoch(self, epoch):
        inner = getattr(self, "batch_sampler", None)
        if getattr(inner, "_unsloth_tp_set_epoch_forward", False):
            inner.set_epoch(epoch)

    SkipBatchSampler.set_epoch = _unsloth_skip_set_epoch


def _tp_rollout_copies(data_size, data_rank):
    import torch.distributed as dist

    if not dist.is_initialized():
        return 1
    world = dist.get_world_size()
    ranks = [None] * world
    dist.all_gather_object(ranks, data_rank)
    copies = world // data_size if data_size and world % data_size == 0 else 1
    return copies if ranks == [r // copies for r in range(world)] else 1


def _tp_explicit_generation_batch(config):
    """Size the batch by data replicas, not the world: TP peers share completions, and split_batches already divides one batch among replicas."""
    import os

    from ..parallel_env import read_layout

    layout = read_layout()
    if layout is None or layout.tp <= 1 or layout.cp > 1 or layout.pp > 1:
        return None
    accelerator = config.get("accelerator_config")
    if isinstance(accelerator, (str, os.PathLike)):
        from transformers.trainer_pt_utils import AcceleratorConfig
        accelerator = AcceleratorConfig.from_json_file(accelerator)
        config["accelerator_config"] = accelerator
    split = (
        accelerator.get("split_batches", False)
        if isinstance(accelerator, dict)
        else getattr(accelerator, "split_batches", False)
    )
    batch = config["per_device_train_batch_size"] * (1 if split else layout.dp)
    requested = config["generation_batch_size"]
    if requested <= 0 or batch <= 0 or requested % batch:
        raise ValueError(
            f"Unsloth: generation_batch_size ({requested}) must be a positive multiple of the "
            f"data-parallel batch size ({batch}). Tensor parallel peers share completions."
        )
    if requested % config["num_generations"]:
        raise ValueError("Unsloth: generation_batch_size must be divisible by num_generations.")
    config["steps_per_generation"] = requested // batch
    config["generation_batch_size"] = None
    return requested


def _tp_share_grpo_rollout(trainer, tp_mesh, copies):
    """All shards must score the same response, including when generation runs outside the TP model."""
    rollout = getattr(trainer, "rollout_func", None)
    if (
        not callable(rollout)
        or getattr(trainer, "use_vllm", False)
        or copies <= 1
        or copies != tp_mesh.size()
        or not any(c.__name__.endswith("GRPOTrainer") for c in type(trainer).__mro__)
        or getattr(rollout, "_unsloth_tp_shared", False)
    ):
        return
    from ..context_parallel import _broadcast_from_group_root
    from .tp_replica import sync_generation_rng

    manager = types.SimpleNamespace(group = tp_mesh.get_group())

    @functools.wraps(rollout)
    def shared(*args, **kwargs):
        # The callback may call trainer.model.generate(), which requires every shard. Share the
        # entire result before TRL unpacks IDs, logprobs, environment masks and reward metadata.
        result = rollout(*args, **kwargs)
        result = _broadcast_from_group_root(result, manager, trainer.accelerator.device)
        # Independent samplers can leave different RNG states for TRL's shuffle_sequence_dict.
        sync_generation_rng(trainer.model)
        return result

    shared._unsloth_tp_shared = True
    trainer.rollout_func = shared


def _tp_grpo_independent_rollout(trainer):
    rollout = getattr(trainer, "rollout_func", None)
    return getattr(trainer, "use_vllm", False) or (
        rollout is not None and not getattr(rollout, "_unsloth_tp_shared", False)
    )


def _tp_grpo_repeat_sampler(trainer, sampler, dp_size):
    """Resize TRL's GRPO / RLOO RepeatSampler, which counts each tp rank as a data rank (context parallel keeps its block)."""
    args = trainer.args
    num_generations = getattr(args, "num_generations", None)
    steps = getattr(args, "steps_per_generation", None)
    # Group-advantage trainers only (Unsloth's generated subclasses included): SDFT shares the sampler, not the group mean.
    if (
        not any(
            c.__name__ == "RepeatSampler" and c.__module__.startswith("trl.")
            for c in type(sampler).__mro__
        )
        or not any(
            c.__name__.endswith(("GRPOTrainer", "RLOOTrainer")) for c in type(trainer).__mro__
        )
        or not num_generations
        or not steps
        or _tp_grpo_independent_rollout(trainer)
        or getattr(sampler, "mini_repeat_count", None) != num_generations
        or sampler.batch_size * num_generations != getattr(args, "generation_batch_size", None)
        or _env_data_layout() is not None
    ):
        return sampler
    rows = (getattr(trainer, "_train_batch_size", None) or args.per_device_train_batch_size) * steps
    # split_batches deals each batch over the dp replicas instead of one whole batch per replica.
    split = dp_size > 1 and bool(getattr(trainer.accelerator, "split_batches", False))
    local = rows // dp_size if split else rows
    if local % num_generations or (split and rows % dp_size):
        # The group mean would pair a completion with its own tp copy or another prompt's rows.
        raise ValueError(
            f"Unsloth: tensor parallel ranks share their completions, so each rank's local generation batch "
            f"(per_device_train_batch_size * steps_per_generation{' / dp' if split else ''} = {rows}"
            f"{f' / {dp_size}' if split else ''}) must be a multiple of num_generations ({num_generations}). Raise "
            "gradient_accumulation_steps / steps_per_generation or per_device_train_batch_size."
        )
    sampler.batch_size = local * dp_size // num_generations
    return sampler


def _tp_grpo_eval_batch(trainer, dp_size):
    """TRL checks eval batches against world size, but tp peers share rows: each rank's batch must hold whole groups."""
    args = trainer.args
    if (
        getattr(trainer, "_get_eval_sampler", None) is None
        or not any(
            c.__name__.endswith(("GRPOTrainer", "RLOOTrainer")) for c in type(trainer).__mro__
        )
        or _tp_grpo_independent_rollout(trainer)
        or _env_data_layout() is not None
    ):
        return
    generations = getattr(args, "num_generations_eval", None) or getattr(
        args, "num_generations", None
    )
    if not generations:
        return
    # split_batches deals each eval batch over the dp replicas.
    split = dp_size > 1 and bool(getattr(trainer.accelerator, "split_batches", False))
    group = generations * dp_size if split else generations
    # transformers 4.x loads the deprecated per_gpu_eval_batch_size over per_device_eval_batch_size.
    field = (
        "per_gpu_eval_batch_size"
        if getattr(args, "per_gpu_eval_batch_size", None)
        else "per_device_eval_batch_size"
    )
    if getattr(args, field) % group == 0:
        return
    # Trainer shrank a requested eval batch to the train batch; round up to whole groups if within the request.
    requested = (
        trainer.__dict__.get("_unsloth_eval_batch_before_shrink")
        if field == "per_device_eval_batch_size"
        else None
    )
    whole = -(-getattr(args, field) // group) * group
    if requested and whole <= requested:
        setattr(args, field, whole)
        return

    def message():
        size = getattr(args, field)
        shrunk = f", shrunk from the requested {requested}" if requested else ""
        return (
            f"Unsloth: tensor parallel ranks share their completions, so {field} ({size}{shrunk}) "
            f"must be a multiple of {group} (num_generations_eval or num_generations"
            f"{' * dp under split_batches' if split else ''}) to keep whole prompt groups on each rank."
        )

    strategy = getattr(args, "eval_strategy", "no")
    if (
        getattr(trainer, "eval_dataset", None) is not None
        and getattr(strategy, "value", strategy) != "no"
    ):
        raise ValueError(message())
    get_sampler = trainer._get_eval_sampler

    @functools.wraps(get_sampler)
    def _get_eval_sampler(*args_, **kwargs):
        sampler = get_sampler(*args_, **kwargs)
        if getattr(args, field) % group and any(
            c.__name__ == "RepeatSampler" and c.__module__.startswith("trl.")
            for c in type(sampler).__mro__
        ):
            raise ValueError(message())
        return sampler

    trainer.__dict__["_get_eval_sampler"] = _get_eval_sampler


def _tp_train_sampler(trainer, dp_size, dp_rank):
    # Trainer can't see native TP/PP; the loader shards over data ranks only, so the step size must too.
    total = getattr(trainer, "get_total_train_batch_size", None)
    if getattr(total, "__module__", None) == "transformers.trainer":

        @functools.wraps(total)
        def total_batch_size(
            args = None,
            *_,
            **__,
        ):
            args = trainer.args if args is None else args
            replicas = 1 if trainer.accelerator.split_batches else dp_size
            return trainer._train_batch_size * args.gradient_accumulation_steps * replicas

        trainer.__dict__["get_total_train_batch_size"] = total_batch_size
    get_sampler = getattr(trainer, "_get_train_sampler", None)
    if get_sampler is None:
        return

    @functools.wraps(get_sampler)
    def _get_train_sampler(*args, **kwargs):
        sampler = _tp_grpo_repeat_sampler(trainer, get_sampler(*args, **kwargs), dp_size)
        return _tp_fix_train_sampler(sampler, trainer.args, dp_size, dp_rank)

    trainer.__dict__["_get_train_sampler"] = _get_train_sampler


def tp_trainer_setup(
    model = None,
    phase = "pre",
    trainer = None,
):
    """Called around Trainer.__init__ (models/_utils.py) for a tensor parallel model. Returns True if it is one."""
    import torch.distributed as dist

    if phase == "pre":
        if model is None or not is_tensor_parallel(model):
            return False
        tp_mesh, dp_mesh = _tp_meshes(model)
        if tp_mesh is None:
            raise RuntimeError(
                "Unsloth: pass the Trainer the outermost model (the one apply_tensor_parallel was given, or a "
                "wrapper of it)."
            )
        ranks = tp_mesh.size() * (dp_mesh.size() if dp_mesh is not None else 1) * _pp_size(model)
        if dist.is_initialized() and ranks != dist.get_world_size():
            raise RuntimeError(
                f"Unsloth: the Trainer on a tensor parallel model needs every rank in the tp mesh, or in the (dp, "
                f"tp) mesh after shard_model(model, FSDP2Config(mesh = mesh['dp'])); the tp mesh covers "
                f"{ranks} of {dist.get_world_size()} ranks."
            )
        _install_tp_accelerate_hooks()
        return True
    model = trainer.model
    tp_mesh, dp_mesh = _tp_meshes(model)
    cpu_shards = tp_mesh.device_type == "cpu"
    _tp_bnb_optim(trainer.args, cpu_shards)
    from .pp_native import is_pipeline_parallel

    pipeline = is_pipeline_parallel(model)
    _refuse_tp_trainer_args(trainer.args, cpu_shards, pipeline)
    _refuse_full_finetuning_fsdp2(model)
    ddp_mesh = _ddp_mesh(model)
    dp_size, dp_rank = (dp_mesh.size(), dp_mesh.get_local_rank()) if dp_mesh is not None else (1, 0)
    # The gradient mesh flattens (dp, cp) under context parallel, whose peers read the same rows.
    cp_data = _env_data_layout()
    data_size, data_rank = cp_data or (dp_size, dp_rank)
    trainer.accelerator.__dict__[_TP_DATA] = (data_size, data_rank)
    if not pipeline and cp_data is None:
        copies = _tp_rollout_copies(data_size, data_rank)
        trainer.accelerator.__dict__[_TP_ROLLOUT_COPIES] = copies
        _tp_share_grpo_rollout(trainer, tp_mesh, copies)
    if not pipeline:  # pp_env gathers over its own dp group (pp_env._dp_gather)
        trainer.accelerator.__dict__[_TP_GATHER] = dp_mesh
        # Trainer's counter gathers over world, not dp (tp-fold): fix only the new increment, not restored counts.
        track = getattr(trainer, "_track_num_input_tokens", None)
        if getattr(track, "__module__", None) == "transformers.trainer" and "gather" in getattr(
            getattr(track, "__code__", None), "co_names", ()
        ):
            tp = tp_mesh.size()

            @functools.wraps(track)
            def track_tokens(*args, **kwargs):
                before = trainer.state.num_input_tokens_seen
                result = track(*args, **kwargs)
                added = trainer.state.num_input_tokens_seen - before
                trainer.state.num_input_tokens_seen = before + added // tp
                return result

            trainer.__dict__["_track_num_input_tokens"] = track_tokens
    _tp_train_sampler(trainer, data_size, data_rank)
    _tp_grpo_eval_batch(trainer, data_size)
    trainer.__dict__["_unsloth_tensor_parallel"] = (
        True  # the generated TRL trainers skip for_inference()
    )
    _tp_scaler(trainer, dp_size)
    if not pipeline:  # pipeline parallel forms the router aux loss itself (pp_env)
        _tp_router_aux(trainer, tp_mesh.size())
    _tp_first_batch_check(trainer, tp_mesh)
    trainer.__dict__["save_model"] = types.MethodType(_tp_trainer_save_model, trainer)
    for name in ("evaluate", "predict") if cp_data is not None and not pipeline else ():
        trainer.__dict__[name] = _refuse_tp_trainer_call(name)
    # Per-rank shards, patched on instance; FSDP2 class-hook gathers lose packed tp part order.
    for name, method in (
        ("_save_optimizer_and_scheduler", _tp_save_optimizer_and_scheduler),
        ("_load_optimizer_and_scheduler", _tp_load_optimizer_and_scheduler),
        ("_load_from_checkpoint", _tp_load_from_checkpoint),
        ("_load_best_model", _tp_load_best_model),
    ):
        trainer.__dict__[name] = types.MethodType(method, trainer)
    sync = None
    if ddp_mesh is not None:
        # DDP-style dp (UNSLOTH_TP_SIZE without UNSLOTH_FSDP2): torch DDP cannot wrap DTensor parameters, so
        # the gradients are averaged over the dp mesh before clipping (Accelerator.clip_grad_norm_ below) or,
        # without clipping, at the optimizer step.
        sync = {"mesh": ddp_mesh, "synced": False}
        if tp_plan_expert_parallel(model):
            from .ep_native import _reset_keep_state

            # Its experts' gradients are summed over the expert groups' replicas.
            sync["model"], sync["keep_state"] = model, _reset_keep_state(model)
        trainer.accelerator.__dict__[_DP_SYNC] = sync
    create_optimizer = trainer.create_optimizer

    def create_optimizer_tp(*args, **kwargs):
        # A trainable outside the tp regions (modules_to_save) is a plain tensor next to the LoRA DTensors:
        # foreach / fused kernels take one kind per group. Split before create_scheduler records the groups.
        optimizer = create_optimizer(*args, **kwargs)
        from .fsdp2_native import _inner_optimizer, _mixed_param_groups, _split_mixed_param_groups

        inner = _inner_optimizer(optimizer)
        from ..parallel_capabilities import refuse_shard_unaware_optimizer

        refuse_shard_unaware_optimizer(inner, "tp")  # Muon would orthogonalize the tp shards
        if getattr(trainer, "lr_scheduler", None) is not None and _mixed_param_groups(inner):
            # A prebuilt scheduler keeps one base LR / lambda per original group: split groups would go unscheduled.
            raise ValueError(
                "Unsloth: this tensor parallel model mixes DTensor (tensor parallel) and plain trainable parameters "
                "in one optimizer group, which foreach / fused optimizers cannot step, and Trainer(optimizers = "
                "(optimizer, scheduler)) already built the scheduler over those groups. Build the optimizer over "
                "`unsloth.models.fsdp2_native.split_param_groups(...)` before the scheduler, or pass only the optimizer."
            )
        _split_mixed_param_groups(inner)
        _tp_localize_bnb(optimizer)
        if sync is not None and not getattr(inner, "_unsloth_tp_dp_hooked", False):
            inner.register_step_pre_hook(functools.partial(_dp_sync_before_step, sync))
            inner._unsloth_tp_dp_hooked = True
        return optimizer

    trainer.__dict__["create_optimizer"] = create_optimizer_tp
    # transformers 5.x clips mixed DTensor / plain gradients (modules_to_save next to the LoRA DTensors) in its
    # own _mixed_mesh_grad_norm, which sums every DTensor's local square over its mesh and skips the dp
    # average: keep them on Accelerator.clip_grad_norm_ (tp_clip_grad_norm_ counts each element once).
    trainer.__dict__["_has_mixed_mesh_grads"] = lambda model: False
    return True


def tp_plan_expert_parallel(model):
    from .ep_native import is_expert_parallel
    return is_expert_parallel(model)


def _tp_localize_bnb(optimizer):
    from .fsdp2_native import _inner_optimizer, _is_bnb_optimizer_class, _localize_bnb_optimizer
    from .fsdp2_torchao_optim import prepare_torchao_dtensor_optimizer

    inner = _inner_optimizer(optimizer)
    if prepare_torchao_dtensor_optimizer(inner):
        return
    if _localize_bnb_optimizer(optimizer) or not _is_bnb_optimizer_class(type(inner)):
        return
    raise RuntimeError(
        f"Unsloth: a tensor parallel model's parameters are DTensors, which this bitsandbytes optimizer "
        f"({type(inner).__name__}) cannot step; only bitsandbytes Adam / AdamW, Lion, AdEMAMix, "
        "SGD, RMSprop and Adagrad step local shards. Use optim = "
        "'adamw_8bit' or 'adamw_torch'." + _env_hint()
    )


def _dp_average(params, mesh):
    """Averages grads over dp (one all-reduce per dtype/device bucket); a param with grads on only
    some replicas gets zeros first, so buckets match; params with no grad stay None."""
    import torch.distributed as dist
    from torch._utils import _flatten_dense_tensors

    from .ep_native import _REPLICA_BUCKET_BYTES, _copy_reduced_bucket, _replica_buckets

    # One expert parallel rank's own experts already hold every rank's gradient (ep_native).
    params = [p for p in params if p.requires_grad and getattr(p, "_unsloth_ep", None) is None]
    if not params:
        return
    group, n = mesh.get_group(), mesh.size()
    device = (
        torch.device(mesh.device_type, getattr(torch, mesh.device_type).current_device())
        if mesh.device_type in _ACCELERATOR_TYPES
        else torch.device(mesh.device_type)
    )
    has = torch.tensor([p.grad is not None for p in params], dtype = torch.int32, device = device)
    dist.all_reduce(has, op = dist.ReduceOp.MAX, group = group)
    grads = []
    for p, any_grad in zip(params, has.tolist()):
        if not any_grad:
            continue
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        g = p.grad
        grads.append(g._local_tensor if _is_dtensor(g) else g)
    with torch.no_grad():
        # Capped buckets (as EP's replica sync): one flat copy of every gradient would double their memory.
        for tensors in _replica_buckets(grads, _REPLICA_BUCKET_BYTES):
            if (
                len(tensors) == 1
                and tensors[0].is_contiguous()
                and tensors[0].dtype != torch.float16
            ):
                _collective(tensors[0], group, lambda t: dist.all_reduce(t, group = group))
                tensors[0].div_(n)
                continue
            flat = _flatten_dense_tensors(tensors)
            if flat.dtype == torch.float16:
                # fp16 sum can overflow past 65504 though the mean is finite.
                flat = flat.float()
            _collective(flat, group, lambda t: dist.all_reduce(t, group = group))
            flat.div_(n)
            _copy_reduced_bucket(tensors, flat)
            del flat


def _dp_sync_before_step(sync, optimizer, args, kwargs):
    if (
        "keep_state" in sync
    ):  # ep_native._room_for_rows: the optimizer's memory is part of the peak from here on
        sync["keep_state"]["steps"] += 1
    if sync["synced"]:
        sync["synced"] = False  # clip_grad_norm_ already averaged this step's gradients
        return None
    _dp_average([p for group in optimizer.param_groups for p in group["params"]], sync["mesh"])
    if sync.get("model") is not None:
        from .ep_native import ep_sync_expert_grads
        ep_sync_expert_grads(sync["model"])
    return None


# Trainer checkpoints under tensor parallelism: every rank writes its own local shards of the trainable
# weights and of the optimizer state (DTensor entries as local tensors), the scheduler / scaler / RNG / trainer
# state stay as the Trainer writes them, and save_model writes the 1-GPU adapter. Rank 0 also writes the optimizer
# state in its 1-GPU form (optimizer.pt): a resume on the same layout reads the per-rank files, on another layout
# (or one GPU) the adapter and optimizer.pt, resharded (portable_resume.py).
_CKPT_DIR = "unsloth_tp"


def _ckpt_path(directory, rank):
    import os
    return os.path.join(directory, _CKPT_DIR, f"rank{rank:05d}.pt")


# The rank set a resume needs: a checkpoint missing any listed rank file reads as incomplete (Studio's check).
RANK_INVENTORY = "ranks.json"


def _write_rank_inventory(directory, subdir):
    import json
    import os

    import torch.distributed as dist

    if dist.is_initialized() and dist.get_rank() != 0:
        return
    world = dist.get_world_size() if dist.is_initialized() else 1
    path = os.path.join(directory, subdir, RANK_INVENTORY)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding = "utf-8") as f:
        json.dump({"world": world, "files": [f"rank{r:05d}.pt" for r in range(world)]}, f)
    os.replace(tmp, path)


def _atomic_torch_save(obj, path):
    """torch.save via a same-directory temp file, so a failed write leaves the previous file whole."""
    import os

    tmp = f"{path}.tmp{os.getpid()}"
    try:
        with open(tmp, "wb") as f:
            torch.save(obj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp)
        raise
    try:  # directories cannot be opened on Windows
        fd = os.open(os.path.dirname(path) or ".", os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _flag_device(group = None):
    import torch.distributed as dist

    backend = str(dist.get_backend(group)).lower()
    if "nccl" in backend and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    if "xccl" in backend and hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu", torch.xpu.current_device())
    return torch.device("cpu")


def _agree_write(fn, group = None):
    """Collective (also the post-write barrier): raise on every rank of `group` if any rank's write failed."""
    import torch.distributed as dist

    failed, out = None, None
    try:
        out = fn()
    except Exception as exc:
        failed = exc
    if not dist.is_initialized():
        if failed is not None:
            raise failed
        return out
    flag = torch.tensor([0 if failed is None else 1], dtype = torch.int32, device = _flag_device(group))
    dist.all_reduce(flag, op = dist.ReduceOp.MAX, group = group)
    if failed is not None:
        raise RuntimeError(
            f"Unsloth: rank {dist.get_rank()} failed to write its checkpoint state: {failed}"
        ) from failed
    if flag.item():
        raise RuntimeError(
            f"Unsloth: another rank failed to write its checkpoint state (rank {dist.get_rank()} wrote its "
            "own); the checkpoint is incomplete, see that rank's error."
        )
    return out


def _cp_width():
    from . import tp_env
    layout = tp_env._LAYOUT if tp_env._LAYOUT is not tp_env._UNSET else None
    return int(getattr(layout, "cp", 1) or 1)


def _expert_lora_b_layout(model):
    """The process-wide UNSLOTH_MOE_LORA_B_LAYOUT if the model trains fused expert lora_B, else None. Not per
    wrapper: zoo measures that on the first forward, so a save after training and a resume before it can disagree."""
    for module in model.modules():
        lora_B = getattr(module, "lora_B", None)
        if not hasattr(lora_B, "items"):
            continue
        if int(getattr(module, "num_experts", 1) or 1) <= 1 and not _is_one_expert_stack(module):
            continue
        if any(
            getattr(getattr(B, "weight", None), "requires_grad", False) for B in lora_B.values()
        ):
            return _lora_b_layout()
    return None


def _tp_layout(trainer):
    import torch.distributed as dist

    tp_mesh, dp_mesh = _tp_meshes(trainer.model)
    params = [
        (name, tuple((p._local_tensor if _is_dtensor(p) else p).shape))
        for name, p in trainer.model.named_parameters()
        if p.requires_grad
    ]
    pp = _pp_size(trainer.model)
    cp = _cp_width()
    return {
        "world": dist.get_world_size() if dist.is_initialized() else 1,
        **(
            {"pp": pp} if pp > 1 else {}
        ),  # pp_env Trainer checkpoints (a tp-only layout keeps its old keys)
        # Without cp, tp=2,cp=2 and tp=2 x 2 replicas look alike, so resume skips wrong rows.
        **({"cp": cp} if cp > 1 else {}),
        "tp": tp_mesh.size() if tp_mesh is not None else 1,
        "dp": dp_mesh.size() if dp_mesh is not None else 1,
        "dp_kind": None
        if dp_mesh is None
        else ("ddp" if _ddp_mesh(trainer.model) is not None else "fsdp2"),
        "params": params,
    }


def _tp_ownership(trainer):
    """Slice this rank holds (tp coordinate, plus FSDP2 dp shard): _tp_layout shapes match on a transposed mesh."""
    tp_mesh, dp_mesh = _tp_meshes(trainer.model)
    out = {}
    if tp_mesh is not None:
        out["tp_rank"] = int(tp_mesh.get_local_rank())
    if dp_mesh is not None and _ddp_mesh(trainer.model) is None:
        out["dp_rank"] = int(dp_mesh.get_local_rank())
    from .ep_native import _mesh, is_expert_parallel

    if is_expert_parallel(trainer.model):
        out["ep_rank"] = int(_mesh(trainer.model).get_local_rank())
    return out


def _shared_low_bit_state(optimizer):
    """Shared state_dict() for both files; None for other optimizers, or hooks/overrides expecting a call per file."""
    from .fsdp2_native import _inner_optimizer

    inner = _inner_optimizer(optimizer)
    if (
        getattr(type(inner), "_unsloth_exports_local_shards", False) is not True
        or getattr(inner, "_optimizer_state_dict_pre_hooks", None)
        or getattr(inner, "_optimizer_state_dict_post_hooks", None)
        or "state_dict" in vars(inner)
    ):
        return None
    return inner.state_dict()


def _optimizer_local_state(optimizer, state_dict = None):
    from .fsdp2_native import _inner_optimizer

    if state_dict is None:
        state_dict = _inner_optimizer(optimizer).state_dict()
    dtensors, state = [], {}
    for index, entry in state_dict["state"].items():
        out = {}
        for key, value in entry.items():
            if _is_dtensor(value):
                out[key] = value.to_local().detach()
                dtensors.append((index, key))
            else:
                out[key] = value.detach() if torch.is_tensor(value) else value
        state[index] = out
    return {"state": state, "param_groups": state_dict["param_groups"], "dtensor": dtensors}


def _tp_pack_adam_shards(optimizer, payload):
    from .fsdp2_native import _inner_optimizer
    from ..optimizers.adamw_4bit import AdamW4bit

    inner = _inner_optimizer(optimizer)
    if not isinstance(inner, AdamW4bit) or type(inner).state_dict is not AdamW4bit.state_dict:
        return
    saved = payload["optimizer"]
    slots = inner._slots()
    shapes = {}
    for i, key in saved["dtensor"]:
        if key != "exp_avg":
            continue
        p, _ = slots[i]
        raw = inner.state.get(p, {})
        if "m_codes" in raw:
            shapes[i] = tuple(p._local_tensor.shape)
            saved["state"][i] = {k: v.detach() if torch.is_tensor(v) else v for k, v in raw.items()}
    if shapes:
        # Older readers see a layout mismatch and use the portable fallback.
        saved["packed_shapes"] = shapes
        payload["layout"]["packed_adam_shards"] = 1


def _tp_unpack_adam_shards(inner, saved):
    from ..optimizers.adamw_4bit import AdamW4bit

    if isinstance(inner, AdamW4bit):
        return saved  # load_state_dict imports local codes directly, including precision changes.
    from ..optimizers.cpu_offload_step import float_moments

    eps = {i: g["eps"] for g in saved["param_groups"] for i in g["params"]}
    state = dict(saved["state"])
    for i, shape in saved["packed_shapes"].items():
        state[i] = float_moments(state[i], shape, eps[i])
    return dict(saved, state = state)


def _load_optimizer_local_state(optimizer, saved):
    from .fsdp2_native import _inner_optimizer

    from .portable_resume import _adapt_torchao_adam

    DTensor = _dtensor_api()[0]
    inner = _inner_optimizer(optimizer)
    from .portable_resume import _adam_backend_switch

    # An older embedding_learning_rate group layout is remapped by the instance loader, which a backend switch
    # bypasses (or reads after the keys are aligned): migrate the positional checkpoint once, first.
    migrate = inner.__dict__.get("_unsloth_migrate_legacy_state")
    migrated = bool(
        migrate is not None and not saved["dtensor"] and _adam_backend_switch(inner, saved)
    )
    if migrated:
        saved = {**migrate(saved), "dtensor": []}
    saved = _adapt_torchao_adam(inner, saved)
    params = [p for group in inner.param_groups for p in group["params"]]
    saved_ids = [i for group in saved["param_groups"] for i in group["params"]]
    if len(params) != len(saved_ids):
        raise RuntimeError(
            f"Unsloth: tensor parallel resume: the checkpoint's optimizer has {len(saved_ids)} parameters, this "
            f"one {len(params)}."
        )
    param_of = dict(zip(saved_ids, params))
    wrap = {tuple(x) for x in saved["dtensor"]}
    param_groups = saved["param_groups"]
    # Offloaded state (state_offload / cpu_offload_step) stays on the host, as in portable_resume._load_named:
    # moving it to the device first held all of it there at once.
    on_host = getattr(getattr(inner, "_unsloth_state_offloader", None), "load_on_host", None)
    if not callable(on_host):
        on_host = getattr(inner.__dict__.get("_unsloth_cpu_optimizer_step"), "load_on_host", None)
    from .portable_resume import _is_bnb

    host = callable(on_host) and not _is_bnb(inner)  # bitsandbytes state: loaded as before
    from .portable_resume import _is_adamw_bf16

    is_bf16_adam = _is_adamw_bf16(inner)
    to_torch_adam = isinstance(inner, (torch.optim.Adam, torch.optim.AdamW)) or is_bf16_adam
    saved_eps = {i: g.get("eps", 1e-8) for g in param_groups for i in g["params"]}
    state, converted_any = {}, False
    for index, entry in saved["state"].items():
        p = param_of[index]
        origin = {}
        from .portable_resume import _BNB_WRAPPED, _TORCH_ADAM_KEYS, _normalize_entry

        if to_torch_adam and "m_codes" in entry and "v_codes" in entry:
            # AdamW4bit keeps a plain param's packed 4-bit codes (DTensor params export dense moments): decode
            # with the saved eps, which the 4-bit first moment depends on.
            from ..optimizers.cpu_offload_step import float_moments

            local = p._local_tensor if _is_dtensor(p) else p
            origin = {"exp_avg": "m_codes", "exp_avg_sq": "v_codes"}
            entry = float_moments(entry, local.shape, saved_eps[index])
        elif to_torch_adam and ("state1" in entry or _BNB_WRAPPED in entry):
            converted = _normalize_entry(entry)
            if converted is None:
                raise RuntimeError(
                    "Unsloth: tensor parallel resume: the checkpoint's optimizer state cannot be read by torch "
                    "AdamW (a bitsandbytes optimizer with one moment)."
                )
            origin = {torch_key: bnb_key for bnb_key, torch_key in _TORCH_ADAM_KEYS.items()}
            entry = converted
        out = {}
        for key, value in entry.items():
            if (index, origin.get(key, key)) in wrap:
                local = p._local_tensor
                if host:
                    from .portable_resume import _host_dtensor
                    value = _host_dtensor(value, p, local)
                else:
                    value = DTensor.from_local(
                        value.to(local.device),
                        p.device_mesh,
                        p.placements,
                        run_check = False,
                        shape = p.shape,
                        stride = p.stride(),
                    )
            out[key] = value
        state[index] = out
        converted_any = converted_any or bool(origin)
    # AdamW4bit / cross-backend groups lack the live optimizer's own keys (amsgrad/fused for AdamW, seed for AdamWBF16).
    if converted_any or (
        to_torch_adam
        and (
            any(
                set(g) - {"params"} != set(live) - {"params"}
                for g, live in zip(param_groups, inner.param_groups)
            )
            if is_bf16_adam
            else any("amsgrad" not in g for g in param_groups)
        )
    ):
        from .fsdp2_bnb_optim import _align_param_group_keys

        # bitsandbytes' group keys (optim_bits, ...) out, torch AdamW's (foreach, fused, ...) in.
        param_groups = [dict(group) for group in param_groups]
        _align_param_group_keys(inner, {"param_groups": param_groups})
        # An amsgrad receiver skips its state init for a non-empty entry: seed the running max with the decoded
        # second moment (the saved optimizer kept no history of it).
        for group in param_groups:
            if group.get("amsgrad"):
                for i in group["params"]:
                    entry = state.get(i, {})
                    if "exp_avg_sq" in entry and "max_exp_avg_sq" not in entry:
                        entry["max_exp_avg_sq"] = entry["exp_avg_sq"].clone()
    loaded = {"state": state, "param_groups": param_groups}
    if host:
        # The class method: the instance's load_state_dict is the offloader's override.
        return on_host(functools.partial(type(inner).load_state_dict, inner), loaded)
    if not wrap and _is_bnb(inner) and _adam_backend_switch(inner, loaded):
        # Plain-param (PP/EP) stock bnb Adam: its own loader keeps exp_avg/exp_avg_sq and fails at step() without state1.
        from .fsdp2_bnb_optim import _align_param_group_keys
        from .portable_resume import _bnb_import

        # _bnb_import reads state keys as positions in the group order.
        position = {i: k for k, i in enumerate(saved_ids)}
        loaded = {
            "state": {position[k]: v for k, v in state.items() if v},
            "param_groups": [
                dict(group, params = [position[i] for i in group["params"]]) for group in param_groups
            ],
        }
        _align_param_group_keys(inner, loaded)
        load = functools.partial(_bnb_import, inner)
        # UNSLOTH_OFFLOAD_OPTIMIZER_STATE: keep the imported state on the host, as portable_resume._load_named does.
        return on_host(load, loaded) if callable(on_host) else load(loaded)
    load = inner.load_state_dict
    if migrated:
        load = getattr(load, "__wrapped__", load)  # skip a second legacy migration
    load(loaded)


def _release_inference_replica(*models):
    """Drop a replica left by generate / for_inference (local, no collective): while it is in, named_parameters()
    yields its whole tensors instead of the shards the optimizer and the checkpoint hold."""
    from .tp_replica import release_replica
    for model in models:
        if model is not None:
            release_replica(model)


def _pp_merge_group_lists(states, active, groups):
    """Per-group lists take entry gi from the first stage with params in group gi (frozen stages keep base lr)."""
    import copy

    merged = copy.deepcopy(states[0])
    for key, value in merged.items():
        if key == "_schedulers" and isinstance(value, list):
            nested = [state.get(key) for state in states]
            if all(isinstance(x, list) and len(x) == len(value) for x in nested):
                merged[key] = [
                    _pp_merge_group_lists([x[i] for x in nested], active, groups)
                    if all(isinstance(x[i], dict) for x in nested)
                    else value[i]
                    for i in range(len(value))
                ]
            continue
        if not isinstance(value, list) or len(value) != groups:
            continue
        lists = [state.get(key) for state in states]
        if not all(isinstance(x, list) and len(x) == groups for x in lists):
            continue
        merged[key] = [
            copy.deepcopy(
                next((lists[r][gi] for r in range(len(states)) if active[r][gi]), value[gi])
            )
            for gi in range(groups)
        ]
    return merged


def _pp_whole_scheduler_state(optimizer, scheduler):
    """Collective: the 1-GPU scheduler.pt state, or None when a stage failed or the group counts differ."""
    from .portable_resume import _all_gather_object

    try:
        mine = (scheduler.state_dict(), [bool(group["params"]) for group in optimizer.param_groups])
    except Exception:
        mine = (None, None)
    every = _all_gather_object(mine)
    if any(state is None or active is None for state, active in every):
        return None
    groups = {len(active) for _, active in every}
    if len(groups) != 1:
        return None
    return _pp_merge_group_lists(
        [state for state, _ in every], [active for _, active in every], groups.pop()
    )


def _tp_save_optimizer_and_scheduler(self, output_dir):
    import os

    import torch.distributed as dist

    _release_inference_replica(self.model)
    rank = dist.get_rank() if dist.is_initialized() else 0
    path = _ckpt_path(output_dir, rank)
    trainables = {
        name: (p._local_tensor if _is_dtensor(p) else p).detach()
        for name, p in self.model.named_parameters()
        if p.requires_grad
    }
    optimizer = getattr(self, "optimizer", None)
    shared = _shared_low_bit_state(optimizer) if optimizer is not None else None
    payload = {
        "layout": _tp_layout(self),
        "trainables": trainables,
        "expert_lora_b": _expert_lora_b_layout(self.model),
        # Outside "layout" so an older Unsloth still resumes this checkpoint.
        "ownership": _tp_ownership(self),
        "optimizer": _optimizer_local_state(optimizer, shared) if optimizer is not None else None,
    }
    if shared is not None and payload["layout"]["tp"] > 1:
        _tp_pack_adam_shards(optimizer, payload)
    scheduler = getattr(self, "lr_scheduler", None)
    # The same optimizer state in the 1-GPU form (collective, rank 0 holds it): resumes on another layout.
    from .portable_resume import portable_optimizer_state, write_portable_optimizer

    portable, why = (
        portable_optimizer_state(self.model, optimizer, state_dict = shared)
        if optimizer is not None
        else (None, None)
    )

    whole_scheduler = (
        _pp_whole_scheduler_state(optimizer, scheduler)
        if scheduler is not None and optimizer is not None and payload["layout"].get("pp", 1) > 1
        else None
    )

    def write():
        os.makedirs(os.path.dirname(path), exist_ok = True)
        # Stages can have different param groups: each rank keeps its own scheduler for a same-layout resume.
        if scheduler is not None and payload["layout"].get("pp", 1) > 1:
            payload["pp_scheduler"] = scheduler.state_dict()
        _atomic_torch_save(payload, path)
        write_portable_optimizer(output_dir, portable, why)
        if self.args.should_save and scheduler is not None:
            from transformers.trainer import SCHEDULER_NAME
            state = (
                whole_scheduler
                if whole_scheduler is not None
                else payload["pp_scheduler"]
                if "pp_scheduler" in payload
                else scheduler.state_dict()
            )
            _atomic_torch_save(state, os.path.join(output_dir, SCHEDULER_NAME))
        _write_rank_inventory(output_dir, _CKPT_DIR)

    _agree_write(write)


_PORTABLE = object()  # _tp_resume_payload: resume from the 1-GPU adapter + optimizer.pt


def _load_payload_mapped(path):
    try:
        return _resume_torch_load(path, map_location = "cpu", mmap = True)
    except RuntimeError as e:
        if "mmap can only be used" not in str(e):
            raise
    return _resume_torch_load(path, map_location = "cpu")


def _tp_resume_payload(self, checkpoint):
    """This rank's checkpoint state on the saved layout, or _PORTABLE when any rank's layout differs (or has no
    rank file) and the checkpoint has the 1-GPU adapter + optimizer.pt (collective: every rank decides alike)."""
    import os

    import torch.distributed as dist

    cached = self.__dict__.get("_unsloth_tp_resume")
    if cached is not None and cached[0] == checkpoint:
        return cached[1]
    from .adafactor_sharded import refuse_adafactor_on_another_layout

    refuse_adafactor_on_another_layout(self, checkpoint)
    rank = dist.get_rank() if dist.is_initialized() else 0
    path = _ckpt_path(checkpoint, rank)
    payload, error = None, None
    if not os.path.isfile(path):
        error = RuntimeError(
            f"Unsloth: tensor parallel resume needs the per-rank state {path}, which this checkpoint does not "
            "have (it was not written by a tensor parallel Trainer, or with save_only_model = True, which saves "
            "no optimizer state to resume from)." + _env_hint()
        )
    else:
        from ..import_fixes import refuse_pickle_checkpoint_on_old_torch
        refuse_pickle_checkpoint_on_old_torch(path)  # Not voted: every rank refuses alike.
        try:
            # Voted on below, never raised: raising here would leave the peers waiting in the vote.
            if self.__dict__.get("_unsloth_tp_best_load"):
                # Best model: only the trainables are read; map the file so the optimizer state stays on disk.
                payload = _load_payload_mapped(path)
            else:
                payload = _resume_torch_load(path, map_location = "cpu")
            got = payload["layout"]
            if got.get("packed_adam_shards") == 1:
                got = {k: v for k, v in got.items() if k != "packed_adam_shards"}
        except Exception as exc:
            payload, got = None, None
            error = RuntimeError(
                f"Unsloth: tensor parallel resume cannot read this rank's state {path} "
                f"({type(exc).__name__}: {exc}); the file is damaged or was not written by Unsloth's tensor "
                "parallel Trainer, and the checkpoint has no 1-GPU optimizer.pt to resume from instead."
            )
    if payload is not None:
        want = _tp_layout(self)
        if want != got:
            diff = {
                k: (got.get(k), want.get(k))
                for k in ("world", "pp", "cp", "tp", "dp", "dp_kind")
                if got.get(k) != want.get(k)
            }
            error = RuntimeError(
                f"Unsloth: tensor parallel resume from {checkpoint}: the checkpoint was written on another layout "
                f"({diff or 'trainable parameter names / shard shapes differ'}) and has no 1-GPU optimizer.pt "
                "(an older Unsloth, or an optimizer whose state cannot be converted); resume with the same world "
                "size, UNSLOTH_TP_SIZE / UNSLOTH_CP_SIZE and data parallel mode."
            )
        else:
            saved_owner, this_owner = payload.get("ownership"), _tp_ownership(self)
            if saved_owner is not None and saved_owner != this_owner:
                error = RuntimeError(
                    f"Unsloth: tensor parallel resume from {checkpoint}: rank {rank} held the slice {saved_owner} "
                    f"when it was saved and holds {this_owner} now (a different device mesh with the same widths); "
                    "its rank file would load another rank's rows, and the checkpoint has no 1-GPU optimizer.pt "
                    "to reshard from. Resume with the device mesh it was saved with."
                )
    from .portable_resume import _agree, portable_available

    if not _agree(error is None):
        if portable_available(checkpoint, self.model):
            _print_rank0(
                f"Unsloth: {checkpoint} was written on another parallel layout; resuming from its 1-GPU adapter "
                "and optimizer state, resharded."
            )
            self.__dict__["_unsloth_tp_resume"] = (checkpoint, _PORTABLE)
            return _PORTABLE
        if error is None:
            error = RuntimeError(
                f"Unsloth: tensor parallel resume from {checkpoint}: another rank's checkpoint state is unreadable "
                "or was written on another layout (see that rank's error)."
            )
        raise error
    # Outside "layout" so an older Unsloth still resumes this checkpoint; absent in older checkpoints.
    saved_b, this_b = payload.get("expert_lora_b"), _expert_lora_b_layout(self.model)
    if saved_b and this_b and saved_b != this_b:
        raise RuntimeError(
            f"Unsloth: tensor parallel resume from {checkpoint}: the checkpoint's MoE expert lora_B were trained "
            f"with UNSLOTH_MOE_LORA_B_LAYOUT={saved_b} and this run reads them as {this_b}. Both have the same "
            f"shape, so loading would pair columns with the wrong experts. Resume with "
            f"UNSLOTH_MOE_LORA_B_LAYOUT={saved_b}."
        )
    self.__dict__["_unsloth_tp_resume"] = (checkpoint, payload)
    return payload


def _tp_load_from_checkpoint(
    self,
    resume_from_checkpoint,
    model = None,
):
    target = model if model is not None else self.model
    _release_inference_replica(self.model, target)
    payload = _tp_resume_payload(self, resume_from_checkpoint)
    if payload is _PORTABLE:
        from .portable_resume import portable_load_weights

        n = portable_load_weights(target, resume_from_checkpoint)
        _print_rank0(
            f"Unsloth: parallel resume: every rank took its slices of {n} trainable tensors from "
            f"{resume_from_checkpoint}'s 1-GPU adapter."
        )
        return
    with torch.no_grad():
        for name, p in target.named_parameters():
            if p.requires_grad:
                local = p._local_tensor if _is_dtensor(p) else p
                local.copy_(payload["trainables"][name].to(local.device))
    _print_rank0(
        f"Unsloth: tensor parallel resume: every rank restored its local shards from {resume_from_checkpoint}."
    )


def _tp_load_best_model(self):
    import os

    import torch.distributed as dist

    best = self.state.best_model_checkpoint
    if dist.is_initialized():
        names = [None] * dist.get_world_size()
        dist.all_gather_object(names, os.path.basename(os.path.normpath(best)))
        if len(set(names)) != 1:
            raise RuntimeError(
                f"Unsloth: load_best_model_at_end: the ranks picked different best checkpoints {sorted(set(names))} "
                "(their evaluation metrics differ), so no single checkpoint can be restored. Return the same "
                "metric on every rank, or set load_best_model_at_end = False."
            )
    self.__dict__["_unsloth_tp_best_load"] = True
    try:
        self._load_from_checkpoint(best)
    finally:
        # No optimizer load follows (unlike a resume) to drop the cached rank payload.
        self.__dict__.pop("_unsloth_tp_resume", None)
        self.__dict__.pop("_unsloth_tp_best_load", None)


def _load_regrouped_optimizer_state(trainer, optimizer, saved):
    """_load_optimizer_local_state, after matching the saved parameter groups to a changed embedding split."""
    from .fsdp2_native import _inner_optimizer, split_param_groups

    inner = _inner_optimizer(optimizer)
    if "packed_shapes" in saved:
        saved = _tp_unpack_adam_shards(inner, saved)
    groups = saved.get("param_groups", ())
    # embedding_bits = 32 also drops the Trainer's empty groups, even when no embedding trains (LoRA).
    from .portable_resume import _is_adamw_bf16, _is_bnb_adam, _torchao_low_bit

    torch_adam = type(inner) in (torch.optim.Adam, torch.optim.AdamW) or _is_adamw_bf16(inner)
    dense_reader = torch_adam or _torchao_low_bit(inner) or _is_bnb_adam(inner)
    if dense_reader and (
        any(g.get("optim_bits") == 32 for g in groups) or len(groups) != len(inner.param_groups)
    ):
        from .portable_resume import _adamw_4bit, _remap_embedding_bits
        numels = _adamw_4bit().embedding_numels(trainer.model)
        saved = _remap_embedding_bits(trainer, inner, saved, split_param_groups, numels = numels)
    if getattr(inner, "_embedding_numels", ()):
        from ..optimizers.adamw_4bit import AdamW4bitFromTrainer
        from .portable_resume import _remap_embedding_bits
        if isinstance(inner, AdamW4bitFromTrainer):
            saved = _remap_embedding_bits(trainer, inner, saved, split_param_groups)
    from .portable_resume import _prepare_packed_adam

    _load_optimizer_local_state(optimizer, _prepare_packed_adam(trainer, inner, saved))


def _tp_load_optimizer_and_scheduler(self, checkpoint, *args, **kwargs):
    import os

    if checkpoint is None:
        return None
    _release_inference_replica(self.model)
    payload = _tp_resume_payload(self, checkpoint)
    if payload is _PORTABLE:
        _load_portable_optimizer(self.model, self.optimizer, checkpoint, trainer = self)
    elif payload.get("optimizer") is not None:
        _load_regrouped_optimizer_state(self, self.optimizer, payload["optimizer"])
    from transformers.trainer import SCHEDULER_NAME

    path = os.path.join(checkpoint, SCHEDULER_NAME)
    # Older shards and portable resumes still use the shared file.
    local = None if payload is _PORTABLE else payload.get("pp_scheduler")
    if getattr(self, "lr_scheduler", None) is not None and (
        local is not None or os.path.isfile(path)
    ):
        from .portable_resume import remap_scheduler_state
        state = local if local is not None else _resume_torch_load(path)
        self.lr_scheduler.load_state_dict(remap_scheduler_state(self.optimizer, state))
    self.__dict__.pop("_unsloth_tp_resume", None)
    return None


def _dp_gather_rows(t, size, group):
    """Concatenate all ranks' rows on dim 0; gather into the result when supported, else list + cat (2x memory)."""
    import torch.distributed as dist

    # Gathered values are metrics, never differentiated; all_gather_into_tensor raises on inputs that require grad.
    t = t.detach()
    t = t.reshape(1) if t.ndim == 0 else t.contiguous()
    # all_gather_into_tensor warns FutureWarning on torch >= 2.14 (renamed all_gather_single).
    gather_into = getattr(dist, "all_gather_single", None) or getattr(
        dist, "all_gather_into_tensor", None
    )
    # Substring match: a mixed default group reports "cpu:gloo,cuda:nccl".
    backend = str(dist.get_backend(group)).lower()
    if (
        gather_into is not None
        and t.numel()
        and "mpi" not in backend
        and ("nccl" in backend or "gloo" in backend)
    ):
        out = t.new_empty((size * t.shape[0], *t.shape[1:]))
        gather_into(out, t, group = group)
        return out
    parts = [torch.empty_like(t) for _ in range(size)]
    dist.all_gather(parts, t, group = group)
    return torch.cat(parts, dim = 0)


def _dp_gather(data, dp_mesh):
    """Gathers over dp replicas only (tp ranks hold identical results); dp=1 returns input."""
    if dp_mesh is None or dp_mesh.size() == 1:
        return data
    from accelerate.utils import recursively_apply

    group, size = dp_mesh.get_group(), dp_mesh.size()

    def one(t):
        return _dp_gather_rows(t, size, group)

    return recursively_apply(one, data, error_on_other_type = True)


def _dp_gather_object(obj, dp_mesh):
    if dp_mesh is None or dp_mesh.size() == 1:
        return obj
    import torch.distributed as dist

    out = [None] * dp_mesh.size()
    dist.all_gather_object(out, obj, group = dp_mesh.get_group())
    return [x for y in out for x in y]


def _refuse_tp_trainer_call(name):
    def refuse(*args, **kwargs):
        raise RuntimeError(
            f"Unsloth: Trainer.{name} is not supported under context parallel x tensor parallel yet (the eval "
            "loss is not gathered over the data mesh); evaluate without context parallel, or on one GPU."
            + _env_hint()
        )

    return refuse


def _tp_trainer_save_model(
    self,
    output_dir = None,
    _internal_call = False,
):
    """Trainer.save_model for a tensor parallel model: the 1-GPU PEFT adapter, or for full finetuning the whole
    1-GPU model (collective, rank 0 writes)."""
    output_dir = output_dir if output_dir is not None else self.args.output_dir
    if tp_plan_expert_parallel(self.model):
        self.model.save_pretrained(output_dir)  # ep_native's: collective, rank 0 writes
    elif _has_peft_config(self.model):
        save_tp_adapter(self.model, output_dir)
    else:
        from .tp_replica import tp_collective
        model = self.model
        tp_collective(model, "save_model", lambda: model.save_pretrained(output_dir), "all")
    processing = getattr(self, "processing_class", None) or getattr(self, "tokenizer", None)
    if processing is not None and self.args.should_save:
        processing.save_pretrained(output_dir)


def _has_peft_config(model):
    return any(getattr(level, "peft_config", None) for level in _tp_chain(model))


def _router_aux_module(model):
    """The module that owns router_aux_loss_coef (the MoE CausalLM), else None."""
    if not isinstance(model, torch.nn.Module):
        return None
    for module in model.modules():
        if "router_aux_loss_coef" in vars(module):
            return module
    return None


def _forward_weights_router_aux(owner):
    """Does owner's forward (or a module-level `<Class>_forward` it calls, as zoo's compiled forwards do) weight the
    aux term with zoo's unsloth_ga_scale_aux_loss? Read from the code objects only: this module imports nothing that
    needs an accelerator (tests load tp_native without the unsloth package)."""
    todo = [(owner.__dict__.get("forward"), 1), (getattr(type(owner), "forward", None), 1)]
    seen = []
    while todo:
        fn, depth = todo.pop(0)
        for _ in range(8):
            fn = getattr(fn, "__func__", fn)
            code = getattr(fn, "__code__", None)
            if code is None:
                break
            if fn not in seen:
                seen.append(fn)
                if "unsloth_ga_scale_aux_loss" in code.co_names:
                    return True
                scope = getattr(fn, "__globals__", None) or {}
                if depth > 0:
                    todo.extend(
                        (scope[name], depth - 1)
                        for name in code.co_names
                        if name.endswith("_forward") and callable(scope.get(name))
                    )
            fn = getattr(fn, "__wrapped__", None)
    return False


def _compute_loss_adds_router_aux(compute_loss):
    """TRL >= 1.15 SFTTrainer.compute_loss adds router_aux_loss_coef x aux itself, after the loss scale (same test
    as models/pp_env._compute_loss_adds_router_aux)."""
    for _ in range(8):
        names = getattr(getattr(compute_loss, "__code__", None), "co_names", ())
        if "router_aux_loss_coef" in names and "current_gradient_accumulation_steps" in names:
            return True
        compute_loss = getattr(compute_loss, "__wrapped__", None)
        if compute_loss is None:
            return False
    return False


def _tp_router_aux_scale(trainer, tp):
    """1 / tp for a MoE forward that adds router_aux_loss_coef x aux_loss unweighted (the stock transformers
    forward, zoo's GA scaler absent, a Trainer that does not add the aux loss itself), else 1.0.

    The Trainer multiplies the loss by the world size (dp x tp) and its token count counts every dp replica's
    tokens tp times, so the token-normalised cross entropy comes out as on dp GPUs. An unweighted aux loss is
    the same on every tp rank (replicated router inputs) and would be carried tp times. Zoo's scaler weights
    it by local / num_items_in_batch, which already divides by tp; TRL >= 1.15 adds it after the scaling."""
    inner = _router_aux_module(getattr(trainer, "model", None))
    if inner is None or tp <= 1:
        return 1.0
    # Without cross-device token averaging the Trainer neither gathers the count nor multiplies the loss by
    # the world size: nothing is carried tp times.
    if not getattr(getattr(trainer, "args", None), "average_tokens_across_devices", False):
        return 1.0
    if _forward_weights_router_aux(inner):
        return 1.0
    if _compute_loss_adds_router_aux(getattr(type(trainer), "compute_loss", None)):
        return 1.0
    return 1.0 / tp


def _tp_router_aux(trainer, tp):
    """Inside a training step whose loss the Trainer multiplies by the world size (evaluation is not),
    run the CausalLM with router_aux_loss_coef x _tp_router_aux_scale. outputs.aux_loss stays unscaled."""
    scale = _tp_router_aux_scale(trainer, tp)
    if scale == 1.0:
        return
    inner = _router_aux_module(trainer.model)
    original = trainer.training_step

    def training_step(self, *args, **kwargs):
        coef = vars(inner).get("router_aux_loss_coef")
        num_items = kwargs.get("num_items_in_batch", args[2] if len(args) > 2 else None)
        # Trainer.compute_loss multiplies by the world size only with a count that reaches the loss.
        scaled = num_items is not None and (
            getattr(self, "model_accepts_loss_kwargs", False)
            or getattr(self, "compute_loss_func", None) is not None
        )
        if not scaled or isinstance(coef, bool) or not isinstance(coef, (int, float)) or not coef:
            return original(*args, **kwargs)
        inner.router_aux_loss_coef = coef * scale
        try:
            return original(*args, **kwargs)
        finally:
            inner.router_aux_loss_coef = coef

    trainer.__dict__["training_step"] = types.MethodType(training_step, trainer)


def _check_same_tp_batch(inputs, tp_mesh):
    """tp peers compute one forward together; differing rows would silently train on mixed shards."""
    import torch.distributed as dist

    if (
        tp_mesh is None
        or tp_mesh.size() <= 1
        or not (dist.is_available() and dist.is_initialized())
    ):
        return
    from ..batch_digest import batch_digest

    digests = [None] * tp_mesh.size()
    dist.all_gather_object(digests, batch_digest(inputs), group = tp_mesh.get_group())
    if len(set(digests)) != 1:
        raise RuntimeError(
            "Unsloth: tensor parallel peers received different batches. The dataloader must shard by data "
            "parallel rank only, and random per-sample transforms in the dataset or collator must draw from "
            "the same seed on every peer of a tp group." + _env_hint()
        )


def _tp_first_batch_check(trainer, tp_mesh):
    if tp_mesh is None or tp_mesh.size() <= 1:
        return
    original = trainer.training_step

    def training_step(self, model, inputs, *args, **kwargs):
        if not self.__dict__.get("_unsloth_tp_batch_checked"):
            _check_same_tp_batch(inputs, tp_mesh)
            self.__dict__["_unsloth_tp_batch_checked"] = True
        return original(model, inputs, *args, **kwargs)

    trainer.__dict__["training_step"] = types.MethodType(training_step, trainer)


def _tp_scaler(trainer, dp):
    """float16: one GradScaler inf decision for all ranks (each tp rank sees other gradient shards)."""
    from .fsdp2_native import _scaler_for_native

    accelerator = trainer.accelerator
    # Read by _utils._parallel_forced_scaler.
    accelerator.__dict__[_SCALE_DIVISOR] = dp
    if not _scaler_for_native(trainer):
        return
    handler = getattr(accelerator, "scaler_handler", None)
    user = handler.to_kwargs() if handler is not None and hasattr(handler, "to_kwargs") else {}
    if "init_scale" not in user:
        # The loss scale grows with dp (the Trainer's token-count scaling), never with tp.
        accelerator.scaler._init_scale = 2.0**16 / dp


def _install_tp_accelerate_hooks():
    from accelerate import Accelerator

    if getattr(Accelerator, "_unsloth_tp_hooks", False):
        return
    original_prepare_model = Accelerator.prepare_model
    original_data_loader = Accelerator.prepare_data_loader
    original_clip = Accelerator.clip_grad_norm_
    original_gather_for_metrics = Accelerator.gather_for_metrics

    def _tp_model(self, model):
        if self.__dict__.get(_TP_DATA) is None:
            return False
        if not is_tensor_parallel(model):
            from .pp_native import is_pipeline_parallel
            if not is_pipeline_parallel(
                model
            ):  # UNSLOTH_PP_SIZE (pp_env.pp_trainer_setup): no DDP either
                return False
        try:
            from .fsdp2_native import is_native_fsdp2
        except Exception:
            return True
        return not is_native_fsdp2(model)  # native FSDP2 (dp > 1) prepares it itself

    def prepare_model(
        self,
        model,
        device_placement = None,
        evaluation_mode = False,
    ):
        if not _tp_model(self, model):
            return original_prepare_model(
                self, model, device_placement = device_placement, evaluation_mode = evaluation_mode
            )
        # No DDP over the tp ranks and no device move; evaluation_mode keeps only the autocast wrap.
        if getattr(model, "_is_accelerate_prepared", False):
            if model not in self._models:
                self._models.append(model)
            return model
        return original_prepare_model(self, model, device_placement = False, evaluation_mode = True)

    def prepare_data_loader(self, data_loader, *args, **kwargs):
        layout = self.__dict__.get(_TP_DATA)
        if layout is None:
            return original_data_loader(self, data_loader, *args, **kwargs)
        if isinstance(getattr(data_loader, "dataset", None), torch.utils.data.IterableDataset):
            raise RuntimeError(
                "Unsloth: the Trainer on a tensor parallel model needs a map-style dataset (accelerate "
                "dispatches iterable datasets over every rank)." + _env_hint()
            )
        dp_size, dp_rank = layout
        # Trainer seeds by process_index; tp peers need equal transforms, so seed by dp rank.
        init_fn = getattr(data_loader, "worker_init_fn", None)
        if isinstance(init_fn, functools.partial) and "rank" in (init_fn.keywords or {}):
            data_loader.worker_init_fn = functools.partial(
                init_fn.func, *init_fn.args, **{**init_fn.keywords, "rank": dp_rank}
            )
        cls = type(self)
        # accelerate shards by process index: give it the dp layout so tp ranks share batches.
        self.__class__ = type(
            "UnslothTensorParallelDataAccelerator",
            (cls,),
            {
                "num_processes": property(lambda s: dp_size),
                "process_index": property(lambda s: dp_rank),
            },
        )
        try:
            prepared = original_data_loader(self, data_loader, *args, **kwargs)
        finally:
            self.__class__ = cls
        _tp_forward_set_epoch(prepared)
        return prepared

    def clip_grad_norm_(
        self,
        parameters,
        max_norm,
        norm_type = 2,
    ):
        if self.__dict__.get(_TP_DATA) is None:
            return original_clip(self, parameters, max_norm, norm_type = norm_type)
        if float(norm_type) != 2.0:
            raise RuntimeError(
                "Unsloth: tensor parallel gradient clipping supports the 2-norm only."
            )
        self.unscale_gradients()
        parameters = list(parameters)
        sync = self.__dict__.get(_DP_SYNC)
        if sync is not None:
            _dp_average(parameters, sync["mesh"])
            sync["synced"] = True
            if sync.get("model") is not None:
                from .ep_native import _mesh, ep_clip_grad_norm_, ep_sync_expert_grads

                ep_sync_expert_grads(sync["model"])
                for p in parameters:
                    if _is_dtensor(p.grad):
                        p.grad = _replicate_grad(p.grad)
                return ep_clip_grad_norm_(
                    parameters, max_norm, group = _mesh(sync["model"]).get_group()
                )
        return tp_clip_grad_norm_(parameters, max_norm)

    def gather_for_metrics(
        self,
        input_data,
        use_gather_object = False,
    ):
        # Gather over dp only: the eval loader is sharded over dp, so remainder truncation is the dp world's.
        if _TP_GATHER not in self.__dict__:
            return original_gather_for_metrics(
                self, input_data, use_gather_object = use_gather_object
            )
        from accelerate.utils import recursively_apply

        dp_mesh = self.__dict__[_TP_GATHER]
        try:
            recursively_apply(lambda x: x, input_data, error_on_other_type = True)
            all_tensors = True
        except TypeError:
            all_tensors = False
        use_gather_object = use_gather_object or not all_tensors
        if use_gather_object:
            data = _dp_gather_object(input_data, dp_mesh)
        else:
            data = _dp_gather(input_data, dp_mesh)
        try:
            remainder = self.gradient_state.remainder
            if not self.gradient_state.end_of_dataloader or remainder <= 0:
                return data

            def adjust(tensor):
                return tensor[:remainder]

            return adjust(data) if use_gather_object else recursively_apply(adjust, data)
        except Exception:
            return data

    Accelerator.gather_for_metrics = gather_for_metrics
    Accelerator.prepare_model = prepare_model
    Accelerator.prepare_data_loader = prepare_data_loader
    Accelerator.clip_grad_norm_ = clip_grad_norm_
    Accelerator._unsloth_tp_hooks = True
