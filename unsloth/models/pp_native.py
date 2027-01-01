# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Pipeline parallel training: LoRA is applied before the split; save_adapter is collective."""

from __future__ import annotations

import ast
import collections
import contextlib
import os
import dataclasses
import functools
import inspect
import itertools
import math
import re
import sys
import textwrap
import types
import warnings
from typing import Optional

import torch
import torch.nn as nn

from ._block_compile import pipeline_schedule_step
from .pp_schedules import (
    SCHEDULE_NAMES,
    allow_split_backward,
    compiled_blocks,
    non_reentrant_checkpointing_only,
    split_backward_keeps_function_nodes,
    split_backward_scope,
    single_backward_kernels,
    resolve_stages_per_rank,
    schedule_spec,
    stage_indices,
    torch_schedule_class,
    validate_schedule,
)

__all__ = [
    "PPConfig",
    "PipelineParallel",
    "apply_pipeline_parallel",
    "check_mesh_composition",
    "check_pipeline_model",
    "check_pp_dp_composition",
    "derive_pp_split",
    "is_pipeline_parallel",
    "pipeline_stage_of",
    "split_layers",
]

_PP_FLAG = "_unsloth_pp"
_SCHEDULES = SCHEDULE_NAMES
_MOE_CONFIG_KEYS = ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts")
# The router auxiliary loss is carried between stages only for families with a parity test.
_PP_MOE_AUX_WRAPPERS = (
    "Qwen3_5MoeForConditionalGeneration",
    "Qwen4ExpForConditionalGeneration",
    "Qwen4MoeForConditionalGeneration",
)
_PP_MOE_AUX_FAMILIES = (
    "Qwen3MoeForCausalLM",
    "Qwen3_5MoeForCausalLM",
    "Qwen3NextForCausalLM",
    "Qwen4ExpForCausalLM",
    "Qwen4MoeForCausalLM",
    # OLMoE, Qwen2-MoE and GraniteMoE record router logits from transformers 5.x on.
    "MixtralForCausalLM",
    "OlmoeForCausalLM",
    "Qwen2MoeForCausalLM",
    "FlexOlmoForCausalLM",
    "Ernie4_5_MoeForCausalLM",
    "GraniteMoeForCausalLM",
    *_PP_MOE_AUX_WRAPPERS,
)
_PP_MOE_AUX_SCHEDULES = ("gpipe", "1f1b")
# MoE models with bias-based router balancing have no aux loss to carry between stages.
_PP_MOE_NO_AUX_FAMILIES = (
    "DeepseekV41ForCausalLM",
    "Gemma4ForCausalLM",
    "Gemma4ForConditionalGeneration",
    # Inkling 2 balances its routers with e_score_correction_bias; its CausalLM loss has no router term.
    "Inkling2ForCausalLM",
    "Inkling2ForConditionalGeneration",
    "Inkling2LoopForCausalLM",
    "Inkling2LoopForConditionalGeneration",
    "MuseSparkForConditionalGeneration",
    "NemoChonkForCausalLM",
)
_ADAPTER_COMPOSED = "Unsloth: pipeline parallelism over {} runs on a pp-only mesh; pp x dp / pp x tp is not supported yet."
# Layers reading another layer's state, or extra per-layer inputs: a stage boundary would cut them.
_CROSS_LAYER_CONFIG_KEYS = (
    "num_kv_shared_layers",
    "altup_num_inputs",
    "hidden_size_per_layer_input",
    "kv_lora_rank",
)
# Post-layer modules that fold the residual streams: run once, on the last stage, like the final norm.
_POST_LAYER_MODULES = ("hyper_connection_mixer", "streams_read")
_ATTENTION_LAYER_TYPES = {"full_attention", "sliding_attention", "chunked_attention", "attention"}
# These layers keep state across tokens inside one layer, never across layers, so any cut is safe.
_PP_HYBRID_FAMILIES = {
    "NemoChonkForCausalLM": {"linear_attention"},
    "Qwen4ForCausalLM": {"linear_attention", "qwen_sparse_attention", "indexed_attention"},
    "Qwen4ForConditionalGeneration": {
        "linear_attention",
        "qwen_sparse_attention",
        "indexed_attention",
    },
    "Qwen4ExpForCausalLM": {"linear_attention", "qwen_sparse_attention", "indexed_attention"},
    "Qwen4ExpForConditionalGeneration": {
        "linear_attention",
        "qwen_sparse_attention",
        "indexed_attention",
    },
    "Qwen4MoeForCausalLM": {"linear_attention", "qwen_sparse_attention", "indexed_attention"},
    "Qwen4MoeForConditionalGeneration": {
        "linear_attention",
        "qwen_sparse_attention",
        "indexed_attention",
    },
    "Qwen3_5ForCausalLM": {"linear_attention"},
    "Qwen3_5ForConditionalGeneration": {"linear_attention"},
    "Qwen3_5MoeForCausalLM": {"linear_attention"},
    "Qwen3_5MoeForConditionalGeneration": {"linear_attention"},
    "Qwen3NextForCausalLM": {"linear_attention"},
}
_MEDIA_CONFIG_KEYS = ("vision_config", "audio_config", "speech_config")
_MEDIA_INPUTS = ("pixel", "image", "video", "audio", "input_features", "speech")
# A text-only pipeline refuses these batch keys, never drops them.
_MEDIA_INPUT_KEYS = (
    "pixel_values",
    "pixel_values_videos",
    "image_grid_thw",
    "video_grid_thw",
    "image_position_ids",
    "video_position_ids",
    "input_features",
    "input_features_mask",
    "audio_values",
    "mm_encoder_outputs",
)
# 0 / 1 mask of tokens the router aux loss counts when no attention_mask says so; never passed to the model.
_REAL_TOKENS = "_unsloth_pp_real_tokens"
_STEP_KWARGS = ("attention_mask", "position_ids", _REAL_TOKENS)
_CP_STEP_KWARGS = (*_STEP_KWARGS, "shift_labels")
_STAGE_IDS = "_unsloth_pp_input_ids"  # the batch's token ids, for stages after the first
_MULTI_STAGE_DP = (
    "Unsloth: native FSDP2 data parallel over a pipeline with several stages per rank is not supported "
    "(each FSDP2 root must be one stage's module); use one stage per rank (schedule = 'gpipe' / '1f1b') "
    "with a dp mesh, or no dp mesh."
)
# Root mesh dimension names FSDP2 shards over; a replicated dp axis composes with several stages per rank.
_SHARDED_DP_DIMS = (
    "dp",
    "dp_shard",
    "fsdp",
)
_SIMPLE = (bool, int, float, str, type(None))


@dataclasses.dataclass
class PPConfig:
    # Decoder layers per stage, e.g. [10, 6]; None balances by weight elements.
    layers_per_stage: Optional[list] = None
    # lm_head + loss cost relative to a decoder weight element (split balance only).
    lm_head_cost: float = 1.0
    # dtype of the hidden states sent between stages; None = the input embedding dtype.
    activation_dtype: Optional[torch.dtype] = None
    # Broadcast trainable parameters from pp rank 0: every stage must start from one adapter.
    sync_trainable: bool = True
    # (micro-batch, seq) shapes kept built; each built schedule holds its stages' P2P receive buffers.
    max_cached_shapes: int = 1
    # Stages per rank for multi-stage schedules; None = the schedule's default (1 for gpipe / 1f1b, else 2).
    stages_per_rank: Optional[int] = None
    # Keep other stages' modules on the CPU so each rank can rebuild the whole model after training.
    keep_replica: bool = False
    # Other ranks of a stage: DDP-style replicas with their own router aux loss; False: they shard it.
    replicas: bool = False
    # Frozen table rows kept for checkpoint recomputes; None = in-flight micro-batches (at least 2).
    frozen_table_memo_slots: Optional[int] = None
    # Train a multimodal checkpoint on text, without its towers; None refuses such a checkpoint.
    text_only: Optional[bool] = None
    # The caller (pp_env.py) runs send_tied_grad before and send_tied_weight after each step.
    sync_tied: bool = False


class _StageOutput(BaseException):
    """BaseException so no `except Exception` swallows it; no custom __init__, which Dynamo cannot trace."""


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


def _decoder_of(inner):
    get_decoder = getattr(inner, "get_decoder", None)
    if callable(get_decoder):
        try:
            decoder = get_decoder()
        except Exception:
            decoder = None
        if isinstance(decoder, nn.Module) and decoder is not inner:
            return decoder
    prefix = getattr(inner, "base_model_prefix", None)
    decoder = getattr(inner, prefix, None) if isinstance(prefix, str) else None
    return decoder if isinstance(decoder, nn.Module) and decoder is not inner else None


def _owner(root, target):
    for name, module in root.named_modules():
        for attr, child in module._modules.items():
            if child is target:
                return module, attr
    return None, None


def _model_chain(model):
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


def is_pipeline_parallel(model) -> bool:
    if not isinstance(model, nn.Module):
        return False
    try:
        chain = _model_chain(model)
    except Exception:
        chain = [model]
    return any(m.__dict__.get(_PP_FLAG) is not None for m in chain)


def pipeline_stage_of(model):
    if not isinstance(model, nn.Module):
        return None
    for level in _model_chain(model):
        stage = level.__dict__.get("_unsloth_pp_stage")
        if stage is not None:
            return stage
    return None


def tied_copy_of(model):
    stage = pipeline_stage_of(model)
    return None if stage is None else stage.tied_copy()


_SHAPE_HISTORY = 64


class _DroppedSchedule:
    def __init__(self, schedule):
        self.pipeline_order = getattr(schedule, "pipeline_order", None)
        self.schedule_name = getattr(schedule, "schedule_name", type(schedule).__name__)


PP_FREE_SENT_STATS = {"freed": 0, "bytes": 0}


def _free_sent_outputs_enabled():
    return os.environ.get("UNSLOTH_PP_FREE_SENT_OUTPUTS", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


class _SentOutput(torch.autograd.Function):
    """Identity whose output no autograd node saves, so its data can be dropped after the send."""

    @staticmethod
    def forward(ctx, x):
        return x.detach()

    @staticmethod
    def backward(ctx, grad):
        return grad


@functools.lru_cache(maxsize = None)
def _freeing_stage_class():
    """Frees non-last forward outputs once sent, keeping their shape for autograd's check."""
    from torch.distributed.pipelining import PipelineStage

    def stand_in(t):
        return torch.empty((1,), dtype = t.dtype, device = t.device).expand(t.shape)

    class _FreeingStage(PipelineStage):
        def forward_maybe_with_nosync(self, *args, **kwargs):
            out = super().forward_maybe_with_nosync(*args, **kwargs)
            if self.is_last or not self.has_backward or not torch.is_grad_enabled():
                return out

            def wrap(t):
                if isinstance(t, torch.Tensor) and t.requires_grad and t.is_floating_point():
                    t = _SentOutput.apply(t)
                    t._unsloth_pp_sent = True
                return t

            return tuple(wrap(t) for t in out) if isinstance(out, tuple) else wrap(out)

        def get_fwd_send_ops(self, fwd_chunk_id):
            ops = super().get_fwd_send_ops(fwd_chunk_id)
            if not ops or not self.has_backward:
                return ops
            cache = self.__dict__.get("fwd_cache")
            if not isinstance(cache, dict) or fwd_chunk_id not in cache:
                return ops  # not torch's 2.10 - 2.14 layout: keep the outputs
            outputs = cache[fwd_chunk_id][0]
            sending = self.__dict__.setdefault("_unsloth_pp_sending", [])
            for t in outputs:
                if not getattr(t, "_unsloth_pp_sent", False) or t.dim() == 0:
                    continue
                if t.untyped_storage().nbytes() <= t.element_size():
                    continue
                ptr = t.untyped_storage().data_ptr()
                for op in ops:
                    if op.tensor.untyped_storage().data_ptr() == ptr:
                        # Own handle on the bytes, since t is emptied below.
                        op.tensor = op.tensor.detach()
                        sending.append(op.tensor)
                t.data = stand_in(t)
                PP_FREE_SENT_STATS["freed"] += 1
            return ops

        def _release_sent(self):
            sending = self.__dict__.get("_unsloth_pp_sending")
            while sending:
                alias = sending.pop()
                PP_FREE_SENT_STATS["bytes"] += alias.untyped_storage().nbytes()
                alias.data = stand_in(alias)

        def backward_one_chunk(self, *args, **kwargs):
            # Every send fired so far has been waited (GPipe after its forwards, 1F1B before each backward).
            self._release_sent()
            return super().backward_one_chunk(*args, **kwargs)

        def clear_runtime_states(self):
            self._release_sent()
            return super().clear_runtime_states()

    return _FreeingStage


@functools.lru_cache(maxsize = None)
def _torch_keeps_sent_outputs():
    """Torch 2.10 - 2.14 keep sent outputs in fwd_cache until backward; torch 2.15 frees them itself."""
    from torch.distributed.pipelining import PipelineStage

    if hasattr(PipelineStage, "release_fwd_send_outputs"):
        return False
    for cls in PipelineStage.__mro__:
        init = cls.__dict__.get("__init__")
        code = getattr(init, "__code__", None)
        if code is not None and "fwd_cache" in code.co_names:
            return True
    return False


def _stage_class(adjacent, train, schedule_cls):
    from torch.distributed.pipelining import PipelineStage, Schedule1F1B, ScheduleGPipe

    # Multi-stage schedules wait their sends at step end, so only GPipe / 1F1B free.
    free = (
        train
        and not adjacent
        and schedule_cls in (ScheduleGPipe, Schedule1F1B)
        and _free_sent_outputs_enabled()
        and _torch_keeps_sent_outputs()
    )
    if free:
        return _freeing_stage_class()
    return _adjacent_stage_class(not train) if adjacent else PipelineStage


@functools.lru_cache(maxsize = None)
def _static_metadata_stage_class(base):
    """For STATIC stages, torch's post-metadata cleanup would reshard FSDP2 modules and clear their grads."""
    if not hasattr(base, "_post_metadata_inference_cleanup"):
        return base
    try:
        from torch.distributed.pipelining._utils import InferenceMode
    except ImportError:
        return base

    class _StaticMetadataStage(base):
        def _post_metadata_inference_cleanup(self):
            if getattr(self, "_inference_mode", None) is not InferenceMode.STATIC:
                return super()._post_metadata_inference_cleanup()

    return _StaticMetadataStage


@functools.lru_cache(maxsize = None)
def _adjacent_stage_class(forward_only):
    """On torch < 2.12, drop torch's warm-up send / recv to this same rank: gloo has no pair to itself."""
    from torch.distributed.pipelining import PipelineStage

    class _AdjacentStage(PipelineStage):
        if not hasattr(PipelineStage, "_is_same_rank"):

            def _get_init_p2p_neighbors_ops(self):
                return [
                    op
                    for op in super()._get_init_p2p_neighbors_ops()
                    if getattr(op, "group_peer", None) != self.group_rank
                ]

        if forward_only:

            def get_local_bwd_output(self, mb_index):
                if not self.has_backward:
                    return ()
                return super().get_local_bwd_output(mb_index)

            def set_local_bwd_input(self, next_stage_bwd_outputs, mb_index):
                if not self.has_backward:
                    return None
                return super().set_local_bwd_input(next_stage_bwd_outputs, mb_index)

    return _AdjacentStage


def _root_mesh(mesh):
    get = getattr(mesh, "_get_root_mesh", None)
    if callable(get):
        try:
            return get()
        except Exception:
            pass
    try:
        from torch.distributed.device_mesh import _mesh_resources
        return _mesh_resources.get_root_mesh(mesh)
    except Exception:
        return None


def check_multi_stage_dp(pp_mesh, stages_per_rank):
    """Must run before the model is cut or a checkpoint is read."""
    if stages_per_rank <= 1 or pp_mesh is None:
        return
    root = _root_mesh(pp_mesh)
    if root is None or root is pp_mesh:
        return
    own = set(getattr(pp_mesh, "mesh_dim_names", None) or ())
    names = tuple(getattr(root, "mesh_dim_names", None) or ())
    for i, name in enumerate(names):
        if name in _SHARDED_DP_DIMS and name not in own and root.size(i) > 1:
            raise ValueError(f"{_MULTI_STAGE_DP} (mesh dimension {name!r} of size {root.size(i)})")


def check_mesh_composition(meshes, what = "pipeline parallel composition"):
    """Meshes must be orthogonal dims of one init_device_mesh whose sizes multiply to the world size."""
    import torch.distributed as dist

    world = dist.get_world_size() if dist.is_initialized() else 1
    me = dist.get_rank() if dist.is_initialized() else 0
    names = sorted(meshes)
    sizes = {name: meshes[name].size() for name in names}
    for name in names:
        if meshes[name].ndim != 1:
            raise ValueError(
                f"Unsloth: {what} takes 1-D meshes (mesh['{name}']), got a {meshes[name].ndim}-D one."
            )
    ranks = {name: set(meshes[name].mesh.flatten().tolist()) for name in names}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            if ranks[a] & ranks[b] != {me}:
                raise ValueError(
                    f"Unsloth: {what}: the {a} mesh (ranks {sorted(ranks[a])}) and the {b} mesh (ranks "
                    f"{sorted(ranks[b])}) must be two dimensions of one init_device_mesh, meeting only at "
                    f"this rank ({me})."
                )
    roots = [_root_mesh(meshes[name]) for name in names]
    if all(r is not None for r in roots) and any(r is not roots[0] for r in roots):
        raise ValueError(
            f"Unsloth: {what}: the {', '.join(names)} meshes must come from one init_device_mesh(..., "
            f"mesh_dim_names = (...)) (e.g. mesh['pp'] and mesh['dp'] of the same mesh)."
        )
    covered = math.prod(sizes.values())
    if covered != world:
        raise ValueError(
            f"Unsloth: {what}: {' x '.join(f'{n} {sizes[n]}' for n in names)} = {covered} ranks, but the world "
            f"has {world}; every rank must be in one pipeline stage of one data / tensor parallel replica."
        )
    return covered


def check_pp_dp_composition(model, dp_mesh):
    """Raises before anything is sharded; a tp mesh must be applied before dp."""
    stage = pipeline_stage_of(model)
    if stage is None:
        raise ValueError("Unsloth: this model is not split by apply_pipeline_parallel.")
    if stage.model is not model:
        raise ValueError(
            "Unsloth: native FSDP2 over a pipeline parallel model needs the model apply_pipeline_parallel was "
            f"given ({type(stage.model).__name__}), not a level inside it ({type(model).__name__})."
        )
    if stage.dp_mesh is not None:
        raise ValueError(
            "Unsloth: this pipeline stage is already sharded over a data parallel mesh."
        )
    if stage.stages_per_rank > 1:
        raise ValueError(_MULTI_STAGE_DP)
    if stage.ctx.stage_forward is not None:
        # pipeline_stage_forward bypasses the FSDP root's hooks: root embeddings / norm / lm_head would stay sharded.
        raise ValueError(
            f"Unsloth: native FSDP2 data parallel over a pipeline that runs {type(stage.model).__name__}'s own "
            "pipeline_stage_forward is not supported yet; use a pp-only mesh."
        )
    if dp_mesh is None:
        raise ValueError(
            "Unsloth: native FSDP2 over a pipeline parallel model needs FSDP2Config(mesh = mesh['dp']), the "
            "data parallel dimension of the mesh whose mesh['pp'] apply_pipeline_parallel used."
        )
    meshes = {"pp": stage.mesh, "dp": dp_mesh}
    if stage.tp_mesh is not None:
        meshes["tp"] = stage.tp_mesh
    try:
        check_mesh_composition(meshes, "pipeline parallel x native FSDP2 data parallel")
    except ValueError as exc:
        root = _root_mesh(stage.mesh)
        names = getattr(root, "mesh_dim_names", None) or ()
        hint = ""
        if "tp" in names and "tp" not in meshes:
            hint = " Apply apply_tensor_parallel(model, mesh['tp']) before shard_model."
        raise ValueError(f"{exc}{hint}") from None
    return stage


@dataclasses.dataclass
class _Parts:
    inner: nn.Module
    decoder: nn.Module  # the base model holding embed / layers / norm
    layers: nn.ModuleList
    layers_name: str  # attribute of `decoder`
    embed: nn.Module
    lm_head: nn.Module
    norms: list  # [(name, module)]: other parameter-holding decoder children (final norm)
    source: str  # "transformers" (base_model_pp_plan) / "structural"
    tied: bool
    # [(container, name, module)]
    towers: list = dataclasses.field(default_factory = list)
    ple: Optional["_PerLayerInputs"] = None
    # Set when the decoder forward carries state between layers that the generic split cannot see.
    adapter: object = None


@dataclasses.dataclass
class _PerLayerInputs:
    """Gemma 4 E2B / E4B: the first stage sends later layers' projection columns with the hidden states."""

    layers: int
    width: int
    table: str = "embed_tokens_per_layer"
    projection: str = "per_layer_model_projection"
    norm: str = "per_layer_projection_norm"


def _has_params(module):
    return next(module.parameters(), None) is not None


def _stage_width(model, hidden):
    """A model class may set `_unsloth_pp_stage_width(config) -> int` to override the width."""
    text = _text_config(model)
    for obj in (_unwrap(model), _decoder_of(_unwrap(model))):
        fn = getattr(type(obj), "_unsloth_pp_stage_width", None) if obj is not None else None
        if callable(fn):
            return int(fn(text))
    from ._residual_width import residual_stream_width

    return residual_stream_width(text, hidden)


def _carry_layout(model, n):
    """One (trailing shape, dtype) per carried tensor in call order; dtype None = the activation dtype."""
    text = _text_config(model)
    inner = _unwrap(model)
    layout = None
    for obj in (inner, _decoder_of(inner)):
        fn = getattr(type(obj), "_unsloth_pp_carry", None) if obj is not None else None
        if callable(fn):
            layout = [(tuple(shape), dtype) for shape, dtype in fn(text)]
            break
    if layout is None and str(getattr(text, "model_type", "")).startswith("deepseek_v41"):
        # DeepSeek-V4.1: hc_mult residual streams, and the next sublayer's float32 stream mixing weights.
        hc, hidden = int(text.hc_mult), int(text.hidden_size)
        layout = [((hc, hidden), None), ((hc,), torch.float32)]
    if n == 1 and layout is None:
        return None
    if layout is None or len(layout) != n:
        raise ValueError(
            f"Unsloth: pipeline parallelism found {type(inner).__name__} layers carrying {n} tensors between "
            "layers but no layout for them (set `_unsloth_pp_carry(config)` on the model class)."
        )
    return layout


def _layer_tables(decoder, layers, layers_name):
    """Layer-indexed ModuleDicts, e.g. DeepSeek-V4.1 engram_tables."""
    out = []
    n = len(layers)
    for name, child in decoder.named_children():
        if name == layers_name or not isinstance(child, nn.ModuleDict) or not len(child):
            continue
        if all(k.isdigit() and int(k) < n for k in child.keys()):
            out.append((name, child))
    return out


class _PPTableStub(nn.Module):
    """Stands in for another stage's per-layer table; the pass-through layer never reads its rows."""

    def __init__(self, index):
        super().__init__()
        self.__dict__["_pp_index"] = index

    def forward(self, *args, **kwargs):
        return None

    def extra_repr(self):
        return f"layer {self._pp_index}, owned by another pipeline stage"


def _read_from_files(table):
    store = getattr(table, "frozen_table_store", None)
    if getattr(store, "planes", None):
        planes = {name: plane.locations for name, plane in store.planes.items()}
        try:
            table.frozen_table_store = type(store)(
                planes, decode = store.decode, mode = "disk", reader = store.reader, name = store.name
            )
        except OSError:
            pass  # files moved after load: the open mapping still reads them
        table._memo = []
    return table


def _model_adapter(decoder):
    from .inkling2 import inkling2_pipeline_adapter
    return inkling2_pipeline_adapter(decoder)


def _defining_module_attr(cls, name):
    """Falls back to the class's function globals if sys.modules lost or replaced its module."""
    import sys

    value = getattr(sys.modules.get(cls.__module__), name, None)
    if value is not None:
        return value
    for attr in vars(cls).values():
        fn = getattr(attr, "__func__", attr)
        scope = getattr(fn, "__globals__", None)
        if isinstance(scope, dict) and scope.get("__name__") == cls.__module__:
            return scope.get(name)
    return None


def _cut_points(parts):
    """Layer indices where a stage may start; None = anywhere."""
    import sys

    n = len(parts.layers)
    if parts.adapter is not None:
        return [p for p in parts.adapter.cut_points() if 0 < p < n]
    reads = _kv_shared_reads(parts)
    if reads:
        return [cut for cut in range(1, n) if not any(s < cut <= j for s, j in reads)]
    config = getattr(parts.inner, "config", None)
    for obj in (parts.inner, parts.decoder):
        keys = _defining_module_attr(type(obj), "pipeline_handoff_keys")
        if callable(keys):
            return [cut for cut in range(1, n) if not keys(config, cut)]
    for obj in (parts.inner, parts.decoder):
        fn = getattr(type(obj), "pipeline_safe_cut_points", None)
        if fn is None:
            fn = _defining_module_attr(type(obj), "pipeline_safe_cut_points")
        if callable(fn):
            points = sorted({int(i) for i in fn(getattr(parts.inner, "config", None))})
            return [p for p in points if 0 < p < len(parts.layers)]
    return None


def _find_parts(model) -> _Parts:
    inner = _unwrap(model)
    decoder = _decoder_of(inner)
    if decoder is None:
        raise ValueError(
            f"Unsloth: pipeline parallelism found no decoder inside {type(inner).__name__} "
            "(no get_decoder() / base_model_prefix module)."
        )
    text = _text_config(model)
    n = getattr(text, "num_hidden_layers", None)
    # For a decoder-only use of an encoder-decoder config, num_hidden_layers is the encoder's.
    counts = {n, getattr(text, "decoder_layers", None)} - {None}
    pp_plan = getattr(text, "base_model_pp_plan", None) or getattr(
        getattr(inner, "config", None), "base_model_pp_plan", None
    )
    layers_name, source = None, "structural"
    named = dict(decoder.named_children())
    if isinstance(pp_plan, dict) and pp_plan:
        missing = [k for k in pp_plan if k not in named]
        lists = [k for k in pp_plan if isinstance(named.get(k), nn.ModuleList)]
        if not missing and len(lists) == 1:
            layers_name, source = lists[0], "transformers"
    if layers_name is None:
        for name, child in named.items():
            if (
                isinstance(child, nn.ModuleList)
                and len(child)
                and (n is None or len(child) in counts)
            ):
                layers_name = name
                break
    if layers_name is None:
        raise ValueError(
            f"Unsloth: pipeline parallelism found no decoder layer list in {type(decoder).__name__} "
            f"(no direct ModuleList child of num_hidden_layers = {n} layers)."
        )
    layers = named[layers_name]
    adapter = _model_adapter(decoder)
    adapted = set(adapter.extra_modules) if adapter is not None else set()
    embed = inner.get_input_embeddings() if hasattr(inner, "get_input_embeddings") else None
    lm_head = inner.get_output_embeddings() if hasattr(inner, "get_output_embeddings") else None
    if not isinstance(embed, nn.Module) or _owner(decoder, embed)[0] is None:
        raise ValueError(
            "Unsloth: pipeline parallelism needs the input embedding inside the decoder "
            f"({type(decoder).__name__})."
        )
    if not isinstance(lm_head, nn.Module) or _owner(inner, lm_head)[0] is None:
        raise ValueError(
            f"Unsloth: pipeline parallelism needs a causal LM head ({type(inner).__name__} has no "
            "get_output_embeddings module)."
        )
    if _owner(decoder, lm_head)[0] is not None:
        raise ValueError("Unsloth: pipeline parallelism v1 needs the lm_head outside the decoder.")
    norms = []
    tables = {name for name, _ in _layer_tables(decoder, layers, layers_name)}
    ple = _per_layer_inputs(decoder, text, len(layers))
    if ple is not None:
        tables |= {ple.table, ple.projection, ple.norm}
    for name, child in named.items():
        if child is layers or child is embed or name in tables or not _has_params(child):
            continue
        if _owner(child, embed)[0] is not None or child is embed:
            continue
        norms.append((name, child))
    hidden = getattr(text, "hidden_size", None)
    vocab = getattr(text, "vocab_size", None)
    order = list(decoder._modules)
    others = []
    for name, child in norms:
        base = getattr(child, "original_module", child)  # PEFT modules_to_save wraps it
        norm_like = "norm" in name.lower() or "Norm" in type(base).__name__
        too_big = bool(hidden) and sum(p.numel() for p in base.parameters()) > 4 * hidden
        # Learned position tables are indexed by positions, so later stages need nothing; token-indexed ones are refused.
        positional = (
            isinstance(base, nn.Embedding)
            and isinstance(vocab, int)
            and base.num_embeddings != vocab
            and order.index(name) < order.index(layers_name)
        )
        if positional:
            continue
        if name in _POST_LAYER_MODULES and order.index(name) > order.index(layers_name):
            continue
        if name in adapted:
            continue
        if not norm_like or too_big:
            others.append(name)
    if others:
        raise ValueError(
            "Unsloth: pipeline parallelism v1 only splits embed / layers / final norm / lm_head, but "
            f"{type(decoder).__name__} also holds {others} (side inputs or per-layer embeddings)."
        )
    media = _media_keys(inner)
    towers = []
    inside = {id(p) for p in decoder.parameters()}
    for name, child in inner.named_children():
        if child is decoder or child is lm_head or not _has_params(child):
            continue
        if _owner(child, lm_head)[0] is not None:
            continue
        if _owner(child, decoder)[0] is not None:
            # Decoder wrapper (e.g. OPTModel.decoder): fine when it holds nothing else.
            if all(id(p) in inside for p in child.parameters()):
                continue
            # A multimodal wrapper: the decoder plus towers beside it.
            extra = [
                (child, n, c)
                for n, c in child.named_children()
                if c is not decoder
                and _owner(c, decoder)[0] is None
                and any(id(p) not in inside for p in c.parameters())
            ]
            covered = inside | {id(p) for _, _, c in extra for p in c.parameters()}
            if media and extra and all(id(p) in covered for p in child.parameters()):
                towers.extend(extra)
                continue
        elif media:
            towers.append((inner, name, child))
            continue
        raise ValueError(
            f"Unsloth: pipeline parallelism v1 found an extra module {name} ({type(child).__name__}) "
            f"next to the decoder of {type(inner).__name__} (multimodal towers / extra heads are v2)."
        )
    e_w = getattr(embed, "weight", None)
    h_w = getattr(lm_head, "weight", None)
    tied = e_w is not None and e_w is h_w
    return _Parts(
        inner,
        decoder,
        layers,
        layers_name,
        embed,
        lm_head,
        norms,
        source,
        tied,
        towers,
        ple,
        adapter,
    )


def _per_layer_inputs(decoder, text, n):
    width = getattr(text, "hidden_size_per_layer_input", None)
    spec = _PerLayerInputs(n, width) if isinstance(width, int) and width > 0 else None
    if spec is None or getattr(text, "altup_num_inputs", None):
        return None
    modules = [decoder._modules.get(name) for name in (spec.table, spec.projection, spec.norm)]
    methods = [
        getattr(decoder, name, None)
        for name in ("get_per_layer_inputs", "project_per_layer_inputs")
    ]
    if not all(isinstance(m, nn.Module) for m in modules) or not all(callable(m) for m in methods):
        return None
    weight = getattr(modules[0], "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.dim() != 2 or weight.shape[1] != n * width:
        return None
    return spec


def _kv_shared_reads(parts):
    """[(source layer, KV-shared layer)]; None when a shared layer's source is unknown."""
    sources, reads = {}, []
    for i, layer in enumerate(parts.layers):
        attn = getattr(layer, "self_attn", None)
        kind = getattr(attn, "layer_type", None)
        if getattr(attn, "is_kv_shared_layer", False) is True:
            if kind not in sources:
                return None
            reads.append((sources[kind], i))
        elif getattr(attn, "store_full_length_kv", False) is True:
            sources[kind] = i
    return reads


def _media_keys(inner):
    config = getattr(inner, "config", None)
    keys = [key for key in _MEDIA_CONFIG_KEYS if getattr(config, key, None) is not None]
    if keys and not _takes_media(inner):
        return []  # a text-only class over a composite config (native DeepSeek-V4.1 keeps vision_config)
    return keys


def _takes_media(inner):
    """Unreadable signature: assume it takes media, so towers left in place are refused."""
    try:
        names = inspect.signature(type(inner).forward).parameters
    except (TypeError, ValueError):
        return True
    return any(any(k in n for k in _MEDIA_INPUTS) for n in names)


def _refuse_shared_across_stages(parts, bounds):
    """A trainable parameter used by layers of two stages would be trained as two independent copies."""
    stage_of = {i: k for k, (start, end) in enumerate(bounds) for i in range(start, end)}
    owners = {}
    for i, layer in enumerate(parts.layers):
        for name, p in layer.named_parameters():
            stages, first, param = owners.setdefault(
                id(p), (set(), f"{parts.layers_name}.{i}.{name}", p)
            )
            stages.add(stage_of[i])
    shared = [first for stages, first, p in owners.values() if len(stages) > 1 and p.requires_grad]
    if shared:
        raise ValueError(
            f"Unsloth: pipeline parallelism v1 cannot split layers that share trainable parameters across "
            f"stages ({shared[:3]}: a block reused by several layers). Keep the sharing layers on one stage "
            "(layers_per_stage, when they are adjacent), or use native FSDP2 (UNSLOTH_FSDP2=1)."
        )


def _forward_candidates(inner):
    """Also searches closure cells: some wrappers drop __wrapped__."""
    first = inner.__dict__.get("forward") or type(inner).forward
    out, todo, seen = [], [getattr(first, "__func__", first)], set()
    while todo and len(out) < 12:
        fn = todo.pop(0)
        fn = getattr(fn, "__func__", fn)
        if id(fn) in seen:
            continue
        seen.add(id(fn))
        out.append(fn)
        wrapped = getattr(fn, "__wrapped__", None)
        if wrapped is not None:
            todo.append(wrapped)
        for cell in getattr(fn, "__closure__", None) or ():
            try:
                value = cell.cell_contents
            except ValueError:
                continue
            if inspect.isfunction(value) or inspect.ismethod(value):
                todo.append(value)
    return out


def _is_unsloth_function(fn):
    module = getattr(fn, "__module__", None) or ""
    filename = os.path.basename(getattr(getattr(fn, "__code__", None), "co_filename", "") or "")
    return (
        module.split(".")[0] in ("unsloth", "unsloth_zoo")
        or module.startswith("unsloth_compiled")
        or filename.startswith("unsloth_compiled")
    )


_MEAN_LOSS = "_unsloth_pp_mean_loss"


def _token_share_of_mean_loss(out, loss, kwargs, num_items_in_batch, masked):
    logits = out[1] if isinstance(out, (tuple, list)) else out.logits
    shifted = kwargs.get("shift_labels")
    if (
        shifted is not None
    ):  # context parallel shifts, then cuts the rows: this forward shifted its shard only
        summed = torch.nn.functional.cross_entropy(
            logits.flatten(0, 1).float(),
            shifted.flatten().to(logits.device),
            reduction = "sum",
        )
        return summed / num_items_in_batch
    kept = kwargs["labels"][:, 1:] != -100
    mask = kwargs.get("attention_mask") if masked else None
    if isinstance(mask, torch.Tensor) and mask.dim() == 2:
        kept = kept & (mask[:, -kept.shape[1] :].to(kept.device) != 0)
    tokens = int(kept.sum())
    if not tokens:  # a filler micro-batch: its mean is NaN
        return logits[:, :1].float().sum() * 0
    return loss * (tokens / num_items_in_batch)


def _own_source(fn):
    """inspect.getsource(fn) shows the wrapped function of a functools.wraps wrapper."""
    try:
        return inspect.getsource(getattr(fn, "__code__", fn))
    except (OSError, TypeError):
        return ""


def _check_loss_normalization(inner):
    """Micro-batch losses are summed, so a forward that drops num_items_in_batch gives n_microbatches times the loss."""
    inner.__dict__.pop(_MEAN_LOSS, None)
    candidates = _forward_candidates(inner)
    for fn in candidates:
        source = _own_source(fn)
        passes_kwargs = re.search(r"loss_function\([^()]*(?:\([^()]*\)[^()]*)*\*\*\s*\w+", source)
        if "num_items_in_batch" in source or passes_kwargs:
            return
        shifted = "shift_labels" in source and "CrossEntropyLoss()" in source
        if shifted or re.search(r"self\.loss_function\(\s*logits\s*=[^*]*?labels\s*=", source):
            # Gemma 4 on Transformers 5.5, Gemma 3, Qwen3-VL and Qwen3.5 before 5.17, unless a GPU load rewrote them
            inner.__dict__[_MEAN_LOSS] = "shift_attention_mask" in source
            return
        if _is_unsloth_function(fn) and not hasattr(fn, "__wrapped__"):
            return
    names = ", ".join(
        f"{getattr(fn, '__qualname__', type(fn).__name__)}"
        f" ({getattr(getattr(fn, '__code__', None), 'co_filename', '?')})"
        for fn in candidates[:3]
    )
    raise ValueError(
        f"Unsloth: pipeline parallelism v1 needs the {type(inner).__name__} loss to take num_items_in_batch "
        "(self.loss_function(..., **kwargs)); this forward computes a per-micro-batch mean, so micro-batches "
        f"cannot be summed like gradient accumulation (forward: {names})."
    )


def check_pipeline_model(model):
    """Runs before LoRA freezes the base, so the tied embedding trainability check waits for the split."""
    parts = _find_parts(model)
    _refuse_unsupported(model, parts, at_load = True)
    return parts


@dataclasses.dataclass
class _MoEAux:
    owner: nn.Module
    config: object  # a wrapper's text_config, else the CausalLM's config
    router_class: type  # the module whose output[index] is a layer's router logits
    index: int
    num_experts: int
    top_k: int
    routers: dict = dataclasses.field(default_factory = dict)  # {decoder layer: routers in it}


def _moe_marker(text, layers):
    for key in _MOE_CONFIG_KEYS:
        value = getattr(text, key, None)
        if isinstance(value, int) and value > 0:
            return f"{key} = {value}"
    for name, module in layers.named_modules():
        leaf = name.rsplit(".", 1)[-1]
        cls = type(module).__name__
        if leaf == "experts" or "Experts" in cls or "SparseMoe" in cls or "MoE" in cls:
            return f"{name}: {cls}"
    return None


# Router probabilities handled at once, in elements; bounds memory.
_ROUTER_CHUNK = 1 << 22


def _same_shape_runs(logits):
    """`logits` in order, cut where the shape or dtype changes or a run reaches _ROUTER_CHUNK elements."""
    run = []
    for gate in logits:
        if run and (
            gate.shape != run[0].shape
            or gate.dtype != run[0].dtype
            or (len(run) + 1) * gate.numel() > _ROUTER_CHUNK
        ):
            yield run
            run = []
        run.append(gate)
    if run:
        yield run


class _LayerStatistics(torch.autograd.Function):
    """Saves only the router logits, which the layers hold anyway, not float32 probabilities."""

    @staticmethod
    def forward(ctx, flat, num_experts, top_k, *gates):
        ctx.save_for_backward(flat, *gates)
        # Off: the probabilities stay in the logits' own dtype, the sums in float32.
        with torch.autocast(gates[0].device.type, enabled = False):
            stacked = torch.stack(gates)
            # Not from the probabilities: bfloat16 rounds close ones to ties, which moves up to 11% of the tokens.
            selected = torch.topk(stacked, top_k, dim = -1).indices.reshape(-1)
            weights = torch.softmax(stacked, dim = -1)
            del stacked
            per_token = weights.sum(dim = 0, dtype = torch.float32)
            if flat is None:
                taken = per_token.new_ones(()).expand(selected.numel())
            else:
                taken = flat.repeat_interleave(top_k).repeat(len(gates))
                per_token *= flat.unsqueeze(-1)
            # bincount syncs the host to size its output; float32 sums of ones are exact below 2**24.
            counts = per_token.new_zeros(num_experts).scatter_add_(0, selected, taken)
            ctx.mark_non_differentiable(counts)
            return counts, per_token.sum(dim = 0)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, _, grad):
        flat, *gates = ctx.saved_tensors
        with torch.autocast(gates[0].device.type, enabled = False):
            stacked = torch.stack(gates).requires_grad_()
            slope = grad if flat is None else grad * flat.unsqueeze(-1)
            with torch.enable_grad():
                weights = torch.softmax(stacked, dim = -1)
            slope = slope.to(stacked.dtype).expand_as(stacked)
            (out,) = torch.autograd.grad(weights, stacked, slope)
        return None, None, None, *out.unbind(0)


def _router_statistics(
    logits,
    num_experts,
    top_k,
    attention_mask = None,
):
    """float32 [2 E + 1]: per-expert top-k counts, per-expert probability sums (differentiable), row count."""
    device = (
        logits[0].device
        if logits
        else (attention_mask.device if attention_mask is not None else None)
    )
    counts = torch.zeros(num_experts, dtype = torch.float32, device = device)
    probs = torch.zeros(num_experts, dtype = torch.float32, device = device)
    rows = torch.zeros((), dtype = torch.float32, device = device)
    flat = None
    if attention_mask is not None:
        if attention_mask.dim() != 2:
            raise ValueError(
                "Unsloth: pipeline parallelism over a mixture-of-experts model takes a 2-D attention_mask "
                f"(the router auxiliary loss weights tokens by it), got {tuple(attention_mask.shape)}."
            )
        flat = attention_mask.reshape(-1).to(device = device, dtype = torch.float32)
    for gates in _same_shape_runs(logits):
        layers, tokens = len(gates), gates[0].shape[0]
        if flat is not None and tokens != flat.numel():
            raise ValueError(
                f"Unsloth: router logits have {tokens} rows but the attention_mask {flat.numel()} tokens."
            )
        run_counts, run_probs = _LayerStatistics.apply(
            flat, num_experts, top_k, *(g.to(device) for g in gates)
        )
        counts, probs = counts + run_counts, probs + run_probs
        rows = rows + layers * (tokens if flat is None else flat.sum())
    return torch.cat([counts, probs, rows.reshape(1)])


def _load_balancing_from_statistics(stats, num_experts):
    """Take the mean share out first: the bfloat16 softmax backward subtracts a constant share badly."""
    counts, probs, rows = stats[:num_experts], stats[num_experts : 2 * num_experts], stats[-1]
    # An all-masked micro-batch has no routed rows: return 0, not 0 / 0 = NaN.
    rows = rows.clamp_min(1)
    share, probs = counts / rows, probs / rows
    mean = share.mean()
    return (torch.sum((share - mean) * probs) + (mean * probs.sum()).detach()) * num_experts


class _CarriedRouterAux:
    """Whole-batch router aux loss, not the micro-batch sum; GPipe only: all forwards must precede any backward."""

    def __init__(
        self,
        n_microbatches,
        real_microbatches,
        num_experts,
        shards = None,
    ):
        self.shards = shards
        self.m = int(n_microbatches)
        self.real = int(real_microbatches)
        self.num_experts = int(num_experts)
        self.seen = 0
        self.stats = []
        self.weights = []
        self.additive = True
        self._grad = None
        self._total = None

    def total(self):
        if self._total is None and self.stats:
            stats = torch.stack([s.float() for s in self.stats]).sum(dim = 0)
            weight = self.weight()
            if self.shards is not None:
                import torch.distributed as dist

                weight = torch.as_tensor(weight, device = stats.device, dtype = stats.dtype)
                both = torch.cat([stats, weight.reshape(1)])
                dist.all_reduce(both, group = self.shards)
                stats, weight = both[:-1], both[-1]
            self._total = stats, weight
        return self._total

    def weight(self):
        if not self.weights:
            return 0.0
        return sum(self.weights) if self.additive else self.weights[0]

    def value(self):
        """Router aux loss over the whole batch, without its coefficient, or None."""
        total = self.total()
        return (
            None if total is None else _load_balancing_from_statistics(total[0], self.num_experts)
        )

    def grad(self, like):
        if self.seen != self.m:
            raise RuntimeError(
                "Unsloth: the router auxiliary loss over the whole batch needs every micro-batch forward before "
                f"the first backward (GPipe), but a backward ran after {self.seen} of {self.m} forwards."
            )
        if self._grad is None:
            stats, weight = self.total()
            E = self.num_experts
            grad = torch.zeros_like(stats)
            rows = stats[-1].clamp_min(1)
            if torch.is_tensor(weight):  # a number stays one: float32 would round weight * E
                weight = weight.to(device = stats.device, dtype = stats.dtype)
            # Without the mean count, as in _load_balancing_from_statistics.
            grad[E : 2 * E] = weight * E * (stats[:E] - stats[:E].mean()) / (rows * rows)
            self._grad = grad
        return self._grad.to(device = like.device)


class _CarriedRouterAuxTerm(torch.autograd.Function):
    """0 in the forward; the backward gives this micro-batch's statistics the whole-batch load-balancing gradient."""

    @staticmethod
    def forward(ctx, stats, carried, dtype):
        ctx.carried = carried
        ctx.device, ctx.dtype = stats.device, stats.dtype
        return stats.new_zeros((), dtype = dtype)

    @staticmethod
    def backward(ctx, grad):
        whole = ctx.carried.grad(grad)
        return (whole * grad.float()).to(device = ctx.device, dtype = ctx.dtype), None, None


def _statistics_match_transformers(
    module,
    num_experts,
    top_k,
    reference = None,
):
    """Refuse when transformers changes its load-balancing formula, rather than train on a different loss."""
    if reference is None:
        reference = getattr(sys.modules.get(module), "load_balancing_loss_func", None)
    if not callable(reference):
        return False
    # Unwrapped: Zoo's Qwen3-MoE holds it in torch.compile, whose CPU build can fail on a machine with cards.
    reference = inspect.unwrap(reference)
    g = torch.Generator().manual_seed(0)
    logits = tuple(torch.randn(6, num_experts, generator = g) for _ in range(3))
    mask = torch.tensor([[1, 1, 1], [1, 0, 0]])
    try:
        for m in (None, mask):
            expected = reference(logits, num_experts, top_k, m)
            stats = _router_statistics(logits[:1], num_experts, top_k, m) + _router_statistics(
                logits[1:], num_experts, top_k, m
            )
            got = _load_balancing_from_statistics(stats, num_experts)
            if not torch.allclose(torch.as_tensor(expected).float(), got, rtol = 1e-5, atol = 1e-6):
                return False
    except Exception:
        return False
    return True


def _router_logits_recorder(parts):
    recorder = (getattr(type(parts.decoder), "_can_record_outputs", None) or {}).get(
        "router_logits"
    )
    router_class = getattr(recorder, "target_class", None)
    index = getattr(recorder, "index", None)
    if (
        not isinstance(router_class, type)
        or not isinstance(index, int)
        or getattr(recorder, "layer_name", None)
    ):
        return None
    return router_class, index


def _moe_aux_plan(parts):
    """None means the family's router aux loss cannot be carried, and the model is refused."""
    inner = parts.inner
    if type(inner).__name__ not in _PP_MOE_AUX_FAMILIES:
        return None
    recorded = _router_logits_recorder(parts)
    if recorded is None:
        return None
    router_class, index = recorded
    wrapper = type(inner).__name__ in _PP_MOE_AUX_WRAPPERS
    config = inner.config.get_text_config() if wrapper else inner.config
    if wrapper and not isinstance(getattr(config, "router_aux_loss_coef", None), (int, float)):
        return None
    source = config if wrapper else inner
    num_experts = getattr(source, "num_experts", None)
    top_k = getattr(source, "num_experts_per_tok", None)
    if (
        not isinstance(num_experts, int)
        or not isinstance(top_k, int)
        or not 0 < top_k <= num_experts
    ):
        return None
    routers = {}
    for i, layer in enumerate(parts.layers):
        count = sum(isinstance(m, router_class) for m in layer.modules())
        if count:
            routers[i] = count
    if not routers or not _statistics_match_transformers(
        type(inner).__module__, num_experts, top_k
    ):
        return None
    return _MoEAux(inner, config, router_class, index, num_experts, top_k, routers)


def _router_aux_requested(ctx, config):
    on = getattr(ctx, "output_router_logits", None)
    if on is None:
        on = getattr(config, "output_router_logits", False)
    return bool(on)


def _router_aux_coef(moe):
    """Read per step: trainers rewrite the coef after the split."""
    if type(moe.owner).__name__ in _PP_MOE_AUX_WRAPPERS:
        return moe.config.router_aux_loss_coef
    return moe.owner.router_aux_loss_coef


def _scaler_called_by(fn, depth = 1):
    """Follows __wrapped__ and, up to `depth`, module-level *_forward calls (Unsloth Zoo's compiled forwards)."""
    seen = 0
    while fn is not None and seen < 8:
        seen += 1
        fn = getattr(fn, "__func__", fn)
        code = getattr(fn, "__code__", None)
        names = getattr(code, "co_names", ())
        scope = getattr(fn, "__globals__", None) or {}
        if "unsloth_ga_scale_aux_loss" in names:
            scaler = scope.get("unsloth_ga_scale_aux_loss")
            if callable(scaler):
                return scaler
        elif "unsloth_ga_scale_aux_loss" in getattr(code, "co_freevars", ()):
            return fn.__closure__[code.co_freevars.index("unsloth_ga_scale_aux_loss")].cell_contents
        elif depth > 0:
            for name in names:
                if name.endswith("_forward") and callable(scope.get(name)):
                    scaler = _scaler_called_by(scope[name], depth - 1)
                    if scaler is not None:
                        return scaler
        fn = getattr(fn, "__wrapped__", None)
    return None


def _forward_aux_scaler(owner):
    """The aux loss scaler the installed forward calls, or None; read from the forward, not a version check."""
    scaler = _scaler_called_by(owner.__dict__.get("forward"))
    return (
        scaler if scaler is not None else _scaler_called_by(getattr(type(owner), "forward", None))
    )


def _forward_aux_weighting(owner, term, kwargs, num_items_in_batch):
    """Weight `term` by this micro-batch's token share of the window, as the rewritten forward does on one GPU."""
    scaler = _forward_aux_scaler(owner)
    labels = kwargs.get("labels")
    if scaler is None or labels is None:
        return term
    loss_kwargs = {
        k: kwargs[k] for k in ("shift_labels", "packed_seq_lengths") if kwargs.get(k) is not None
    }
    if num_items_in_batch is not None:
        loss_kwargs["num_items_in_batch"] = num_items_in_batch
    return scaler(
        term,
        labels,
        kwargs.get("attention_mask"),
        loss_kwargs,
        num_items_in_batch = num_items_in_batch,
        model = owner,
    )


def _record_router(ctx, module, args, output):
    if ctx.router_logits is not None:  # inside this stage's forward (not a checkpoint recompute)
        index = ctx.moe.index
        ctx.router_logits.append(output[index] if isinstance(output, (tuple, list)) else output)


def _forward_has_router_aux(inner):
    for fn in _forward_candidates(inner):
        try:
            source = inspect.getsource(fn)
        except (OSError, TypeError):
            continue
        # Reading router logits adds nothing to the loss; an auxiliary term does.
        if re.search(r"aux_loss|load_balancing", source):
            return True
    return False


def _router_aux_coef_of(inner, text):
    coef = getattr(inner, "router_aux_loss_coef", None)
    if not isinstance(coef, (int, float)) or isinstance(coef, bool):
        coef = getattr(text, "router_aux_loss_coef", None)
    return coef if isinstance(coef, (int, float)) and not isinstance(coef, bool) else None


def _router_aux_off(
    inner,
    text,
    output_router_logits = None,
):
    if not hasattr(text, "output_router_logits"):
        return False  # no transformers switch for it: not known to be off
    on = output_router_logits
    if on is None:
        on = getattr(text, "output_router_logits", False)
    return not on or _router_aux_coef_of(inner, text) == 0


def _uncarried_moe_owner(model, parts = None):
    """The MoE CausalLM whose aux loss pp does not carry (so trained only with it off), else None."""
    parts = parts if parts is not None else _find_parts(model)
    inner = parts.inner
    name = type(inner).__name__
    if name in _PP_MOE_NO_AUX_FAMILIES:
        return None
    if name in _PP_MOE_AUX_FAMILIES and _router_logits_recorder(parts) is not None:
        return None
    if _moe_marker(_text_config(model), parts.layers) is None:
        return None
    return inner


def _uncarried_router_aux_message(inner, what):
    return (
        f"Unsloth: pipeline parallelism trains {type(inner).__name__} (mixture-of-experts) only with its router "
        f"auxiliary loss off, but {what}: the loss is carried between stages only for "
        f"{', '.join(_PP_MOE_AUX_FAMILIES)} (when the decoder records router logits: transformers 5.x for OLMoE, "
        "Qwen2-MoE and GraniteMoE), so the last stage would add it over its own layers' routers only. "
        "Turn it off (router_aux_loss_coef = 0.0 in SFTConfig, which TRL >= 1.x otherwise sets from the "
        "architecture; or model.config.output_router_logits = False with a plain Trainer), or use native FSDP2 "
        "(UNSLOTH_FSDP2=1)."
    )


def _refuse_uncarried_router_aux(ctx, kwargs):
    """A Trainer may enable the auxiliary loss after the split, so every stage forward checks again."""
    inner = ctx.uncarried_moe
    if inner is None:
        return
    text = (
        inner.config.get_text_config() if hasattr(inner.config, "get_text_config") else inner.config
    )
    requested = kwargs.get("output_router_logits")
    if requested is None:
        requested = getattr(ctx, "output_router_logits", None)
    if not _router_aux_off(inner, text, requested):
        what = f"output_router_logits is on with router_aux_loss_coef = {_router_aux_coef_of(inner, text)}"
        schedule = getattr(ctx, "uncarried_schedule", None)
        if schedule is not None:
            raise ValueError(
                f"Unsloth: pipeline parallelism split {type(inner).__name__} (mixture-of-experts) with schedule = "
                f"{schedule!r} and its router auxiliary loss off, but {what}: the loss is carried between stages "
                f"with schedule = {' / '.join(map(repr, _PP_MOE_AUX_SCHEDULES))} (one stage per rank) only. "
                "Turn it off (router_aux_loss_coef = 0.0 in SFTConfig) or use one of those schedules."
            )
        raise ValueError(_uncarried_router_aux_message(inner, what))
    if hasattr(text, "output_router_logits"):
        kwargs["output_router_logits"] = False


def _refuse_unsupported(
    model,
    parts,
    at_load = False,
    text_only = None,
    sync_tied = False,
):
    """at_load: structural checks only; text-only is decided at the split."""
    text = _text_config(model)
    inner = parts.inner
    media = _media_keys(inner)
    if media and not at_load and (text_only is not True or not parts.towers):
        towers = ", ".join(name for _, name, _ in parts.towers) or "none found"
        raise ValueError(
            f"Unsloth: pipeline parallelism v1 trains the language model of {type(inner).__name__} ({', '.join(media)}) "
            f"on text only, with its towers ({towers}) kept out of the pipeline: pass PPConfig(text_only = True) "
            "(under UNSLOTH_PP_SIZE the Trainer sets it when no image / audio reaches the dataset or collator, or "
            "set UNSLOTH_PP_TEXT_ONLY=1). Multimodal training: use native FSDP2 (UNSLOTH_FSDP2=1) instead."
        )
    moe = None
    marker = _moe_marker(text, parts.layers)
    if marker is not None and type(inner).__name__ in _PP_MOE_NO_AUX_FAMILIES:
        if _forward_has_router_aux(inner):
            raise ValueError(
                f"Unsloth: {type(inner).__name__} is listed as having no router auxiliary loss, but its forward "
                "adds one; pipeline parallelism would drop that term."
            )
        marker = None
    if (
        marker is not None
        and _uncarried_moe_owner(model, parts) is not None
        and _router_aux_off(inner, text)
    ):
        # Aux loss off: nothing to carry; the stage forward refuses if it is turned on later.
        marker = None
    if marker is not None:
        moe = _moe_aux_plan(parts)
        if moe is None:
            how = (
                "the router auxiliary loss is carried between stages only for "
                f"{', '.join(_PP_MOE_AUX_FAMILIES)} when the decoder records router logits (transformers 5.x for "
                f"OLMoE, Qwen2-MoE and GraniteMoE); {type(inner).__name__} is not proven"
            )
            raise ValueError(
                f"Unsloth: pipeline parallelism v1 does not support this mixture-of-experts model ({marker}): "
                f"{how}. Use native FSDP2 (UNSLOTH_FSDP2=1) instead."
            )
    for key in _CROSS_LAYER_CONFIG_KEYS:
        value = getattr(text, key, None)
        if key == "hidden_size_per_layer_input" and parts.ple is not None:
            continue
        if key == "num_kv_shared_layers" and _kv_shared_reads(parts):
            continue
        if value:
            what = "multi-head latent attention" if key == "kv_lora_rank" else "cross-layer state"
            raise ValueError(
                f"Unsloth: pipeline parallelism v1 does not support {what} ({key} = {value})."
            )
    layer_types = getattr(text, "layer_types", None)
    if isinstance(layer_types, (list, tuple)) and parts.adapter is None:
        allowed = _ATTENTION_LAYER_TYPES | _PP_HYBRID_FAMILIES.get(type(inner).__name__, set())
        odd = sorted({t for t in layer_types if t not in allowed})
        if odd:
            raise ValueError(
                f"Unsloth: pipeline parallelism v1 does not support hybrid layer stacks (layer_types {odd})."
            )
    classes = {type(layer).__name__ for layer in parts.layers}
    if len(classes) > 1 and parts.adapter is None:
        raise ValueError(
            "Unsloth: pipeline parallelism v1 needs one decoder layer class, got "
            f"{sorted(classes)} (non-homogeneous stacks are v2)."
        )
    for m in _model_chain(model):
        if m.__dict__.get("_unsloth_tp") is not None:
            raise ValueError(
                "Unsloth: apply_pipeline_parallel must come before apply_tensor_parallel (each pipeline "
                "stage is tensor parallel inside): load the model again, call apply_pipeline_parallel(model, "
                "mesh['pp']), then apply_tensor_parallel(model, mesh['tp'])."
            )
    if any(type(m).__name__.startswith("FSDP") for m in model.modules()):
        raise ValueError(
            "Unsloth: apply_pipeline_parallel must come before FSDP2 (each pipeline stage is sharded over the "
            "data parallel mesh): call apply_pipeline_parallel(model, mesh['pp']) first, then "
            "shard_model(model, FSDP2Config(mesh = mesh['dp']))."
        )
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        DTensor = ()
    if (
        any(isinstance(p, DTensor) for p in model.parameters())
        or (getattr(model, "tp_size", None) or 1) > 1
    ):
        raise ValueError(
            "Unsloth: this model is already distributed (DTensor parameters or a transformers tp_plan); "
            "load it without tp_plan before apply_pipeline_parallel."
        )
    if parts.ple is not None and not at_load:
        table = parts.decoder._modules[parts.ple.table]
        if any(p.requires_grad for p in table.parameters()):
            raise ValueError(
                f"Unsloth: pipeline parallelism splits the per-layer embedding table ({parts.ple.table}) by layer "
                "and needs it frozen; leave it out of modules_to_save / trainable_token_indices."
            )
    if parts.tied and parts.embed.weight.requires_grad and not at_load and not sync_tied:
        raise ValueError(
            "Unsloth: pipeline parallelism trains tied input / output embeddings only from a trainer, without "
            "tensor parallel stages or FSDP2 (the first and last stage would each update their own copy). Use "
            'UNSLOTH_PARALLEL="pp=2" or "pp=2,dp=2", freeze the embeddings, or untie them before splitting.'
        )
    # parts.tied misses PEFT trainable tokens on tied embeddings (.weight is re-merged per read); match by id.
    embed_trainables = {id(p) for p in parts.embed.parameters() if p.requires_grad}
    if parts.tied and sync_tied:
        embed_trainables.discard(id(parts.embed.weight))
    if (
        not at_load
        and embed_trainables
        and any(id(p) in embed_trainables for p in parts.lm_head.parameters())
    ):
        raise ValueError(
            "Unsloth: pipeline parallelism cannot train token rows shared by tied input / output embeddings "
            "(trainable_token_indices on a model with tie_word_embeddings): the first and last stage would each "
            "update their own copy, and the saved adapter keeps only one. Drop trainable_token_indices (LoRA "
            "alone trains fine), or train these rows without UNSLOTH_PP_SIZE (one GPU, DDP or UNSLOTH_FSDP2=1)."
        )
    _check_loss_normalization(inner)
    return moe


def _forward_function(module):
    forward = module.__dict__.get("forward") or type(module).forward
    forward = getattr(forward, "__func__", forward)
    seen = 0
    while hasattr(forward, "__wrapped__") and seen < 8:
        forward = forward.__wrapped__
        seen += 1
    return forward


def _layer_loop_source(decoder, layers_name):
    """Also searches closures: Unsloth Zoo's Gemma 4 wrapper drops __wrapped__."""
    first = _forward_function(decoder)
    for fn in [first, *_forward_candidates(decoder)]:
        try:
            source = textwrap.dedent(inspect.getsource(fn))
        except (OSError, TypeError):
            continue
        if f"self.{layers_name}" in source:
            return source
    return textwrap.dedent(inspect.getsource(first))


def _layer_call_format(decoder, layers_name):
    """'tuple': hidden = layer(...)[0] (Unsloth fast forwards, transformers 4.x); 'tensor': hidden = layer(...) (5.x)"""
    try:
        source = _layer_loop_source(decoder, layers_name)
        tree = ast.parse(source)
    except (OSError, TypeError, SyntaxError) as exc:
        raise ValueError(
            f"Unsloth: pipeline parallelism cannot read the {type(decoder).__name__} forward ({exc})."
        ) from None
    formats = set()
    for loop in ast.walk(tree):
        if not isinstance(loop, ast.For) or f"self.{layers_name}" not in ast.unparse(loop.iter):
            continue
        target = loop.target
        if isinstance(target, ast.Tuple) and target.elts:
            target = target.elts[-1]
        if not isinstance(target, ast.Name):
            continue
        var = target.id
        body = ast.Module(body = loop.body, type_ignores = [])
        text = ast.unparse(body)
        for node in ast.walk(body):
            if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
                continue
            call = node.value
            if not (isinstance(call.func, ast.Name) and call.func.id == var):
                continue
            if len(node.targets) != 1:
                continue
            target = node.targets[0]
            if isinstance(target, ast.Tuple) and len(target.elts) > 1:
                # `h, pre_mix = layer(h, pre_mix, ...)`: the layer returns every tensor it is handed
                names = [e.id if isinstance(e, ast.Name) else None for e in target.elts]
                given = [a.id if isinstance(a, ast.Name) else None for a in call.args[: len(names)]]
                if None not in names and names == given:
                    formats.add(f"carry:{len(names)}")
                continue
            if not isinstance(target, ast.Name):
                continue
            out = target.id
            first = call.args[0] if call.args else None
            if isinstance(first, ast.Name) and first.id == out:
                formats.add("tensor")
            elif f"{out}[0]" in text:
                formats.add("tuple")
            elif isinstance(first, ast.Name) and f"{first.id} = {out}" in text.splitlines():
                formats.add("tensor")  # `out = layer(hidden, ...); hidden = out` (Qwen3-VL)
        # A layer handed to a checkpoint function would run the pass-through inside the checkpoint.
        for node in ast.walk(body):
            if (
                isinstance(node, ast.Call)
                and any(var in ast.unparse(a) for a in node.args)
                and "checkpoint" in ast.unparse(node.func).lower()
            ):
                if (
                    "GradientCheckpointingLayer" not in text
                    and "ActivationCheckpointingLayer" not in text
                ):
                    formats.add("checkpointed")
    if "checkpointed" in formats:
        if getattr(decoder, "gradient_checkpointing", False):
            raise ValueError(
                f"Unsloth: the {type(decoder).__name__} forward wraps every layer in a checkpoint call; "
                "pipeline parallelism v1 needs per-layer checkpointing (GradientCheckpointingLayer)."
            )
        formats.discard("checkpointed")
    if len(formats) != 1:
        raise ValueError(
            f"Unsloth: pipeline parallelism cannot tell how {type(decoder).__name__}.forward calls its "
            f"{layers_name} (found {sorted(formats) or 'no layer call'})."
        )
    return formats.pop()


def _weight_elements(p, owner = None):
    # Logical elements, not storage: bitsandbytes 4-bit, packed expert stacks and GGUF blocks hold fewer.
    shape = getattr(getattr(p, "quant_state", None), "shape", None)
    if shape is None:
        shape = getattr(p, "_original_shape", None)
    if (
        shape is None
        and getattr(type(owner), "_unsloth_gguf_packed_linear", False)
        and owner._parameters.get("weight_packed") is p
    ):
        shape = owner.shape
    if (
        shape is None
        and p.dtype == torch.uint8
        and isinstance(getattr(owner, "ggml_type", None), int)
        and owner._parameters.get("weight") is p
    ):
        # transformers' GgufLinear / GgufEmbedding store packed uint8, so count the logical elements instead.
        if isinstance(getattr(owner, "in_features", None), int):
            shape = (owner.out_features, owner.in_features)
        elif isinstance(getattr(owner, "num_embeddings", None), int):
            shape = (owner.num_embeddings, owner.embedding_dim)
    if shape is not None:
        return int(math.prod(shape))
    return p.numel()


def _layer_cost(layer):
    total, seen = 0, set()
    for module_name, module in layer.named_modules():
        for name, p in module._parameters.items():
            if p is None or id(p) in seen or "lora_" in f"{module_name}.{name}":
                continue
            seen.add(id(p))
            total += _weight_elements(p, module)
    return max(total, 1)


def split_layers(
    costs,
    num_stages,
    last_extra = 0.0,
    first_extra = 0.0,
    cut_points = None,
):
    """Contiguous [start, end) ranges minimizing the largest stage cost; later stages start at `cut_points` if given."""
    n = len(costs)
    allowed = None if cut_points is None else set(cut_points)
    if num_stages < 1 or num_stages > n:
        raise ValueError(
            f"Unsloth: cannot split {n} decoder layers into {num_stages} pipeline stages (at least one "
            "layer per stage)."
        )
    prefix = [0.0]
    for c in costs:
        prefix.append(prefix[-1] + float(c))

    def cost(i, j, k):
        c = prefix[j] - prefix[i]
        if k == 0:
            c += first_extra
        if k == num_stages - 1:
            c += last_extra
        return c

    inf = float("inf")
    # best[k][j]: smallest max cost of stages 0..k covering layers [0, j)
    best = [[inf] * (n + 1) for _ in range(num_stages)]
    cut = [[0] * (n + 1) for _ in range(num_stages)]
    for j in range(1, n + 1):
        best[0][j] = cost(0, j, 0)
    for k in range(1, num_stages):
        for j in range(k + 1, n + 1):
            for i in range(k, j):
                if allowed is not None and i not in allowed:
                    continue
                value = max(best[k - 1][i], cost(i, j, k))
                if value < best[k][j] - 1e-9:
                    best[k][j], cut[k][j] = value, i
    if best[num_stages - 1][n] == inf:
        raise ValueError(
            f"Unsloth: cannot split {n} decoder layers into {num_stages} pipeline stages starting only at the "
            f"model's safe cut points {sorted(allowed)} (layers sharing per-forward state stay on one stage). "
            "Use fewer stages."
        )
    bounds, j = [], n
    for k in range(num_stages - 1, 0, -1):
        i = cut[k][j]
        bounds.append((i, j))
        j = i
    bounds.append((0, j))
    return bounds[::-1]


def derive_pp_split(
    model,
    num_stages,
    config: Optional[PPConfig] = None,
):
    """[(start, end)] decoder layer ranges per stage (dry run: no change to the model)."""
    config = config or PPConfig()
    parts = _find_parts(model)
    n = len(parts.layers)
    if config.layers_per_stage is not None:
        sizes = [int(s) for s in config.layers_per_stage]
        if len(sizes) != num_stages or sum(sizes) != n or min(sizes) < 1:
            raise ValueError(
                f"Unsloth: layers_per_stage {sizes} must give {num_stages} stages >= 1 layer summing to {n}."
            )
        bounds, start = [], 0
        for s in sizes:
            bounds.append((start, start + s))
            start += s
        cuts = _cut_points(parts)
        bad = [b for b, _ in bounds[1:] if cuts is not None and b not in cuts]
        if bad:
            raise ValueError(
                f"Unsloth: layers_per_stage {sizes} starts stages at layers {bad}, which are not safe cut points of "
                f"{type(parts.inner).__name__} ({cuts}): layers there read per-forward state of an earlier layer."
            )
        return bounds
    costs = [_layer_cost(layer) for layer in parts.layers]
    if getattr(parts.lm_head, "_unsloth_packed_lm_head", False):
        head = parts.lm_head._parameters["weight_packed"]  # logical size, without decoding the head
    else:
        head = parts.lm_head.weight if hasattr(parts.lm_head, "weight") else None
    last_extra = float(config.lm_head_cost) * (
        _weight_elements(head, parts.lm_head) if head is not None else 0
    )
    return split_layers(costs, num_stages, last_extra = last_extra, cut_points = _cut_points(parts))


def _simple_attrs(module):
    out = {}
    for key, value in module.__dict__.items():
        if key.startswith("_") or key in ("training", "gradient_checkpointing"):
            continue
        if isinstance(value, _SIMPLE) or (
            isinstance(value, (tuple, list)) and all(isinstance(v, _SIMPLE) for v in value)
        ):
            out[key] = value
    return out


try:
    from transformers.modeling_layers import GradientCheckpointingLayer as _CheckpointLayer
except (
    Exception
):  # transformers without GradientCheckpointingLayer: forwards checkpoint by isinstance
    _CheckpointLayer = nn.Module


class _PPPassThrough(_CheckpointLayer):
    """Stand-in for another stage's decoder layer; never checkpointed, so its outputs stay in this stage's graph."""

    gradient_checkpointing = property(lambda self: False, lambda self, value: None)
    # Read by _frozen_prefix: previous-stage hidden states carry gradient; never detach them.
    _unsloth_pipeline_stand_in = True

    def __init__(self, index, ctx, source):
        nn.Module.__init__(self)
        for key, value in _simple_attrs(source).items():
            self.__dict__[key] = value
        for sub in ("self_attn", "attention", "attn", "mlp"):
            child = source._modules.get(sub)
            if child is not None:
                self.__dict__[sub] = types.SimpleNamespace(**_simple_attrs(child))
        self.__dict__["_pp_index"] = index
        self.__dict__["_pp_ctx"] = ctx
        self.__dict__["_unsloth_skip_checkpoint"] = True

    def forward(self, *args, **kwargs):
        return self._pp_ctx.pass_through(self._pp_index, args, kwargs)

    def extra_repr(self):
        return f"index={self._pp_index}, owned by another pipeline stage"


class _PPTowerStub(nn.Module):
    def __init__(self, name, source):
        super().__init__()
        for key, value in _simple_attrs(source).items():
            self.__dict__[key] = value
        self.__dict__["_pp_tower"] = name

    def forward(self, *args, **kwargs):
        raise RuntimeError(
            f"Unsloth: {self._pp_tower} is kept out of this pipeline parallel model (text-only training, "
            "PPConfig(text_only = True)); a batch with images / audio cannot be trained under pipeline "
            "parallelism. Use native FSDP2 (UNSLOTH_FSDP2=1) for multimodal training."
        )

    def extra_repr(self):
        return f"{self._pp_tower}, kept out of the pipeline (text-only training)"


def _refuse_media_inputs(kwargs, what):
    media = sorted(k for k in kwargs if k in _MEDIA_INPUT_KEYS and kwargs[k] is not None)
    if media:
        raise ValueError(
            f"Unsloth: PipelineParallel.{what} got {media}: pipeline parallelism trains multimodal checkpoints on "
            "text only (their vision / audio towers are not in the pipeline), so this batch cannot be trained "
            "here and is not dropped. Use native FSDP2 (UNSLOTH_FSDP2=1) for multimodal training."
        )


def _tower_adapter_state(model, parts):
    """{adapter: {saved key: live parameter}} of the towers' PEFT entries (never trained under text-only)."""
    adapters = list(getattr(model, "peft_config", {}) or {})
    if not adapters or not parts.towers:
        return None
    from peft import get_peft_model_state_dict

    towers = [m for _, _, m in parts.towers]
    prefixes = tuple(
        name + "." for name, module in model.named_modules() if any(module is t for t in towers)
    )
    out = {}
    live = model.state_dict(keep_vars = True)
    for adapter in adapters:
        state = get_peft_model_state_dict(model, state_dict = live, adapter_name = adapter)
        out[adapter] = {k: v for k, v in state.items() if k.startswith(prefixes)}
    return out if any(out.values()) else None


def _tower_trainables(model, parts):
    """Call before the stubs replace the towers."""
    from .portable_resume import _trainables, _tree_keys

    inside = {id(p) for _, _, module in parts.towers for p in module.parameters()}
    names = [n for n, p in _trainables(model) if id(p) in inside]
    keys = _tree_keys(model) if names else {}
    return [(n, keys[n]) for n in names if n in keys]


class _PPLayerTableSlice(nn.Module):
    """This rank's embed_tokens_per_layer columns, others zero-filled; rows keep the table's own dtype."""

    def __init__(self, source, owned, layers, width):
        super().__init__()
        weight = source.weight
        index = torch.tensor(
            [i * width + j for i in owned for j in range(width)],
            dtype = torch.long,
            device = weight.device,
        )
        with torch.no_grad():
            self.weight = nn.Parameter(weight.index_select(1, index), requires_grad = False)
        scale = source._buffers.get("embed_scale")
        if scale is not None:
            self.register_buffer("embed_scale", scale.detach().clone(), persistent = False)
        self.padding_idx = getattr(source, "padding_idx", None)
        self.register_buffer(
            "_pp_owned",
            torch.tensor(owned, dtype = torch.long, device = weight.device),
            persistent = False,
        )
        self.__dict__["_pp_layers"] = (tuple(owned), layers, width)
        self.__dict__["_pp_out_dtype"] = _embedding_output_dtype(source)

    def forward(self, input_ids):
        owned, layers, width = self._pp_layers
        rows = torch.nn.functional.embedding(input_ids, self.weight, self.padding_idx)
        dtype = self.__dict__.get("_pp_out_dtype") or self.weight.dtype
        if rows.dtype != dtype:
            rows = rows.to(dtype)
        scale = self._buffers.get("embed_scale")
        if scale is not None:
            rows = rows * scale.to(dtype)
        out = rows.new_zeros((*input_ids.shape, layers, width))
        index = self._pp_owned
        if index.device != rows.device:
            index = index.to(rows.device)
        # In place: the table is frozen and `out` is fresh, so an out-of-place copy only adds a second slab.
        return out.index_copy_(-2, index, rows.view(*input_ids.shape, len(owned), width))

    def extra_repr(self):
        owned, layers, width = self._pp_layers
        return f"layers {list(owned)} of {layers}, {width} columns each"


def _ple_get(
    ctx,
    decoder,
    original,
    input_ids = None,
    inputs_embeds = None,
):
    if not ctx.active:
        return original(input_ids, inputs_embeds)
    if input_ids is None:
        raise RuntimeError(
            "Unsloth: pipeline parallelism looks up the per-layer inputs by token id; it was called without "
            "input_ids."
        )
    return decoder._modules[ctx.ple.table](input_ids)


def _ple_project(
    ctx,
    decoder,
    original,
    inputs_embeds,
    per_layer_inputs = None,
):
    if not ctx.active:
        return original(inputs_embeds, per_layer_inputs)
    layers, width = ctx.ple.layers, ctx.ple.width
    if ctx.is_first:
        projection = original(inputs_embeds, None)
    else:
        received = ctx.ple_input
        received = received.view(*received.shape[:2], layers - ctx.start, width)
        projection = torch.nn.functional.pad(received, (0, 0, ctx.start, 0))
    if not ctx.is_last:
        ctx.ple_output = projection[:, :, ctx.end :]
    if per_layer_inputs is None:
        return projection
    # No cast, as in the model: a float16 sum rounds every layer's input and distorts gradients.
    mixed = projection + per_layer_inputs
    scale = decoder.per_layer_input_scale
    if type(scale) in (int, float) and mixed.is_floating_point():
        # In place on the fresh sum only: `projection` itself is still sent unscaled.
        return mixed.mul_(scale)
    return mixed * scale


def _install_per_layer_inputs(pp_stage, parts, owned, kept):
    """The projection and its norm train on the first stage only."""
    ple, decoder, ctx = parts.ple, parts.decoder, pp_stage.ctx
    ctx.ple = ple
    table = decoder._modules[ple.table]
    stub = _PPLayerTableSlice(table, owned, ple.layers, ple.width)
    if kept is not None:
        kept.append((decoder, ple.table, table, stub))
    setattr(decoder, ple.table, stub)
    for name, fn in (
        ("get_per_layer_inputs", _ple_get),
        ("project_per_layer_inputs", _ple_project),
    ):
        decoder.__dict__[name] = functools.partial(fn, ctx, decoder, getattr(decoder, name))
    if pp_stage.is_first:
        return []
    foreign = [decoder._modules[ple.projection], decoder._modules[ple.norm]]
    for module in foreign:
        for p in module.parameters():
            p.requires_grad_(False)
    return foreign


def _placeholder(weight):
    """Same shape / dtype / device as `weight`, no storage (zero stride)."""
    return torch.zeros((), dtype = weight.dtype, device = weight.device).expand(weight.shape)


class _PPEmbeddingStub(nn.Module):
    """Input embedding on stages > 0: zeros in the real embedding's output dtype, which masks and rotary tables use."""

    def __init__(self, source):
        super().__init__()
        for key, value in _simple_attrs(source).items():
            self.__dict__[key] = value
        weight = source.weight
        self.__dict__["weight"] = _placeholder(weight)
        scale = getattr(source, "embed_scale", None)
        if scale is not None:
            self.__dict__["embed_scale"] = scale
        self.__dict__["_pp_width"] = weight.shape[-1]
        self.__dict__["_pp_out_dtype"] = _embedding_output_dtype(source)

    def forward(self, input_ids, *args, **kwargs):
        self.__dict__["_last_ids"] = input_ids  # pp_driver: a wrapper that embeds the tokens itself
        return torch.zeros(
            (*input_ids.shape, self._pp_width), dtype = self._pp_out_dtype, device = input_ids.device
        )


def _embedding_output_dtype(embedding):
    """What `embedding` returns for one token (a patched / scaled embedding may upcast), else its weight dtype."""
    weight = embedding.weight
    try:
        with torch.no_grad():
            out = embedding(torch.zeros((1, 1), dtype = torch.long, device = weight.device))
        if isinstance(out, torch.Tensor) and out.is_floating_point():
            return out.dtype
    except Exception:
        pass
    return weight.dtype


class _PPHeadStub(nn.Module):
    """lm_head on stages before the last; never called, those stages stop after their last layer."""

    def __init__(self, source):
        super().__init__()
        for key, value in _simple_attrs(source).items():
            self.__dict__[key] = value
        self.__dict__["weight"] = _placeholder(source.weight)

    def forward(self, *args, **kwargs):
        raise RuntimeError("Unsloth: lm_head lives on the last pipeline stage.")


class _StageContext:
    def __init__(
        self,
        start,
        end,
        is_first,
        is_last,
        tuple_format,
        carry = None,
    ):
        self.start, self.end = start, end
        self.is_first, self.is_last = is_first, is_last
        self.tuple_format = tuple_format
        self.carry = (
            carry  # [(trailing shape, dtype)] for layers carrying several tensors, else None
        )
        # carry_at(boundary): layout before a layer when it depends on the cut; None = carry.
        self.carry_at = None
        # (decoder, causal LM, sequence_segments or None) when the model has pipeline_stage_forward, else None.
        self.stage_forward = None
        self.active = False
        self.stage_input = None
        # Token count on ctx: non-tensor kwargs become split-backward inputs on torch < 2.13.
        self.num_items_in_batch = None
        # The fused CE saves its gradients at this GradScaler's scale, so float16 gradients do not underflow.
        self.loss_scaler = None
        # Router aux loss carry (_MoEAux), the running forward's router logits, per-micro-batch aux losses.
        self.moe = None
        self.router_logits = None
        self.aux_losses = []
        self.trainer_aux = None  # (coef, divisor): pp_env._trainer_router_aux
        # Real rows of the step's batch when the aux loss must cover the whole batch; None: per micro-batch.
        self.aux_batch_rows = None
        self.aux_replicas = 1
        self.shards = None
        self.carried_aux = None  # _CarriedRouterAux of the running step (more than one micro-batch)
        # Per-step request (None: config decides); pp_env._router_aux_request.
        self.output_router_logits = None
        self.uncarried_moe = None
        self.uncarried_schedule = (
            None  # an aux-off split on a schedule that does not carry the aux loss
        )
        self.ple = None
        self.ple_input = None
        self.ple_output = None
        self.wire_dtypes = None
        # pp_driver.generate: this stage's KV cache of the running micro-batch (_StagePast) and its new tokens.
        self.past = None
        self.past_seq = 0

    def layout(self, boundary):
        """The carried tensors' layout at the stage boundary before layer `boundary`."""
        return self.carry if self.carry_at is None else self.carry_at(boundary)

    def configure(self, start, end, is_first, is_last):
        """Several stages of one rank share this context; one runs at a time."""
        self.start, self.end = start, end
        self.is_first, self.is_last = is_first, is_last

    def pass_through(self, index, args, kwargs):
        if not self.active:
            raise RuntimeError(
                "Unsloth: this model is split for pipeline parallelism (apply_pipeline_parallel); "
                "train it with PipelineParallel.step, or save the adapter and use it on one GPU."
            )
        if index < self.start:
            hidden = self.stage_input
        elif self.carry is not None:
            n = len(self.carry)
            if len(args) < n:
                raise RuntimeError(
                    f"Unsloth: pipeline pass-through layer {index} expected its {n} carried tensors positionally."
                )
            hidden = tuple(args[:n])
            if not self.is_last:
                raise _StageOutput(hidden)
        else:
            hidden = args[0] if args else kwargs.get("hidden_states")
            if not self.is_last:
                raise _StageOutput(hidden)
        if self.carry is not None:
            return hidden if len(self.carry) > 1 else hidden[0]
        if self.past is not None:
            if self.past.fast:
                return hidden, self.past.stand_in(self.past_seq)
            self.past.advance(index, self.past_seq, hidden.device)
        return (hidden,) if self.tuple_format else hidden


_WIRE_DTYPE_KEYS = itertools.count()


class _WireDtypes:
    """Dtypes before the wire cast, published before send and read after receive so the next stage can cast back."""

    def __init__(self, group_ranks):
        import torch.distributed as dist

        key = next(_WIRE_DTYPE_KEYS)  # every rank applies the same pipelines in the same order
        prefix = f"unsloth_pp_wire/{'-'.join(map(str, group_ranks))}/{key}/"
        self.store = dist.PrefixStore(prefix, dist.distributed_c10d._get_default_store())
        self.published = set()
        self.received = {}

    @staticmethod
    def _key(boundary, mode):
        return f"{boundary}/{int(mode[0])}{int(mode[1])}"

    @torch.compiler.disable
    def publish(self, boundary, mode, dtypes):
        key = self._key(boundary, mode)
        if key not in self.published:
            self.store.set(key, ",".join(str(d).removeprefix("torch.") for d in dtypes))
            self.published.add(key)

    @torch.compiler.disable
    def fetch(self, boundary, mode):
        key = self._key(boundary, mode)
        dtypes = self.received.get(key)
        if dtypes is None:
            raw = self.store.get(key).decode()
            dtypes = self.received[key] = [getattr(torch, name) for name in raw.split(",")]
        return dtypes


# Last-stage loss: fused (chunked lm_head + CE; UNSLOTH_PP_FUSED_CE=0 disables), logits, or own forward.
PP_FUSED_CE_STATS = {"fused": 0, "logits": 0, "own": 0}


def _is_causal_lm_loss(fn):
    """Stock ForCausalLMLoss or unsloth_zoo's drop-in for it: shifted token CE, ignore_index -100."""
    return getattr(fn, "_unsloth_fused_loss", None) is not None or (
        getattr(fn, "__name__", None) == "ForCausalLMLoss"
        and str(getattr(fn, "__module__", "")).startswith("transformers.")
    )


def _fusable_head_weight(head, h):
    """lm_head's weight if the weight alone gives the logits (no bias, no live adapter), else None."""
    base = getattr(head, "base_layer", head)
    if type(base) is not nn.Linear or base.bias is not None:
        return None
    if getattr(head, "_unsloth_vocab_parallel", False) or getattr(
        base, "_unsloth_vocab_parallel", False
    ):
        return None  # a vocab-sharded head scores its own shard
    if base is not head:
        try:
            from .fused_label_smoothing import output_head_not_fusable
        except Exception:
            return None
        if output_head_not_fusable(head):
            return None
    weight = base.weight
    if type(weight) not in (torch.Tensor, nn.Parameter) or not weight.is_floating_point():
        return None
    if any(
        getattr(m, a, None) is not None
        for m in (head, base)
        for a in ("activation_fake_quantizer", "weight_fake_quantizer")
    ):
        return None
    if h.dtype != weight.dtype and not torch.is_autocast_enabled(h.device.type):
        return None  # lm_head(h) raises on the mismatch; keep that path's behaviour
    return weight


def _fused_stage_loss(
    inner,
    h,
    labels,
    num_items_in_batch,
    loss_scaler = None,
):
    """Fused CE: grads made in forward at loss_scaler's scale, divided out in backward; None if not applicable."""
    if os.environ.get("UNSLOTH_PP_FUSED_CE", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    head = getattr(inner, "lm_head", None)
    if head is None or not _is_causal_lm_loss(inner.loss_function):
        return None
    # A packed head is scored through lm_head_module, never decoded whole.
    packed = getattr(head, "_unsloth_packed_lm_head", False)
    weight = None if packed else _fusable_head_weight(head, h)
    if weight is None and not packed:
        return None
    try:
        from unsloth_zoo.fused_losses.cross_entropy_loss import unsloth_fused_ce_loss
    except Exception:
        return None
    scaling = None
    if loss_scaler is not None and torch.is_grad_enabled():
        scaling = float(loss_scaler.get_scale())
    PP_FUSED_CE_STATS["fused"] += 1
    return unsloth_fused_ce_loss(
        trainer = None,
        hidden_states = h,
        lm_head_weight = weight,
        lm_head_bias = None,
        labels = labels,
        mask = None,
        n_items = num_items_in_batch,
        scaling = scaling,
        target_gb = None,
        torch_compile = True,
        shift_labels = True,
        **({"lm_head_module": head} if packed else {}),
    )


def _requires_grad_output(module, args, output):
    if output.is_leaf and output.is_floating_point() and not output.is_inference():
        output.requires_grad_(True)


class _PPStageModule(nn.Module):
    """`swaps` [(container, key, stand-in)] replace this rank's modules of its other stages during the forward."""

    def __init__(
        self,
        model,
        ctx,
        dtype,
        hidden_size,
        stage = None,
    ):
        super().__init__()
        self.model = model
        self.__dict__["_pp_ctx"] = ctx
        self.__dict__["_pp_dtype"] = dtype
        self.__dict__["_pp_hidden"] = hidden_size
        self.__dict__["_pp_warned"] = False
        self.__dict__["_pp_stage"] = stage

    def forward(self, x, *carry, **kwargs):
        stage = self._pp_stage
        if stage is None:
            return self._stage_forward(x, *carry, **kwargs)
        start, end, is_first, is_last, swaps = stage
        self._pp_ctx.configure(start, end, is_first, is_last)
        originals = [(container, key, container._modules[key]) for container, key, _ in swaps]
        for container, key, stand_in in swaps:
            container._modules[key] = stand_in
        try:
            return self._stage_forward(x, *carry, **kwargs)
        finally:
            for container, key, original in originals:
                container._modules[key] = original

    def _model_stage_forward(self, input_ids, kwargs):
        """Runs this stage's layers through the model's own pipeline_stage_forward (DeepSeek-V4.1)."""
        ctx = self._pp_ctx
        decoder, inner, segments = ctx.stage_forward
        mask = kwargs.get("attention_mask")
        positions = kwargs.get("position_ids")
        if (
            positions is not None
            if segments is None
            # ordinary 0, 1, 2, ... positions give None; packed / left-padded rows are segmented
            else segments(positions, mask, *input_ids.shape[:2]) is not None
        ):
            raise ValueError(
                f"Unsloth: pipeline parallelism over {type(inner).__name__} takes one right-padded sequence per row; "
                "packed or left-padded rows are not supported yet."
            )
        h, pre_mix = (None, None) if ctx.is_first else ctx.stage_input
        h, pre_mix, _ = decoder.pipeline_stage_forward(
            ctx.start,
            ctx.end,
            hidden_states = h,
            pre_mix = pre_mix,
            input_ids = input_ids,
            attention_mask = mask,
        )
        if not ctx.is_last:
            return self._wire((h, pre_mix))
        labels = kwargs.get("labels")
        if labels is None:
            raise RuntimeError("Unsloth: the last pipeline stage needs labels to return a loss.")
        loss = _fused_stage_loss(
            inner, h, labels, ctx.num_items_in_batch, getattr(ctx, "loss_scaler", None)
        )
        if loss is not None:
            return loss
        PP_FUSED_CE_STATS["logits"] += 1
        extra = (
            {} if ctx.num_items_in_batch is None else {"num_items_in_batch": ctx.num_items_in_batch}
        )
        return inner.loss_function(
            logits = inner.lm_head(h), labels = labels, vocab_size = inner.vocab_size, **extra
        )

    def _mode(self):
        return (self.model.training, torch.is_grad_enabled())

    def _publish(self, tensors):
        wire = self._pp_ctx.wire_dtypes
        if wire is not None:
            wire.publish(self._pp_ctx.end, self._mode(), [t.dtype for t in tensors])

    def _restore(self, tensors):
        wire = self._pp_ctx.wire_dtypes
        if wire is None:
            return tensors
        dtypes = wire.fetch(self._pp_ctx.start, self._mode())
        return tuple(t if t.dtype == d else t.to(d) for t, d in zip(tensors, dtypes)) + tuple(
            tensors[len(dtypes) :]
        )

    def _wire(self, tensors):
        """The carried tensors as sent: [micro-batch, seq, prod(trailing shape)], in their declared dtypes."""
        ctx = self._pp_ctx
        self._publish(tensors)
        out = []
        carry_at = getattr(ctx, "carry_at", None)
        layout = ctx.carry if carry_at is None else carry_at(ctx.end)
        for t, (shape, dtype) in zip(tensors, layout):
            if tuple(t.shape[2:]) != tuple(shape):
                raise RuntimeError(
                    f"Unsloth: pipeline stage carried a tensor of shape {tuple(t.shape)}, expected "
                    f"[micro-batch, seq, *{tuple(shape)}]."
                )
            want = dtype or self._pp_dtype
            if t.dtype != want:
                if dtype is None and not self._pp_warned and ctx.wire_dtypes is None:
                    self.__dict__["_pp_warned"] = True
                    warnings.warn(
                        f"Unsloth: pipeline stage hidden states are {t.dtype}, sent as {want} "
                        "(PPConfig.activation_dtype).",
                        stacklevel = 3,
                    )
                t = t.to(want)
            if t.dim() != 3:
                # Outputs must not be views: split-backward schedules detach them in place.
                t = t.flatten(2).clone()
            elif torch.compiler.is_compiling() or t._is_view():
                t = t.clone()  # compiled: always (Dynamo cannot trace _is_view, a bool)
            out.append(t)
        return tuple(out)

    def _ple_wire(self, hidden):
        ctx = self._pp_ctx
        out = ctx.ple_output
        if out is None:
            raise RuntimeError(
                "Unsloth: this pipeline stage did not compute its per-layer inputs (project_per_layer_inputs)."
            )
        out = out.reshape(*out.shape[:2], -1).to(self._pp_dtype)
        if not out.requires_grad and torch.is_grad_enabled():
            # Frozen projection: a leaf so the next stage's gradient has somewhere to go.
            return out.detach().clone().requires_grad_()
        # Split-backward schedules detach stage outputs in place: no views.
        if out._is_view() or not out.is_contiguous():
            out = out.clone(memory_format = torch.contiguous_format)
        return out

    def _hand_over(self, hidden):
        """The tensors this stage sends for its last layer's hidden states (one carried stream)."""
        ctx = self._pp_ctx
        if hidden.shape[-1] != self._pp_hidden or hidden.dim() != 3:
            raise RuntimeError(
                f"Unsloth: pipeline stage output has shape {tuple(hidden.shape)}, expected "
                f"[micro-batch, seq, {self._pp_hidden}]."
            ) from None
        if ctx.wire_dtypes is not None:
            self._publish(
                (hidden,) if ctx.ple is None or ctx.ple_output is None else (hidden, ctx.ple_output)
            )
        if hidden.dtype != self._pp_dtype:
            if not self._pp_warned and ctx.wire_dtypes is None:
                self.__dict__["_pp_warned"] = True
                warnings.warn(
                    f"Unsloth: pipeline stage hidden states are {hidden.dtype}, sent as "
                    f"{self._pp_dtype} (PPConfig.activation_dtype).",
                    stacklevel = 3,
                )
            hidden = hidden.to(self._pp_dtype)
        return (hidden,) if ctx.ple is None else (hidden, self._ple_wire(hidden))

    def _take_over(self, received):
        """Sets the stage's input from the tensors the previous stage sent."""
        ctx = self._pp_ctx
        received = self._restore(received)
        if ctx.carry is not None:
            ctx.stage_input = tuple(
                w.view(*w.shape[:2], *shape)
                for w, (shape, _) in zip(received, ctx.layout(ctx.start))
            )
        elif ctx.ple is not None:
            ctx.stage_input, ctx.ple_input = received
        else:
            (ctx.stage_input,) = received

    def decoder_forward(
        self,
        forward,
        decoder,
        received,
        kwargs,
        embeds = False,
        past = None,
        routers = None,
    ):
        """Returns the tensors for the next stage, or the decoder's output on the last stage."""
        ctx = self._pp_ctx
        kwargs = dict(kwargs, use_cache = past is not None, return_dict = True)
        kwargs.update(output_attentions = False, output_hidden_states = False)
        ids = kwargs["input_ids"]
        hook = None
        if (
            received is None
            and torch.is_grad_enabled()
            and getattr(decoder, "gradient_checkpointing", False)
        ):
            # Reentrant checkpointing needs an input that requires grad; transformers 4.x may drop its own hook here.
            hook = decoder.get_input_embeddings().register_forward_hook(_requires_grad_output)
        try:
            if received is not None:
                self._take_over(received)
            if embeds and ctx.ple is not None:
                kwargs["per_layer_inputs"] = decoder.get_per_layer_inputs(ids, None)
            if embeds:
                kwargs["inputs_embeds"] = decoder.get_input_embeddings()(kwargs.pop("input_ids"))
            if past is not None:
                kwargs["past_key_values"] = past.argument()
                ctx.past, ctx.past_seq = past, ids.shape[1]
            ctx.active = True
            ctx.router_logits = routers
            out = forward(**kwargs)
        except _StageOutput as stop:
            hidden = stop.args[0]
            return self._wire(hidden) if ctx.carry is not None else self._hand_over(hidden)
        finally:
            ctx.active = False
            ctx.past = ctx.router_logits = None
            decoder.__dict__.pop("_unsloth_stage_past", None)
            if hook is not None:
                hook.remove()
            ctx.stage_input = ctx.ple_input = ctx.ple_output = None
        if not ctx.is_last:
            raise RuntimeError(
                "Unsloth: a pipeline stage finished its forward without reaching its boundary."
            )
        return out

    def _router_statistics(self, captured, carry, attention_mask, device):
        """This stage's load-balancing statistics plus the received `carry`, or None when the aux loss is off."""
        ctx = self._pp_ctx
        moe = ctx.moe
        if not _router_aux_requested(ctx, moe.config):
            return None
        if torch.is_grad_enabled():  # checkpointing can be turned on after the split
            _refuse_aux_with_reentrant_checkpointing(self, moe.config, on = True)
        expected = sum(moe.routers.get(i, 0) for i in range(ctx.start, ctx.end))
        if len(captured) != expected:
            raise RuntimeError(
                f"Unsloth: pipeline stage layers [{ctx.start}, {ctx.end}) ran {len(captured)} "
                f"{moe.router_class.__name__} routers, expected {expected}: the router auxiliary loss "
                "would miss some of them (a forward that bypasses the router module)."
            )
        stats = _router_statistics(captured, moe.num_experts, moe.top_k, attention_mask)
        if stats.device != device:
            stats = stats.to(device)
        return stats + carry[0] if carry else stats

    def _carried_router_aux(self, loss, stats, kwargs):
        """Records this micro-batch's statistics and adds a zero-valued term carrying the whole-batch gradient."""
        ctx = self._pp_ctx
        moe, carried = ctx.moe, ctx.carried_aux
        index = carried.seen
        carried.seen += 1
        if index >= carried.real:
            # A filler micro-batch adds no loss, but its received carry must stay in the graph.
            return loss + 0 * stats.sum().to(loss.device)
        if ctx.trainer_aux is not None:
            # TRL's compute_loss adds coef x aux / divisor once per batch.
            coef, divisor = ctx.trainer_aux
            weight, additive = coef / divisor / ctx.aux_replicas, False
        else:
            # The token share is linear in tokens, so micro-batch weights add up; without a share the coefficient counts once.
            one = torch.ones((), device = loss.device, dtype = torch.float32)
            share = _forward_aux_weighting(moe.owner, one, kwargs, ctx.num_items_in_batch)
            additive = share is not one
            weight = _router_aux_coef(moe) * (
                share.detach().float() if additive else 1.0 / ctx.aux_replicas
            )
        carried.additive = additive
        carried.stats.append(stats.detach())
        carried.weights.append(weight)
        return loss + _CarriedRouterAuxTerm.apply(stats, carried, loss.dtype).to(loss.device)

    def _stage_forward(self, x, *carry, **kwargs):
        ctx = self._pp_ctx
        moe = ctx.moe
        # Later stages get real input_ids (stub ignores them), so model code matches one GPU.
        ids = kwargs.pop(_STAGE_IDS, None)
        real_tokens = kwargs.pop(_REAL_TOKENS, None)
        if ctx.is_first:
            input_ids = x
        else:
            input_ids = (
                ids
                if ids is not None
                else torch.zeros(x.shape[:2], dtype = torch.long, device = x.device)
            )
            if ctx.carry is not None:
                n = len(ctx.carry)
                wires, carry = self._restore((x, *carry[: n - 1])), carry[n - 1 :]
                ctx.stage_input = tuple(
                    w.view(*w.shape[:2], *shape)
                    for w, (shape, _) in zip(wires, ctx.layout(ctx.start))
                )
            elif ctx.ple is not None:
                (ctx.stage_input, ctx.ple_input), carry = self._restore((x, carry[0])), carry[1:]
            else:
                (ctx.stage_input,) = self._restore((x,))
        ctx.active = True
        captured = None
        try:
            # Pass-through layers return hidden states only: no per-layer attentions / hidden states.
            kwargs.update(output_attentions = False, output_hidden_states = False)
            if ctx.num_items_in_batch is not None:
                kwargs["num_items_in_batch"] = ctx.num_items_in_batch
            if moe is not None:
                # Aux loss would cover only last-stage routers; formed here from all stages.
                kwargs["output_router_logits"] = False
                ctx.router_logits = []
            else:
                _refuse_uncarried_router_aux(ctx, kwargs)
            if ctx.stage_forward is not None:
                return self._model_stage_forward(input_ids, kwargs)
            out = self.model(input_ids = input_ids, use_cache = False, **kwargs)
        except _StageOutput as stop:
            hidden = stop.args[0]
            if ctx.carry is not None:
                outs = self._wire(hidden)
                if moe is None:
                    return outs
                stats = self._router_statistics(
                    ctx.router_logits,
                    carry,
                    kwargs.get("attention_mask") if real_tokens is None else real_tokens,
                    outs[0].device,
                )
                if stats is None:
                    stats = (
                        carry[0].to(outs[0].device) * 0
                        if carry
                        else torch.zeros(
                            2 * moe.num_experts + 1, dtype = torch.float32, device = outs[0].device
                        )
                    )
                return (*outs, stats)
            sent = self._hand_over(hidden)
            if moe is None:
                return sent if len(sent) > 1 else sent[0]
            device = sent[0].device
            stats = self._router_statistics(
                ctx.router_logits,
                carry,
                kwargs.get("attention_mask") if real_tokens is None else real_tokens,
                device,
            )
            if stats is None:
                if carry:
                    # torch 2.10/2.11 pipelining needs a grad per received input; zero here.
                    stats = carry[0].to(device) * 0
                else:
                    stats = torch.zeros(2 * moe.num_experts + 1, dtype = torch.float32, device = device)
            return (*sent, stats)
        finally:
            ctx.active = False
            ctx.stage_input = None
            ctx.ple_input = ctx.ple_output = None
            captured, ctx.router_logits = ctx.router_logits, None
        if not ctx.is_last:
            raise RuntimeError(
                "Unsloth: a pipeline stage finished its forward without reaching its boundary."
            )
        loss = getattr(out, "loss", None)
        if loss is None and isinstance(out, (tuple, list)):
            loss = out[0]
        if not isinstance(loss, torch.Tensor) or loss.dim() != 0:
            raise RuntimeError("Unsloth: the last pipeline stage needs labels to return a loss.")
        masked = _unwrap(self.model).__dict__.get(_MEAN_LOSS)
        if masked is not None and ctx.num_items_in_batch is not None:
            loss = _token_share_of_mean_loss(out, loss, kwargs, ctx.num_items_in_batch, masked)
        if moe is not None:
            stats = self._router_statistics(
                captured,
                carry,
                kwargs.get("attention_mask") if real_tokens is None else real_tokens,
                loss.device,
            )
            if stats is not None and ctx.carried_aux is not None:
                loss = self._carried_router_aux(loss, stats, kwargs)
            elif stats is not None:
                # transformers' CausalLM forward: loss += router_aux_loss_coef * load_balancing_loss.
                if ctx.shards is not None:
                    from ..context_parallel import _SumOverGroup
                    stats = _SumOverGroup.apply(stats, ctx.shards)
                aux = _load_balancing_from_statistics(stats, moe.num_experts)
                ctx.aux_losses.append(aux.detach())
                if ctx.trainer_aux is not None:
                    coef, divisor = ctx.trainer_aux
                    loss = loss + coef * aux.to(loss.device) / divisor / ctx.aux_replicas
                else:
                    term = _router_aux_coef(moe) * aux.to(loss.device)
                    weighted = _forward_aux_weighting(
                        moe.owner, term, kwargs, ctx.num_items_in_batch
                    )
                    # A token share already counts the replicas' tokens; the plain coefficient does not.
                    loss = loss + (weighted / ctx.aux_replicas if weighted is term else weighted)
            elif carry:
                # Auxiliary loss off: a zero term keeps the received carry in the graph.
                loss = loss + 0 * carry[0].sum().to(loss.device)
        return loss


def _gradient_checkpointing_on(model):
    from unsloth.models._gc_config_default import (
        is_activation_checkpointing as _is_activation_checkpointing,
    )
    return any(
        getattr(m, "gradient_checkpointing", False) is True for m in model.modules()
    ) or bool(_is_activation_checkpointing(_unwrap(model)))


def _zoo_slot_lease_present():
    """Without unsloth_zoo PR #2071's slot leases, smart checkpointing under 1F1B overwrites offloaded activations."""
    module = sys.modules.get("unsloth_zoo.gradient_checkpointing")
    if module is None:
        return None  # smart gradient checkpointing not loaded
    return hasattr(module, "_CpuSlotLease")


def _check_torch_pipelining():
    """Probe signatures before the split: older torch fails only after this rank's stage was cut out."""
    try:
        from torch.distributed.pipelining import Schedule1F1B, ScheduleGPipe
    except ImportError as e:
        raise RuntimeError(
            f"Unsloth: pipeline parallelism needs torch.distributed.pipelining (torch >= 2.10); "
            f"torch {torch.__version__} has none ({e})."
        ) from None
    for cls in (ScheduleGPipe, Schedule1F1B):
        init = inspect.signature(cls.__init__).parameters
        step = inspect.signature(cls.step).parameters
        if "scale_grads" not in init or "return_outputs" not in step:
            raise RuntimeError(
                f"Unsloth: pipeline parallelism needs torch >= 2.10 (Schedule scale_grads and "
                f"step(return_outputs)); torch {torch.__version__} lacks them. The model was not modified."
            )


_REENTRANT_ROUTER_AUX = (
    "Unsloth: pipeline parallelism carries the router auxiliary loss only without gradient checkpointing or "
    "with torch's non-reentrant one: reentrant checkpointing would drop its gradient. Leave use_reentrant = True "
    "out of gradient_checkpointing_kwargs. If it still stops (Transformers 4 or TRL below 1), load the model and add "
    "LoRA with use_gradient_checkpointing = False. Or train without the auxiliary loss (router_aux_loss_coef = 0.0 "
    "in SFTConfig, or config.output_router_logits = False)."
)


def _refuse_aux_with_reentrant_checkpointing(
    model,
    config,
    on = None,
):
    """Reentrant checkpointing runs the first layer under no_grad; aux loss gets no gradient."""
    if not (getattr(config, "output_router_logits", False) if on is None else on):
        return
    if non_reentrant_checkpointing_only(model) is False:
        raise ValueError(_REENTRANT_ROUTER_AUX)


def _check_schedule(model, spec, props):
    if (
        props["interleaved"]
        and _gradient_checkpointing_on(model)
        and _zoo_slot_lease_present() is False
    ):
        raise ValueError(
            f"Unsloth: the {spec.name} pipeline schedule interleaves forwards and backwards, which this "
            "unsloth_zoo's smart gradient checkpointing does not support (offloaded activations of a pending "
            "micro-batch would be overwritten). Use schedule = 'gpipe' (or 'loopedbfs'), or update unsloth_zoo "
            "(host slot leases, unsloth-zoo PR #2071)."
        )
    fused = single_backward_kernels(model) if props["split_backward"] else []
    if fused:
        raise ValueError(
            f"Unsloth: the {spec.name} pipeline schedule splits each backward into an input and a weight pass, "
            f"which runs the backward of Unsloth's fused LoRA kernels ({', '.join(fused)}) twice; they can run it "
            "once. Use schedule = 'interleaved1f1b' (or 'loopedbfs'), or load the model without the fused LoRA "
            "path."
        )
    if props["split_backward"] and not split_backward_keeps_function_nodes():
        compiled = compiled_blocks(model)
        if compiled:
            shown = ", ".join(compiled[:3]) + (
                f" and {len(compiled) - 3} more" if len(compiled) > 3 else ""
            )
            raise ValueError(
                f"Unsloth: the {spec.name} pipeline schedule splits each backward into an input and a weight "
                f"pass, which torch {torch.__version__} cannot run over torch.compile'd blocks ({shown}): its "
                "weight pass reads _input_metadata of the compiled (AOTAutograd) backward nodes after their graph "
                "root is released, which needs torch >= 2.13. Use schedule = 'interleaved1f1b' (or 'loopedbfs', "
                "a non zero-bubble schedule), disable the compiled blocks (UNSLOTH_BLOCK_COMPILE=0, UNSLOTH_COMPILE_DISABLE=1, no "
                "module.compile()), or upgrade torch. The model was not modified."
            )
    if props["split_backward"] and non_reentrant_checkpointing_only(model) is False:
        raise ValueError(
            f"Unsloth: the {spec.name} pipeline schedule splits each backward into an input and a weight pass "
            "(torch.autograd.grad), which reentrant gradient checkpointing (transformers' default, Unsloth "
            "smart checkpointing) cannot run. Turn gradient checkpointing off, use torch's non-reentrant "
            "checkpointing (gradient_checkpointing_kwargs = {'use_reentrant': False}), or use "
            "schedule = 'interleaved1f1b'."
        )


def _refuse_generate(*args, **kwargs):
    raise RuntimeError(
        "Unsloth: generation is not supported on a pipeline parallel model in v1; save the adapter "
        "(PipelineParallel.save_adapter) and generate on one GPU."
    )


def _refuse_peft_unload(level, name):
    """Each rank holds only its stage's LoRA, so PEFT's merge / unload is refused unless _ACTIVE."""

    def refused(*args, **kwargs):
        from . import tp_replica
        if tp_replica._ACTIVE:
            if hasattr(type(level), name):
                return getattr(type(level), name)(level, *args, **kwargs)
            # getattr(level, name) would find this override again: resolve via the class __getattr__.
            return type(level).__getattr__(level, name)(*args, **kwargs)
        raise RuntimeError(
            f"Unsloth: `{name}()` is not supported on a pipeline parallel model: each rank holds only its own "
            "stage's trained LoRA weights, so the other stages would keep untrained adapters (or be missing). "
            "Save a merged model with `model.save_pretrained_merged(...)` (or push_to_hub_merged), called on "
            "every rank, which gathers every stage first, then load it on one GPU; or generate with "
            "`model.generate(...)` on the pipeline parallel model directly."
        )

    refused._unsloth_pp_refuses_unload = True
    return refused


def _batch_kwargs(kwargs, bsz, device, what):
    """Size-1 batch dims (broadcast position_ids) are expanded so they split per micro-batch."""
    out = {}
    for key, value in kwargs.items():
        if isinstance(value, torch.Tensor):
            if value.dim() == 0 or value.shape[0] not in (1, bsz):
                raise ValueError(
                    f"Unsloth: PipelineParallel.{what} {key} must have the batch dimension first "
                    f"({bsz} or 1), got {tuple(value.shape)}."
                )
            if value.shape[0] == 1 and bsz > 1:
                value = value.expand(bsz, *value.shape[1:])
            value = value.to(device)
        out[key] = value
    return out


def _restore_grads(kept):
    for p, grad in kept:
        p.grad = grad if p.grad is None else p.grad + grad


_GATHER_BYTES = 32 * 2**20


class _LoraNotSaved(RuntimeError):
    """Raised by every stage of a pp group at once, with no collective left open."""


def _gloo_opens():
    """Voted on before new_group: one stage without gloo would leave the others waiting in it."""
    import torch.distributed as dist

    if os.environ.get("UNSLOTH_PP_SAVE_THROUGH_RAM", "1").strip() == "0":
        return False
    try:
        for name in os.environ.get("GLOO_SOCKET_IFNAME", "").split(","):
            if name:
                dist.ProcessGroupGloo.create_device(interface = name)
            else:
                dist.ProcessGroupGloo.create_default_device()
        return True
    except Exception:
        return False


class PipelineParallel:
    """This rank's pipeline stage of a model split by apply_pipeline_parallel."""

    def __init__(
        self,
        model,
        mesh,
        parts,
        bounds,
        n_microbatches,
        schedule,
        config,
        tuple_format,
        dtype,
        stages_per_rank = 1,
        carry = None,
        carry_at = None,
    ):
        import torch.distributed as dist

        self.model = model
        self.mesh = mesh
        self.group = mesh.get_group()
        self.num_stages = mesh.size()  # pp ranks
        self.stage_index = (
            mesh.get_local_rank()
        )  # this rank's pp index (its stage with one stage per rank)
        self.bounds = bounds  # [start, end) decoder layers of every stage (pp x stages_per_rank)
        self.spec = schedule_spec(schedule)
        # A split (zero bubble) backward: each step runs with donated buffers off (split_backward_scope).
        self.split_backward = False
        self.stages_per_rank = int(stages_per_rank)
        self.total_stages = self.num_stages * self.stages_per_rank
        if len(bounds) != self.total_stages:
            raise ValueError(
                f"Unsloth: {len(bounds)} layer ranges for {self.total_stages} pipeline stages."
            )
        self.local_stages = stage_indices(
            self.spec, self.stage_index, self.num_stages, self.stages_per_rank
        )
        self.start, self.end = bounds[self.local_stages[0]]
        self.n_microbatches = n_microbatches
        self.schedule = self.spec.name
        # Steps (on the last stage) whose router aux loss was formed over the whole split batch.
        self.carried_router_aux_steps = 0
        self.schedule_auto = False  # pp_env: the default 1F1B (UNSLOTH_PP_SCHEDULE unset)
        self.config = config
        self.parts = parts
        self._foreign_prefixes = ()  # set by apply_pipeline_parallel
        self.activation_dtype = dtype
        self.carry = carry
        self.carry_at = carry_at
        self.ctx = _StageContext(
            self.start, self.end, self.is_first, self.is_last, tuple_format, carry = carry
        )
        self.ctx.carry_at = carry_at
        hidden = getattr(_text_config(model), "hidden_size", None) or parts.embed.weight.shape[-1]
        self.hidden_size = _stage_width(model, int(hidden))
        self.module = _PPStageModule(model, self.ctx, dtype, self.hidden_size)
        self.stage_modules = [self.module]  # one per local stage (set by apply_pipeline_parallel)
        self._global_ranks = [dist.get_global_rank(self.group, i) for i in range(self.num_stages)]
        last_owner = next(
            r
            for r in range(self.num_stages)
            if self.total_stages - 1
            in stage_indices(self.spec, r, self.num_stages, self.stages_per_rank)
        )
        self._last_global_rank = self._global_ranks[last_owner]
        self._shapes = collections.OrderedDict()
        self._scaler = None
        self._step_scaler = (
            None  # the enabled GradScaler of the last step (clip_grad_norm_ checks it)
        )
        self._mb_losses = []
        self._loss_multiplier = 1
        self.last_aux_loss = None  # mixture-of-experts models: the step's router auxiliary loss
        # {"memo_hits", "memo_misses"} of the last step's frozen lookup tables; None: no tables.
        self.last_table_memo = None
        self.dp_mesh = None  # set by shard_model (FSDP2 over the data parallel dimension)
        # DDP-style dp: the loss is normalised over all replicas' tokens; the caller averages gradients.
        self.ddp_mesh = None
        self.shared_experts = False
        self.cp = None
        self.sync_mesh = None
        self._kept = (
            None  # PPConfig.keep_replica: [(container, key, module, stub)] of the other stages
        )
        self.replica = (
            None  # pp_env: the whole model is in place (for_inference / generate / exports)
        )
        # Recorded on the whole model: a stage can be frozen while the others train.
        self.full_finetuning = not hasattr(model, "peft_config") and any(
            p.requires_grad for p in model.parameters()
        )
        self._unsplit = []
        self._file_tables = []
        self._tied_keys = ()
        self._tied_differ = False
        self._tied_grad_sent = False
        self._tower_adapter = None  # pp rank 0: the CPU copy save_adapter writes
        self._tower_live = None  # keep_replica: the kept towers' own parameters, on every rank
        self._tower_trainables = []
        self.owned_layers = None

    @property
    def tp_mesh(self):
        for level in _model_chain(self.model):
            mesh = level.__dict__.get("_unsloth_tp_mesh")
            if mesh is not None:
                return mesh
        return None

    @property
    def expert_parallel(self):
        ep_native = sys.modules.get(f"{__package__}.ep_native")
        if ep_native is None or not ep_native.is_expert_parallel(self.model):
            return 1
        return ep_native._mesh(self.model).size()

    @property
    def composed(self):
        """True when the stage spans more ranks than its pp group (dp and / or tp)."""
        import torch.distributed as dist
        return dist.is_initialized() and dist.get_world_size() != self.num_stages

    def _meshes(self):
        meshes = {"pp": self.mesh}
        if self.dp_mesh is not None:
            meshes["dp"] = self.dp_mesh
        elif self.ddp_mesh is not None:
            meshes["dp"] = self.ddp_mesh
        if self.tp_mesh is not None:
            meshes["tp"] = self.tp_mesh
        if self.cp is not None:
            meshes["cp"] = self.cp.mesh
        return meshes

    def _check_composed(self):
        if not self.composed:
            return
        meshes = self._meshes()
        try:
            check_mesh_composition(meshes)
        except ValueError as exc:
            names = getattr(_root_mesh(self.mesh), "mesh_dim_names", None) or ("tp", "dp")
            missing = (
                " then ".join(
                    call
                    for name, call in (
                        ("tp", "apply_tensor_parallel(model, mesh['tp'])"),
                        ("dp", "shard_model(model, FSDP2Config(mesh = mesh['dp']))"),
                    )
                    if name not in meshes and (name in names or not set(names) & {"tp", "dp"})
                )
                or "apply_tensor_parallel over the tp dimension / shard_model over the dp dimension"
            )
            raise RuntimeError(
                f"Unsloth: this pipeline stage spans {', '.join(meshes)} only ({exc}). Apply the other mesh "
                f"dimensions before training: {missing}."
            ) from None

    def _attach_data_parallel(
        self,
        dp_mesh,
        mp_policy = None,
    ):
        """Call after shard_model; an outer FSDP2 root with no own params defers reduce-scatter to perform_reduce_grad."""
        from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

        if self.stages_per_rank > 1:
            raise ValueError(_MULTI_STAGE_DP)
        policy = MixedPrecisionPolicy(
            param_dtype = None,
            reduce_dtype = getattr(mp_policy, "reduce_dtype", None),
            cast_forward_inputs = False,
        )
        fully_shard(self.module, mesh = dp_mesh, mp_policy = policy, reshard_after_forward = False)
        from .fsdp2_save import _install_replicated_grad_reset

        _install_replicated_grad_reset(self.module)
        self.dp_mesh = dp_mesh
        self._shapes.clear()

    @property
    def is_first(self):
        return 0 in self.local_stages

    @property
    def is_last(self):
        return self.total_stages - 1 in self.local_stages

    @property
    def device(self):
        return _stage_device(self.module)

    def parameters(self):
        """This stage's trainable parameters (disjoint across stages)."""
        return [p for p in self.module.parameters() if p.requires_grad]

    def __repr__(self):
        if self.stages_per_rank > 1:
            ranges = ", ".join(
                f"{k}: [{self.bounds[k][0]}, {self.bounds[k][1]})" for k in self.local_stages
            )
            return (
                f"PipelineParallel(rank {self.stage_index} / {self.num_stages}, stages {{{ranges}}} of "
                f"{self.total_stages}, {self.schedule}, n_microbatches = {self.n_microbatches})"
            )
        return (
            f"PipelineParallel(stage {self.stage_index} / {self.num_stages}, layers [{self.start}, "
            f"{self.end}), {self.schedule}, n_microbatches = {self.n_microbatches})"
        )

    def _loss_fn(self, output, target):
        self._mb_losses.append(output.detach())
        if self._loss_multiplier != 1:
            # FSDP2 averages grads over dp: scale by dp x (replica loss sum / global tokens).
            output = output * self._loss_multiplier
        return output if self._scaler is None else self._scaler.scale(output)

    def _schedule_for(
        self,
        mb,
        seq,
        n_microbatches = None,
        train = True,
    ):
        m = int(n_microbatches or self.n_microbatches)
        key = self._shape_key(mb, seq, m, train)
        if self._built(key):
            self._shapes.move_to_end(key)
            return self._shapes[key]
        device = self.device
        hidden = (mb, seq, self.hidden_size)
        moe = self.ctx.moe
        stages = []

        def streams(boundary):
            # requires_grad is part of the static metadata: received hidden states need their grad.
            if self.carry is None:
                return torch.empty(
                    hidden, dtype = self.activation_dtype, device = "meta", requires_grad = True
                )
            return tuple(
                torch.empty(
                    (mb, seq, math.prod(shape)),
                    dtype = dtype or self.activation_dtype,
                    device = "meta",
                    requires_grad = True,
                )
                for shape, dtype in self.ctx.layout(boundary)
            )

        def per_layer(layer):
            ple = self.ctx.ple
            width = (ple.layers - layer) * ple.width
            return torch.empty(
                (mb, seq, width), dtype = self.activation_dtype, device = "meta", requires_grad = True
            )

        # Adjacent stages on one rank occur in V schedules and in loop schedules at pp 1.
        adjacent = any(k + 1 in self.local_stages for k in self.local_stages)
        cls = torch_schedule_class(self.spec)
        if not self.spec.multi and (not train or self.step_schedule(m) == "gpipe"):
            from torch.distributed.pipelining import ScheduleGPipe
            cls = ScheduleGPipe
        stage_cls = _stage_class(adjacent, train, cls)
        if self.dp_mesh is not None:
            stage_cls = _static_metadata_stage_class(stage_cls)
        for index, module in zip(self.local_stages, self.stage_modules):
            if index == 0:
                example_in = torch.empty((mb, seq), dtype = torch.long, device = "meta")
            else:
                example_in = streams(self.bounds[index][0])
                if self.ctx.ple is not None:
                    example_in = (example_in, per_layer(self.bounds[index][0]))
            if index == self.total_stages - 1:
                example_out = torch.empty(
                    (), dtype = torch.float32, device = "meta", requires_grad = True
                )
            else:
                example_out = streams(self.bounds[index][1])
                if self.ctx.ple is not None:
                    example_out = (example_out, per_layer(self.bounds[index][1]))
            if moe is not None:
                # Router stats travel with hidden states; gradients reach all stages' routers.
                stats = torch.empty(
                    (2 * moe.num_experts + 1,),
                    dtype = torch.float32,
                    device = "meta",
                    requires_grad = True,
                )

                def plus(x):
                    return (*x, stats) if isinstance(x, tuple) else (x, stats)

                if index != 0:
                    example_in = plus(example_in)
                if index != self.total_stages - 1:
                    example_out = plus(example_out)
            stages.append(
                stage_cls(
                    module,
                    index,
                    self.total_stages,
                    device,
                    input_args = example_in,
                    output_args = example_out,
                    group = self.group,
                )
            )
        schedule = cls(
            stages if self.spec.multi else stages[0],
            m,
            loss_fn = self._loss_fn,
            scale_grads = False,
        )
        self._shapes[key] = schedule
        self._shapes.move_to_end(key)
        # Dropping older schedules frees their receive buffers; their keys stay for in_flight_profile.
        built = [k for k, v in self._shapes.items() if not isinstance(v, _DroppedSchedule)]
        for k in built[: max(0, len(built) - max(1, int(self.config.max_cached_shapes)))]:
            self._shapes[k] = _DroppedSchedule(self._shapes[k])
        while len(self._shapes) > _SHAPE_HISTORY:
            self._shapes.popitem(last = False)
        return schedule

    def step(
        self,
        input_ids,
        labels,
        num_items_in_batch = None,
        scaler = None,
        n_microbatches = None,
        loss_scale = 1.0,
        **kwargs,
    ):
        """Forward + backward of one optimizer step's batch (the same batch on every pp rank), split into
        n_microbatches micro-batches (the default given to apply_pipeline_parallel unless passed here). Gradients accumulate into this stage's parameters (call
        optimizer.zero_grad between steps). Returns the batch loss (sum over tokens / num_items_in_batch,
        unscaled) on every rank.

        A mixture-of-experts model with output_router_logits on (the trainer's request, else the config's) adds
        router_aux_loss_coef x the load-balancing loss of each micro-batch (over all stages' routers), as gradient
        accumulation over the same micro-batches does in one process; their sum (without the coefficient) is in
        last_aux_loss. Under the Trainer (pp_env sets ctx.aux_batch_rows) a split batch forms it once over the
        whole batch instead, as one process does for that batch (GPipe only; _CarriedRouterAux).

        With FSDP2 over a dp mesh, each dp replica passes its own slice of the global batch (pp / tp peers the
        same one); num_items_in_batch is the token count of the whole global batch (default: this slice's
        count summed over dp) and the returned loss is the global batch loss."""
        import torch.distributed as dist

        from .pp_env import _note_trained, release_replica

        if self.replica is not None:
            release_replica(
                self
            )  # a whole model gathered for generate / a save: back to this stage
        # A later requires_grad_(False) before generate / export must still sync what native loops trained.
        _note_trained(self)
        self._check_composed()
        _refuse_media_inputs(kwargs, "step")
        if self.parts.adapter is not None and (
            self.composed
            or self.dp_mesh is not None
            or self.tp_mesh is not None
            or self.ddp_mesh is not None
        ):
            raise ValueError(_ADAPTER_COMPOSED.format(type(self.parts.inner).__name__))
        unknown = sorted(set(kwargs) - set(_STEP_KWARGS if self.cp is None else _CP_STEP_KWARGS))
        if unknown:
            raise ValueError(
                f"Unsloth: PipelineParallel.step takes input_ids, labels, attention_mask, position_ids; got "
                f"{unknown}. A row of packed sequences: position_ids that restart at 0 per document, no attention_mask."
            )
        if labels is None:
            raise ValueError(
                "Unsloth: PipelineParallel.step needs labels (the last stage computes the loss)."
            )
        if input_ids.dim() != 2 or tuple(labels.shape) != tuple(input_ids.shape):
            raise ValueError(
                f"Unsloth: PipelineParallel.step takes [batch, seq] input_ids and labels, got "
                f"{tuple(input_ids.shape)} / {tuple(labels.shape)}."
            )
        bsz, seq = input_ids.shape
        m = int(n_microbatches or self.n_microbatches)
        if bsz % m:
            raise ValueError(
                f"Unsloth: the batch size {bsz} must be a multiple of n_microbatches = {m}."
            )
        if self.step_schedule(m) == "1f1b" and m < self.num_stages:
            raise ValueError(
                f"Unsloth: the 1F1B schedule needs n_microbatches >= stages ({m} < {self.num_stages})."
            )
        if self.spec.multi and m != self.n_microbatches:
            raise ValueError(
                f"Unsloth: the {self.schedule} schedule was validated for n_microbatches = "
                f"{self.n_microbatches}; a per-step count ({m}) is supported on single-stage schedules only."
            )
        device = self.device
        dp_mesh = self.dp_mesh if self.dp_mesh is not None else self.ddp_mesh
        dp_group = dp_mesh.get_group() if dp_mesh is not None else None
        if num_items_in_batch is None:
            count = (labels[:, 1:] != -100).sum()
            if dp_group is not None:
                # ... over the whole global batch: every dp replica's slice.
                count = count.to(device = device, dtype = torch.int64)
                dist.all_reduce(count, group = dp_group)
            num_items_in_batch = int(count)
        if isinstance(num_items_in_batch, torch.Tensor):
            num_items_in_batch = int(
                num_items_in_batch
            )  # a non-tensor kwarg is replicated per micro-batch
        num_items_in_batch = max(num_items_in_batch, 1)
        if self.cp is not None:
            from ..context_parallel import get_cp_manager

            if get_cp_manager() is not self.cp:
                batch = {"input_ids": input_ids, "labels": labels, **kwargs}
                real = _REAL_TOKENS if self._router_aux_on() else None
                with self.cp.stage_batch(batch, bsz // m, real):
                    return self.step(
                        num_items_in_batch = num_items_in_batch,
                        scaler = scaler,
                        n_microbatches = m,
                        loss_scale = loss_scale,
                        **batch,
                    )
            dp_mesh = self.sync_mesh
            dp_group = dp_mesh.get_group()
        # Gradients are averaged over dp, so scale by dp x (this replica's loss sum / global tokens).
        self._loss_multiplier = (dp_mesh.size() if dp_mesh is not None else 1) * float(loss_scale)
        fresh = not self._built(self._shape_key(bsz // m, seq, m, True))
        schedule = self._schedule_for(bsz // m, seq, m)
        step_kwargs = _batch_kwargs(kwargs, bsz, device, "step")
        self._refuse_packed_rows(kwargs.get("position_ids"), kwargs.get("attention_mask"))
        step_kwargs["labels"] = labels.to(device)
        if self._needs_stage_ids():
            step_kwargs[_STAGE_IDS] = input_ids.to(device)
        self.ctx.num_items_in_batch = num_items_in_batch
        self.ctx.aux_replicas = dp_mesh.size() if dp_mesh is not None else 1
        if scaler is not None and scaler.is_enabled():
            scaler.scale(
                torch.zeros((), device = device)
            )  # every stage's scaler holds the scale (unscale_)
            self._scaler = scaler
            self._bind_scaler(scaler)
            self.ctx.loss_scaler = scaler
        self._step_scaler = scaler if scaler is not None and scaler.is_enabled() else None
        self._mb_losses = []
        self.ctx.aux_losses = []
        self._start_carried_router_aux(bsz, m)
        if self.ctx.carried_aux is not None and (
            self.spec.multi or self.step_schedule(m) != "gpipe"
        ):
            self.ctx.carried_aux = None
            raise ValueError(
                f"Unsloth: the router auxiliary loss over a batch split into {m} micro-batches needs the GPipe "
                f"schedule (every forward before the first backward), not {self.schedule}: set "
                "UNSLOTH_PP_SCHEDULE=gpipe (or leave it unset), or UNSLOTH_PP_MICROBATCHES=1."
            )
        args = (input_ids.to(device),) if self.is_first else ()
        target = step_kwargs["labels"] if self.is_last else None
        tables = self._size_frozen_table_memo(m)
        # torch >= 2.12 clears FSDP2 grads on a schedule's first step: keep accumulated ones and add them back.
        kept = self._take_fsdp_grads() if fresh and self.dp_mesh is not None else None
        try:
            with (
                split_backward_scope(getattr(self, "split_backward", False)),
                pipeline_schedule_step(self, m),
            ):
                schedule.step(*args, target = target, return_outputs = False, **step_kwargs)
        finally:
            self._scaler = None
            self.ctx.loss_scaler = None
            self.ctx.num_items_in_batch = None
            if kept:
                _restore_grads(kept)
        if tables is not None:
            self.last_table_memo = tables.frozen_table_step_stats()
        if self.dp_mesh is not None:
            self._average_replicated_grads()
        try:
            total = self._batch_loss(m, device, dp_group)
        finally:
            self.ctx.carried_aux = None
            self.ctx.aux_replicas = 1
        return total * float(loss_scale) if loss_scale != 1 else total

    def _take_fsdp_grads(self):
        kept = []
        for p in self.module.parameters():
            if p.grad is not None:
                kept.append((p, p.grad))
                p.grad = None
        return kept

    def step_schedule(self, m):
        """The default 1F1B becomes GPipe if m < stages or the aux loss is whole-batch; an explicit schedule is kept."""
        if (
            self.schedule_auto
            and self.schedule == "1f1b"
            and (m < self.num_stages or self.whole_batch_router_aux(m))
        ):
            return "gpipe"
        return self.schedule

    def whole_batch_router_aux(self, m):
        """True when a split batch forms its router aux loss over the whole batch (pp_env set aux_batch_rows)."""
        ctx = self.ctx
        moe = ctx.moe
        if int(m) <= 1 or moe is None or ctx.aux_batch_rows is None:
            return False
        if not _router_aux_requested(ctx, moe.config):
            return False
        try:
            return bool(_router_aux_coef(moe))
        except AttributeError:
            return True

    def _router_aux_on(self):
        moe = self.ctx.moe
        if moe is None or not _router_aux_requested(self.ctx, moe.config):
            return False
        try:
            return bool(_router_aux_coef(moe))
        except AttributeError:
            return True

    def _built(self, key):
        return key in self._shapes and not isinstance(self._shapes[key], _DroppedSchedule)

    def _shape_key(self, mb, seq, m, train):
        # The schedule class depends on the step (GPipe for a whole-batch router aux loss), not on the shape alone.
        return (mb, seq, m, train, self.step_schedule(m) if train else None)

    def _start_carried_router_aux(self, bsz, m):
        self.ctx.carried_aux = None
        if not self.whole_batch_router_aux(m):
            return
        rows = int(self.ctx.aux_batch_rows)
        per = bsz // m
        self.ctx.carried_aux = _CarriedRouterAux(
            m,
            min(m, -(-rows // per)),
            self.ctx.moe.num_experts,
            None if self.cp is None else self.cp.group,
        )

    def _in_flight(self, m):
        """Micro-batches this rank has forwarded but not yet backpropagated, at most."""
        if self.step_schedule(m) == "1f1b":
            return min(m, self.num_stages - self.stage_index)
        return m  # GPipe: every forward before any backward; multi-stage schedules: bounded by m

    def in_flight_profile(self):
        """Micro-batches in flight after each forward, per local stage; None if unsized (no step yet, overlapped F + B)."""
        if self.stages_per_rank <= 1:
            return None
        try:
            from torch.distributed.pipelining.schedules import _ComputationType as C
        except ImportError:
            return None
        owned = sorted(getattr(self, "owned_layers", None) or ())
        stages = [
            (k, [i for i in owned if self.bounds[k][0] <= i < self.bounds[k][1]])
            for k in self.local_stages
        ]
        slot = {k: j for j, (k, _) in enumerate(stages)}
        ignored = {
            getattr(C, name)
            for name in (
                "SEND_F",
                "RECV_F",
                "SEND_B",
                "RECV_B",
                "UNSHARD",
                "RESHARD",
                "REDUCE_GRAD",
            )
            if hasattr(C, name)
        }
        weight = getattr(C, "BACKWARD_WEIGHT", None)
        split_input = getattr(C, "BACKWARD_INPUT", None)
        profile, most = [], 0
        for key, schedule in self._shapes.items():
            if not (isinstance(key, tuple) and len(key) >= 5 and key[3]):
                continue
            order = getattr(schedule, "pipeline_order", None)
            actions = None if order is None else order.get(self.stage_index)
            if actions is None:
                return None
            actions = [a for a in actions if a is not None]
            most = max(most, int(key[2]))
            has_weight = {a.stage_index for a in actions if a.computation_type == weight}
            live = set()
            for a in actions:
                kind, k = a.computation_type, a.stage_index
                if kind in ignored:
                    continue
                if k not in slot:
                    return None
                if kind == C.FORWARD:
                    live.add((k, a.microbatch_index))
                    held = [0] * len(stages)
                    for s, _ in live:
                        held[slot[s]] += 1
                    profile.append(tuple(held))
                elif (
                    kind == C.FULL_BACKWARD
                    or kind == weight
                    or (kind == split_input and k not in has_weight)
                ):
                    live.discard((k, a.microbatch_index))
                elif kind != split_input:
                    return None
        if not profile:
            return None
        return {"stages": stages, "profile": profile, "microbatches": most}

    def _size_frozen_table_memo(self, m):
        """One memo slot per in-flight micro-batch, so checkpoint recomputes find their rows."""
        tables = sys.modules.get("unsloth_zoo.frozen_table_store")
        if tables is None or not hasattr(tables, "set_frozen_table_memo_slots"):
            return None
        slots = self.config.frozen_table_memo_slots
        slots = int(slots) if slots is not None else max(2, self._in_flight(m))
        if not tables.set_frozen_table_memo_slots(self.model, slots):
            return None
        tables.frozen_table_next_step()
        return tables

    def _refuse_packed_rows(self, positions, mask):
        """Every stage refuses packed rows (NemoChonk reshapes them mid-stage); one alone would hang the next."""
        if positions is None or not getattr(
            self.parts.inner, "_unsloth_packed_rows_per_document", False
        ):
            return
        rows = positions if positions.dim() == 2 else positions.view(1, -1)
        restarts = rows[:, 1:] == 0
        if mask is not None and mask.dim() == 2:
            restarts = restarts & (mask[:, 1:] != 0) & (mask[:, :-1] != 0)
        if bool(restarts.any()):
            raise ValueError(
                f"Unsloth: pipeline parallelism over {type(self.parts.inner).__name__} takes one right-padded "
                "sequence per row; packed or left-padded rows are not supported yet."
            )

    def _needs_stage_ids(self):
        return any(k != 0 for k in self.local_stages)

    def _batch_loss(self, m, device, dp_group):
        """Sum of the last stage's micro-batch losses, on every rank of the pp group (summed over dp)."""
        import torch.distributed as dist

        if self.is_last:
            if len(self._mb_losses) != m:
                raise RuntimeError(
                    f"Unsloth: expected {m} micro-batch losses, got {len(self._mb_losses)}."
                )
            total = torch.stack([l.float() for l in self._mb_losses]).sum().reshape(1).to(device)
            self._mb_losses = []
            carried = self.ctx.carried_aux
            if self.ctx.moe is not None and carried is not None:
                # The whole batch's aux loss, added once (its micro-batch terms were 0-valued).
                value = carried.value()
                aux = torch.zeros((), device = device) if value is None else value.float().to(device)
                weight = carried.weight()
                if torch.is_tensor(weight):
                    weight = weight.float().to(device)
                total = torch.cat([total + weight * aux, aux.reshape(1)])
                self.carried_router_aux_steps += 1
            elif self.ctx.moe is not None:
                aux = [a.float().reshape(1).to(device) for a in self.ctx.aux_losses]
                aux = torch.cat(aux).sum() if aux else torch.zeros((), device = device)
                total = torch.cat([total, aux.reshape(1)])
        else:
            total = torch.zeros(1 + (self.ctx.moe is not None), dtype = torch.float32, device = device)
        self.ctx.aux_losses = []
        if self.num_stages > 1:
            dist.broadcast(total, src = self._last_global_rank, group = self.group)
        if dp_group is not None:
            dist.all_reduce(total, group = dp_group)  # each replica's sum / global tokens
        if self.ctx.moe is not None:
            # Summed over micro-batches, without router_aux_loss_coef; the returned loss already includes coef x this.
            self.last_aux_loss = total[1] if self.cp is None else total[1] / self.cp.size
        return total[0]

    @torch.no_grad()
    def eval_loss(
        self,
        input_ids,
        labels,
        num_items_in_batch = None,
        n_microbatches = None,
        **kwargs,
    ):
        """Forward only: this batch's token mean loss on every pp rank; each dp replica evaluates its own batch."""
        if self.replica is not None:
            from .pp_env import release_replica
            release_replica(self)
        self._check_composed()
        _refuse_media_inputs(kwargs, "eval_loss")
        unknown = sorted(set(kwargs) - set(_STEP_KWARGS if self.cp is None else _CP_STEP_KWARGS))
        if unknown:
            raise ValueError(f"Unsloth: PipelineParallel.eval_loss takes no {unknown}.")
        bsz, seq = input_ids.shape
        m = int(n_microbatches or self.n_microbatches)
        if bsz % m:
            raise ValueError(
                f"Unsloth: the batch size {bsz} must be a multiple of n_microbatches = {m}."
            )
        device = self.device
        if num_items_in_batch is None:
            num_items_in_batch = int((labels[:, 1:] != -100).sum())
        if self.cp is not None:
            from ..context_parallel import get_cp_manager
            if get_cp_manager() is not self.cp:
                batch = {"input_ids": input_ids, "labels": labels, **kwargs}
                real = _REAL_TOKENS if self._router_aux_on() else None
                with self.cp.stage_batch(batch, bsz // m, real):
                    return self.eval_loss(
                        num_items_in_batch = num_items_in_batch, n_microbatches = m, **batch
                    )
        step_kwargs = _batch_kwargs(kwargs, bsz, device, "eval_loss")
        self._refuse_packed_rows(kwargs.get("position_ids"), kwargs.get("attention_mask"))
        step_kwargs["labels"] = labels.to(device)
        if self._needs_stage_ids():
            step_kwargs[_STAGE_IDS] = input_ids.to(device)
        schedule = self._schedule_for(bsz // m, seq, m, train = False)
        self._mb_losses = []
        self._loss_multiplier = 1
        args = (input_ids.to(device),) if self.is_first else ()
        target = step_kwargs["labels"] if self.is_last else None
        has_backward = schedule._has_backward
        schedule._has_backward = (
            False  # what schedule.eval() does; called directly for return_outputs
        )
        self.ctx.num_items_in_batch = max(int(num_items_in_batch), 1)
        # Forward only: the whole-batch value needs no schedule order.
        self._start_carried_router_aux(bsz, m)
        self.ctx.aux_replicas = 1 if self.cp is None else self.cp.size
        try:
            schedule.step(*args, target = target, return_outputs = False, **step_kwargs)
        except BaseException:
            self.ctx.carried_aux = None
            raise
        finally:
            schedule._has_backward = has_backward
            self.ctx.num_items_in_batch = None
            # No backward pops forward caches; free them now, not at the next eval_loss.
            for st in getattr(schedule, "_stages", None) or (schedule._stage,):
                st.clear_runtime_states()
        try:
            return self._batch_loss(m, device, None if self.cp is None else self.cp.group)
        finally:
            self.ctx.carried_aux = None
            self.ctx.aux_replicas = 1

    def _average_replicated_grads(self):
        """The schedule runs backwards with gradient sync off, so FSDP2-replicated grads are averaged over dp here."""
        params = self.model.__dict__.get("_unsloth_replicated_grad_params")
        if not params:
            return
        import torch.distributed as dist

        from .fsdp2_save import _sync_replicated_grads, model_mesh

        state = self.model.__dict__.setdefault("_unsloth_replicated_grad_state", {"queued": False})
        _sync_replicated_grads(
            params,
            dist,
            model_mesh(self.model) or self.dp_mesh,
            state.setdefault("buffers", {}),
            state.pop("pending", None),
        )

    def _grad_copies(self, grad):
        stage_ranks = torch.distributed.get_world_size() // self.num_stages if self.composed else 1
        try:
            from torch.distributed.tensor import DTensor, Replicate
        except ImportError:
            DTensor = None
        if DTensor is None or not isinstance(grad, DTensor):
            return grad, grad, stage_ranks
        if any(pl.is_partial() for pl in grad.placements):
            grad = grad.redistribute(
                grad.device_mesh,
                [Replicate() if pl.is_partial() else pl for pl in grad.placements],
            )
        mesh = grad.device_mesh
        shards = math.prod(
            mesh.size(i)
            for i, pl in enumerate(grad.placements)
            if pl.is_shard() or "StridedShard" in type(pl).__name__
        )
        if stage_ranks % mesh.size() or stage_ranks % shards:
            raise ValueError(
                f"Unsloth: a gradient on a {mesh.size()}-rank mesh does not fit this stage's {stage_ranks} ranks."
            )
        local = getattr(grad, "_local_tensor", None)
        return grad, (grad.to_local() if local is None else local), stage_ranks // shards

    def _tied_weight(self):
        parts = self.parts
        if not parts.tied or self.num_stages < 2 or self.is_first == self.is_last:
            return None
        weight = (parts.embed if self.is_first else parts.lm_head).weight
        return weight if weight.requires_grad else None

    def tied_copy(self):
        return None if self.is_first else self._tied_weight()

    def send_tied_grad(self):
        """Last stage's grad moves to the first, which alone steps the weight (random rounding would part two copies)."""
        import torch.distributed as dist

        from .tp_native import _collective

        weight = self._tied_weight()
        if weight is None or self._tied_grad_sent:
            return
        self._tied_grad_sent = True
        if self.is_first:
            other = torch.empty_like(weight)
            _collective(
                other, self.group, lambda t: dist.recv(t, self._global_ranks[-1], self.group)
            )
            weight.grad = other if weight.grad is None else weight.grad.add_(other)
        else:
            grad = torch.zeros_like(weight) if weight.grad is None else weight.grad
            _collective(
                grad.contiguous(),
                self.group,
                lambda t: dist.send(t, self._global_ranks[0], self.group),
            )
            weight.grad = None

    def send_tied_weight(self):
        import torch.distributed as dist

        from .tp_native import _collective

        self._tied_grad_sent = False
        weight = self._tied_weight()
        if weight is None:
            return
        with torch.no_grad():
            if self.is_first:
                _collective(
                    weight.detach().contiguous(),
                    self.group,
                    lambda t: dist.send(t, self._global_ranks[-1], self.group),
                )
            else:
                new = torch.empty_like(weight)
                _collective(
                    new, self.group, lambda t: dist.recv(t, self._global_ranks[0], self.group)
                )
                weight.copy_(new)

    def clip_grad_norm_(
        self,
        max_norm,
        parameters = None,
        eps = 1e-6,
    ):
        """Clips by global 2-norm over stages and returns it; dp/tp count each element once."""
        import torch.distributed as dist

        from .tp_native import _scale_tensors_, _square_sum

        self._check_unscaled()
        params = self.parameters() if parameters is None else list(parameters)
        params = [p for p in params if p.grad is not None]
        device = self.device
        sq = torch.zeros((), dtype = torch.float64, device = device)
        grads = []
        for p in params:
            full, local, copies = self._grad_copies(p.grad)
            if getattr(p, "_unsloth_ep", None) is not None:
                copies = max(copies // self.expert_parallel, 1)
            if full is not p.grad:
                p.grad = full
            grads.append(local)
            part = _square_sum(local.detach(), torch.float64).to(device)
            sq = sq + (part / copies if copies != 1 else part)
        if self.composed:
            dist.all_reduce(sq)  # the meshes cover the world (checked by step)
        elif self.num_stages > 1:
            dist.all_reduce(sq, group = self.group)
        total = sq.sqrt()
        _scale_tensors_(grads, total, float(max_norm), eps)
        return total.float()

    def unscale_(self, scaler, optimizer):
        """Unscale gradients and agree on overflow across stages before scaler.step / scaler.update."""
        if scaler.is_enabled():
            self._bind_scaler(scaler)
        scaler.unscale_(optimizer)

    def _bind_scaler(self, scaler):
        """unscale_ and step agree on found_inf across stages; bound until scaler.update()."""
        import weakref

        bound = scaler.__dict__.get("_unsloth_pp_agree")
        if bound is not None and bound() is self:
            return
        cls = type(scaler)
        unscale = cls.unscale_.__get__(scaler)
        update = cls.update.__get__(scaler)
        check_inf = getattr(cls, "_check_inf_per_device", None)
        check_inf = check_inf.__get__(scaler) if check_inf is not None else None
        pipeline = weakref.ref(self)

        def unscale_(optimizer):
            unscale(optimizer)
            pp = pipeline()
            if pp is not None and scaler.is_enabled():
                pp._agree_found_inf(scaler, optimizer)

        def check_inf_per_device_(optimizer):
            # scaler.step on a fused optimizer checks here instead of calling unscale_.
            found = check_inf(optimizer)
            pp = pipeline()
            if pp is not None and scaler.is_enabled():
                pp._agree_found_inf(scaler, optimizer)
            return scaler._per_optimizer_states[id(optimizer)].get("found_inf_per_device", found)

        def update_(new_scale = None):
            try:
                return update(new_scale)
            finally:
                for name in ("unscale_", "update", "_check_inf_per_device", "_unsloth_pp_agree"):
                    scaler.__dict__.pop(name, None)
                pp = pipeline()
                if pp is not None and pp._step_scaler is scaler:
                    pp._step_scaler = None

        scaler.unscale_ = unscale_
        scaler.update = update_
        if check_inf is not None:
            scaler._check_inf_per_device = check_inf_per_device_
        scaler._unsloth_pp_agree = pipeline

    def _check_unscaled(self):
        scaler = self._step_scaler
        if scaler is None or not scaler.is_enabled():
            return
        try:
            from torch.amp.grad_scaler import OptState
        except ImportError:
            return
        states = getattr(scaler, "_per_optimizer_states", {}) or {}
        if any(
            state.get("stage") in (OptState.UNSCALED, OptState.STEPPED) for state in states.values()
        ):
            return  # scaler.step unscales first: STEPPED gradients are unscaled too
        raise ValueError(
            "Unsloth: PipelineParallel.clip_grad_norm_ got gradients still multiplied by the float16 "
            "loss scale. Call scaler.unscale_(optimizer) (or pp.unscale_(scaler, optimizer)) first, as "
            "torch.amp requires before clipping."
        )

    def _agree_found_inf(self, scaler, optimizer):
        import torch.distributed as dist

        state = scaler._per_optimizer_states[id(optimizer)]
        found = state["found_inf_per_device"]
        device = self.device
        total = torch.zeros(1, dtype = torch.float32, device = device)
        for t in found.values():
            total = torch.maximum(total, t.reshape(1).float().to(device))
        if self.composed:
            dist.all_reduce(total, op = dist.ReduceOp.MAX)
        elif self.num_stages > 1:
            dist.all_reduce(total, op = dist.ReduceOp.MAX, group = self.group)
        if not found:
            found[device] = total
        for dev, t in found.items():
            t.copy_(total.to(t.device).reshape(t.shape))

    def _adapters(self, kwargs):
        adapters = kwargs.get("selected_adapters") or list(
            getattr(self.model, "peft_config", {}) or {}
        )
        if not adapters:
            raise ValueError("Unsloth: PipelineParallel.save_adapter needs a PEFT model.")
        return list(adapters)

    def _ram_group(self):
        import torch.distributed as dist

        from ..nccl_env import GLOO_BESIDE_NCCL, gloo_group_timeout

        if "gloo" in str(dist.get_backend(self.group)):
            return self.group
        if "_unsloth_ram_group" not in self.__dict__:
            group = None
            if self._every_stage(_gloo_opens()):
                try:
                    group = dist.new_group(
                        list(self._global_ranks),
                        backend = "gloo",
                        timeout = gloo_group_timeout(self.group),
                        use_local_synchronization = True,
                        group_desc = GLOO_BESIDE_NCCL,
                    )
                except Exception:
                    pass
                if not self._every_stage(group is not None):
                    group = None
            self.__dict__["_unsloth_ram_group"] = group
        return self.__dict__["_unsloth_ram_group"]

    def _every_stage(self, ok):
        import torch.distributed as dist

        from .tp_native import _flag_device

        flag = torch.tensor([int(ok)], dtype = torch.int32, device = _flag_device(self.group))
        dist.all_reduce(flag, op = dist.ReduceOp.MIN, group = self.group)
        return bool(flag.item())

    def _gather_adapters(
        self,
        local,
        first,
        failed = None,
    ):
        import torch.distributed as dist

        parts, size, most = [[]], 0, 0
        for adapter, state in (local or {}).items():
            for key, value in state.items():
                n = value.numel() * value.element_size()
                if parts[-1] and size + n > _GATHER_BYTES:
                    parts.append([])
                    size = 0
                parts[-1].append((adapter, key, value))
                size += n
                most = max(most, size)
        plans = [None] * self.num_stages
        dist.all_gather_object(plans, (len(parts), most, failed), group = self.group)
        failed = [f"stage {k}: {why}" for k, (_, _, why) in enumerate(plans) if why is not None]
        if failed:
            raise _LoraNotSaved(
                f"Unsloth: the LoRA was not saved ({'; '.join(failed)}). The trained model is unchanged: "
                "save it again once this is solved."
            )
        group = self._ram_group()
        if group is None:
            group, room = self.group, True
            held = self.num_stages + 1 if first else 2
            from ..out_of_memory import out_of_memory_errors

            need = held * (max(most for _, most, _ in plans) + (1 << 20))
            try:
                torch.empty(need, dtype = torch.uint8, device = self.device)
            except out_of_memory_errors():
                room = False
            if not self._every_stage(room):
                raise _LoraNotSaved(
                    f"Unsloth: the LoRA was not saved: a card has less than {need / 2**20:.0f} MiB free to collect "
                    "it. The trained model is unchanged: free some memory (del trainer; gc.collect(); "
                    "torch.cuda.empty_cache()) and save it again."
                )
        gathered = [{adapter: {} for adapter in local} for _ in plans] if first else None
        for turn in range(max(count for count, _, _ in plans)):
            got = [None] * self.num_stages if first else None
            dist.gather_object(
                parts[turn] if turn < len(parts) else [],
                got,
                dst = self._global_ranks[0],
                group = group,
            )
            for stage, part in enumerate(got or ()):
                for adapter, key, value in part:
                    gathered[stage].setdefault(adapter, {})[key] = value
        return gathered

    def adapter_state_dict(self, **kwargs):
        """Every stage's PEFT adapter state, merged on pp rank 0 (collective); None on the other ranks."""
        import torch.distributed as dist
        from peft import get_peft_model_state_dict

        local, failed = {}, None
        raw = gather = None
        back = {}
        experts = contextlib.nullcontext()
        if self.composed or self.dp_mesh is not None or self.tp_mesh is not None:
            # Gathering DTensors is collective: every dp / tp rank must visit the same keys in the same order.
            from .tp_native import _full, _is_dtensor, _param_layouts

            full = self.model.state_dict(keep_vars = True)
            if self.expert_parallel > 1:
                from .ep_expert_lists import remote_experts_for_save
                from .ep_native import ep_full_adapter_state_dict

                full.update(ep_full_adapter_state_dict(self.model, adapter = True, to_cpu = True))
                # PEFT >= 0.22 selects by module: it would drop the experts of the other ranks.
                experts = remote_experts_for_save(self.model)
            # PEFT >= 0.22 gathers DTensors and drops the tp layout; map each selection back.
            raw = {k: v.to_local() if _is_dtensor(v) else v for k, v in full.items()}
            back = {id(raw[k]): v for k, v in full.items()}
            layouts = _param_layouts(self.model)

            def gather(v):
                v = back.get(id(v), v)
                return _full(v, v, layouts.get(id(v)))

        def select():
            with torch.no_grad(), experts:
                for adapter in self._adapters(kwargs):
                    selected = get_peft_model_state_dict(
                        self.model,
                        state_dict = raw,
                        adapter_name = adapter,
                        save_embedding_layers = kwargs.get("save_embedding_layers", "auto"),
                    )
                    local[adapter] = {
                        k: v if gather is not None else v.detach().to("cpu", copy = True)
                        for k, v in selected.items()
                        if not k.startswith(self._foreign_prefixes)
                    }

        if gather is not None:
            from .tp_native import _agree_write

            # The gathers below also run over tp / dp: a failing rank must stop those peers too.
            _agree_write(select, None if self.composed else self.group)
            with torch.no_grad():
                for state in local.values():
                    for k in state:
                        state[k] = gather(state[k]).detach().to("cpu", copy = True)
        else:
            try:
                select()
            except Exception as error:
                if self.num_stages == 1:
                    raise
                failed = f"{type(error).__name__}: {error}"
        if self.num_stages == 1:
            if self.composed and dist.get_rank() != 0:
                return None
            self._merge_tower_adapter(local)
            return local
        first = self.stage_index == 0
        gathered = self._gather_adapters(local, first, failed)
        if not first or (self.composed and dist.get_rank() != 0):
            return None  # one pp group (the one holding global rank 0) writes
        merged = {adapter: {} for adapter in local}
        for part in gathered:
            for adapter, state in part.items():
                merged[adapter].update(state)
        self._merge_tower_adapter(merged)
        return merged

    def restore_tower_adapter(self, checkpoint):
        """Restores the checkpoint's tower values (saves, generate, exports); pp rank 0 reads, all ranks raise on error."""
        from .portable_resume import _all_gather_object

        error, read = None, {}
        try:
            for adapter, state in (self._tower_adapter or {}).items():
                from peft.utils.save_and_load import load_peft_weights

                named = os.path.join(checkpoint, adapter)
                saved = load_peft_weights(
                    named if adapter != "default" and os.path.isdir(named) else checkpoint,
                    device = "cpu",
                )
                read[adapter] = {
                    k: saved[k].to(v.dtype).clone()
                    for k, v in state.items()
                    if k in saved and saved[k].shape == v.shape
                }
                state.update(read[adapter])
        except Exception as e:
            error = f"{type(e).__name__}: {e}"
        every = _all_gather_object((error, read))
        error = next((e for e, _ in every if e is not None), None)
        if error is not None:
            raise RuntimeError(
                f"Unsloth: cannot read the vision / audio tower adapter of {checkpoint} ({error})."
            )
        read = next((r for _, r in every if r), {})
        with torch.no_grad():
            for adapter, state in (self._tower_live or {}).items():
                for key, value in read.get(adapter, {}).items():
                    state[key].data.copy_(value)

    def whole_state_dict(self):
        """Collective: the one-process state dict on global rank 0's CPU, None on the other ranks."""
        import torch.distributed as dist

        from .tp_replica import _comm_device

        if self.dp_mesh is not None:
            raise NotImplementedError(
                "Unsloth: a pipeline stage sharded by FSDP2 cannot save the whole model yet."
            )
        state = self.model.state_dict()
        if self.tp_mesh is not None:
            from .tp_native import tp_full_state_dict
            state = tp_full_state_dict(self.model, to_cpu = True)
        own = {
            name: tensor.detach()
            for name, tensor in state.items()
            if not name.startswith(self._foreign_prefixes)
        }
        plans = [None] * self.num_stages
        dist.all_gather_object(plans, _tensor_plan(own), group = self.group)
        device = _comm_device(self.group, self.device)
        if self.composed and self._global_ranks[0] != 0:
            return None
        whole = {}
        if self.stage_index == 0:
            whole.update({name: tensor.cpu() for name, tensor in own.items()})
            for prefix, module in self._unsplit:
                whole.update({prefix + k: v.cpu() for k, v in module.state_dict().items()})
        for index, plan in enumerate(plans[1:], start = 1):
            for name, shape, dtype in plan:
                if self.stage_index == index:
                    dist.send(own[name].contiguous().to(device), self._global_ranks[0], self.group)
                elif self.stage_index == 0:
                    tensor = torch.empty(shape, dtype = dtype, device = device)
                    dist.recv(tensor, self._global_ranks[index], self.group)
                    whole.setdefault(name, tensor.cpu())
        if whole and self._tied_keys:
            embed, head = self._tied_keys
            self._tied_differ = head in whole and not torch.equal(whole[head], whole[embed])
            whole[head] = whole[embed]  # shared again, so it is written once
        return whole if self.stage_index == 0 else None

    def save_model(self, save_directory, **kwargs):
        from .tp_native import _agree_write

        whole = self.whole_state_dict()
        kwargs.pop("state_dict", None)

        def write():
            if whole is not None:
                if self._tied_differ:
                    raise RuntimeError(
                        "Unsloth: the first and the last pipeline stage hold different values of the tied input / "
                        "output embedding, so the model was not saved. Please report this to Unsloth."
                    )
                stubs = [tables[key] for tables, key, _ in self._file_tables]
                try:
                    for tables, key, table in self._file_tables:
                        tables[key] = table
                    type(self.parts.inner).save_pretrained(
                        self.parts.inner, save_directory, state_dict = whole, **kwargs
                    )
                finally:
                    for (tables, key, _), stub in zip(self._file_tables, stubs):
                        tables[key] = stub

        _agree_write(write, None if self.composed else self.group)

    def _merge_tower_adapter(self, merged):
        for adapter, state in (self._tower_adapter or {}).items():
            if adapter in merged:
                merged[adapter].update(state)

    def save_adapter(self, save_directory, **kwargs):
        """Write the standard 1-GPU PEFT adapter from pp rank 0 (collective over the pp ranks)."""
        import torch.distributed as dist

        from . import frozen_table_provenance as provenance
        from .lora_init import fast_pissa_adapters, write_fast_pissa_markers

        provenance.install()
        cast_lora = kwargs.pop("_unsloth_cast_lora", False)
        # The writer may own neither the frozen tables nor any layer initialized with PiSSA.
        tables = provenance.table_provenance(self.model)
        fast = fast_pissa_adapters(self.model)
        if self.num_stages > 1:
            parts = [None] * self.num_stages
            dist.all_gather_object(parts, (tables, fast), group = self.group)
            tables = provenance.merge_provenance([part[0] for part in parts])
            fast = set().union(*(part[1] for part in parts))
        merged = failed = None
        try:
            merged = self.adapter_state_dict(**kwargs)
        except _LoraNotSaved as error:
            failed = error

        def write():
            nonlocal merged
            if failed is not None:
                raise failed
            if merged is not None and cast_lora:
                dtype = self.model.get_input_embeddings().weight.dtype
                merged = {
                    adapter: {k: (v.to(dtype) if "lora_" in k else v) for k, v in tensors.items()}
                    for adapter, tensors in merged.items()
                }
            if merged is not None:
                import peft.peft_model as peft_model

                selection = peft_model.get_peft_model_state_dict

                def gathered(
                    model,
                    state_dict = None,
                    adapter_name = "default",
                    **unused,
                ):
                    return merged[adapter_name]

                kwargs.pop("state_dict", None)
                kwargs.setdefault("is_main_process", True)
                # PEFT's own writer, fed the merged selection of every stage.
                peft_model.get_peft_model_state_dict = gathered
                try:
                    peft_model.PeftModel.save_pretrained(self.model, save_directory, **kwargs)
                finally:
                    peft_model.get_peft_model_state_dict = selection
                if kwargs.get("is_main_process", True):
                    # The class call above bypasses record_fast_pissa's instance save wrapper.
                    selected = kwargs.get("selected_adapters")
                    written = merged if selected is None else selected
                    write_fast_pissa_markers(save_directory, fast.intersection(written))
                    # Write every stage's tables, replacing the writer stage's own record that PEFT's save wrote there.
                    provenance.write_adapter_provenance(
                        self.model, save_directory, tables, kwargs.get("selected_adapters")
                    )

        if self.composed:
            group = None
        elif self.num_stages > 1:
            group = self.group
        else:
            return write()
        from .tp_native import _agree_write

        _agree_write(write, group)


def _tensor_plan(state):
    return [(name, tuple(t.shape), t.dtype) for name, t in state.items()]


def _default_activation_dtype(model, parts):
    """Input embedding dtype, but float32 for models forced to float32: their activations overflow float16."""
    dtype = parts.embed.weight.dtype
    if dtype not in (torch.float16, torch.bfloat16):
        return dtype
    stamps = [getattr(level, "_unsloth_forced_float32", None) for level in _model_chain(model)]
    stamps = [s for s in stamps if s is not None]
    forced = any(stamps) if stamps else os.environ.get("UNSLOTH_FORCE_FLOAT32", "0") == "1"
    return torch.float32 if forced else dtype


def _local_stage_modules(pp_stage, parts, owned):
    layers = parts.layers
    # Real modules of this rank's layers: `layers` has pass-throughs for other local stages during a forward.
    pp_stage.owned_layers = {i: layers[i] for i in owned}
    stand_ins = {i: _PPPassThrough(i, pp_stage.ctx, layers[i]) for i in owned}
    embed_owner = _owner(parts.decoder, parts.embed) if pp_stage.is_first else None
    embed_stub = _PPEmbeddingStub(parts.embed) if pp_stage.is_first else None
    modules = []
    for k in pp_stage.local_stages:
        start, end = pp_stage.bounds[k]
        swaps = [(layers, str(i), stand_ins[i]) for i in owned if not (start <= i < end)]
        if k != 0 and embed_owner is not None:
            swaps.append((embed_owner[0], embed_owner[1], embed_stub))
        stage = (start, end, k == 0, k == pp_stage.total_stages - 1, swaps)
        modules.append(
            _PPStageModule(
                pp_stage.model,
                pp_stage.ctx,
                pp_stage.activation_dtype,
                pp_stage.hidden_size,
                stage = stage,
            )
        )
    return modules


def _sync_trainable(
    model,
    group,
    src,
    owners = None,
):
    """Broadcast trainables from `src`; those in `owners` ({id: pp ranks}) only among owners: others may hold zeros."""
    import torch.distributed as dist

    from .tp_native import _collective

    me = dist.get_rank(group) if owners is not None else None
    with torch.no_grad():
        for param in model.parameters():
            if not param.requires_grad:
                continue
            held = owners.get(id(param)) if owners is not None else None
            if held is None:
                _collective(param.data, group, lambda t: dist.broadcast(t, src = src, group = group))
                continue
            if len(held) < 2:
                continue
            root = 0 if 0 in held else min(held)
            # Non-owners receive into scratch: their copy may be a zero-stride placeholder.
            buf = (
                param.data
                if me in held
                else torch.empty(param.shape, dtype = param.dtype, device = param.device)
            )
            root = dist.get_global_rank(group, root)
            _collective(buf, group, lambda t: dist.broadcast(t, src = root, group = group))


def _stage_device(module):
    from ._compute_device import compute_device
    device = compute_device(module)
    return torch.device("cpu") if device is None or device.type == "meta" else device


def _default_mesh(model):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh

    if not dist.is_initialized():
        raise RuntimeError(
            "Unsloth: apply_pipeline_parallel needs an initialized process group (torchrun) or a pp_mesh."
        )
    return init_device_mesh(
        _stage_device(model).type, (dist.get_world_size(),), mesh_dim_names = ("pp",)
    )


def apply_pipeline_parallel(
    model,
    pp_mesh = None,
    n_microbatches = None,
    schedule = "gpipe",
    config: Optional[PPConfig] = None,
) -> PipelineParallel:
    """Keep this rank's stage of `model` in place. Apply LoRA first; every rank must hold the same model."""
    import torch.distributed as dist

    existing = None
    for level in _model_chain(model) if isinstance(model, nn.Module) else ():
        existing = existing or level.__dict__.get("_unsloth_pp_stage")
    if existing is not None:
        return existing
    if any(
        level.__dict__.get("_unsloth_ep") is not None
        for level in (_model_chain(model) if isinstance(model, nn.Module) else ())
    ):
        raise NotImplementedError(
            "Unsloth: apply_pipeline_parallel cannot split an expert parallel model (apply_expert_parallel): its "
            "experts are already split by index over the ranks. ep with pipeline parallel is not supported."
        )
    if isinstance(model, nn.Module):
        from .layout_offload import refuse_swapped
        refuse_swapped(model, "pipeline parallel")
    _check_torch_pipelining()
    config = config or PPConfig()
    spec = schedule_spec(schedule)
    schedule = spec.name
    stages_per_rank = resolve_stages_per_rank(spec, config.stages_per_rank)
    if pp_mesh is None:
        pp_mesh = _default_mesh(model)
    if pp_mesh.ndim != 1:
        raise ValueError("Unsloth: apply_pipeline_parallel takes a 1-D pp mesh (pass mesh['pp']).")
    pp = pp_mesh.size()
    if dist.is_initialized() and pp != dist.get_world_size():
        # The pp mesh must be one dimension of a mesh covering every rank; dp / tp are applied after the split.
        root = _root_mesh(pp_mesh)
        if (
            root is None
            or root is pp_mesh
            or root.ndim < 2
            or root.size() != dist.get_world_size()
            or dist.get_world_size() % pp
        ):
            raise ValueError(
                f"Unsloth: the pipeline parallel mesh has {pp} of {dist.get_world_size()} ranks. Pass mesh['pp'] of "
                "one init_device_mesh(..., (pp, dp), mesh_dim_names = ('pp', 'dp')) (or ('pp', 'tp') / ('pp', "
                "'dp', 'tp')) covering every rank, then shard_model(model, FSDP2Config(mesh = mesh['dp'])) / "
                "apply_tensor_parallel(model, mesh['tp']); or a pp mesh over all ranks."
            )
    n_microbatches = int(n_microbatches or pp)
    if n_microbatches < 1:
        raise ValueError("Unsloth: n_microbatches must be >= 1.")
    if schedule == "1f1b" and n_microbatches < pp:
        raise ValueError(
            f"Unsloth: the 1F1B schedule needs n_microbatches >= stages ({n_microbatches} < {pp})."
        )
    parts = _find_parts(model)
    moe = _refuse_unsupported(model, parts, text_only = config.text_only, sync_tied = config.sync_tied)
    aux_off_route = False
    if (
        moe is not None
        and (schedule not in _PP_MOE_AUX_SCHEDULES or stages_per_rank != 1)
        and _router_aux_off(parts.inner, _text_config(model))
    ):
        # Aux off: nothing to carry; the stage forward refuses if it is turned on after the split.
        moe, aux_off_route = None, True
    if moe is not None and (schedule not in _PP_MOE_AUX_SCHEDULES or stages_per_rank != 1):
        raise ValueError(
            f"Unsloth: pipeline parallelism over a mixture-of-experts model ({type(parts.inner).__name__}) "
            f"carries the router auxiliary loss with schedule = {' / '.join(map(repr, _PP_MOE_AUX_SCHEDULES))} "
            f"(one stage per rank) only; got {schedule!r} with {stages_per_rank} stages per rank."
        )
    if moe is not None:
        _refuse_aux_with_reentrant_checkpointing(model, moe.config)
    total_stages = pp * stages_per_rank
    rank = pp_mesh.get_local_rank()
    check_multi_stage_dp(pp_mesh, stages_per_rank)
    # Run the torch schedule's own checks before anything is cut.
    props = validate_schedule(spec, pp_mesh.get_group(), pp, stages_per_rank, n_microbatches, rank)
    _check_schedule(model, spec, props)
    if parts.adapter is not None:
        call_format, tuple_format, carry = "adapter", False, None
    else:
        call_format = _layer_call_format(parts.decoder, parts.layers_name)
        tuple_format = call_format == "tuple"
        carry = None
        if not tuple_format:
            carry = _carry_layout(model, int(call_format.partition(":")[2] or 1))
    bounds = derive_pp_split(model, total_stages, config)
    carry_at = None
    if parts.adapter is not None:
        carry_at = parts.adapter.carry
        carry = carry_at(bounds[0][1])
    _refuse_shared_across_stages(parts, bounds)
    from .pp_load import check_preloaded_split, loaded_by, release_preload_guards

    # pipeline_sharded_loading read only this rank's stages: the split must be the one it loaded.
    preloaded = check_preloaded_split(
        model,
        pp_mesh,
        schedule,
        stages_per_rank,
        bounds,
        stage_indices(spec, rank, pp, stages_per_rank),
        parts,
    )
    if config.keep_replica and (stages_per_rank > 1 or preloaded is not None):
        raise ValueError(
            "Unsloth: PPConfig.keep_replica (UNSLOTH_PP_SIZE) keeps the whole model for generate / exports: it "
            "needs one stage per rank (gpipe / 1f1b) and a model loaded in full, not pipeline_sharded_loading."
        )
    dtype = config.activation_dtype or _default_activation_dtype(model, parts)
    if config.sync_trainable and pp > 1:
        owners = None
        if preloaded is not None:
            owners = loaded_by(parts, spec, pp, stages_per_rank, bounds)
        _sync_trainable(
            model, pp_mesh.get_group(), dist.get_global_rank(pp_mesh.get_group(), 0), owners
        )

    donated_off = props["split_backward"] and allow_split_backward()
    pp_stage = PipelineParallel(
        model,
        pp_mesh,
        parts,
        bounds,
        n_microbatches,
        schedule,
        config,
        tuple_format,
        dtype,
        stages_per_rank = stages_per_rank,
        carry = carry,
        carry_at = carry_at,
    )
    pp_stage.split_backward = bool(props["split_backward"])
    if pp > 1 and dtype != parts.embed.weight.dtype:
        pp_stage.ctx.wire_dtypes = _WireDtypes(pp_stage._global_ranks)
    stage_fn = getattr(type(parts.decoder), "pipeline_stage_forward", None)
    if carry is not None and callable(stage_fn) and moe is None:
        module = sys.modules.get(type(parts.decoder).__module__)
        pp_stage.ctx.stage_forward = (
            parts.decoder,
            parts.inner,
            getattr(module, "sequence_segments", None),
        )
    if parts.adapter is not None:
        parts.adapter.install(parts.decoder, pp_stage.ctx, _StageOutput)
    local = pp_stage.local_stages
    owned = sorted({i for k in local for i in range(*bounds[k])})
    start, end = bounds[local[0]]
    is_first, is_last = pp_stage.is_first, pp_stage.is_last
    layers = parts.layers
    kept = [] if config.keep_replica else None
    unsplit = []
    if rank == 0 and pp_stage.full_finetuning:
        modules = [module for _, _, module in parts.towers]
        if parts.ple is not None:
            modules.append(parts.decoder._modules[parts.ple.table])
        names = {id(module): name for name, module in model.named_modules()}
        unsplit = [(names[id(module)] + ".", module) for module in modules]
        if parts.tied:
            pp_stage._tied_keys = [f"{names[id(m)]}.weight" for m in (parts.embed, parts.lm_head)]
    if parts.towers:
        live = _tower_adapter_state(model, parts) if rank == 0 or kept is not None else None
        if rank == 0 and live:
            pp_stage._tower_adapter = {
                adapter: {k: v.detach().cpu().clone() for k, v in state.items()}
                for adapter, state in live.items()
            }
        if kept is not None:
            pp_stage._tower_live = live
        pp_stage._tower_trainables = _tower_trainables(model, parts)
        stubs = []
        for container, name, module in parts.towers:
            stub = _PPTowerStub(name, module)
            if kept is not None:
                kept.append((container, name, module, stub))
            setattr(container, name, stub)
            stubs.append((container, name, stub))
        if kept is None:
            # Hold only the stubs, so the towers' GPU memory is freed.
            parts = pp_stage.parts = dataclasses.replace(parts, towers = stubs)
    if moe is None:
        pp_stage.ctx.uncarried_moe = (
            parts.inner if aux_off_route else _uncarried_moe_owner(model, parts)
        )
        pp_stage.ctx.uncarried_schedule = schedule if aux_off_route else None
    if moe is not None:
        pp_stage.ctx.moe = moe
        from ._block_compile import ROUTER_COLLECTORS

        ROUTER_COLLECTORS.add(pp_stage.ctx)
        for i in owned:
            for module in layers[i].modules():
                if isinstance(module, moe.router_class):
                    module.register_forward_hook(functools.partial(_record_router, pp_stage.ctx))
    for i in range(len(layers)):
        if i not in owned:
            stub = _PPPassThrough(i, pp_stage.ctx, layers[i])
            if kept is not None:
                kept.append((layers, i, layers[i], stub))
            layers[i] = stub
    for _, tables in _layer_tables(parts.decoder, layers, parts.layers_name):
        for key in list(tables.keys()):
            if int(key) not in owned:
                stub = _PPTableStub(int(key))
                if rank == 0 and pp_stage.full_finetuning and not _has_params(tables[key]):
                    # In no stage's state dict, so save_model puts it back.
                    table = tables[key] if kept is not None else _read_from_files(tables[key])
                    pp_stage._file_tables.append((tables, key, table))
                if kept is not None:
                    kept.append((tables, key, tables[key], stub))
                tables[key] = stub
    ple_foreign = []
    if parts.ple is not None:
        if carry is not None or pp_stage.ctx.stage_forward is not None:
            raise ValueError(
                "Unsloth: pipeline parallelism carries per-layer inputs only beside one hidden state stream."
            )
        ple_foreign = _install_per_layer_inputs(pp_stage, parts, owned, kept)
    embed, lm_head = parts.embed, parts.lm_head
    if not is_first:
        parent, attr = _owner(parts.decoder, parts.embed)
        embed = _PPEmbeddingStub(parts.embed)
        if kept is not None:
            kept.append((parent, attr, parts.embed, embed))
        setattr(parent, attr, embed)
    if not is_last:
        parent, attr = _owner(parts.inner, parts.lm_head)
        lm_head = _PPHeadStub(parts.lm_head)
        if kept is not None:
            kept.append((parent, attr, parts.lm_head, lm_head))
        setattr(parent, attr, lm_head)
    pp_stage._unsplit = [(name, m if kept is not None else m.cpu()) for name, m in unsplit]
    # Norms before the layer list feed the first stage, later ones the last; frozen on non-owner stages.
    order = list(parts.decoder._modules)
    foreign = list(ple_foreign)
    for name, norm in parts.norms:
        input_side = order.index(name) < order.index(parts.layers_name)
        owner = parts.adapter.owner_layer(name) if parts.adapter is not None else None
        if owner is not None:
            mine = (
                owner in owned
            )  # Inkling-2-Mini's message_input: the stage holding the looped layers
        else:
            mine = is_first if input_side else is_last
        if not mine:
            for p in norm.parameters():
                p.requires_grad_(False)
            foreign.append(norm)
    # Adapter keys of norms another stage trains: that stage's copy is the one saved.
    pp_stage._foreign_prefixes = tuple(
        name + "." for name, module in model.named_modules() if any(module is f for f in foreign)
    )
    # The stage object must not keep a dropped embedding / lm_head alive.
    parts = pp_stage.parts = dataclasses.replace(parts, embed = embed, lm_head = lm_head)
    if stages_per_rank > 1:
        pp_stage.stage_modules = _local_stage_modules(pp_stage, parts, owned)
        pp_stage.module = pp_stage.stage_modules[0]
    if preloaded is not None:
        release_preload_guards(preloaded)  # the placeholder layers / embedding / head are gone now
    info = {
        "size": pp,
        "rank": rank,
        "layers": (start, end),
        "bounds": bounds,
        "source": parts.source,
        "schedule": schedule,
        "stages_per_rank": stages_per_rank,
        "local_stages": tuple(local),
    }
    inner = parts.inner
    for level in _model_chain(model):
        level.__dict__[_PP_FLAG] = info
        level.__dict__["_unsloth_pp_stage"] = pp_stage
        if callable(getattr(level, "generate", None)):
            if kept is not None:
                from .pp_env import replica_generate
                level.__dict__["generate"] = replica_generate(level, level.__dict__.get("generate"))
            else:
                level.__dict__["generate"] = _refuse_generate
        for name in ("merge_and_unload", "unload"):
            if callable(getattr(level, name, None)):
                level.__dict__[name] = _refuse_peft_unload(level, name)
    del inner
    if kept is not None:
        from .pp_env import offload_kept
        pp_stage._kept = kept
        offload_kept(pp_stage)
    for level in _model_chain(model):
        level.__dict__.pop("_unsloth_checkpointing_holders", None)
    import gc

    gc.collect()  # The dropped layers sit in reference cycles: free their weights now.
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if (dist.get_rank() if dist.is_initialized() else rank) == 0:
        print(
            f"Unsloth: pipeline parallel over {pp} ranks x {stages_per_rank} stages ({schedule}, "
            f"{n_microbatches} micro-batches, {parts.source} parts): decoder layers per stage "
            f"{[e - s for s, e in bounds]}"
            + (", tied embeddings kept on the first and last stage" if parts.tied else "")
            + (
                f"; text only, towers kept out of the pipeline ({', '.join(n for _, n, _ in parts.towers)})"
                if parts.towers
                else ""
            )
            + (
                "; per-layer inputs: table columns per stage, the projection sent from the first stage"
                if parts.ple is not None
                else ""
            )
            + (
                "; compiled backward graphs built without donated buffers inside each step (zero bubble runs "
                "autograd.grad with retain_graph)"
                if donated_off
                else ""
            )
            + "."
        )
    return pp_stage
