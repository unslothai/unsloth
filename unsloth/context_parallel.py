# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

from __future__ import annotations

import ast
import contextlib
import functools
import os
import re
import sys
import threading
import types
import weakref
from typing import Iterator, Optional

import torch
import torch.nn.functional as F
import torch.distributed as dist

try:
    from torch.distributed.tensor.experimental import context_parallel
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor
except (ImportError, AttributeError):
    context_parallel = None
    DeviceMesh = None
    DTensor = None

try:
    # Re-exported from _context_parallel._attention on torch >= 2.10; defined here on 2.7 - 2.9.
    from torch.distributed.tensor.experimental._attention import _cp_options, set_rotate_method
except (ImportError, AttributeError):
    _cp_options = None
    set_rotate_method = None

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
except ImportError:
    SDPBackend = None
    sdpa_kernel = None

_CP_BACKENDS = ("auto", "ring", "ulysses")
_ROTATE_METHODS = ("allgather", "alltoall")


def _torch_supports_context_parallel() -> bool:
    from packaging.version import Version
    return context_parallel is not None and Version(
        Version(torch.__version__).base_version
    ) >= Version("2.7.0")


def _ring_sdpa_backends(efficient = False):
    # Math kernel is not ringed; efficient is fp32-only (torch 2.14 fp16/bf16 dq/dk bug).
    if SDPBackend is None:
        return None
    backends = [SDPBackend.FLASH_ATTENTION]
    if efficient:
        backends.append(SDPBackend.EFFICIENT_ATTENTION)
    cudnn = getattr(SDPBackend, "CUDNN_ATTENTION", None)
    op = getattr(torch.ops.aten, "_scaled_dot_product_cudnn_attention", None)
    if cudnn is not None and op is not None:
        try:
            from torch.distributed.tensor.experimental._context_parallel import _attention
        except ImportError:
            try:
                from torch.distributed.tensor.experimental import _attention
            except ImportError:
                _attention = None
        handled = getattr(_attention, "custom_ops", None)
        if isinstance(handled, dict) and op.default in handled:
            backends.append(cudnn)
    return backends


def _compute_dtype(model):
    config = getattr(model, "config", None)
    for c in (getattr(config, "text_config", None), config):
        dtype = getattr(c, "dtype", None) or getattr(c, "torch_dtype", None)
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype, None)
        if isinstance(dtype, torch.dtype):
            return dtype
    return getattr(model, "dtype", None)


def _cp_replaced_functions():
    # torch's CP registry of SDPA wrappers: _context_parallel._attention (>= 2.10) or experimental._attention.
    modules = []
    try:
        from torch.distributed.tensor.experimental._context_parallel import _attention as new_layout
        modules.append(new_layout)
    except ImportError:
        pass
    try:
        from torch.distributed.tensor.experimental import _attention as old_layout
        modules.append(old_layout)
    except ImportError:
        pass
    for module in modules:
        registry = getattr(module, "_replaced_functions", None)
        if isinstance(registry, dict):
            return registry
    return None


def context_parallel_options(config) -> tuple:
    size = getattr(config, "context_parallel_size", 1)
    size = 1 if size is None else size
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ValueError(
            f"Unsloth: context_parallel_size must be a positive integer, got {size!r}."
        )
    backend = getattr(config, "context_parallel_backend", None) or "auto"
    if backend not in _CP_BACKENDS:
        raise ValueError(
            f"Unsloth: context_parallel_backend must be one of {_CP_BACKENDS}, got {backend!r}."
        )
    rotate_method = getattr(config, "context_parallel_rotate_method", None) or "allgather"
    if rotate_method not in _ROTATE_METHODS:
        raise ValueError(
            "Unsloth: context_parallel_rotate_method must be one of "
            f"{_ROTATE_METHODS}, got {rotate_method!r}."
        )
    return size, backend, rotate_method


# DeepSeek Ulysses forwards build their own masks, so only these layer types and the sliding window are exempt.
_ULYSSES_OWN_MASK_LAYER_TYPES = {
    "deepseek_v32": ("deepseek_sparse_attention", "indexed_attention"),
    "deepseek_v4": (
        "sliding_attention",
        "compressed_sparse_attention",
        "heavily_compressed_attention",
    ),
}


# Model types whose Ulysses mixers refuse packed batches, for a model ID string (no modules to walk yet).
_ULYSSES_HYBRID_PACKING_MODEL_TYPES = {
    "kimi_linear": "KimiDeltaAttention",
    "kimi_k3": "KimiDeltaAttention",
    "minimax": "MiniMaxLightningAttention",
}


def ulysses_packing_blocker(model, model_types = ()) -> Optional[str]:
    """Class name of the first module refusing packed batches, else None; a model ID uses config types."""
    from .utils.ulysses_deepseek import (
        DEEPSEEK_ULYSSES_ATTENTION_CLASSES,
        DEEPSEEK_ULYSSES_MODEL_TYPES,
    )
    from .utils.ulysses_hybrid import is_ulysses_kimi_delta, is_ulysses_lightning

    if not isinstance(model, torch.nn.Module):
        for model_type in model_types or ():
            if model_type in DEEPSEEK_ULYSSES_MODEL_TYPES:
                return DEEPSEEK_ULYSSES_MODEL_TYPES[model_type]
            if model_type in _ULYSSES_HYBRID_PACKING_MODEL_TYPES:
                return _ULYSSES_HYBRID_PACKING_MODEL_TYPES[model_type]
            if model_type in INKLING2_MODEL_TYPES:
                return INKLING2_MODEL_TYPES[model_type]
            if model_type in QWEN4_MODEL_TYPES:
                return QWEN4_MODEL_TYPES[model_type]
            if model_type in NEMOCHONK_MODEL_TYPES:
                return NEMOCHONK_MODEL_TYPES[model_type]
            if model_type in DEEPSEEK_V41_MODEL_TYPES:
                return DEEPSEEK_V41_MODEL_TYPES[model_type]
        return None
    for module in model.modules():
        if (
            type(module).__name__ in DEEPSEEK_ULYSSES_ATTENTION_CLASSES
            or is_ulysses_kimi_delta(module)
            or is_ulysses_lightning(module)
            or is_ulysses_inkling2_attention(module)
            or is_ulysses_qwen4_attention(module)
            or is_ulysses_qwen4_table_layer(module)
            or is_ulysses_nemochonk_attention(module)
            or is_deepseek_v41_attention(module)
        ):
            return type(module).__name__
    return None


def _ddp_ignore_indexer(model, attn_name: str, attention) -> None:
    # Indexer: no grad (discrete top-k); DDP ignores it as CP sets find_unused_parameters off.
    names = [
        f"{attn_name}.{sub}.{p}"
        for sub, module in attention.named_modules()
        if sub.rsplit(".", 1)[-1] == "indexer"
        for p, _ in module.named_parameters()
    ]
    if names:
        ignored = set(getattr(model, "_ddp_params_and_buffers_to_ignore", ()))
        model._ddp_params_and_buffers_to_ignore = sorted(ignored.union(names))


def _keep_layer_out_of_block_compile(model, attn_name: str) -> None:
    # Eager Ulysses is a graph break; a failed fp32 MoE compile raises CheckpointError in V3.2 CP=2.
    parent = attn_name.rpartition(".")[0]
    if not parent:
        return
    from .models._block_compile import _OFF

    model.get_submodule(parent).__dict__["_unsloth_block_mode"] = _OFF


def _model_heads(model):
    """per_layer_config is read first since Gemma 4 global reads raise."""
    config = getattr(model, "config", None)
    text = getattr(config, "text_config", None) or config
    if not isinstance(getattr(text, "num_attention_heads", None), int):
        return []
    counts = set()
    try:
        # The per-layer view's len() reads num_hidden_layers, which remote-code ChatGLM configs do not define.
        layers = list(getattr(text, "per_layer_config", None) or ())
    except (AttributeError, TypeError):
        layers = []
    for layer in layers or [text]:
        heads = getattr(layer, "num_attention_heads", None)
        heads = heads if isinstance(heads, int) else text.num_attention_heads
        kv = getattr(layer, "num_key_value_heads", None)
        counts.add((heads, kv if isinstance(kv, int) and kv > 0 else heads))
    # Without a per-layer view (older Gemma 4 configs), global layers may have their own KV head count.
    global_kv = getattr(text, "num_global_key_value_heads", None)
    layer_types = getattr(text, "layer_types", None) or ()
    if (
        not layers
        and isinstance(global_kv, int)
        and global_kv > 0
        and getattr(text, "attention_k_eq_v", False)
        and (not layer_types or "full_attention" in layer_types)
    ):
        counts.add((text.num_attention_heads, global_kv))
    return sorted(counts)


def _ulysses_head_plans(
    model,
    size: int,
    tp: int = 1,
    padded: bool = False,
) -> None:
    # Each tensor parallel rank holds heads / tp, and kv heads / tp or all of them when not divisible.
    plan = ulysses_padded_head_plan if padded else ulysses_head_plan
    for heads, kv in _model_heads(model):
        plan(heads // tp, kv // tp if kv % tp == 0 else kv, size)


def _pads_ulysses_heads(model) -> bool:
    """Only Unsloth's own attention forwards (utils/ulysses.py) can run zero-padded Ulysses heads."""
    return (
        isinstance(model, torch.nn.Module)
        and _uses_unsloth_attention(model)
        and not _stateful_mixers(model)
    )


def _auto_padded_ulysses_enabled() -> bool:
    # Kill switch: UNSLOTH_CP_AUTO_PADDED_ULYSSES=0 restores ring for heads that do not split over cp.
    import os
    value = os.environ.get("UNSLOTH_CP_AUTO_PADDED_ULYSSES", "1").strip().lower()
    return value not in ("0", "false", "no", "off")


def packs_rows(config) -> Optional[bool]:
    """False only when the trainer arguments turn both packing and padding-free off; None when unknown."""
    if config is None:
        return None
    if isinstance(config, dict):
        packing, padding_free = config.get("packing"), config.get("padding_free")
    else:
        packing = getattr(config, "packing", None)
        padding_free = getattr(config, "padding_free", None)
    if packing is False and padding_free is False:
        return False
    return True if (packing or padding_free) else None


def resolve_cp_backend(
    backend,
    size: int,
    model = None,
    tp: int = 1,
    rl: bool = False,
    packed: Optional[bool] = None,
) -> str:
    """Outside RL, 'auto' is Ulysses, or ring when heads do not split over cp and are not padded."""
    backend = backend or "auto"
    if backend != "auto" or size <= 1:
        return backend
    if rl:
        return "ulysses"
    try:
        _ulysses_head_plans(model, size, tp)
    except ValueError:
        # Never read this rank's GPU here: ranks with mixed GPUs must agree on the backend.
        if packed is not False and _auto_padded_ulysses_enabled() and _pads_ulysses_heads(model):
            try:
                _ulysses_head_plans(model, size, tp, padded = True)
            except ValueError:
                return "ring"
            return "ulysses"
        return "ring"
    return "ulysses"


def _unsupported_attention(
    config,
    backend = "ring",
    generic = False,
) -> Optional[str]:
    # Ring and fast Llama refuse mask, window, softcap; generic Ulysses keeps window, softcap.
    allowed = {"full_attention", "linear_attention"} if backend == "ulysses" else {"full_attention"}
    windows_ok = generic and backend == "ulysses"
    if windows_ok:
        allowed = allowed | {"sliding_attention"}
    configs = [config]
    text_config = getattr(config, "text_config", None)
    if text_config is not None and text_config is not config:
        configs.append(text_config)
    for c in configs:
        if c is None:
            continue
        own_mask = (
            _ULYSSES_OWN_MASK_LAYER_TYPES.get(getattr(c, "model_type", None))
            if backend == "ulysses"
            else None
        )
        layer_types = getattr(c, "layer_types", None)
        if own_mask and layer_types:
            layer_types = [t for t in layer_types if t not in own_mask]
        if layer_types and any(t not in allowed for t in layer_types):
            kinds = sorted({t for t in layer_types if t not in allowed})
            hint = (
                " (use context_parallel_backend = 'ulysses')"
                if kinds == ["linear_attention"]
                else ""
            )
            return f"{', '.join(kinds)} layers{hint}"
        # Any positive window, even with use_sliding_window off: Unsloth's masks read it directly.
        sliding_window = getattr(c, "sliding_window", None)
        if not (own_mask or windows_ok) and (
            (isinstance(sliding_window, int) and sliding_window > 0)
            or getattr(c, "use_sliding_window", None) is True
        ):
            return "sliding window attention"
        if getattr(c, "attention_chunk_size", None):
            return "chunked attention"
        # DeepSeek's own forwards apply no softcap, so it refuses there even on the generic route.
        if (own_mask or not windows_ok) and getattr(c, "attn_logit_softcapping", None):
            return "attention logit softcapping"
    return None


def _unregister_cp_sharding_rules() -> None:
    try:
        from torch.distributed.tensor.experimental._context_parallel._sharding_rules import (
            unregister_cp_sharding_rules,
        )
    except ImportError:
        return
    unregister_cp_sharding_rules(clear_the_cache = False)


# A module global, not a ContextVar: CUDA runs backward (and checkpoint recompute) on another thread.
_ACTIVE_MANAGER: Optional["ContextParallelManager"] = None


def _seq_len_rope(module) -> bool:
    kinds = getattr(module, "rope_type", None)
    kinds = kinds.values() if isinstance(kinds, dict) else (kinds,)
    return any(kind in ("dynamic", "longrope") for kind in kinds)


def _rope_over_full_positions(module) -> None:
    """Dynamic/longrope RoPE needs max(position_ids); slicing full tables would pin them for backward."""
    forward = module.forward

    @functools.wraps(forward)
    def full_positions_forward(x, position_ids, *args, **kwargs):
        manager = get_cp_manager()
        full = getattr(manager, "full_position_ids", None)
        local = position_ids.shape[-1]
        if (
            not isinstance(full, torch.Tensor)
            or full.ndim != 2
            or full.shape != (position_ids.shape[0], local * manager.size)
        ):
            return forward(x, position_ids, *args, **kwargs)
        start = manager.mesh.get_local_rank() * local
        full = full.to(position_ids.device)
        # Cap appended alignment positions so they do not switch LongRoPE factors or dynamic NTK scaling.
        bound = getattr(manager, "position_bound", None)
        if not isinstance(bound, torch.Tensor) or bound.numel() != 1:
            bound = full.max()
        bound = bound.to(device = full.device, dtype = full.dtype)
        ids = torch.cat(
            [full[:, start : start + local].clamp_max(bound), bound.expand(full.shape[0], 1)],
            dim = -1,
        )
        cos, sin = forward(x, ids, *args, **kwargs)
        return cos[:, :local], sin[:, :local]

    module.forward = full_positions_forward
    module._unsloth_cp_full_rope = True


# Before the imports below: on the CPU route they bind this from the partially initialised module.
def get_cp_manager() -> Optional["ContextParallelManager"]:
    return _ACTIVE_MANAGER


from .device_type import DEVICE_TYPE_TORCH
from .utils.ulysses import _document_positions, ulysses_head_plan, ulysses_padded_head_plan
from .utils.ulysses_inkling2 import (
    INKLING2_LAYER_TYPES,
    INKLING2_MODEL_TYPES,
    check_inkling2_heads,
    is_ulysses_inkling2_attention,
    is_ulysses_inkling2_conv,
    wrap_inkling2_attention_forward,
    wrap_inkling2_conv_forward,
)
from .utils.ulysses_deepseek import (
    DEEPSEEK_ULYSSES_ATTENTION_CLASSES,
    wrap_deepseek_attention_forward,
)
from .utils.ulysses_deepseek_v41 import (
    DEEPSEEK_V41_LAYER_TYPES,
    DEEPSEEK_V41_MODEL_TYPES,
    deepseek_v41_group_tokens,
    is_deepseek_v41_attention,
    is_deepseek_v41_text_model,
    wrap_deepseek_v41_attention_forward,
    wrap_deepseek_v41_text_model,
)
from .utils.ulysses_nemochonk import (
    NEMOCHONK_MODEL_TYPES,
    check_nemochonk_heads,
    is_ulysses_nemochonk_attention,
    wrap_nemochonk_attention_forward,
)
from .utils.ulysses_qwen4 import (
    QWEN4_LAYER_TYPES,
    QWEN4_MODEL_TYPES,
    is_ulysses_qwen4_attention,
    is_ulysses_qwen4_table_layer,
    needs_newer_transformers,
    wrap_qwen4_attention_forward,
    wrap_qwen4_table_layer,
)
from .utils.ulysses_hybrid import (
    GATED_DELTA_ATTENTION_CLASSES,
    check_ulysses_mixer_heads,
    hf_attention_forward,
    install_hf_attention_wrapper,
    is_hf_registry_attention,
    is_ulysses_gated_delta,
    is_ulysses_mixer,
    wrap_ulysses_mixer_forward,
)

_ULYSSES_OWN_MASK_LAYER_TYPES.update(
    {model_type: INKLING2_LAYER_TYPES for model_type in INKLING2_MODEL_TYPES}
)
_ULYSSES_OWN_MASK_LAYER_TYPES.update(
    {model_type: DEEPSEEK_V41_LAYER_TYPES for model_type in DEEPSEEK_V41_MODEL_TYPES}
)
_ULYSSES_OWN_MASK_LAYER_TYPES.update(
    {model_type: QWEN4_LAYER_TYPES for model_type in QWEN4_MODEL_TYPES}
)

# shift_labels is built before sharding so each shard's last token keeps its next-token target.
_BUFFER_NAMES = ("input_ids", "attention_mask", "labels", "position_ids", "shift_labels")
_PAD_VALUES = {"labels": -100, "shift_labels": -100, "attention_mask": 0, "input_ids": 0}
_MULTIMODAL_INPUTS = (
    "pixel_values",
    "pixel_values_videos",
    "image_grid_thw",
    "video_grid_thw",
    "input_features",
)


def _multimodal_inputs(inputs: dict) -> list:
    return sorted(
        name
        for name, value in inputs.items()
        if value is not None and (name in _MULTIMODAL_INPUTS or name.startswith("pixel_values"))
    )


# These models pass language_model nothing per token but inputs_embeds and position_ids.
_MEDIA_CP_MODEL_TYPES = frozenset(("qwen2_vl", "qwen2_5_vl"))
_MEDIA_CP_INPUTS = frozenset(
    ("pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw")
)
_MEDIA_ROW_BUFFERS = ("mm_token_type_ids", "token_type_ids")
_MEDIA_CP_SHARDS = [0]


def _media_cp_enabled() -> bool:
    import os
    return os.environ.get("UNSLOTH_CP_MEDIA", "1") != "0"


def _media_language_models(model) -> list:
    config = getattr(model, "config", None)
    if getattr(config, "model_type", None) not in _MEDIA_CP_MODEL_TYPES:
        return []
    return [
        module
        for name, module in model.named_modules()
        if name.rpartition(".")[2] == "language_model" and not _in_media_tower(name)
    ]


def _media_language_model_pre_hook(_module, module_args, module_kwargs):
    manager = get_cp_manager()
    shard = None if manager is None else manager.__dict__.get("_media_shard")
    if shard is None:
        return module_args, module_kwargs
    rank, size, total = shard
    embeds = module_kwargs.get("inputs_embeds")
    if module_args or not isinstance(embeds, torch.Tensor) or embeds.shape[1] != total:
        raise RuntimeError(
            "Unsloth: context parallelism on image / video batches expects the language model to get the "
            f"whole row ({total} tokens) as inputs_embeds."
        )
    local = total // size
    start, end = rank * local, (rank + 1) * local
    module_kwargs["inputs_embeds"] = embeds[:, start:end].contiguous()
    positions = module_kwargs.get("position_ids")
    if not isinstance(positions, torch.Tensor) or positions.shape[-1] != total:
        raise RuntimeError(
            "Unsloth: context parallelism on image / video batches needs the model's whole-row M-RoPE "
            f"position_ids, got {None if positions is None else tuple(positions.shape)} for a {total} token "
            "row. Pass mm_token_type_ids from the processor."
        )
    module_kwargs["position_ids"] = positions[..., start:end].contiguous()
    mask = module_kwargs.get("attention_mask")
    if isinstance(mask, torch.Tensor) and mask.ndim == 2 and mask.shape[1] == total:
        module_kwargs["attention_mask"] = mask[:, start:end].contiguous()
    cache_position = module_kwargs.get("cache_position")
    if isinstance(cache_position, torch.Tensor) and cache_position.shape[-1] == total:
        module_kwargs["cache_position"] = cache_position[..., start:end].contiguous()
    _MEDIA_CP_SHARDS[0] += 1
    return module_args, module_kwargs


_INSTALLED_MESH = []
_INSTALLED_PARALLELISM_CONFIG = []


def _stateful_mixers(model) -> list:
    from .utils.packing import _iter_stateful_mixers
    if not isinstance(model, torch.nn.Module):
        return []
    # Qwen4's n-gram table layers get the tokens and states before their shard: no scan to split.
    return [
        (m, kind) for m, kind in _iter_stateful_mixers(model) if not is_ulysses_qwen4_table_layer(m)
    ]


def _positions_restart(position_ids, attention_mask) -> bool:
    restart = position_ids[:, 1:] <= position_ids[:, :-1]
    if isinstance(attention_mask, torch.Tensor) and attention_mask.shape == position_ids.shape:
        # Right padding may carry any positions; only steps between real tokens count.
        valid = attention_mask.bool()
        restart = restart & valid[:, 1:] & valid[:, :-1]
    return bool(restart.any())


def _hybrid_config_blocker(model) -> Optional[str]:
    config = getattr(model, "config", None)
    # vision_config is allowed (Qwen3.5 ships one); image / video batches are checked in _prepare_inputs.
    text_config = getattr(config, "text_config", None) or config
    if getattr(text_config, "output_router_logits", False) and _cp_router_aux_target(model) is None:
        # The load balancing loss is a product of per-sequence means, not a sum over shards.
        return "the MoE router auxiliary loss (output_router_logits)"
    if any(
        isinstance(getattr(m, "experts", None), torch.nn.ModuleList) and not _runs_every_expert(m)
        for m in model.modules()
    ):
        # Experts run only when routed; unused ones stall DDP if find_unused_parameters is off.
        return (
            "sparse MoE layers with per-expert modules, as transformers 4 builds them (transformers 5 fuses them: "
            "pip install -U transformers, or drop cp)"
        )
    return None


# Each cp rank sees only its shard's router logits, so the statistics are summed over the cp group.
def _cp_router_aux_enabled() -> bool:
    import os
    return os.environ.get("UNSLOTH_CP_ROUTER_AUX", "1") != "0"


def _causal_lm(model):
    if not isinstance(model, torch.nn.Module):
        return None
    for module in model.modules():
        if "router_aux_loss_coef" in vars(module):
            return module
    return None


def _forward_functions(owner):
    """Zoo's compiled CausalLM forward delegates to a module-level `<Class>_forward`."""
    found, todo = (
        [],
        [(owner.__dict__.get("forward"), 1), (getattr(type(owner), "forward", None), 1)],
    )
    while todo:
        fn, depth = todo.pop(0)
        for _ in range(8):
            fn = getattr(fn, "__func__", fn)
            code = getattr(fn, "__code__", None)
            if code is None:
                break
            if fn not in found:
                found.append(fn)
                scope = getattr(fn, "__globals__", None) or {}
                if depth > 0:
                    todo.extend(
                        (scope[name], depth - 1)
                        for name in code.co_names
                        if name.endswith("_forward") and callable(scope.get(name))
                    )
            fn = getattr(fn, "__wrapped__", None)
    return found


def _forward_globals(owner):
    # TRL's fused-head forward names load_balancing_loss_func without defining it: skip such globals.
    for fn in _forward_functions(owner):
        if "load_balancing_loss_func" in fn.__code__.co_names and callable(
            fn.__globals__.get("load_balancing_loss_func")
        ):
            return fn.__globals__
    return None


def _cp_router_aux_target(model):
    """(globals, original load_balancing_loss_func) of the CausalLM forward, or None."""
    if not _cp_router_aux_enabled():
        return None
    from .models.moe_router_aux import _router_loss_owner

    inner = _router_loss_owner(model)
    config = getattr(inner, "config", None)
    text = getattr(config, "text_config", None) or config
    family = str(getattr(text, "model_type", "") or "").removesuffix("_text")
    from .parallel_capabilities import CP_ROUTER_AUX_FAMILIES

    if inner is None or family not in CP_ROUTER_AUX_FAMILIES:
        return None
    scope = _forward_globals(inner)
    if scope is None:
        return None
    original = scope.get("load_balancing_loss_func")
    original = getattr(original, "_unsloth_cp_original", original)
    # Vision language classes read them from the text config at each forward.
    num_experts = getattr(inner, "num_experts", None) or getattr(text, "num_experts", None)
    top_k = getattr(inner, "num_experts_per_tok", None) or getattr(
        text, "num_experts_per_tok", None
    )
    if not callable(original) or not isinstance(num_experts, int) or not isinstance(top_k, int):
        return None
    from .models.pp_native import _statistics_match_transformers

    if not _statistics_match_transformers(None, num_experts, top_k, reference = original):
        return None
    return scope, original


class _SumOverGroup(torch.autograd.Function):
    """All-reduce (sum) whose backward also sums: each shard gets the gradient of all peers' terms."""

    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        out = x.detach().clone()
        dist.all_reduce(out, group = group)
        return out

    @staticmethod
    def backward(ctx, grad):
        grad = grad.contiguous().clone()
        dist.all_reduce(grad, group = ctx.group)
        return grad, None


def _cp_packed_tail_mask(manager, rows: int, device) -> Optional[torch.Tensor]:
    """Shards are contiguous: rank r holds [r * rows, (r + 1) * rows); packed_seq_lengths stays global."""
    from .models.moe_router_aux import _packed_mask_enabled, _packed_real_tokens

    lengths = getattr(manager, "packed_seq_lengths", None)
    if (
        not _packed_mask_enabled()
        or not torch.is_tensor(lengths)
        or lengths.dim() != 1
        or not lengths.numel()
    ):
        return None
    start = manager.mesh.get_local_rank() * rows
    positions = torch.arange(start, start + rows, device = device)
    if torch.compiler.is_compiling():
        # A tensor comparison: no data-dependent branch, no specialization on each document split.
        return (positions < lengths.sum().to(device)).reshape(1, -1)
    used = _packed_real_tokens(lengths)
    if used >= start + rows:
        return None
    return (positions < used).reshape(1, -1)


def _cp_load_balancing_loss(original):
    @functools.wraps(original)
    def load_balancing_loss_func(
        gate_logits,
        num_experts = None,
        top_k = 2,
        attention_mask = None,
    ):
        manager = _ACTIVE_MANAGER
        scale = getattr(manager, "router_aux_scale", None)
        if (
            scale is None
            or manager.size <= 1
            or not isinstance(gate_logits, tuple)
            or not gate_logits
        ):
            return original(gate_logits, num_experts, top_k, attention_mask)
        if not manager.in_training_step:
            # The 1 / cp offsets the world-size factor training_step puts on the loss; evaluation has none.
            scale = 1.0
        from .models.pp_native import _load_balancing_from_statistics, _router_statistics

        if torch.is_grad_enabled() and not any(g.requires_grad for g in gate_logits):
            # Reentrant checkpointing runs the layers under no_grad: the loss would add a value but no gradient.
            raise ValueError(
                "Unsloth: context parallelism forms the router auxiliary loss over the cp group only with "
                "gradient checkpointing off, Unsloth's checkpointing (use_gradient_checkpointing = 'unsloth', "
                "which checkpoints MoE models non-reentrantly) or gradient_checkpointing_kwargs = "
                "{'use_reentrant': False}; reentrant checkpointing would drop its gradient. Or train without "
                "the auxiliary loss (router_aux_loss_coef = 0.0 in SFTConfig)."
            )
        rows = gate_logits[0].shape[0]
        if manager.router_aux_full_mask and attention_mask is not None:
            # DPO shards inside the decoder, so the calling CausalLM still holds the mask of the whole rows.
            pad = (-attention_mask.shape[1]) % (manager.size * manager.align)
            attention_mask = torch.nn.functional.pad(attention_mask, (0, pad))
            attention_mask = attention_mask.chunk(manager.size, dim = 1)[
                manager.mesh.get_local_rank()
            ]
        if attention_mask is not None and (
            not isinstance(attention_mask, torch.Tensor)
            or attention_mask.dim() != 2
            or attention_mask.numel() != rows
        ):
            raise ValueError(
                "Unsloth: context parallelism forms the router auxiliary loss from a 2-D [batch, seq] attention "
                f"mask of the shard's {rows} tokens, got "
                f"{tuple(attention_mask.shape) if isinstance(attention_mask, torch.Tensor) else type(attention_mask).__name__}."
            )
        # The tokens context parallel appended to reach the cp multiple are not in the one-process batch.
        real = manager.real_token_mask(rows)
        mask = None if attention_mask is None else attention_mask.reshape(1, -1).ne(0)
        if real is not None:
            real = real.reshape(1, -1).to(gate_logits[0].device)
            mask = real if mask is None else mask.to(real.device) & real
        tail = _cp_packed_tail_mask(manager, rows, gate_logits[0].device)
        if tail is not None:
            mask = tail if mask is None else mask.to(tail.device) & tail
        stats = _router_statistics(gate_logits, num_experts, top_k, mask)
        stats = _SumOverGroup.apply(stats, manager.mesh.get_group())
        return _load_balancing_from_statistics(stats, num_experts) * scale

    load_balancing_loss_func._unsloth_cp_original = original
    return load_balancing_loss_func


def _router_aux_scale(trainer, size: int) -> float:
    """Zoo's forward and TRL >= 1.15 already average peers; a plain forward would count it per peer: 1 / cp."""
    from .models.moe_router_aux import _router_loss_owner
    from .models.pp_env import _compute_loss_adds_router_aux

    inner = _router_loss_owner(getattr(trainer, "model", None))
    if inner is not None and any(
        "unsloth_ga_scale_aux_loss" in fn.__code__.co_names + fn.__code__.co_freevars
        for fn in _forward_functions(inner)
    ):
        return 1.0
    compute_loss = getattr(type(trainer), "compute_loss", None)
    if getattr(compute_loss, "_unsloth_cpu", False) and _compute_loss_adds_router_aux(compute_loss):
        return 1.0
    return 1.0 / size


def _install_in_local_import(model, rl: bool = False) -> None:
    """TRL's chunked loss forward imports Mixtral's loss inside its body, so Mixtral's module must be patched."""
    from .models.moe_router_aux import _router_loss_owner

    name = "load_balancing_loss_func"
    if rl or any(
        name in fn.__code__.co_names and name not in fn.__globals__
        for fn in _forward_functions(_router_loss_owner(model))
    ):
        from transformers.models.mixtral import modeling_mixtral
        if not hasattr(modeling_mixtral.load_balancing_loss_func, "_unsloth_cp_original"):
            modeling_mixtral.load_balancing_loss_func = _cp_load_balancing_loss(
                modeling_mixtral.load_balancing_loss_func
            )


def _install_cp_router_aux(
    trainer,
    manager,
    rl: bool = False,
) -> None:
    """With ``rl`` (DPO) every peer holds the whole loss, so the auxiliary loss is not divided by cp."""
    if not getattr(trainer, "_unsloth_cp_router_aux", False):
        return
    target = _cp_router_aux_target(getattr(trainer, "model", None))
    if target is None or manager.backend != "ulysses":
        raise RuntimeError("Unsloth: the context parallel router auxiliary loss lost its target.")
    scope, original = target
    if getattr(scope.get("load_balancing_loss_func"), "_unsloth_cp_original", None) is not original:
        scope["load_balancing_loss_func"] = _cp_load_balancing_loss(original)
    _install_in_local_import(getattr(trainer, "model", None), rl)
    manager.router_aux_scale = 1.0 if rl else _router_aux_scale(trainer, manager.size)
    manager.router_aux_full_mask = rl


def _runs_every_expert(block) -> bool:
    # Remote MoE (Kimi-Linear) gives unrouted experts zero grads under CP unless ep_size > 1.
    if (getattr(block, "ep_size", 1) or 1) > 1:
        return False
    return getattr(getattr(type(block), "forward", None), "_unsloth_remote_moe_shim", False)


_EXPERT_TOKENS = "_unsloth_cp_expert_tokens"
_EXPERT_STEPPED = "_unsloth_cp_expert_stepped"


def record_expert_tokens(block, token_counts) -> None:
    # Counts accumulate since the grad was last None; checkpoint recompute may double count, only > 0 matters.
    if not torch.is_grad_enabled():
        return
    if block.__dict__.pop(_EXPERT_STEPPED, False):
        # First forward after an optimizer step (and the zero_grad after it).
        start_expert_window([block])
    seen = block.__dict__.get(_EXPERT_TOKENS)
    block.__dict__[_EXPERT_TOKENS] = (
        token_counts.detach().clone() if seen is None else seen.add_(token_counts)
    )


def forget_expert_tokens(block) -> None:
    # Non-CP forward: None expert grads are already single-process, so the step must not drop them.
    block.__dict__.pop(_EXPERT_TOKENS, None)
    block.__dict__.pop(_EXPERT_STEPPED, None)


def start_expert_window(blocks) -> None:
    """Forget counts of experts whose grads are None; with set_to_none = False counts carry over."""
    for block in blocks:
        seen = block.__dict__.get(_EXPERT_TOKENS)
        block.__dict__.pop(_EXPERT_STEPPED, None)
        if seen is None:
            continue
        keep = [
            any(p.grad is not None for p in expert.parameters() if p.requires_grad)
            for expert in block.experts
        ]
        if not any(keep):
            del block.__dict__[_EXPERT_TOKENS]
        elif not all(keep):
            seen.mul_(torch.tensor(keep, dtype = seen.dtype, device = seen.device))


def drop_idle_expert_grads(blocks, group = None) -> int:
    """Set .grad None on experts no rank routed to, among CP-counted blocks; CP off keeps all."""
    # Counted if a CP forward ran since the last step and no non-CP one since; CP peers agree.
    blocks = [
        b
        for b in blocks
        if b.__dict__.get(_EXPERT_TOKENS) is not None and not b.__dict__.get(_EXPERT_STEPPED)
    ]
    if not blocks:
        return 0
    counts = []
    for block in blocks:
        seen = block.__dict__[_EXPERT_TOKENS]
        # The next forward starts a new window (start_expert_window), after the trainer's zero_grad.
        block.__dict__[_EXPERT_STEPPED] = True
        counts.append(seen.to(torch.long))
    device = counts[0].device
    total = torch.cat([c.to(device) for c in counts])
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(total, group = group)
    idle = total.eq(0).tolist()
    dropped = 0
    offset = 0
    for block in blocks:
        for expert_index, expert in enumerate(block.experts):
            if idle[offset + expert_index]:
                for param in expert.parameters():
                    param.grad = None
                dropped += 1
        offset += len(block.experts)
    return dropped


def install_idle_expert_grad_hook(
    optimizer,
    model,
    group = None,
    window = None,
) -> bool:
    """Step pre-hook after backward; count window advances even when GradScaler skips optimizer.step()."""
    while not isinstance(optimizer, torch.optim.Optimizer) or (
        # accelerate's AcceleratedOptimizer subclasses Optimizer but steps the one it wraps.
        isinstance(getattr(optimizer, "optimizer", None), torch.optim.Optimizer)
    ):
        optimizer = getattr(optimizer, "optimizer", None)
        if optimizer is None:
            return False
    blocks = optimizer.__dict__.get("_unsloth_idle_expert_blocks")
    if blocks is None:
        if not isinstance(model, torch.nn.Module):
            return False
        found = [
            m
            for m in model.modules()
            if isinstance(getattr(m, "experts", None), torch.nn.ModuleList)
            and _runs_every_expert(m)
        ]
        if not found:
            return False
        blocks = [weakref.ref(b) for b in found]

        def hook(_optimizer, _args, _kwargs):
            drop_idle_expert_grads([b for b in (ref() for ref in blocks) if b is not None], group)

        optimizer.__dict__["_unsloth_idle_expert_blocks"] = blocks
        optimizer.__dict__["_unsloth_idle_expert_hook"] = optimizer.register_step_pre_hook(hook)
    if window is not None and optimizer.__dict__.get("_unsloth_idle_expert_window") != window:
        optimizer.__dict__["_unsloth_idle_expert_window"] = window
        start_expert_window([b for b in (ref() for ref in blocks) if b is not None])
    return True


def _optimizer_window(trainer):
    # global_step is fixed across accumulation micro-batches and advances on each step attempt.
    return getattr(getattr(trainer, "state", None), "global_step", None)


def _in_media_tower(name: str) -> bool:
    # Media towers run whole on every rank (Gemma 4's towers also name theirs self_attn).
    return not _MEDIA_TOWER_NAMES.isdisjoint(name.split("."))


def _attention_modules(model) -> list:
    if not hasattr(model, "named_modules"):
        return []
    return [
        module
        for name, module in model.named_modules()
        if name.endswith("self_attn") and not _in_media_tower(name)
    ]


def _uses_unsloth_attention(model, rl = False) -> bool:
    """With rl, the forwards must be marked for DPO / GRPO."""
    from .models.llama import running_forward
    from .utils.attention_dispatch import is_context_parallel_attention

    modules = _attention_modules(model)
    return bool(modules) and all(
        is_context_parallel_attention(running_forward(m), rl) for m in modules
    )


def _generic_hf_attention(model) -> bool:
    """Every attention layer dispatches through ALL_ATTENTION_FUNCTIONS or has its own DeepSeek Ulysses forward."""
    if not isinstance(model, torch.nn.Module) or _stateful_mixers(model):
        return False
    modules = _attention_modules(model)
    return bool(modules) and all(
        is_hf_registry_attention(m) or type(m).__name__ in DEEPSEEK_ULYSSES_ATTENTION_CLASSES
        for m in modules
    )


def _supports_context_parallel(
    model,
    backend = "ring",
    generic = True,
) -> bool:
    if _uses_unsloth_attention(model):
        return not _stateful_mixers(model)
    if backend != "ulysses" or _hybrid_config_blocker(model) is not None:
        return False
    if _inkling2_model(model):
        return _inkling2_ulysses_ready(model)
    modules = _attention_modules(model)
    if modules and all(
        is_ulysses_nemochonk_attention(m) or is_deepseek_v41_attention(m) for m in modules
    ):
        return True
    mixers = _stateful_mixers(model)
    if mixers:
        # Kimi-Linear names its delta attention layers self_attn too; its MLA layers are generic HF attention.
        return all(is_ulysses_mixer(m) for m, _ in mixers) and all(
            type(m).__name__ in GATED_DELTA_ATTENTION_CLASSES
            or is_ulysses_qwen4_attention(m)
            or is_hf_registry_attention(m)
            for m in _attention_modules(model)
            if not is_ulysses_mixer(m)
        )
    return generic and _generic_hf_attention(model)


def _inkling2_model(model) -> bool:
    return isinstance(model, torch.nn.Module) and any(
        is_ulysses_inkling2_attention(m) for m in model.modules()
    )


# Loss -> how many arguments it takes by position before size_average, reduction or the count.
_MEAN_LOSSES = {"CrossEntropyLoss": 1, "cross_entropy": 3, "loss_function": 3}
_MEAN_LOSS_KEYWORDS = frozenset(
    "input target logits labels shift_labels vocab_size weight ignore_index label_smoothing".split()
)


def _takes_own_mean(source) -> bool:
    """True only if certain: the one loss is PyTorch's mean over this GPU's shift_labels, returned as it is."""
    import ast
    import textwrap

    def name(node):
        return getattr(node, "attr", getattr(node, "id", None))

    def reads_shift_labels(call):
        return any(k.arg == "shift_labels" for k in call.keywords) or any(
            "shift_labels" in (getattr(n, "id", None), getattr(n, "value", None))
            for value in (*call.args, *call.keywords)
            for n in ast.walk(value)
        )

    nodes = list(ast.walk(ast.parse(textwrap.dedent(source))))
    parent = {child: n for n in nodes for child in ast.iter_child_nodes(n)}
    calls = [n for n in nodes if isinstance(n, ast.Call)]
    named = [n for n in nodes if name(n) in _MEAN_LOSSES]
    takers = [c for c in calls if name(c.func) not in ("get", "pop") and reads_shift_labels(c)]
    if len(named) != 1 or len(takers) != 1:
        return False
    maker, loss = parent[named[0]], takers[0]
    if (
        getattr(maker, "func", None) is not named[0]
        or len(maker.args) > _MEAN_LOSSES[name(named[0])]
        or any(isinstance(a, ast.Starred) for a in maker.args)
        or not all(
            k.arg in _MEAN_LOSS_KEYWORDS
            or (k.arg == "reduction" and getattr(k.value, "value", None) == "mean")
            for k in maker.keywords
        )
    ):
        return False

    def others(variable):
        return [n for n in nodes if getattr(n, "id", None) == variable.id and n is not variable]

    def kept_in(call):
        """The variable of `variable = call`."""
        up = parent[call]
        target = up.targets[0] if isinstance(up, ast.Assign) and len(up.targets) == 1 else None
        return target if isinstance(target, ast.Name) else None

    if name(named[0]) != "CrossEntropyLoss":
        if loss is not maker:
            return False
    elif loss.func is not maker:
        module = kept_in(maker)
        if module is None or others(module) != [loss.func]:
            return False

    def harmless(use):
        up = parent[use]
        if isinstance(up, ast.Assign):  # loss = None
            return isinstance(up.value, ast.Constant)
        if isinstance(up, ast.AugAssign):  # loss += aux
            return isinstance(up.op, ast.Add)
        if isinstance(up, ast.Attribute):  # aux.to(loss.device)
            return up.attr in ("device", "dtype")
        if isinstance(
            up, ast.keyword
        ):  # CausalLMOutput(loss = loss), not a helper that may rescale it
            return (name(getattr(parent[up], "func", None)) or "")[:1].isupper()
        return isinstance(use.ctx, ast.Load) and isinstance(
            up, (ast.Tuple, ast.Return, ast.Compare)
        )

    if isinstance(parent[loss], ast.Return):
        return True
    result = kept_in(loss)
    return result is not None and all(map(harmless, others(result)))


def _shifted_targets_fault(forward) -> str:
    """Returns "cut": the loss ignores shift_labels. "mean": it ignores num_items_in_batch. "": fine, or unreadable."""
    import inspect

    try:
        source = inspect.getsource(forward)
        named = "shift_labels" in inspect.signature(forward).parameters
    except (OSError, TypeError, ValueError):
        return ""
    if not re.search(r"CrossEntropyLoss\(|cross_entropy\(|loss_function\(", source):
        return ""
    if (
        named
        or re.search(r"""['"]shift_labels['"]""", source)
        or re.search(r"loss_function\((?:[^()]|\([^()]*\))*\*\*", source)
    ):
        try:
            own = "num_items_in_batch" not in source and _takes_own_mean(source)
        except SyntaxError:
            return ""
        return "mean" if own else ""
    return "cut" if "num_items_in_batch" in source else "mean"


def _wrapper_reads_count(head) -> bool:
    """A decorator in the model's own code can turn the mean into a share of num_items_in_batch."""
    libraries = (
        "trl",
        "transformers",
        "accelerate",
        "peft",
        "unsloth",
        "unsloth_zoo",
    )  # they only hand it on
    return any(
        "num_items_in_batch"
        in fn.__code__.co_consts + fn.__code__.co_names + fn.__code__.co_varnames
        for fn in _forward_functions(head)
        if str(fn.__globals__.get("__name__")).partition(".")[0] not in libraries
    )


def _check_shifted_targets(model) -> None:
    from .models._utils import _head_forward, _loss_head

    head = _loss_head(model)
    try:
        fault = _shifted_targets_fault(_head_forward(head))
    except ValueError:
        return
    if fault == "mean" and _wrapper_reads_count(head):
        return
    if fault == "mean":
        raise NotImplementedError(
            "Unsloth: context parallelism needs a model whose loss divides by num_items_in_batch. This model's loss "
            "takes its own mean on each GPU, so the loss and the gradients would be about as many times too large as "
            "there are GPUs in one context parallel group. Use context_parallel_size = 1 (cp=1)."
        )
    if fault == "cut" and int(os.environ.get("RANK", "0") or 0) == 0:
        print(
            "Unsloth: This model's own loss does not use shift_labels. Training goes on, but context parallelism "
            "leaves out one target per row at each cut between two GPUs: the last one before the cut. To train on "
            "all targets, use context_parallel_size = 1 (cp=1) or a model class from Transformers."
        )


def _inkling2_loss_takes_kwargs(model) -> bool:
    import inspect

    seen = set()
    while model is not None and id(model) not in seen:
        seen.add(id(model))
        if type(model).__name__.startswith("Inkling2") and _inkling2_model(model):
            try:
                source = inspect.getsource(inspect.unwrap(type(model).forward))
            except (OSError, TypeError):
                return False
            return any(
                "self.loss_function(" in line and "**kwargs)" in line
                for line in source.splitlines()
            )
        getter = getattr(model, "get_base_model", None)
        model = getter() if callable(getter) else getattr(model, "module", None)
    return False


def _inkling2_ulysses_ready(model) -> bool:
    modules = _attention_modules(model)
    return (
        bool(modules)
        and all(is_ulysses_inkling2_attention(m) for m in modules)
        and all(is_ulysses_inkling2_conv(m) for m, _ in _stateful_mixers(model))
    )


def _check_stateful_mixers(model, backend, size) -> None:
    mixers = _stateful_mixers(model)
    if not mixers:
        return
    if backend == "ulysses" and _inkling2_model(model):
        unsupported = sorted(
            {type(m).__name__ for m, _ in mixers if not is_ulysses_inkling2_conv(m)}
        )
        if unsupported:
            raise NotImplementedError(
                f"Unsloth: Ulysses context parallelism on Inkling 2 does not support {unsupported}."
            )
        check_inkling2_heads(model, size)
        return
    if backend != "ulysses":
        kinds = sorted({type(m).__name__ for m, _ in mixers})
        raise NotImplementedError(
            f"Unsloth: ring context parallelism cannot split the sequential scans of {kinds}; "
            "use context_parallel_backend = 'ulysses'."
        )
    unsupported = sorted({type(m).__name__ for m, _ in mixers if not is_ulysses_mixer(m)})
    if unsupported:
        raise NotImplementedError(
            "Unsloth: Ulysses context parallelism supports Gated DeltaNet, Kimi delta and "
            f"Lightning linear attention only, not {unsupported}."
        )
    for module, _ in mixers:
        check_ulysses_mixer_heads(module, size)


def _self_attn_pre_forward_hook(_module, module_args, module_kwargs):
    if get_cp_manager() is not None and "attention_mask" in module_kwargs:
        module_kwargs["attention_mask"] = None
    return module_args, module_kwargs


def _decoder_layer_pre_forward_hook(_module, module_args, module_kwargs):
    # CP never reads the shard-local mask; pass None so a compiled layer keeps one graph.
    if get_cp_manager() is not None and module_kwargs.get("attention_mask") is not None:
        module_kwargs["attention_mask"] = None
    return module_args, module_kwargs


def leave_flex_attention(model) -> str:
    """Returns the attention taken instead, if any. Gemma 2 and 3's flex block masks do not fit head shards."""
    from transformers import PretrainedConfig

    from .models._utils import attention_used_in_training

    configs, outer, sdpa, new = {}, {}, True, ""
    for name, module in model.named_modules():
        if not _in_media_tower(name) and getattr(module, "_supports_sdpa", True) is False:
            sdpa = False
        if isinstance(getattr(module, "config", None), PretrainedConfig):
            outer[id(module.config)] = module.config
        if not name.endswith("self_attn") or _in_media_tower(name):
            continue
        config = getattr(module, "config", None)
        runs = implementation = getattr(config, "_attn_implementation", None)
        if implementation == "eager" and hf_attention_forward(module) is not type(module).forward:
            # Our own forward runs sdpa for Gemma 3 where its config says eager; transformers' forward would not.
            runs = attention_used_in_training(getattr(config, "model_type", ""), implementation)
        if is_hf_registry_attention(module) and (
            implementation == "flex_attention" or (implementation, runs) == ("eager", "sdpa")
        ):
            configs[id(config)] = config
    for config in configs.values():
        softcapped = getattr(config, "attn_logit_softcapping", None) is not None
        new = "sdpa" if sdpa and not softcapped else "eager"
        config._attn_implementation = new
        for owner in outer.values():
            if owner is not config and any(part is config for part in vars(owner).values()):
                # A dict leaves the towers' configs as they are.
                owner._attn_implementation = {"": new}
    return new


class ContextParallelManager:
    backend = "ring"
    rotate_method = "allgather"
    align = 1  # a Ulysses shard holds a multiple of this many tokens
    router_aux_scale = (
        None  # set by _install_cp_router_aux: the router aux loss is formed over the cp group
    )
    router_aux_full_mask = False
    _peers = None
    in_training_step = (
        False  # inside Trainer.training_step (the loss there is multiplied by the world size)
    )

    def __init__(
        self,
        size: int,
        backend: str = "ring",
        rotate_method: str = "allgather",
        fsdp2: bool = False,
        layout = None,
    ):
        if backend == "ulysses":
            from .models._block_compile import pin_compile_on_one_rank
            pin_compile_on_one_rank()
        self.size = size
        self.backend = backend
        self.rotate_method = rotate_method
        self.fsdp2 = fsdp2
        if layout is not None:
            # Tensor parallel splits rows over dp and averages gradients over (dp, cp): install nothing on accelerator.
            if layout.cp != size:
                raise RuntimeError(
                    f"Unsloth: context_parallel_size = {size} but the parallel layout has cp {layout.cp}."
                )
            self.layout = layout
            self.fsdp2 = False
            self.device_mesh = None
            self.mesh = layout.cp_mesh
            return
        self.layout = None
        from .nccl_env import share_default_group_timeout

        share_default_group_timeout()
        world_size = dist.get_world_size()
        # FSDP2 shards over dp_shard x cp; CP peers see other tokens, so grads reduce like DP.
        self.device_mesh = DeviceMesh(
            DEVICE_TYPE_TORCH,
            torch.arange(world_size).reshape(world_size // size, size),
            mesh_dim_names = ("dp_shard" if fsdp2 else "dp_replicate", "cp"),
        )
        if fsdp2:
            self.device_mesh[("dp_shard", "cp")]._flatten("dp_shard_cp")
        self.mesh = self.device_mesh["cp"]

    @property
    def group(self):
        return self.mesh.get_group()

    @property
    def peers(self):
        """The process group of the ranks that hold the same rows (_row_copies)."""
        if self.layout is None or self.layout.tp == 1:
            return self.group
        if self._peers is None:
            self._peers = self.layout.mesh()[("cp", "tp")]._flatten("cp_tp").get_group()
        return self._peers

    def attach_attention_hooks(self, model: torch.nn.Module) -> None:
        self._ring_float32 = _compute_dtype(model) == torch.float32
        if any(
            isinstance(getattr(m, "experts", None), torch.nn.ModuleList) and _runs_every_expert(m)
            for m in model.modules()
        ):
            # Caller padding counts as expert usage in one process, so the mixers keep its activations.
            self._match_caller_padding = True
        if self.backend == "ulysses":
            self.align = deepseek_v41_group_tokens(model)
            media = _media_language_models(model) if _media_cp_enabled() else []
            for module in media:
                if not getattr(module, "_unsloth_cp_media_hooked", False):
                    module.register_forward_pre_hook(
                        _media_language_model_pre_hook, with_kwargs = True, prepend = True
                    )
                    module._unsloth_cp_media_hooked = True
            self._media_ready = bool(media)
            for module, _ in _stateful_mixers(model):
                if is_ulysses_mixer(module):
                    wrap_ulysses_mixer_forward(module, get_cp_manager)
            # Inkling 2's short convolutions, also those inside k / v projections, take a halo from the previous shard.
            for name, module in model.named_modules():
                if not _in_media_tower(name) and is_ulysses_inkling2_conv(module):
                    wrap_inkling2_conv_forward(module, get_cp_manager)
            # Fast forwards exchange inside run_attention; other HF layers run their attention after the exchange.
            generic = not _uses_unsloth_attention(model)
            if generic:
                leave_flex_attention(model)
            for name, module in model.named_modules() if generic else ():
                if _in_media_tower(name):
                    continue
                if _seq_len_rope(module) and not getattr(module, "_unsloth_cp_full_rope", False):
                    _rope_over_full_positions(module)
            for name, module in model.named_modules():
                if _in_media_tower(name):
                    continue
                if name.endswith("self_attn") and is_ulysses_inkling2_attention(module):
                    wrap_inkling2_attention_forward(module, get_cp_manager)
                elif name.endswith("self_attn") and is_ulysses_nemochonk_attention(module):
                    wrap_nemochonk_attention_forward(module, get_cp_manager)
                    _ddp_ignore_indexer(model, name, module)
                    _keep_layer_out_of_block_compile(model, name)
                elif is_deepseek_v41_text_model(module):
                    wrap_deepseek_v41_text_model(module, get_cp_manager)
                elif name.endswith("self_attn") and is_deepseek_v41_attention(module):
                    wrap_deepseek_v41_attention_forward(module, get_cp_manager)
                    _ddp_ignore_indexer(model, name, module)
                    _keep_layer_out_of_block_compile(model, name)
                elif is_ulysses_qwen4_table_layer(module):
                    wrap_qwen4_table_layer(module, get_cp_manager)
                    _keep_layer_out_of_block_compile(model, name)
                elif name.endswith("self_attn") and is_ulysses_qwen4_attention(module):
                    wrap_qwen4_attention_forward(module, get_cp_manager)
                    _ddp_ignore_indexer(model, name, module)
                    _keep_layer_out_of_block_compile(model, name)
                elif (
                    name.endswith("self_attn")
                    and type(module).__name__ in DEEPSEEK_ULYSSES_ATTENTION_CLASSES
                ):
                    wrap_deepseek_attention_forward(module, get_cp_manager)
                    _ddp_ignore_indexer(model, name, module)
                    _keep_layer_out_of_block_compile(model, name)
                elif name.endswith("self_attn") and (
                    type(module).__name__ in GATED_DELTA_ATTENTION_CLASSES
                    or (generic and is_hf_registry_attention(module))
                ):
                    install_hf_attention_wrapper(
                        module, module.config._attn_implementation, get_cp_manager
                    )
        for name, module in list(model.named_modules()):
            if not name.endswith("self_attn") or _in_media_tower(name):
                continue
            if not getattr(module, "_unsloth_cp_hooked", False):
                module.register_forward_pre_hook(
                    _self_attn_pre_forward_hook, with_kwargs = True, prepend = True
                )
                module._unsloth_cp_hooked = True
            # Skip layers with linear_attn: its scan reads the padding mask.
            layer = model.get_submodule(name.rpartition(".")[0]) if "." in name else None
            if (
                layer is not None
                and not hasattr(layer, "linear_attn")
                and not getattr(layer, "_unsloth_cp_mask_hooked", False)
            ):
                layer.register_forward_pre_hook(
                    _decoder_layer_pre_forward_hook, with_kwargs = True, prepend = True
                )
                layer._unsloth_cp_mask_hooked = True

    def _prepare_inputs(self, inputs: dict) -> None:
        input_ids = inputs.get("input_ids")
        if not isinstance(input_ids, torch.Tensor) or inputs.get("inputs_embeds") is not None:
            raise ValueError(
                "Unsloth: context parallelism needs input_ids batches (not inputs_embeds)."
            )
        multimodal = _multimodal_inputs(inputs)
        bsz, seq_len = input_ids.shape
        packed_seq_lengths = inputs.get("packed_seq_lengths")
        ulysses = self.backend == "ulysses"
        media = self._media_reason(inputs, multimodal, ulysses, packed_seq_lengths)
        if media is not None:
            raise ValueError(
                "Unsloth: context parallelism shards text tokens only; batches with image / video "
                f"inputs ({', '.join(multimodal)}) are not supported ({media}). Train on text-only data, "
                "or use context_parallel_size = 1."
            )
        self._media_rows = bool(multimodal)
        if packed_seq_lengths is not None and not ulysses:
            raise ValueError("Unsloth: ring context parallelism does not support packing.")
        if packed_seq_lengths is not None:
            if bsz != 1:
                raise ValueError(f"Unsloth: packed batches must be a single row, got {bsz} rows.")
            used = int(torch.as_tensor(packed_seq_lengths).sum())
            if used > seq_len:
                raise ValueError(
                    f"Unsloth: packed_seq_lengths sum to {used} but the packed row has {seq_len} tokens."
                )
        if inputs.get("output_router_logits") and getattr(self, "router_aux_scale", None) is None:
            raise ValueError(
                "Unsloth: context parallelism does not support the MoE router auxiliary loss "
                "(output_router_logits): it is a product of per-sequence means, not a sum over shards."
            )
        position_ids = inputs.get("position_ids")
        if isinstance(position_ids, torch.Tensor) and position_ids.ndim != 2:
            # Sharding slices dim 1, which is the batch axis of e.g. Qwen3.5's [4, batch, seq] ids.
            raise ValueError(
                f"Unsloth: context parallelism needs 2D [batch, seq] position_ids, got {position_ids.ndim}D."
            )
        if (
            packed_seq_lengths is None
            and isinstance(position_ids, torch.Tensor)
            and position_ids.ndim == 2
            and _positions_restart(position_ids, inputs.get("attention_mask"))
        ):
            # Without lengths, the target crossing each packed document boundary stays supervised.
            if not ulysses:
                raise ValueError(
                    "Unsloth: ring context parallelism does not support packed batches (position_ids "
                    "that restart). Pass unpacked rows, or use context_parallel_backend = 'ulysses' "
                    "with packed_seq_lengths."
                )
            raise ValueError(
                "Unsloth: Ulysses context parallelism needs packed_seq_lengths for packed batches; "
                "position_ids that restart are not enough."
            )
        # .get: a collator may carry the key with None, which would leave positions shard-local.
        if self._media_rows:
            inputs.pop("position_ids", None)
        elif inputs.get("position_ids") is None and packed_seq_lengths is not None:
            inputs["position_ids"] = _document_positions(
                packed_seq_lengths, seq_len, input_ids.device
            )
        elif inputs.get("position_ids") is None:
            inputs["position_ids"] = (
                torch.arange(seq_len, device = input_ids.device).expand(bsz, -1).contiguous()
            )
        mask = inputs.get("attention_mask")
        if isinstance(mask, torch.Tensor) and (
            mask.ndim != 2 or (mask[:, 1:] > mask[:, :-1]).any()
        ):
            raise ValueError(
                "Unsloth: context parallelism needs 2D right-padded attention masks without holes."
            )
        labels = inputs.get("labels")
        if inputs.get("shift_labels") is None and labels is not None:
            # Shard-local labels cannot see document starts on another shard: mask them here.
            from .utils.packing import mask_packed_boundary_labels
            labels = mask_packed_boundary_labels(labels, packed_seq_lengths)
            inputs["shift_labels"] = F.pad(labels, (0, 1), value = -100)[:, 1:].contiguous()
        pad = (-seq_len) % (self.size * self.align if ulysses else 2 * self.size)
        padded = self.__dict__.get("_padded_input_ids")
        prepared = not pad and padded is not None and padded[0]() is input_ids
        self.caller_seq_len = padded[1] if prepared else seq_len
        positions = inputs.get("position_ids")
        self.position_bound = (
            positions[:, : self.caller_seq_len].amax()
            if isinstance(positions, torch.Tensor)
            else None
        )
        if prepared:
            return  # prepared already (prediction_step, then apply): keep the real length
        self._padded_input_ids = None
        if pad:
            for name in _BUFFER_NAMES:
                tensor = inputs.get(name)
                if not isinstance(tensor, torch.Tensor) or tensor.ndim < 2:
                    continue
                if name == "position_ids":
                    extra = tensor[:, -1:] + torch.arange(1, pad + 1, device = tensor.device)
                    inputs[name] = torch.cat([tensor, extra.to(tensor.dtype)], dim = 1)
                else:
                    inputs[name] = F.pad(tensor, (0, pad), value = _PAD_VALUES.get(name, 0))
            for name in _MEDIA_ROW_BUFFERS if self._media_rows else ():
                tensor = inputs.get(name)
                if isinstance(tensor, torch.Tensor) and tensor.ndim == 2:
                    inputs[name] = F.pad(tensor, (0, pad), value = 0)
            # The appended tokens are not in the single-process batch: the MoE must not count their routes.
            self._padded_input_ids = (weakref.ref(inputs["input_ids"]), seq_len)

    def _media_reason(self, inputs, multimodal, ulysses, packed_seq_lengths) -> Optional[str]:
        if not multimodal:
            return None
        if not _media_cp_enabled():
            return "UNSLOTH_CP_MEDIA = 0"
        unsupported = [name for name in multimodal if name not in _MEDIA_CP_INPUTS]
        if unsupported:
            return (
                f"only image / video inputs of Qwen2-VL / Qwen2.5-VL, not {', '.join(unsupported)}"
            )
        if not ulysses:
            return "image / video rows need context_parallel_backend = 'ulysses'"
        if not self.__dict__.get("_media_ready", False):
            return "only Qwen2-VL / Qwen2.5-VL image / video rows are supported"
        if packed_seq_lengths is not None:
            return "packed image / video rows are not supported"
        if inputs.get("position_ids") is not None:
            return (
                "the model builds M-RoPE position_ids from the whole row; do not pass position_ids"
            )
        return None

    def _real_tokens(self, input_ids) -> Optional[torch.Tensor]:
        # [batch, padded seq] True on tokens of the caller's batch, None when nothing was appended.
        padded = self.__dict__.get("_padded_input_ids")
        if padded is None or padded[0]() is not input_ids:
            return None
        positions = torch.arange(input_ids.shape[1], device = input_ids.device)
        return positions.lt(padded[1]).expand(input_ids.shape[0], -1).contiguous()

    def _note_real_tokens(self, local_ids, local) -> None:
        # Same-size forwards OR their masks: counting a pad as real is harmless, a real token as pad is not.
        if not isinstance(local_ids, torch.Tensor):
            return
        masks = self.__dict__.setdefault("_real_token_masks", {})
        key = local_ids.numel()
        flat = None if local is None else local.reshape(-1)
        if key not in masks:
            masks[key] = flat
        elif masks[key] is not None:
            masks[key] = None if flat is None else masks[key] | flat

    def real_token_mask(self, num_tokens: int) -> Optional[torch.Tensor]:
        """Flat mask of the local shard's tokens in the caller's batch, None when all are; valid through backward."""
        return self.__dict__.get("_real_token_masks", {}).get(num_tokens)

    def _clear_real_tokens(self) -> None:
        self.__dict__.pop("_real_token_masks", None)
        self.__dict__.pop("_caller_pad_lengths", None)

    def _note_caller_padding(self, mask) -> None:
        # Real length per row of the caller's mask, keyed by the full sequence shape the mixers see.
        if not getattr(self, "_match_caller_padding", False) or not isinstance(mask, torch.Tensor):
            return
        if mask.ndim != 2:
            return
        padded = self.__dict__.get("_padded_input_ids")
        caller_len = mask.shape[1] if padded is None else padded[1]
        lengths = tuple(int(n) for n in mask.ne(0).sum(1).tolist())
        if all(n >= caller_len for n in lengths):
            return  # no caller padding: the appended tokens are not counted (real_token_mask)
        store = self.__dict__.setdefault("_caller_pad_lengths", {})
        key = tuple(mask.shape)
        seen = store.get(key)
        # Same shape, different padding in one step: the longer length never treats a real token as pad.
        store[key] = lengths if seen is None else tuple(max(a, b) for a, b in zip(seen, lengths))

    def caller_pad_lengths(self, bsz: int, total: int) -> Optional[tuple]:
        """Real tokens per row, None if unpadded; set only when MoE counts see caller padding."""
        store = self.__dict__.get("_caller_pad_lengths")
        # Hashing the (bsz, total) key specialises a compiled layer's shard length: look up only when set.
        return store.get((bsz, total)) if store else None

    @contextlib.contextmanager
    def _rotate_method_scope(self) -> Iterator[None]:
        # Process-wide torch state, read in forward and backward: set per step, restored after.
        rotate_method = self.rotate_method
        if _cp_options is None or set_rotate_method is None:
            if rotate_method != "allgather":
                raise RuntimeError(
                    f"Unsloth: this PyTorch cannot set the ring rotate method to {rotate_method!r}."
                )
            yield
            return
        previous = _cp_options.rotate_method
        set_rotate_method(rotate_method)
        try:
            yield
        finally:
            _cp_options.rotate_method = previous

    def _ulysses_shard(self, inputs: dict) -> None:
        # Contiguous shards; packed_seq_lengths stays global.
        rank = self.mesh.get_local_rank()
        self.full_position_ids = inputs.get("position_ids")  # RoPE / DeepSeek compressor positions
        self.full_attention_mask = inputs.get("attention_mask")  # Qwen4 indexer
        self._note_caller_padding(inputs.get("attention_mask"))
        real = self._real_tokens(inputs.get("input_ids"))
        if real is not None:
            local = real.shape[1] // self.size
            real = real[:, rank * local : (rank + 1) * local]
        media = self.__dict__.get("_media_rows", False)
        total = inputs["input_ids"].shape[1]
        # Media rows: input_ids, mask and position_ids stay whole here; the LM pre-hook shards the decoder inputs.
        self._media_shard = (rank, self.size, total) if media else None
        for name in _BUFFER_NAMES:
            if media and name in ("input_ids", "attention_mask", "position_ids"):
                continue
            tensor = inputs.get(name)
            if isinstance(tensor, torch.Tensor) and tensor.ndim > 1:
                local = tensor.shape[1] // self.size
                inputs[name] = tensor[:, rank * local : (rank + 1) * local].contiguous()
        local_ids = inputs.get("input_ids")
        if media:
            local = total // self.size
            local_ids = local_ids[:, rank * local : (rank + 1) * local]
        self._note_real_tokens(local_ids, real)

    @contextlib.contextmanager
    def _ulysses_scope(self, inputs: dict) -> Iterator[None]:
        self._ulysses_shard(inputs)
        global _ACTIVE_MANAGER
        previous, _ACTIVE_MANAGER = _ACTIVE_MANAGER, self
        # Some decoders (transformers 5.3 / 5.5) do not forward packed_seq_lengths to linear_attn.
        self.packed_seq_lengths = inputs.get("packed_seq_lengths")
        try:
            if isinstance(self.packed_seq_lengths, torch.Tensor):
                # Build the packed entry outside compile: dynamo does not guard its identity check (stale documents).
                from .utils.packing import get_packed_info_from_kwargs
                get_packed_info_from_kwargs(
                    {"packed_seq_lengths": self.packed_seq_lengths}, inputs["input_ids"].device
                )
            yield
        finally:
            _ACTIVE_MANAGER = previous
            self.packed_seq_lengths = None
            self.full_position_ids = None
            self.full_attention_mask = None
            self._media_shard = None

    def shard_decoder_batch(self, kwargs: dict) -> tuple:
        names = ("input_ids", "attention_mask", "position_ids", "packed_seq_lengths")
        batch = {name: kwargs.get(name) for name in names}
        self._prepare_inputs(batch)
        state = {
            "positions": batch["position_ids"],
            "bound": getattr(self, "position_bound", None),
            "packed": batch["packed_seq_lengths"],
        }
        self._ulysses_shard(batch)
        self._clear_real_tokens()
        # Right padding only (checked): attention never reads the mask.
        batch["attention_mask"] = self.full_attention_mask = None
        rest = {k: v for k, v in kwargs.items() if k not in names}
        if rest.get("ple_input_ids") is not None:
            # Qwen4's multimodal class embeds first and hands its n-gram table the token ids apart.
            local = batch["input_ids"].shape[1]
            rest["ple_input_ids"] = self._own_shard(rest["ple_input_ids"], local)
        return {**rest, **{k: v for k, v in batch.items() if v is not None}}, state

    def _own_shard(self, rows, local):
        rows = torch.nn.functional.pad(rows, (0, local * self.size - rows.shape[1]))
        start = self.mesh.get_local_rank() * local
        return rows[:, start : start + local].contiguous()

    @contextlib.contextmanager
    def stage_scope(self, state: dict, start: int, rows: int) -> Iterator[None]:
        """Ulysses on for `rows` rows from `start` of shard_decoder_batch's call, forward or backward."""
        global _ACTIVE_MANAGER
        previous, _ACTIVE_MANAGER = _ACTIVE_MANAGER, self
        self.packed_seq_lengths = state["packed"]
        positions = state["positions"]
        self.full_position_ids = (
            positions if positions.shape[0] == 1 else positions[start : start + rows]
        )
        self.position_bound = state["bound"]
        try:
            yield
        finally:
            _ACTIVE_MANAGER = previous
            self.packed_seq_lengths = self.full_position_ids = None

    @contextlib.contextmanager
    def stage_batch(
        self,
        inputs: dict,
        rows: int,
        real_tokens: Optional[str] = None,
    ) -> Iterator[None]:
        inputs.pop("packed_seq_lengths", None)
        real = inputs.pop(real_tokens, None)
        if real_tokens is not None and real is None:
            real = inputs.get("attention_mask")
            real = torch.ones_like(inputs["input_ids"]) if real is None else real
        with self.apply(inputs):
            if real is not None:
                inputs[real_tokens] = self._own_shard(real, inputs["input_ids"].shape[1])
            inputs.pop("attention_mask", None)
            self.full_attention_mask = None
            self.full_position_ids = self.full_position_ids[:rows].expand(rows, -1)
            yield

    @contextlib.contextmanager
    def apply(self, inputs: dict) -> Iterator[None]:
        self._prepare_inputs(inputs)
        self._clear_real_tokens()
        try:
            with self._apply(inputs):
                yield
        finally:
            self._clear_real_tokens()

    @contextlib.contextmanager
    def _apply(self, inputs: dict) -> Iterator[None]:
        if self.backend == "ulysses":
            with self._ulysses_scope(inputs):
                yield
            return
        buffers = [
            inputs[name]
            for name in _BUFFER_NAMES
            if isinstance(inputs.get(name), torch.Tensor) and inputs[name].ndim > 1
        ]
        real = self._real_tokens(inputs.get("input_ids"))
        if real is not None:
            buffers.append(real)  # sharded in place with the batch's load-balanced layout
        global _ACTIVE_MANAGER
        previous, _ACTIVE_MANAGER = _ACTIVE_MANAGER, self
        # torch < 2.13 leaves its CP dispatcher installed when the step raises.
        sdpa = F.scaled_dot_product_attention
        dispatcher = getattr(DTensor, "_op_dispatcher", None)
        handlers = getattr(dispatcher, "_custom_op_handlers", None)
        ring_backends = _ring_sdpa_backends(self.__dict__.get("_ring_float32", False))
        registry = _cp_replaced_functions()
        wrappers = set(registry) if registry is not None else None
        raised = False
        try:
            with (
                (
                    sdpa_kernel(ring_backends)
                    if ring_backends is not None
                    else contextlib.nullcontext()
                ),
                self._rotate_method_scope(),
                context_parallel(
                    self.mesh,
                    buffers = buffers,
                    buffer_seq_dims = [1] * len(buffers),
                    no_restore_buffers = set(buffers),
                ),
            ):
                self._note_real_tokens(inputs.get("input_ids"), real)
                yield
        except BaseException:
            raised = True
            raise
        finally:
            _ACTIVE_MANAGER = previous
            F.scaled_dot_product_attention = sdpa
            if raised:
                if handlers is not None:
                    dispatcher._custom_op_handlers = handlers
                _unregister_cp_sharding_rules()
            if wrappers is not None:
                # Drop only the wrappers this step's context added, never one still installed.
                for wrapper in [w for w in registry if w not in wrappers]:
                    if wrapper is not F.scaled_dot_product_attention:
                        registry.pop(wrapper, None)


def _refuse_iterable_datasets(*datasets) -> None:
    # accelerate's batch dispatcher (dispatch_batches, the default for iterable datasets) ignores cp.
    for dataset in datasets:
        for d in dataset.values() if isinstance(dataset, dict) else [dataset]:
            if (
                isinstance(d, torch.utils.data.IterableDataset)
                or "IterableDataset" in type(d).__name__
            ):
                raise NotImplementedError(
                    "Unsloth: context parallelism does not support iterable datasets."
                )


def _cp_gather_for_metrics(accelerator, size: int):
    # Keep one loss per CP group, else last-batch truncation keeps duplicates and drops replicas.
    def gather(tensor, *args, **kwargs):
        if not isinstance(tensor, torch.Tensor) or tensor.ndim == 0:
            return accelerator.gather_for_metrics(tensor, *args, **kwargs)
        gathered = accelerator.gather(tensor)
        gathered = gathered.reshape(-1, size, *tensor.shape)[:, 0].reshape(-1, *tensor.shape[1:])
        state = accelerator.gradient_state
        if state.end_of_dataloader and state.remainder > 0:
            gathered = gathered[: state.remainder]
        return gathered

    return gather


def _gather_cp_shard_scalars(accelerator, size: int) -> None:
    # Pure CP only: row trimming drops shards' scalars; DP replicas need it to dedupe the last batch.
    if getattr(accelerator, "num_processes", None) != size or getattr(
        accelerator, "_unsloth_cp_shard_scalars", False
    ):
        return
    gather_metrics = accelerator.gather_for_metrics

    @functools.wraps(gather_metrics)
    def gather_for_metrics(input_data, *args, **kwargs):
        if (
            isinstance(input_data, torch.Tensor)
            and input_data.ndim == 0
            and not args
            and not kwargs
        ):
            return accelerator.gather(input_data)
        return gather_metrics(input_data, *args, **kwargs)

    accelerator.gather_for_metrics = gather_for_metrics
    accelerator._unsloth_cp_shard_scalars = True


def _gather_shared_row_scalars(accelerator, copies: int) -> None:
    """DPO peers hold the same whole rows: keep one scalar per data parallel rank, so token counts are not repeated."""
    gather_metrics = accelerator.gather_for_metrics

    @functools.wraps(gather_metrics)
    def gather_for_metrics(input_data, *args, **kwargs):
        if not isinstance(input_data, torch.Tensor) or input_data.ndim or args or kwargs:
            return gather_metrics(input_data, *args, **kwargs)
        gathered = accelerator.gather(input_data)[::copies]
        state = accelerator.gradient_state
        if state.end_of_dataloader and state.remainder > 0:
            gathered = gathered[: state.remainder]
        return gathered

    accelerator.gather_for_metrics = gather_for_metrics


def _is_fsdp2(accelerator, distributed_type: str) -> bool:
    plugin = getattr(getattr(accelerator, "state", None), "fsdp_plugin", None)
    return distributed_type == "FSDP" and getattr(plugin, "fsdp_version", 1) == 2


def _check_fsdp2_parallelism_config(accelerator) -> None:
    pc = getattr(getattr(accelerator, "state", None), "parallelism_config", None)
    if pc is None:
        return
    others = {name: getattr(pc, f"{name}_size", 1) or 1 for name in ("dp_replicate", "tp", "sp")}
    others = {name: n for name, n in others.items() if n > 1}
    if others:
        raise NotImplementedError(
            "Unsloth: context parallelism with FSDP2 supports a (dp_shard, cp) mesh only, "
            f"not parallelism_config {others}."
        )


def _install_fsdp2_parallelism_config(state, manager) -> None:
    # cp_size stays 1: above 1, accelerate adds its ring hooks and transformers divides num_items_in_batch by cp.
    from accelerate.parallelism_config import ParallelismConfig

    current = getattr(state, "parallelism_config", None)
    if _INSTALLED_PARALLELISM_CONFIG and current is _INSTALLED_PARALLELISM_CONFIG[1]:
        previous = _INSTALLED_PARALLELISM_CONFIG[0]
    else:
        previous = current
    pc = ParallelismConfig(
        dp_replicate_size = 1,
        dp_shard_size = manager.device_mesh["dp_shard_cp"].size(),
        tp_size = 1,
        cp_size = 1,
    )
    state.parallelism_config = pc
    _INSTALLED_PARALLELISM_CONFIG[:] = [previous, pc]


def _save_model_checks_parallelism_config_first() -> bool:
    # transformers < 5 Trainer.save_model takes any non-None parallelism_config before FSDP.
    try:
        import transformers
        from packaging.version import Version
        return Version(transformers.__version__).major < 5
    except Exception:
        return False


def _fsdp2_units_of(trainer):
    from .models.fsdp2_save import fsdp2_units
    return fsdp2_units(getattr(trainer, "model", None))


def _gathered_save_model(trainer, original_save_model, args, kwargs):
    """An adapter save gathers only trainable and still-saved frozen parameters, never the frozen base model."""
    from .models.fsdp2_save import fsdp2_gathered
    from .save import _fsdp2_peft_saved_frozen

    try:
        from peft import PeftModel
    except ImportError:
        PeftModel = None
    model = trainer.model
    adapter = PeftModel is not None and isinstance(getattr(model, "_orig_mod", model), PeftModel)
    include = _fsdp2_peft_saved_frozen(model, {}) if adapter else None
    with fsdp2_gathered(model, trainable_only = adapter, include = include) as writer:
        if writer is not False:
            return original_save_model(trainer, *args, **kwargs)
        # Rank 0 writes; others run save_model (collective for push_to_hub) but skip writes.
        missing = object()
        previous = trainer.__dict__.get("_save", missing)
        trainer._save = lambda *a, **k: None
        try:
            return original_save_model(trainer, *args, **kwargs)
        finally:
            if previous is missing:
                trainer.__dict__.pop("_save", None)
            else:
                trainer._save = previous


def _restore_parallelism_config(state) -> None:
    if _INSTALLED_PARALLELISM_CONFIG and (
        getattr(state, "parallelism_config", None) is _INSTALLED_PARALLELISM_CONFIG[1]
    ):
        state.parallelism_config = _INSTALLED_PARALLELISM_CONFIG[0]
        _INSTALLED_PARALLELISM_CONFIG.clear()


def _release_accelerator_state(state) -> None:
    if _INSTALLED_MESH and getattr(state, "device_mesh", None) is _INSTALLED_MESH[0]:
        # The mesh an accepted FSDP2 ParallelismConfig indexes, restored with that config.
        state.device_mesh = _INSTALLED_MESH[1] if len(_INSTALLED_MESH) > 1 else None
        _INSTALLED_MESH.clear()
    _restore_parallelism_config(state)


@contextlib.contextmanager
def _cp_state_scope(self):
    """CP state sits on AcceleratorState only in the outermost call; restored when it returns."""
    depth = self.__dict__.get("_unsloth_cp_state_depth", 0)
    self._unsloth_cp_state_depth = depth + 1
    _install_accelerator_state(self)
    try:
        yield
    finally:
        self._unsloth_cp_state_depth = depth
        if depth == 0 and getattr(self, "_context_parallel_manager", None) is not None:
            _release_accelerator_state(getattr(getattr(self, "accelerator", None), "state", None))


def _bind_instance_methods(trainer, methods: dict) -> None:
    import types

    bound = {name: types.MethodType(fn, trainer) for name, fn in methods.items() if fn is not None}
    trainer.__dict__.update(bound)
    trainer.__dict__["_unsloth_cp_bound_methods"] = bound


def _bind_cp_methods(trainer):
    _bind_instance_methods(trainer, getattr(type(trainer), "_unsloth_cp_methods"))
    return trainer


def _unbind_instance_methods(trainer) -> None:
    """Re-wrapped attributes are left alone."""
    bound = trainer.__dict__.pop("_unsloth_cp_bound_methods", None) or {}
    for name, method in bound.items():
        if trainer.__dict__.get(name) is method:
            del trainer.__dict__[name]


def _install_accelerator_state(self):
    manager = getattr(self, "_context_parallel_manager", None)
    accelerator = getattr(self, "accelerator", None)
    state = getattr(accelerator, "state", None)
    if manager is None:
        _release_accelerator_state(state)
        return
    if accelerator is None:
        return
    if manager.device_mesh is None:
        # A root-mesh manager (parallel_env): the tensor parallel hooks split the data and reduce gradients.
        _restore_parallelism_config(accelerator.state)
        _cp_scaler_start(self, accelerator)
        return
    current = getattr(accelerator.state, "device_mesh", None)
    if _INSTALLED_MESH and current is _INSTALLED_MESH[0]:
        current = _INSTALLED_MESH[1] if len(_INSTALLED_MESH) > 1 else None
    accelerator.state.device_mesh = manager.device_mesh
    _INSTALLED_MESH[:] = [manager.device_mesh, current]
    if getattr(manager, "fsdp2", False):
        _install_fsdp2_parallelism_config(accelerator.state, manager)
    else:
        _restore_parallelism_config(accelerator.state)
    _cp_scaler_start(self, accelerator)
    # find_unused_parameters breaks reentrant checkpointing, but layer-skipping models fail at step 2 without it.
    value = getattr(self.args, "ddp_find_unused_parameters", None)
    if value in (None, False):
        value = value is None and _model_may_skip_layers(getattr(self, "model", None))
        self.args.ddp_find_unused_parameters = value
        handler = getattr(accelerator, "ddp_handler", None)
        if handler is not None:
            handler.find_unused_parameters = value
    if self.args.ddp_find_unused_parameters:
        try:
            from .models._ddp_defaults import install_ddp_skip_anchor
            install_ddp_skip_anchor(getattr(self, "model", None))
        except Exception:
            pass


def _model_may_skip_layers(model) -> bool:
    # Sparse per-expert MoE and media towers are refused before training (_hybrid_config_blocker).
    from .models._ddp_defaults import _config_skips_layers
    try:
        return _config_skips_layers(getattr(model, "config", None))
    except Exception:
        return False


def _cp_scaler_start(trainer, accelerator) -> None:
    """CP rank grads are world x one GPU's, so float16 starts the GradScaler at 2**16 / world unless the user set it."""
    scaler = getattr(accelerator, "scaler", None)
    if scaler is None or getattr(scaler, "_unsloth_cp_init_scale", False):
        return
    try:
        if not scaler.is_enabled() or getattr(scaler, "_scale", None) is not None:
            return
        if float(getattr(scaler, "_init_scale", 0.0)) != 2.0**16:
            return
        handler = getattr(accelerator, "scaler_handler", None)
        user = handler.to_kwargs() if handler is not None and hasattr(handler, "to_kwargs") else {}
        if "init_scale" in user:
            return
        from .models.fsdp2_native import _loss_scale_ranks

        world = _loss_scale_ranks(trainer)
    except Exception:
        return
    if world > 1:
        scaler._init_scale = 2.0**16 / world
    scaler._unsloth_cp_init_scale = True


def _model_parallel_axes(model) -> list:
    """Expert parallel is not listed: experts are token-local, so the registry's ep x cp cells decide."""
    import os

    axes = []
    for name, what in (
        ("UNSLOTH_PP_SIZE", "pipeline parallel"),
        ("UNSLOTH_TP_SIZE", "tensor parallel"),
    ):
        raw = str(os.environ.get(name, "")).strip()
        try:
            size = int(raw) if raw else 1  # tp_env._int_env raises its own error on a bad value
        except ValueError:
            size = 1
        if size > 1:
            axes.append(f"{what} ({name}={raw})")
    if isinstance(model, torch.nn.Module):
        try:
            from .models.pp_native import is_pipeline_parallel
            from .models.tp_native import is_tensor_parallel
        except Exception:
            return axes
        if is_pipeline_parallel(model) and not any(a.startswith("pipeline") for a in axes):
            axes.append("pipeline parallel (apply_pipeline_parallel)")
        if is_tensor_parallel(model) and not any(a.startswith("tensor") for a in axes):
            axes.append("tensor parallel (apply_tensor_parallel)")
    return axes


def _expert_parallel_size(model) -> int:
    """UNSLOTH_EP_SIZE, or the ep mesh size of an already sharded model (2 if it cannot be read)."""
    try:
        from .models.ep_native import _mesh, ep_env_size, is_expert_parallel
    except Exception:
        return 1
    try:
        ep = ep_env_size()
    except ValueError:
        ep = 1
    if ep <= 1 and isinstance(model, torch.nn.Module) and is_expert_parallel(model):
        try:
            ep = int(_mesh(model).size())
        except Exception:
            ep = 2
    return ep


def _composed_layout(size: int):
    """The UNSLOTH_PARALLEL / UNSLOTH_TP_SIZE layout whose root mesh has this cp axis, or None."""
    import os

    if not any(
        str(os.environ.get(k, "")).strip() not in ("", "1")
        for k in ("UNSLOTH_TP_SIZE", "UNSLOTH_PP_SIZE")
    ):
        return None
    from .parallel_env import env_cp_size

    if env_cp_size() != size:
        return None  # cp from the trainer config only: the layout was read without a cp axis
    from .models.tp_env import env_layout

    layout = env_layout()
    return layout if layout is not None and layout.cp == size else None


def _settle_and_check(layout, trainer_cls, model, config, backend, peft_config) -> None:
    from .parallel_capabilities import check_layout, settle_pipeline_moe_defaults
    if layout.pp <= 1:  # a pipeline settles in Trainer.__init__
        settle_pipeline_moe_defaults(
            layout, trainer_cls, model, config, cp_backend = backend, peft_config = peft_config
        )
    check_layout(layout, trainer_cls, model, config, cp_backend = backend, peft_config = peft_config)


def _refuse_model_parallel_cp(
    size: int,
    model,
    trainer_cls = None,
    config = None,
    peft_config = None,
    backend = None,
) -> None:
    """Run before the trainer's __init__: a separate (dp, cp) mesh would mix up tp / pp shards."""
    axes = _model_parallel_axes(model)
    import os

    if not axes:
        import types

        from .fsdp2_launch import unsloth_fsdp2_native_requested

        try:
            world = int(os.environ.get("WORLD_SIZE", "1") or 1)
        except ValueError:
            world = 1
        try:
            fsdp2 = bool(unsloth_fsdp2_native_requested())
        except Exception:
            fsdp2 = False
        ep = _expert_parallel_size(model)
        alone = types.SimpleNamespace(
            dp = max(world // size, 1),
            tp = 1,
            pp = 1,
            cp = size,
            fsdp2 = fsdp2,
            cp_backend = None,
            schedule = None,
            ep = ep,  # expert parallel beside cp: the registry's ep x cp cells decide
        )
        # A constructor kwarg overrides the config's value.
        backend = backend or getattr(config, "context_parallel_backend", None)
        _settle_and_check(alone, trainer_cls, model, config, backend, peft_config)
        return

    composable = all("UNSLOTH_" in a for a in axes)
    layout = _composed_layout(size) if composable else None
    if layout is not None:
        backend = backend or getattr(config, "context_parallel_backend", None) or layout.cp_backend
        _settle_and_check(layout, trainer_cls, model, config, backend, peft_config)
        return
    env_cp = str(os.environ.get("UNSLOTH_CP_SIZE", "")).strip()
    hint = ""
    if not env_cp and composable:
        hint = (
            f' To compose them, put cp in the launch layout instead: UNSLOTH_PARALLEL="...,cp={size}" or '
            f"UNSLOTH_CP_SIZE={size} beside the other variables, so the mesh is built with a cp axis."
        )
    raise NotImplementedError(
        f"Unsloth: context parallelism (context_parallel_size = {size}) does not compose with "
        f"{' and '.join(axes)} yet: its context parallel groups would be the other axis' groups, and training "
        "would run with wrong gradients. Use context parallelism alone (with DDP or UNSLOTH_FSDP2=1), or "
        "tensor / pipeline parallelism with context_parallel_size = 1." + hint
    )


def _trainer_model_argument(args, kwargs):
    if "model" in kwargs:
        return kwargs["model"]
    return args[1] if len(args) > 1 else None


_CP_KWARGS = ("context_parallel_size", "context_parallel_backend", "context_parallel_rotate_method")


def _default_cp_config(
    config_cls,
    args,
    kwargs,
    name = None,
):
    """The trainer's __init__ takes no CP kwargs, so move them onto the default config it would build."""
    config = config_cls(name) if name else config_cls()
    for key in _CP_KWARGS:
        if key in kwargs:
            setattr(config, key, kwargs.pop(key))
    if len(args) > 1:  # SFTTrainer(model, None, ...): args excludes self
        args = args[:1] + (config,) + args[2:]
    else:
        kwargs["args"] = config
    return config, args


def _cp_requested(kwargs) -> bool:
    from .parallel_env import env_cp_size

    forwarded = kwargs.get("context_parallel_size")
    forwarded = forwarded if isinstance(forwarded, int) and not isinstance(forwarded, bool) else 1
    return forwarded > 1 or env_cp_size() > 1


def _sft_default_name(model):
    # TRL's SFTTrainer: args = SFTConfig(f"{model_name}-SFT").
    name = (
        model
        if isinstance(model, str)
        else getattr(getattr(model, "config", None), "_name_or_path", None)
    )
    name = str(name or "").rstrip("/").split("/")[-1]
    return f"{name}-SFT" if name else None


def _declares_cp_fields(config) -> bool:
    import dataclasses
    if not dataclasses.is_dataclass(config):
        return True  # a plain namespace / object keeps what is set on it
    return "context_parallel_size" in {f.name for f in dataclasses.fields(config)}


class _ConfigOverlay:
    """Constructor kwargs that name config fields win, as Unsloth's trainer wrapper moves them into the config."""

    def __init__(self, base, overrides):
        self.__dict__["_base"] = base
        self.__dict__["_overrides"] = overrides

    @property
    def __class__(self):
        return type(self.__dict__["_base"])

    def __getattr__(self, name):
        overrides = self.__dict__["_overrides"]
        return overrides[name] if name in overrides else getattr(self.__dict__["_base"], name)


def _effective_config(config, kwargs):
    if config is None:
        return None
    overrides = {
        k: v
        for k, v in kwargs.items()
        if k not in ("model", "args", "peft_config") and hasattr(config, k)
    }
    return _ConfigOverlay(config, overrides) if overrides else config


def _positional_config_to_keyword(
    init,
    self,
    args,
    kwargs,
    require_args = True,
):
    """Binds positionals to names to rebuild config with CP kwargs; unchanged if unbindable."""
    import inspect

    try:
        bound = inspect.signature(init).bind(self, *args, **kwargs)
    except (TypeError, ValueError):
        return args, kwargs
    params = inspect.signature(init).parameters
    if any(
        p.kind is inspect.Parameter.VAR_POSITIONAL and bound.arguments.get(n)
        for n, p in params.items()
    ):
        return args, kwargs
    if require_args and "args" not in bound.arguments:
        return args, kwargs
    out = {}
    for i, (name, value) in enumerate(bound.arguments.items()):
        if i == 0:
            continue
        if params[name].kind is inspect.Parameter.VAR_KEYWORD:
            out.update(value)
        else:
            out[name] = value
    return (), out


def _pipeline_owns_cp() -> bool:
    layout = _composed_layout(_env_cp_size())
    return layout is not None and layout.pp > 1


def _env_cp_size() -> int:
    from .parallel_env import env_cp_size
    return env_cp_size()


def _inject_env_cp(config, kwargs, requested: int, trainer_name: str) -> int:
    """Moves the env cp size / backend into the trainer arguments; returns the cp size the trainer will get."""
    from .parallel_env import env_cp_backend, env_cp_size

    size = env_cp_size()
    backend = env_cp_backend()
    if size > 1 and requested in (1, size) and _pipeline_owns_cp():
        # The pipeline step cuts the rows itself (models/pp_env.py); the trainer runs as without context parallel.
        kwargs.pop("context_parallel_size", None)
        if (getattr(config, "context_parallel_size", None) or 1) > 1:
            config.context_parallel_size = 1
        return 1
    if config is not None and not _declares_cp_fields(config):
        # Unsloth's wrapper rebuilds plain TrainingArguments via to_dict(), dropping attributes set here: use kwargs.
        config = None
    if size == 1:
        if backend is not None and requested > 1:
            if config is not None and "context_parallel_backend" not in kwargs:
                config.context_parallel_backend = backend
            else:
                kwargs["context_parallel_backend"] = backend
        return requested
    if requested > 1 and requested != size:
        raise ValueError(
            f"Unsloth: {trainer_name} asks for context_parallel_size = {requested}, but UNSLOTH_CP_SIZE={size} "
            "(or cp in UNSLOTH_PARALLEL) asks for another; use one of the two."
        )
    if "context_parallel_size" in kwargs or config is None:
        kwargs["context_parallel_size"] = size
        if backend is not None:
            kwargs["context_parallel_backend"] = backend
    else:
        config.context_parallel_size = size
        if backend is not None:
            config.context_parallel_backend = backend
    return size


def _resolve_auto_backend(
    config,
    kwargs,
    size: int,
    model,
    rl: bool = False,
) -> None:
    """Runs before the trainer's __init__, so auto packing and every later check read the same backend."""
    in_kwargs = "context_parallel_backend" in kwargs
    current = (
        kwargs["context_parallel_backend"]
        if in_kwargs
        else getattr(config, "context_parallel_backend", None)
    )
    if (current or "auto") != "auto":
        return
    if isinstance(model, str) and not rl:
        # Heads read now, as a model id loads later; 'auto' picks ring if cp can't split them.
        try:
            from .trainer import _resolve_string_model_config
            model_config = _resolve_string_model_config(model, config)
            model = types.SimpleNamespace(config = model_config) if model_config is not None else None
        except Exception:
            model = None
    layout = _composed_layout(size)
    resolved = resolve_cp_backend(
        "auto",
        size,
        model,
        tp = layout.tp if layout is not None else 1,
        rl = rl,
        packed = packs_rows(_effective_config(config, kwargs) if config is not None else kwargs),
    )
    if in_kwargs or config is None:
        kwargs["context_parallel_backend"] = resolved
    else:
        config.context_parallel_backend = resolved
        try:
            config._unsloth_cp_backend_auto = True
        except Exception:
            pass


def _check_native_fsdp2_reduces_over_cp(model, manager) -> None:
    """CP peers hold different tokens of the same rows, so the FSDP2 mesh must contain the whole cp group."""
    try:
        from .models.fsdp2_native import is_native_fsdp2
        from .models.fsdp2_save import model_mesh
    except Exception:
        return
    if not is_native_fsdp2(model):
        return
    mesh = model_mesh(model)
    manager.fsdp2_native = True
    if mesh is None:
        return  # the default world group
    fsdp_ranks = set(int(r) for r in mesh.mesh.flatten().tolist())
    cp_ranks = set(int(r) for r in manager.mesh.mesh.flatten().tolist())
    if not cp_ranks <= fsdp_ranks:
        raise NotImplementedError(
            f"Unsloth: cp x fsdp2: native FSDP2 shards over ranks {sorted(fsdp_ranks)}, which leaves out context "
            f"parallel peers {sorted(cp_ranks - fsdp_ranks)}; their gradients would not be reduced together. "
            "Instead: let UNSLOTH_PARALLEL / UNSLOTH_FSDP2=1 shard over the whole (dp_shard, cp) mesh (no FSDP2 "
            "sub-mesh), or drop cp."
        )


def _refuse_router_aux_loss_after_init(
    trainer,
    size: int,
    backend: Optional[str] = None,
    rl: bool = False,
) -> None:
    """TRL sets output_router_logits inside __init__; a per-shard aux loss is not the one-process objective."""
    from .parallel_capabilities import Query, _moe, check

    model = getattr(trainer, "model", None)
    moe, aux = _moe(model)
    # DPO passes output_router_logits per forward instead of writing the config: read the trainer's switch too.
    aux = aux or bool(getattr(trainer, "aux_loss_enabled", False))
    if not (moe and aux):
        return
    layout = _composed_layout(size)
    if (
        (not rl or hasattr(trainer, "aux_loss_enabled"))
        and backend == "ulysses"
        and (layout is None or (layout.tp == 1 and layout.pp == 1))
        and _cp_router_aux_target(model) is not None
    ):
        trainer._unsloth_cp_router_aux = True
        return
    check(
        Query(trainer = "sft", moe = True, router_aux_loss = True, cp = size, torch = (99, 0)),
        cells = False,
    )


def _check_cp_runtime(self, size: int, backend: str) -> None:
    # train() would swap in a fresh model without the attention hooks or the support check.
    if getattr(self, "model_init", None) is not None:
        raise NotImplementedError("Unsloth: context parallelism does not support model_init.")
    if not _torch_supports_context_parallel():
        raise RuntimeError(
            f"Unsloth: context_parallel_size > 1 needs PyTorch >= 2.7, found {torch.__version__}."
        )
    if not (dist.is_available() and dist.is_initialized()):
        raise RuntimeError(
            "Unsloth: context_parallel_size > 1 needs torch.distributed. "
            f"Launch with torchrun or accelerate launch using a multiple of {size} processes."
        )
    world_size = dist.get_world_size()
    if world_size % size != 0:
        raise RuntimeError(
            f"Unsloth: world size {world_size} is not a multiple of context_parallel_size {size}."
        )
    if (
        backend == "ring"
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability()[0] < 8
    ):
        # Pure torch ring attention fails in backward without flash attention (seen on 2x T4, torch 2.10).
        raise NotImplementedError(
            "Unsloth: context parallelism needs flash attention (compute capability >= 8.0). "
            "Use context_parallel_backend = 'ulysses'."
        )


# N-gram tables hash the tokens before each position, which a sequence shard lacks at its start.
_NGRAM_TABLE_CONFIG_KEYS = ("ple_layer_ids", "engram_layer_ids")


def _ngram_table_blocker(config) -> Optional[str]:
    for c in (config, getattr(config, "text_config", None)):
        for key in _NGRAM_TABLE_CONFIG_KEYS:
            if c is not None and getattr(c, key, None):
                return key
    return None


def _ngram_tables_take_a_shard(model, stage = False) -> bool:
    """Whether every n-gram table layer gets the tokens before its shard. A pipeline `stage` may hold none."""
    if any(is_deepseek_v41_text_model(m) for m in _modules(model)):
        return True
    tables = [m for m in _modules(model) if type(m).__name__.endswith("PLELayer")]
    if stage and not tables:
        config = getattr(model, "config", None)
        text = getattr(config, "text_config", None) or config
        return getattr(text, "model_type", None) in QWEN4_MODEL_TYPES
    return bool(tables) and all(is_ulysses_qwen4_table_layer(m) for m in tables)


def _modules(model):
    return model.modules() if isinstance(model, torch.nn.Module) else ()


def _check_cp_model(
    model,
    size: int,
    backend: str,
    allow_hybrids: bool = True,
    tp: int = 1,
    stage: bool = False,
) -> None:
    model_config = getattr(model, "config", None)
    table = _ngram_table_blocker(model_config)
    if table is not None and not _ngram_tables_take_a_shard(model, stage):
        raise NotImplementedError(
            f"Unsloth: context parallelism does not support n-gram lookup tables ({table}): their hashes read "
            "the tokens before each position, which a sequence shard boundary would cut off."
        )
    generic = (
        backend == "ulysses" and not _uses_unsloth_attention(model) and _generic_hf_attention(model)
    )
    unsupported = _unsupported_attention(model_config, backend, generic = generic)
    if unsupported is not None:
        raise NotImplementedError(
            f"Unsloth: {backend} context parallelism does not support {unsupported}."
        )
    if backend == "ulysses":
        # Every rank raises here, before any collective.
        _ulysses_head_plans(model, size, tp, padded = _pads_ulysses_heads(model))
        if isinstance(model, torch.nn.Module):
            check_nemochonk_heads(model, size)
    if not allow_hybrids and not all(is_ulysses_gated_delta(m) for m, _ in _stateful_mixers(model)):
        raise NotImplementedError(
            "Unsloth: this model trains with SFTTrainer under context parallelism, but not yet with DPO or GRPO: "
            "of the linear attention hybrids only the Gated DeltaNet ones do."
        )
    _check_stateful_mixers(model, backend, size)
    blocker = _hybrid_config_blocker(model) if _stateful_mixers(model) else None
    if blocker is not None:
        raise NotImplementedError(
            "Unsloth: context parallelism on linear attention hybrids does not support "
            f"{blocker}."
        )
    blocker = _hybrid_config_blocker(model) if generic else None
    if blocker is not None:
        raise NotImplementedError(
            f"Unsloth: Ulysses context parallelism does not support {blocker}."
        )
    if (
        not allow_hybrids
        and _uses_unsloth_attention(model)
        and not _uses_unsloth_attention(model, rl = True)
    ):
        raise NotImplementedError(
            "Unsloth: this model trains with SFTTrainer under context parallelism, but not yet with DPO or GRPO."
        )
    if not _supports_context_parallel(model, backend):
        if backend == "ulysses" and needs_newer_transformers(model):
            import transformers
            raise NotImplementedError(
                "Unsloth: context parallelism on this model needs transformers 5.26 or newer, not "
                f"{transformers.__version__}. Upgrade with: pip install 'transformers>=5.26'"
            )
        raise NotImplementedError(
            "Unsloth: context parallelism supports Unsloth's fast attention (Llama-style, Qwen3, Mistral, Granite, "
            "Cohere) with either backend, and with Ulysses any Hugging Face attention model (attention through "
            "ALL_ATTENTION_FUNCTIONS, e.g. MiniMax-M2) and the Qwen3-Next / Qwen3.5 Gated DeltaNet, Kimi-Linear and "
            "MiniMax-M1 Lightning hybrids, and DeepSeek V3.2 (DSA indexer) / V4 (compressed sink attention)."
        )


# Encoders and projectors a text-only batch never runs; context parallelism only takes text batches.
_MEDIA_TOWER_NAMES = frozenset(
    (
        "visual",
        "vision_tower",
        "vision_model",
        "vision_encoder",
        "multi_modal_projector",
        "mm_projector",
        "embed_vision",
        "audio_tower",
        "audio_model",
        "embed_audio",
    )
)


def _trainable_media_tower_parameters(model) -> list:
    if not isinstance(model, torch.nn.Module):
        return []
    return [
        name
        for name, param in model.named_parameters()
        if param.requires_grad and not _MEDIA_TOWER_NAMES.isdisjoint(name.split("."))
    ]


def _check_cp_trainer(
    self,
    size: int,
    backend: str,
    models,
    allow_fsdp2: bool = False,
    tp: int = 1,
) -> bool:
    """Shared trainer checks; returns whether the trainer runs under FSDP2."""
    import accelerate
    from packaging.version import Version

    if Version(accelerate.__version__) < Version("1.10.0"):
        raise NotImplementedError("Unsloth: context parallelism needs accelerate >= 1.10.0.")
    for model in models:
        if model is not None:
            # SFT shards the inputs of the whole model; the RL hooks only shard Llama-style decoders.
            _check_cp_model(model, size, backend, allow_hybrids = allow_fsdp2, tp = tp)
    accelerator = getattr(self, "accelerator", None)
    distributed_type = getattr(getattr(accelerator, "distributed_type", None), "name", "NO")
    fsdp2 = allow_fsdp2 and _is_fsdp2(accelerator, distributed_type)
    if distributed_type != "NO" and not distributed_type.startswith("MULTI_") and not fsdp2:
        if allow_fsdp2:
            raise NotImplementedError(
                f"Unsloth: context parallelism supports DDP and FSDP2 only, not {distributed_type}"
                + (" version 1." if distributed_type == "FSDP" else ".")
            )
        raise NotImplementedError(
            f"Unsloth: DPO / GRPO context parallelism supports DDP only, not {distributed_type}."
        )
    if fsdp2:
        _check_fsdp2_parallelism_config(accelerator)
    elif (
        distributed_type.startswith("MULTI_")
        and (getattr(accelerator, "num_processes", 2) or 2) > 1
    ):
        # Unused trainable towers break DDP; native FSDP2 also reports MULTI_* but reduces only existing gradients.
        from .models.fsdp2_native import is_native_fsdp2
        for model in models[:1]:  # DPO's reference model, the second one, trains nothing
            if allow_fsdp2 and is_native_fsdp2(model):
                continue
            unused = _trainable_media_tower_parameters(model)
            if unused:
                raise NotImplementedError(
                    "Unsloth: context parallelism trains on text-only batches, so the trainable "
                    f"vision / audio tower ({len(unused)} parameters, e.g. {unused[0]}) never gets a "
                    "gradient and DDP fails at the second step. Freeze it (for LoRA, "
                    "finetune_vision_layers = False) or train with FSDP2."
                )
    if getattr(accelerator, "dispatch_batches", None):
        raise NotImplementedError("Unsloth: context parallelism does not support dispatch_batches.")
    _refuse_iterable_datasets(
        getattr(self, "train_dataset", None), getattr(self, "eval_dataset", None)
    )
    return fsdp2


def patch_sft_trainer(install_cp_methods: bool = False) -> None:
    # CP wrappers bind per trainer unless install_cp_methods: on the class they slow torch 2.10 LoRA with CP off.
    import trl

    trainer_cls = trl.SFTTrainer
    if trainer_cls.__dict__.get("__unsloth_context_parallel__"):
        return

    def _original(name):
        # Inherited methods are looked up per call: Trainer.train etc. may be patched after import.
        if name in trainer_cls.__dict__:
            return trainer_cls.__dict__[name]

        @functools.wraps(getattr(trainer_cls, name, None))
        def inherited(self, *args, **kwargs):
            return getattr(super(trainer_cls, self), name)(*args, **kwargs)

        return inherited

    original_init = trainer_cls.__init__
    original_prediction_step = _original("prediction_step")
    original_training_step = _original("training_step")
    original_train = _original("train")
    original_evaluate = _original("evaluate")
    original_predict = _original("predict")
    original_evaluation_loop = _original("evaluation_loop")
    original_save_model = _original("save_model")
    original_get_train_dataloader = _original("get_train_dataloader")
    has_total_train_batch_size = hasattr(trainer_cls, "get_total_train_batch_size")
    if has_total_train_batch_size:
        original_get_total_train_batch_size = _original("get_total_train_batch_size")

    @functools.wraps(original_init)
    def patched_init(self, *args, **kwargs):
        config = kwargs["args"] if "args" in kwargs else (args[1] if len(args) > 1 else None)
        # CP kwargs reach args only inside the original __init__, where the forwarded value wins, so read them here.
        requested = context_parallel_options(config)[0]
        if "context_parallel_size" in kwargs:
            # An explicit None opts out like 1; a non-integer fails validation later anyway.
            forwarded = kwargs["context_parallel_size"]
            valid = isinstance(forwarded, int) and not isinstance(forwarded, bool)
            requested = forwarded if valid else 1
        if config is None and (requested > 1 or _cp_requested(kwargs)):
            import sys

            import trl

            model = _trainer_model_argument((self,) + args, kwargs)
            module = sys.modules.get(trainer_cls.__module__)
            config_cls = getattr(module, "UnslothSFTConfig", None) or getattr(
                module, "SFTConfig", None
            )
            config, args = _default_cp_config(
                config_cls or trl.SFTConfig, args, kwargs, _sft_default_name(model)
            )
        if "args" not in kwargs and config is not None and not _declares_cp_fields(config):
            from .parallel_env import env_cp_size
            if env_cp_size() > 1:
                # Unsloth's trainer wrapper only folds the env cp kwargs into a keyword `args`.
                args, kwargs = _positional_config_to_keyword(original_init, self, args, kwargs)
        requested = _inject_env_cp(config, kwargs, requested, "SFTTrainer")
        if requested > 1:
            _resolve_auto_backend(
                config, kwargs, requested, _trainer_model_argument((self,) + args, kwargs)
            )
            _refuse_model_parallel_cp(
                requested,
                _trainer_model_argument((self,) + args, kwargs),
                type(self),
                _effective_config(config, kwargs),
                peft_config = kwargs.get("peft_config"),
                backend = kwargs.get("context_parallel_backend"),
            )
        if requested > 1 or install_cp_methods:
            # Before the original __init__ so Unsloth's instance wrappers capture the CP ones.
            _bind_instance_methods(self, cp_methods)
        try:
            original_init(self, *args, **kwargs)
        except BaseException:
            _unbind_instance_methods(self)
            raise
        self._context_parallel_manager = None
        try:
            _cp_init_tail(self)
        except BaseException:
            _unbind_instance_methods(self)
            raise

    def _cp_init_tail(self):
        # Unsloth's attention ignores transformers' own CP: it would stay local to each shard.
        for source, parallelism_config in (
            (
                "parallelism_config",
                getattr(getattr(self, "args", None), "parallelism_config", None),
            ),
            (
                "the accelerate config (parallelism_config_cp_size)",
                getattr(getattr(self, "accelerator", None), "parallelism_config", None),
            ),
        ):
            cp_size = getattr(parallelism_config, "cp_size", 1) or 1
            if cp_size > 1:
                raise NotImplementedError(
                    f"Unsloth: use SFTConfig(context_parallel_size = {cp_size}) instead of "
                    f"{source} with cp_size > 1."
                )
        size, backend, rotate_method = context_parallel_options(getattr(self, "args", None))
        if size > 1 and backend == "auto":
            layout = _composed_layout(size)
            backend = resolve_cp_backend(
                backend,
                size,
                getattr(self, "model", None),
                tp = layout.tp if layout is not None else 1,
                packed = packs_rows(getattr(self, "args", None)),
            )
            self.args.context_parallel_backend = backend
        if size <= 1:
            _install_accelerator_state(self)
            if not install_cp_methods:
                _unbind_instance_methods(self)
            return
        _check_cp_runtime(self, size, backend)
        _refuse_router_aux_loss_after_init(self, size, backend)
        # These recompute loss outside our forward from sharded labels, losing cross-shard targets.
        if (
            getattr(self.args, "label_smoothing_factor", 0)
            or getattr(self, "compute_loss_func", None)
            or getattr(self.args, "loss_type", None) not in (None, "nll")
        ):
            raise NotImplementedError(
                "Unsloth: context parallelism needs loss_type = 'nll' without "
                "label_smoothing_factor or compute_loss_func."
            )
        if getattr(
            self, "model_accepts_loss_kwargs", True
        ) is False and _inkling2_loss_takes_kwargs(getattr(self, "model", None)):
            # Inkling 2 declares accepts_loss_kwargs = False but still hands **kwargs to its loss_function.
            self.model_accepts_loss_kwargs = True
        if getattr(self, "model_accepts_loss_kwargs", True) is False:
            raise NotImplementedError(
                "Unsloth: context parallelism needs a model whose forward accepts loss kwargs "
                "(num_items_in_batch)."
            )
        _check_shifted_targets(getattr(self, "model", None))
        if getattr(self.args, "use_legacy_prediction_loop", False):
            raise NotImplementedError(
                "Unsloth: context parallelism needs use_legacy_prediction_loop = False."
            )
        if getattr(self.args, "average_tokens_across_devices", True) is False:
            raise NotImplementedError(
                "Unsloth: context parallelism needs average_tokens_across_devices = True."
            )
        layout = _composed_layout(size)
        fsdp2 = _check_cp_trainer(
            self,
            size,
            backend,
            [getattr(self, "model", None)],
            allow_fsdp2 = True,
            tp = layout.tp if layout is not None else 1,
        )
        manager = ContextParallelManager(
            size,
            backend,
            rotate_method,
            fsdp2 = fsdp2,
            **({"layout": layout} if layout is not None else {}),
        )
        _check_native_fsdp2_reduces_over_cp(self.model, manager)
        if backend == "ulysses":
            # Also covers context_parallel_size in the config alone (no UNSLOTH_CP_SIZE at import).
            from .nccl_env import apply_ulysses_graph_register_env
            apply_ulysses_graph_register_env(ulysses = True)
        _install_cp_router_aux(self, manager)
        self._context_parallel_manager = manager
        if "_unsloth_cp_bound_methods" not in self.__dict__:
            _bind_instance_methods(self, cp_methods)
        manager.attach_attention_hooks(self.model)
        _install_accelerator_state(self)
        _gather_cp_shard_scalars(self.accelerator, size)
        # The ring calls the flash ops FA3 / FA4 override, so scope them to train() here too.
        from .utils.packing import _scope_flash_attention_impl

        _scope_flash_attention_impl(self.model, self)
        from .parallel_env import announce

        announce(self, layout, manager)
        print(
            f"Unsloth: Context parallelism enabled with size = {size} ({backend}"
            + (f", rotate_method = {rotate_method})" if backend == "ring" else ")")
            + (
                f", FSDP2 sharding over dp_shard = {dist.get_world_size() // size} x cp = {size}."
                if fsdp2
                else "."
            )
        )
        # Installed again by each CP entry point (_cp_state_scope) while it runs.
        _release_accelerator_state(getattr(getattr(self, "accelerator", None), "state", None))

    @functools.wraps(original_prediction_step)
    def patched_prediction_step(self, model, inputs, *args, **kwargs):
        manager = getattr(self, "_context_parallel_manager", None)
        prediction_loss_only = args[0] if args else kwargs.get("prediction_loss_only", True)
        if manager is not None and not prediction_loss_only:
            raise NotImplementedError(
                "Unsloth: context parallelism supports loss-only evaluation; "
                "compute_metrics / predict() need context_parallel_size = 1."
            )
        if manager is None:
            return original_prediction_step(self, model, inputs, *args, **kwargs)
        inputs = self._prepare_inputs(inputs)
        manager._prepare_inputs(inputs)
        shift_labels = inputs.get("shift_labels")
        if not isinstance(shift_labels, torch.Tensor):
            with manager.apply(inputs):
                return original_prediction_step(self, model, inputs, *args, **kwargs)
        # Weight the shard's token mean by its share of targets; a shard without targets adds 0, even at 0 / 0.
        count = shift_labels.ne(-100).sum().clamp_min(1)
        inputs.setdefault("use_cache", False)
        with manager.apply(inputs), torch.no_grad(), self.compute_loss_context_manager():
            local = inputs["shift_labels"].ne(-100).sum()
            loss = self.compute_loss(model, inputs).detach()
        loss = torch.where(local > 0, loss * local / count, torch.zeros_like(loss))
        dist.all_reduce(loss, group = manager.mesh.get_group())
        return loss, None, None

    @functools.wraps(original_train)
    def patched_train(self, *args, **kwargs):
        if getattr(self, "_context_parallel_manager", None) is not None:
            _refuse_iterable_datasets(getattr(self, "train_dataset", None))
        with _cp_state_scope(self):
            return original_train(self, *args, **kwargs)

    @functools.wraps(original_evaluate)
    def patched_evaluate(self, *args, **kwargs):
        if getattr(self, "_context_parallel_manager", None) is not None:
            eval_dataset = args[0] if args else kwargs.get("eval_dataset")
            if eval_dataset is None or isinstance(eval_dataset, str):
                current = self.eval_dataset
                eval_dataset = (
                    current.get(eval_dataset)
                    if isinstance(eval_dataset, str) and isinstance(current, dict)
                    else current
                )
            _refuse_iterable_datasets(eval_dataset)
        with _cp_state_scope(self):
            return original_evaluate(self, *args, **kwargs)

    @functools.wraps(original_predict)
    def patched_predict(self, test_dataset, *args, **kwargs):
        if getattr(self, "_context_parallel_manager", None) is not None:
            _refuse_iterable_datasets(test_dataset)
        with _cp_state_scope(self):
            return original_predict(self, test_dataset, *args, **kwargs)

    @functools.wraps(original_save_model)
    def patched_save_model(self, *args, **kwargs):
        with _cp_state_scope(self):
            return _save_model(self, *args, **kwargs)

    def _save_model(self, *args, **kwargs):
        state = getattr(getattr(self, "accelerator", None), "state", None)
        installed = _INSTALLED_PARALLELISM_CONFIG[1] if _INSTALLED_PARALLELISM_CONFIG else None
        if installed is None or getattr(state, "parallelism_config", None) is not installed:
            return original_save_model(self, *args, **kwargs)
        if _save_model_checks_parallelism_config_first() and _fsdp2_units_of(self):
            return _gathered_save_model(self, original_save_model, args, kwargs)
        # Transformers < 5 would skip the FSDP save branch for a dp_shard config, so clear it.
        state.parallelism_config = None
        try:
            return original_save_model(self, *args, **kwargs)
        finally:
            state.parallelism_config = installed

    @functools.wraps(original_get_train_dataloader)
    def patched_get_train_dataloader(self, *args, **kwargs):
        _share_rebalanced_batches(self)
        loader = original_get_train_dataloader(self, *args, **kwargs)
        return _seed_workers_by_data_rank(self, loader)

    @functools.wraps(original_evaluation_loop)
    def patched_evaluation_loop(self, *args, **kwargs):
        manager = getattr(self, "_context_parallel_manager", None)
        if manager is not None:
            self.gather_function = _cp_gather_for_metrics(self.accelerator, manager.size)
        return original_evaluation_loop(self, *args, **kwargs)

    @functools.wraps(original_training_step)
    def patched_training_step(self, model, inputs, *args, **kwargs):
        manager = getattr(self, "_context_parallel_manager", None)
        if manager is not None:
            num_items = args[0] if args else kwargs.get("num_items_in_batch")
            if (
                num_items is None
                and hasattr(inputs, "get")
                and (inputs.get("labels") is not None or inputs.get("shift_labels") is not None)
            ):
                raise RuntimeError(
                    "Unsloth: context parallelism needs num_items_in_batch in training_step; "
                    "this transformers / trainer path did not pass one."
                )
            # HF summed the count over all D x N ranks while CP peers share a batch: divide by N (exact).
            if args and args[0] is not None:
                args = (args[0] // manager.size, *args[1:])
            elif kwargs.get("num_items_in_batch") is not None:
                kwargs["num_items_in_batch"] = kwargs["num_items_in_batch"] // manager.size
            if not self.__dict__.get("_unsloth_cp_batch_checked"):
                _check_same_batch(inputs, manager)
                self._unsloth_cp_batch_checked = True
            # Without gradient checkpointing the model would build a cache for the sharded scans.
            if hasattr(inputs, "setdefault"):
                inputs.setdefault("use_cache", False)
            install_idle_expert_grad_hook(
                getattr(self, "optimizer", None),
                getattr(self, "model", None),
                window = _optimizer_window(self),
            )
        # Forward and backward both inside, so gradient checkpointing recomputes with ring attention.
        if manager is None:
            return original_training_step(self, model, inputs, *args, **kwargs)
        manager.in_training_step = True
        try:
            with manager.apply(inputs):
                return original_training_step(self, model, inputs, *args, **kwargs)
        finally:
            manager.in_training_step = False

    if has_total_train_batch_size:

        @functools.wraps(original_get_total_train_batch_size)
        def patched_get_total_train_batch_size(self, *args, **kwargs):
            total = original_get_total_train_batch_size(self, *args, **kwargs)
            manager = getattr(self, "_context_parallel_manager", None)
            # CP peers share one batch, but transformers counts all D x N ranks as data parallel.
            if manager is not None and manager.size > 1:
                total = total // manager.size
            return total

    cp_methods = {
        "prediction_step": patched_prediction_step,
        "train": patched_train,
        "evaluate": patched_evaluate,
        "predict": patched_predict,
        "evaluation_loop": patched_evaluation_loop,
        "save_model": patched_save_model,
        "training_step": patched_training_step,
        "get_train_dataloader": patched_get_train_dataloader,
    }
    if has_total_train_batch_size:
        cp_methods["get_total_train_batch_size"] = patched_get_total_train_batch_size

    trainer_cls.__init__ = patched_init
    trainer_cls._unsloth_cp_methods = cp_methods
    trainer_cls.__unsloth_context_parallel__ = True


# Backends with single-tensor collectives; others (MPI) keep the list path.
_FUSED_GATHER_BACKENDS = ("nccl", "gloo", "xccl", "hccl", "ucc")


def _fused_gather_ok(group) -> bool:
    try:
        backend = str(dist.get_backend(group)).lower()
    except Exception:
        return False
    return "mpi" not in backend and any(name in backend for name in _FUSED_GATHER_BACKENDS)


# Newer torch deprecates *_tensor for *_single (same signatures).
_reduce_scatter = getattr(dist, "reduce_scatter_single", None) or getattr(
    dist, "reduce_scatter_tensor", None
)
_all_gather_into = getattr(dist, "all_gather_single", None) or getattr(
    dist, "all_gather_into_tensor", None
)


# DPO / GRPO shard only the decoder (loss sums whole-sequence logps); gather before lm_head.
class _GatherSequence(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group, rank, size):
        ctx.group, ctx.rank, ctx.local = group, rank, x.shape[1]
        # Peers hold equal shards: the manager pads the sequence to a multiple of the group size.
        ctx.fused = (
            _reduce_scatter is not None and _all_gather_into is not None and _fused_gather_ok(group)
        )
        if not ctx.fused:
            x = x.contiguous()
            parts = [torch.empty_like(x) for _ in range(size)]
            dist.all_gather(parts, x, group = group)
            return torch.cat(parts, dim = 1)
        batch, local, rest = x.shape[0], x.shape[1], x.shape[2:]
        # Gather concatenates on dim 0, so sequence goes first.
        if batch == 1:
            out = x.new_empty((batch, size * local, *rest))
            _all_gather_into(
                out.view(size * local, *rest), x.reshape(local, *rest).contiguous(), group = group
            )
            return out
        # Rank-major [N, B, L, *]: a contiguous batch-major shard goes out as is (no staging copy).
        buffer = x.new_empty((size * batch, local, *rest))
        _all_gather_into(buffer, x.contiguous(), group = group)
        # Out of place: an in-place copy into a returned fresh tensor zeroes compiled grads (torch 2.11).
        return (
            buffer.view(size, batch, local, *rest)
            .transpose(0, 1)
            .reshape(batch, size * local, *rest)
        )

    @staticmethod
    def backward(ctx, grad):
        # Peers compute the same loss: the sum is N x each shard's share, and DDP's average then yields one copy.
        if not ctx.fused:
            grad = grad.clone(memory_format = torch.contiguous_format)
            dist.all_reduce(grad, group = ctx.group)
            return grad.narrow(1, ctx.rank * ctx.local, ctx.local), None, None, None
        # Only this rank's slice of the sum is needed: a reduce-scatter sends half an all-reduce's bytes.
        batch, rest = grad.shape[0], grad.shape[2:]
        size = grad.shape[1] // ctx.local
        # [B, N * L, *] -> rank-major [N, B, L, *]; this rank's slice comes back batch-major already.
        source = (
            grad.reshape(batch, size, ctx.local, *rest)
            .transpose(0, 1)
            .clone(memory_format = torch.contiguous_format)
        )
        shard = grad.new_empty((batch, ctx.local, *rest))
        _reduce_scatter(shard, source.view(size * batch, ctx.local, *rest), group = ctx.group)
        return shard, None, None, None


def gather_sequence(x, manager):
    return _GatherSequence.apply(x, manager.group, manager.mesh.get_local_rank(), manager.size)


def _rl_decoder_pre_hook(module, args, kwargs):
    manager = get_cp_manager()
    stack = module._unsloth_cp_rl_stack
    if manager is None or manager is not module._unsloth_cp_rl_manager:
        stack.append(None)
        return None
    has_cache = kwargs.get("past_key_values") is not None or kwargs.get("cache") is not None
    if args or has_cache or kwargs.get("input_ids") is None:
        raise NotImplementedError(
            "Unsloth: DPO / GRPO context parallelism shards keyword input_ids training forwards "
            "only (no positional inputs, inputs_embeds or KV cache)."
        )
    for key in ("prefix_seg_info", "output_attentions"):
        if kwargs.get(key):
            raise NotImplementedError(f"Unsloth: context parallelism does not support {key}.")
    media = _multimodal_inputs(kwargs)
    if media:
        raise NotImplementedError(
            "Unsloth: DPO / GRPO context parallelism trains on text rows only, not on batches with image / video "
            f"inputs ({', '.join(media)})."
        )
    for name in _MEDIA_ROW_BUFFERS:
        if kwargs.get(name) is not None:
            kwargs[name] = None
    batch = {
        name: kwargs.get(name)
        for name in ("input_ids", "attention_mask", "position_ids", "packed_seq_lengths")
    }
    seq_len = batch["input_ids"].shape[1]
    manager._prepare_inputs(batch)
    manager._ulysses_shard(batch)
    for name in ("input_ids", "position_ids"):
        if batch.get(name) is not None:
            # Fresh in the ambient grad / inference mode: a shard view keeps its base's inference flag.
            kwargs[name] = batch[name].clone()
    if module._unsloth_cp_rl_takes_use_cache:
        # Without checkpointing GRPO leaves the config's use_cache on, and the decoder would build a cache.
        kwargs["use_cache"] = False
    # Ulysses attention drops validated right padding; a shard mask differs per peer and recompiles blocks.
    if "attention_mask" in kwargs:
        kwargs["attention_mask"] = None
    # Claimed by this call alone: a second or nested call of the same decoder gathers every state.
    selection = getattr(_LAST_HIDDEN, "selection", None)
    if selection is not None and selection.decoder is module:
        selection.decoder = None
        # Claim on every rank (the vote needs all), but a call not made directly by the audited forward votes no.
        if (
            selection.caller is not None
            and _direct_caller_code(sys._getframe(1)) is not selection.caller
        ):
            selection.allowed = False
    else:
        selection = None
    stack.append((seq_len, selection))
    return args, kwargs


def _direct_caller_code(frame):
    while frame is not None:
        name = frame.f_globals.get("__name__", "")
        if name != "torch" and not name.startswith("torch."):
            return frame.f_code
        frame = frame.f_back
    return None


class _LastHiddenSelection:
    __slots__ = ("decoder", "allowed", "truncated", "caller")

    def __init__(
        self,
        decoder,
        allowed = True,
        caller = None,
    ):
        self.decoder = decoder
        # Code object the claiming decoder call must come from directly (None: any caller).
        self.caller = caller
        # A False verdict still claims, so all ranks vote alike and keep every state.
        self.allowed = bool(allowed)
        self.truncated = False


# Thread-local: other threads never see this selection, so timing cannot make ranks disagree.
_LAST_HIDDEN = threading.local()


@contextlib.contextmanager
def last_hidden_state_only(
    decoder,
    allowed = True,
    caller = None,
) -> Iterator[_LastHiddenSelection]:
    """The next ``decoder`` call on this thread may gather only its last hidden state; None selects nothing."""
    selection = _LastHiddenSelection(decoder, allowed, caller)
    previous = getattr(_LAST_HIDDEN, "selection", None)
    _LAST_HIDDEN.selection = selection
    try:
        yield selection
    finally:
        _LAST_HIDDEN.selection = previous


# Marks forwards audited to read only the decoder's last state and pass its hidden_states tuple on untouched.
_PASSTHROUGH_MARKER = "_unsloth_cp_hidden_states_passthrough"
_PASSTHROUGH_AUDIT = {}  # code object -> {decoder attribute names: verdict}


# Decoder output fields a forward may read anywhere: none of them is (or holds) the hidden-state tuple.
_FREE_OUTPUT_FIELDS = frozenset(
    ("last_hidden_state", "past_key_values", "cache", "attentions", "router_logits")
)
_NESTED_SCOPES = (
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.Lambda,
    ast.ClassDef,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)
# Reach a local by name (locals()["outputs"]) past the checks below.
_INTROSPECTION = frozenset(("locals", "vars", "globals", "eval", "exec"))


def _decoder_output_passthrough(function, attrs) -> bool:
    """Strict allowlist: True only if the forward returns hidden_states in its ModelOutput without reading them."""
    import inspect
    import textwrap

    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    except Exception:
        return False
    if not tree.body or not isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        return False
    forward = tree.body[0]
    parents = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parents[child] = node
        if isinstance(node, ast.Constant) and node.value == "hidden_states":
            return False
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _INTROSPECTION
        ):
            return False

    def decoder_call(node):
        func = getattr(node, "func", None)
        return (
            isinstance(node, ast.Call)
            and isinstance(func, ast.Attribute)
            and func.attr in attrs
            and isinstance(func.value, ast.Name)
            and func.value.id == "self"
        )

    def in_nested_scope(node):
        node = parents.get(node)
        while node is not None and node is not forward:
            if isinstance(node, _NESTED_SCOPES):
                return True
            node = parents.get(node)
        return node is None

    names = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and node.attr in attrs
            and isinstance(node.value, ast.Name)
            and node.value.id == "self"
        ):
            call = parents.get(node)
            if not (isinstance(call, ast.Call) and call.func is node):
                return False  # the decoder handed on whole
            owner = parents.get(call)
            if (
                isinstance(owner, ast.Assign)
                and len(owner.targets) == 1
                and isinstance(owner.targets[0], ast.Name)
            ):
                names.add(owner.targets[0].id)
            elif isinstance(owner, ast.AnnAssign) and isinstance(owner.target, ast.Name):
                names.add(owner.target.id)
            else:
                return False  # returned or consumed in place
    if not names:
        return False

    def output_class(func):
        path = []
        while isinstance(func, ast.Attribute):
            path.append(func.attr)
            func = func.value
        if not isinstance(func, ast.Name):
            return False
        try:  # getsource above read the innermost function: resolve in its module
            scope = inspect.unwrap(function).__globals__
        except Exception:
            return False
        if func.id not in scope:
            return False
        value = scope[func.id]
        try:
            for attr in reversed(path):
                value = getattr(value, attr)
            from transformers.utils import ModelOutput
        except Exception:
            return False
        return isinstance(value, type) and issubclass(value, ModelOutput)

    def returned_hidden_states(use):
        keyword = parents.get(use)
        if not (isinstance(keyword, ast.keyword) and keyword.arg == "hidden_states"):
            return False
        call = parents.get(keyword)
        return (
            isinstance(call, ast.Call)
            and isinstance(parents.get(call), ast.Return)
            and output_class(call.func)
        )

    for node in ast.walk(tree):
        if isinstance(node, (ast.Global, ast.Nonlocal)) and names.intersection(node.names):
            return False
        if isinstance(node, ast.Attribute) and node.attr == "hidden_states":
            value = node.value
            if not (
                isinstance(value, ast.Name)
                and value.id in names
                and isinstance(node.ctx, ast.Load)
                and returned_hidden_states(node)
            ):
                return False
        if not (isinstance(node, ast.Name) and node.id in names):
            continue
        if in_nested_scope(node):
            return False
        use = parents.get(node)
        if isinstance(node.ctx, ast.Store):
            if isinstance(use, ast.Assign) and use.targets == [node] and decoder_call(use.value):
                continue
            if isinstance(use, ast.AnnAssign) and use.target is node and decoder_call(use.value):
                continue
            return False
        if not isinstance(node.ctx, ast.Load):
            return False  # del
        if isinstance(use, ast.Attribute) and use.value is node and isinstance(use.ctx, ast.Load):
            caller = parents.get(use)
            if isinstance(caller, ast.Call) and caller.func is use:
                return False  # a method, never a field read
            if use.attr in _FREE_OUTPUT_FIELDS or use.attr == "hidden_states":
                continue  # hidden_states was checked above
            return False
        if (
            isinstance(use, ast.Subscript)
            and use.value is node
            and isinstance(use.ctx, ast.Load)
            and isinstance(use.slice, ast.Constant)
            and type(use.slice.value) is int
            and use.slice.value == 0
        ):
            continue
        return False
    return True


_SAFE_WRAPPER_CODES = None


def _safe_forward_wrappers() -> frozenset:
    """Transformers forward decorators passing output on; matched by code identity, not name."""
    global _SAFE_WRAPPER_CODES
    if _SAFE_WRAPPER_CODES is not None:
        return _SAFE_WRAPPER_CODES

    def probe(self, *args, **kwargs):
        return None

    codes = set()
    try:
        from transformers.utils.generic import can_return_tuple
        codes.add(can_return_tuple(probe).__code__)
    except Exception:
        pass
    try:
        from transformers.utils.deprecation import deprecate_kwarg
        codes.add(deprecate_kwarg("_unsloth_probe", version = "0.0.0")(probe).__code__)
    except Exception:
        pass
    _SAFE_WRAPPER_CODES = frozenset(codes)
    return _SAFE_WRAPPER_CODES


def _cp_text_decoder(model):
    # Module structure only, so the result is the same on every rank.
    manager = get_cp_manager()
    if manager is None or model is None:
        return None, None
    decoders = _decoders(model)
    if len(decoders) != 1 or getattr(decoders[0], "_unsloth_cp_rl_manager", None) is not manager:
        return None, None
    decoder = decoders[0]
    attrs = frozenset(name for name, child in model._modules.items() if child is decoder)
    if not attrs:
        return None, None
    return decoder, attrs


def last_hidden_state_decoder(model, forward) -> Optional[torch.nn.Module]:
    """Decoder whose last state alone may be gathered, or None; the verdict on ``forward`` is rank-local."""
    decoder, attrs = _cp_text_decoder(model)
    if decoder is None:
        return None
    return decoder if _forward_passthrough(forward, attrs) else None


def last_hidden_state_scope(
    model,
    forward,
    requested = False,
):
    """Claims from module structure alone, so all ranks reach one vote; rank-local verdicts only change the vote."""
    decoder, attrs = _cp_text_decoder(model)
    if decoder is None:
        return last_hidden_state_only(None)
    allowed = not requested and _forward_passthrough(forward, attrs)
    # Bound to the audited function: only the decoder call it makes itself may be the truncated one.
    caller = _audited_code(forward)
    return last_hidden_state_only(decoder, allowed = allowed and caller is not None, caller = caller)


def _audited_code(forward):
    # The code object of the innermost function _forward_passthrough audits.
    function = getattr(forward, "__func__", forward)
    for _ in range(16):
        if not hasattr(function, "__wrapped__"):
            break
        function = function.__wrapped__
    function = getattr(function, "__func__", function)
    return getattr(function, "__code__", None)


def _forward_passthrough(forward, attrs) -> bool:
    function = getattr(forward, "__func__", forward)
    chain = [function]
    while hasattr(chain[-1], "__wrapped__") and len(chain) < 16:
        chain.append(chain[-1].__wrapped__)
    # Wrappers must be known ones: functools.wraps copies the marker outward, so it cannot vouch for them.
    safe = _safe_forward_wrappers()
    if hasattr(chain[-1], "__wrapped__") or any(
        getattr(f, "__code__", None) not in safe for f in chain[:-1]
    ):
        return False
    if any(getattr(f, _PASSTHROUGH_MARKER, False) for f in chain):
        return True
    inner = getattr(chain[-1], "__func__", chain[-1])
    try:
        key = inner.__code__
    except AttributeError:
        return False
    cached = _PASSTHROUGH_AUDIT.setdefault(key, {})
    if attrs not in cached:
        cached[attrs] = _decoder_output_passthrough(inner, attrs)
    return bool(cached[attrs])


def _truncation_agreed(module, hidden, manager, allowed) -> bool:
    """CP group vote, so rank-local verdicts cannot split gathers; a later forward hook may index hidden_states."""
    hooks = list(module._forward_hooks)
    mine = getattr(module, "_unsloth_cp_rl_post_hook_id", None)
    later = mine not in hooks or hooks.index(mine) != len(hooks) - 1
    flag = torch.tensor([int(later or not allowed)], dtype = torch.int32, device = hidden.device)
    dist.all_reduce(flag, op = dist.ReduceOp.MAX, group = manager.group)
    return not bool(flag.item())


def _rl_decoder_post_hook(module, args, kwargs, output):
    entry = module._unsloth_cp_rl_stack.pop() if module._unsloth_cp_rl_stack else None
    if entry is None:
        return None
    seq_len, selection = entry
    manager = module._unsloth_cp_rl_manager
    last = output[0]

    def _full(x):
        # Not a view: compiled log-softmax would guard on its base and recompile under CP only.
        x = gather_sequence(x, manager)
        return x if x.shape[1] == seq_len else x[:, :seq_len].clone()

    hidden = _full(last)
    layers = output.get("hidden_states") if not isinstance(output, tuple) else None
    if isinstance(output, tuple):
        if kwargs.get("output_hidden_states"):
            raise NotImplementedError(
                "Unsloth: context parallelism needs return_dict = True with output_hidden_states."
            )
        return (hidden, *output[1:])
    output[next(iter(output.keys()))] = hidden
    if (
        layers is not None
        and selection is not None
        and len(layers)
        and _truncation_agreed(module, last, manager, selection.allowed)
    ):
        output["hidden_states"] = (hidden if layers[-1] is last else _full(layers[-1]),)
        selection.truncated = True
    elif layers is not None:
        output["hidden_states"] = tuple(
            hidden if layer is last else _full(layer) for layer in layers
        )
    return output


def _decoders(model):
    # In a vision language model the module around the text decoder takes the input_ids, so that one is used.
    found, modules = [], dict(model.named_modules())
    for name, module in modules.items():
        if hasattr(module, "embed_tokens") and hasattr(module, "layers"):
            if any(name.startswith(prefix + ".") for prefix, _ in found):
                continue
            parent, _, leaf = name.rpartition(".")
            owner = modules.get(parent)
            if leaf == "language_model" and owner is not None and not hasattr(owner, "lm_head"):
                name, module = parent, owner
            found.append((name, module))
    return [module for _, module in found]


def attach_rl_hooks(manager, model) -> None:
    from .import_fixes import _accepts_keyword

    decoders = _decoders(model)
    if not decoders:
        raise NotImplementedError("Unsloth: context parallelism could not find the text decoder.")
    manager.shard_at_decoder = True
    for decoder in decoders:
        decoder._unsloth_cp_rl_manager = manager
        decoder._unsloth_cp_rl_takes_use_cache = _accepts_keyword(decoder.forward, "use_cache")
        decoder._unsloth_cp_rl_stack = []
        if not getattr(decoder, "_unsloth_cp_rl_hooked", False):
            decoder.register_forward_pre_hook(_rl_decoder_pre_hook, with_kwargs = True)
            handle = decoder.register_forward_hook(_rl_decoder_post_hook, with_kwargs = True)
            decoder._unsloth_cp_rl_post_hook_id = handle.id
            decoder._unsloth_cp_rl_hooked = True
    manager.attach_attention_hooks(model)


def _activate(manager) -> None:
    global _ACTIVE_MANAGER
    _ACTIVE_MANAGER = manager


@contextlib.contextmanager
def _manager_scope(manager) -> Iterator[None]:
    previous = get_cp_manager()
    _activate(manager)
    try:
        yield
    finally:
        _activate(previous)


def _row_copies(manager) -> int:
    """Ranks holding the same rows: cp peers, times the tensor parallel ranks of a composed layout."""
    layout = getattr(manager, "layout", None)
    return manager.size * (layout.tp if layout is not None else 1)


def _map_leaves(
    obj,
    fn,
    leaf = torch.Tensor,
):
    if isinstance(obj, leaf):
        return fn(obj)
    if isinstance(obj, (list, tuple)):
        mapped = [_map_leaves(x, fn, leaf) for x in obj]
        return type(obj)(*mapped) if hasattr(obj, "_fields") else type(obj)(mapped)
    if isinstance(obj, dict):
        return type(obj)((k, _map_leaves(v, fn, leaf)) for k, v in obj.items())
    return obj


class _OnDevice:
    def __init__(self, tensor):
        self.tensor, self.on_accelerator = tensor.cpu(), tensor.device.type != "cpu"
        self.inference = tensor.is_inference()
        attrs = getattr(tensor, "__dict__", None)
        self.attrs = (
            {k: v for k, v in attrs.items() if isinstance(v, (bool, int, float, str, type(None)))}
            if attrs
            else None
        )

    def restore(self, device):
        # Peers copy the root's inference mode; a mismatch makes compiled forwards recompile.
        with torch.inference_mode(self.inference):
            tensor = self.tensor.to(device) if self.on_accelerator else self.tensor
            if self.inference and not tensor.is_inference():
                tensor = tensor.clone()
            if self.attrs:
                tensor.__dict__.update(self.attrs)
            return tensor


def _broadcast_from_group_root(obj, manager, device):
    """The group's first rank sends its object so all peers (cp and tp under cp x tp) score the same samples."""
    group = getattr(manager, "peers", None) or manager.group
    src = dist.get_global_rank(group, 0)
    payload = [_map_leaves(obj, _OnDevice) if dist.get_rank() == src else None]
    dist.broadcast_object_list(payload, src = src, group = group)
    return _map_leaves(
        payload[0],
        lambda x: x.restore(device),
        leaf = _OnDevice,
    )


_UNMERGEABLE = object()


def _generation_is_collective(trainer, manager) -> bool:
    """Generation forwards that need every peer (sharded weights): peers must then run the same batch."""
    if getattr(manager, "fsdp2", False):
        return True
    accelerator = getattr(trainer, "accelerator", None)
    distributed_type = getattr(getattr(accelerator, "distributed_type", None), "name", "NO")
    if distributed_type != "NO" and not distributed_type.startswith("MULTI_"):
        return True
    if getattr(trainer, "is_deepspeed_enabled", False) or getattr(
        trainer, "is_fsdp_enabled", False
    ):
        return True
    from .models.fsdp2_native import is_native_fsdp2

    return is_native_fsdp2(getattr(trainer, "model", None))


def _uses_vllm(trainer) -> bool:
    return bool(getattr(trainer, "use_vllm", False) or getattr(trainer.args, "use_vllm", False))


def _vllm_beside_shards(trainer) -> bool:
    """vLLM while TP, PP or EP shards the model: those ranks need the same completions, but each would sample its own."""
    model = getattr(trainer, "model", None)
    engine = getattr(model, "vllm_engine", None)
    return bool(
        getattr(engine, "_unsloth_tensor_parallel", None)
        or getattr(engine, "_unsloth_expert_parallel", None)
        or _model_parallel_axes(model)
        or _expert_parallel_size(model) > 1
    )


def _generation_share(trainer, prompts, args, kwargs, manager):
    """This peer's slice of whole generation groups, or None for the root to generate them all."""
    import os

    if os.environ.get("UNSLOTH_CP_SPLIT_GENERATION", "1") == "0":
        return None
    if trainer.__dict__.get("_unsloth_cp_split_generation_off"):
        return None
    # TRL 0.24 passes images; rollout functions and environments keep per-batch state outside prompts.
    if any(x is not None for x in args) or any(x is not None for x in kwargs.values()):
        return None
    if getattr(trainer, "rollout_func", None) is not None:
        return None
    # TRL 1.0 - 1.9 reset environments per generation row, so a peer generating a share would reset other rows'.
    if (
        getattr(trainer, "environment_factories", None)
        or getattr(trainer, "environments", None)
        or (_uses_vllm(trainer) and _vllm_beside_shards(trainer))
    ):
        return None
    if not isinstance(prompts, list) or _generation_is_collective(trainer, manager):
        return None
    config = trainer.args
    generations = getattr(config, "num_generations", None) or 1
    if not getattr(getattr(trainer, "model", None), "training", True):
        generations = getattr(config, "num_generations_eval", None) or generations
    count = len(prompts)
    groups = count // generations if count % generations == 0 else 0
    # Equal shares: TRL's metric gathers inside _generate need the same row count on every process.
    if groups < manager.size or groups % manager.size:
        return None
    share = count // manager.size
    start = manager.mesh.get_local_rank() * share
    return slice(start, start + share)


def _merge_generation_shares(values, sizes):
    """Concatenates the peers' per-sample outputs in peer order; _UNMERGEABLE for anything else."""
    first = values[0]
    if all(x is None for x in values):
        return None
    if isinstance(first, dict):
        if any(not isinstance(x, dict) or x.keys() != first.keys() for x in values):
            return _UNMERGEABLE
        merged = {}
        for key in first:
            merged[key] = _merge_generation_shares([x[key] for x in values], sizes)
            if merged[key] is _UNMERGEABLE:
                return _UNMERGEABLE
        return merged
    if isinstance(first, list):
        if all(isinstance(x, list) and not x for x in values):
            return []  # TRL >= 1.9 returns tool_images = [] without tools
        if any(not isinstance(x, list) or len(x) != n for x, n in zip(values, sizes)):
            return _UNMERGEABLE
        return [item for x in values for item in x]
    if isinstance(first, torch.Tensor):
        if any(not isinstance(x, torch.Tensor) for x in values):
            return _UNMERGEABLE
        if first.ndim == 0:
            # TRL's token count, gathered over every process already; recounted after the merge.
            return first if all(torch.equal(x.cpu(), first.cpu()) for x in values) else _UNMERGEABLE
        if all(x.shape[0] == n and x.shape[1:] == first.shape[1:] for x, n in zip(values, sizes)):
            return torch.cat(values)
        return _UNMERGEABLE
    if isinstance(first, (bool, int, float, str)) and all(
        type(x) is type(first) and x == first for x in values
    ):
        return first
    return _UNMERGEABLE


def _gather_generation_shares(result, manager, device, sizes):
    if not isinstance(result, tuple) or hasattr(result, "_fields"):
        payload = None
    else:
        payload = _map_leaves(result, _OnDevice)
    gathered = [None] * manager.size
    dist.all_gather_object(gathered, payload, group = manager.group)
    if any(x is None or len(x) != len(gathered[0]) for x in gathered):
        return _UNMERGEABLE
    shares = [_map_leaves(x, lambda leaf: leaf.restore(device), leaf = _OnDevice) for x in gathered]
    merged = []
    for values in zip(*shares):
        value = _merge_generation_shares(list(values), sizes)
        if value is _UNMERGEABLE:
            return _UNMERGEABLE
        merged.append(value)
    return tuple(merged)


def _all_processes_agree(flag: bool, device) -> bool:
    if not (dist.is_available() and dist.is_initialized()):
        return flag
    value = torch.tensor([int(flag)], device = device)
    dist.all_reduce(value, op = dist.ReduceOp.MIN)
    return bool(value.item())


def _metrics_snapshot(trainer):
    metrics = getattr(trainer, "_metrics", None)
    lengths = (
        {mode: {k: len(v) for k, v in values.items()} for mode, values in metrics.items()}
        if isinstance(metrics, dict)
        else None
    )
    return lengths, getattr(getattr(trainer, "state", None), "num_input_tokens_seen", None)


def _restore_metrics(trainer, snapshot) -> None:
    lengths, tokens_seen = snapshot
    if lengths is not None:
        for mode, values in trainer._metrics.items():
            kept = lengths.get(mode, {})
            for key in list(values):
                if key not in kept:
                    del values[key]
                else:
                    del values[key][kept[key] :]
    if tokens_seen is not None:
        trainer.state.num_input_tokens_seen = tokens_seen


def _check_same_prompts(prompts, manager) -> None:
    import hashlib
    import pickle

    digest = hashlib.sha256(pickle.dumps(prompts)).hexdigest()
    digests = [None] * _row_copies(manager)
    dist.all_gather_object(digests, digest, group = getattr(manager, "peers", None) or manager.group)
    if len(set(digests)) != 1:
        raise RuntimeError(
            "Unsloth: context parallel peers received different prompts; the dataloader must shard "
            "by data parallel rank only."
        )


from .batch_digest import batch_digest


def _check_same_batch(inputs, manager) -> None:
    if not (dist.is_available() and dist.is_initialized()):
        return
    digests = [None] * manager.size
    dist.all_gather_object(digests, batch_digest(inputs), group = manager.group)
    if len(set(digests)) != 1:
        raise RuntimeError(
            "Unsloth: context parallel peers received different batches. Random per-sample transforms "
            "in the dataset or collator must draw from the same seed on every peer of a cp group."
        )


def _share_rebalanced_batches(trainer) -> None:
    """Split batch_rebalance over data ranks: transformers' global-rank split would desync CP peers."""
    manager = getattr(trainer, "_context_parallel_manager", None)
    mesh = getattr(manager, "device_mesh", None)
    # A root-mesh manager (parallel_env) takes the tensor parallel route, which already does this.
    if (
        mesh is None
        or manager.size <= 1
        or getattr(getattr(trainer, "args", None), "train_sampling_strategy", None)
        != "batch_rebalance"
        or trainer.__dict__.get("_unsloth_cp_rebalance_by_data_rank")
    ):
        return
    from .models.tp_native import _tp_train_sampler

    _tp_train_sampler(trainer, mesh.size(0), mesh.get_local_rank(0))
    trainer.__dict__["_unsloth_cp_rebalance_by_data_rank"] = True


def _seed_workers_by_data_rank(trainer, loader):
    """transformers seeds dataloader workers by process_index; cp peers share rows, so seed by dp rank."""
    manager = getattr(trainer, "_context_parallel_manager", None)
    mesh = getattr(manager, "device_mesh", None)
    # A root-mesh manager (parallel_env): tensor parallel's prepare_data_loader seeds by dp rank already.
    if mesh is None or manager.size <= 1:
        return loader
    if (
        getattr(getattr(trainer, "args", None), "train_sampling_strategy", None)
        == "batch_rebalance"
    ):
        # A BatchSamplerShard around the rebuilt sampler hides set_epoch, so every epoch would repeat epoch 0.
        from .models.tp_native import _tp_forward_set_epoch
        _tp_forward_set_epoch(loader)
    # accelerate's DataLoaderShard iterates its base_dataloader; skip_first_batches copies the shard's.
    for target in (loader, getattr(loader, "base_dataloader", None)):
        init_fn = getattr(target, "worker_init_fn", None)
        if isinstance(init_fn, functools.partial) and "rank" in (init_fn.keywords or {}):
            target.worker_init_fn = functools.partial(
                init_fn.func, *init_fn.args, **{**init_fn.keywords, "rank": mesh.get_local_rank(0)}
            )
    return loader


def _grpo_eval_groups_fit(args) -> bool:
    generations = (
        getattr(args, "num_generations_eval", None) or getattr(args, "num_generations", None) or 1
    )
    return args.per_device_eval_batch_size % generations == 0


def _check_rl_eval_entry(self, kind: str, dataset) -> None:
    _refuse_iterable_datasets(dataset)
    if kind == "grpo_trainer" and dataset is not None and not _grpo_eval_groups_fit(self.args):
        raise NotImplementedError(
            "Unsloth: GRPO context parallelism needs per_device_eval_batch_size to be multiples of "
            "num_generations (num_generations_eval)."
        )


def _recount_completion_tokens(trainer, result):
    """TRL 0.24 - 1.8 count tokens before CP peers adopt rank 0's completions: recount from the adopted ones."""
    if not isinstance(result, tuple) or len(result) not in (5, 7, 9):
        return result
    index = 2 if len(result) == 5 else 4
    count = result[index]
    if not (isinstance(count, torch.Tensor) and count.ndim == 0):
        return result
    tool_mask = result[2] if len(result) > 5 else None
    if tool_mask is not None:
        local = sum(sum(mask) for mask in tool_mask)
    else:
        local = sum(len(ids) for ids in result[1])
    # As TRL: summed over every process (DAPO later divides by num_processes, which cancels CP copies).
    total = trainer.accelerator.gather(
        torch.tensor([int(local)], device = count.device, dtype = count.dtype)
    ).sum()
    return (*result[:index], total, *result[index + 1 :])


def _refuse_transformers_cp(
    self,
    config_name: str,
    backend_hint: str = "",
) -> None:
    # Unsloth's attention ignores transformers / accelerate CP: it would stay local to each shard.
    for source, parallelism_config in (
        ("parallelism_config", getattr(getattr(self, "args", None), "parallelism_config", None)),
        (
            "the accelerate config (parallelism_config_cp_size)",
            getattr(getattr(self, "accelerator", None), "parallelism_config", None),
        ),
    ):
        cp_size = getattr(parallelism_config, "cp_size", 1) or 1
        if cp_size > 1:
            raise NotImplementedError(
                f"Unsloth: use {config_name}(context_parallel_size = {cp_size}{backend_hint}) "
                f"instead of {source} with cp_size > 1."
            )


def _check_rl_config(self, kind: str) -> None:
    args = self.args
    if kind == "dpo_trainer":
        for name in ("padding_free", "precompute_ref_log_probs", "generate_during_eval"):
            if getattr(args, name, False):
                raise NotImplementedError(
                    f"Unsloth: DPO context parallelism does not support {name} = True."
                )
        return
    if _uses_vllm(self) and _vllm_beside_shards(self):
        raise NotImplementedError(
            "Unsloth: GRPO context parallelism generates with vLLM only without tensor, pipeline or expert parallel "
            "(cp alone or with dp). Drop tp / pp / ep, or generate with model.generate (use_vllm = False)."
        )
    if getattr(args, "scale_rewards", None) == "batch" or (
        getattr(args, "multi_objective_aggregation", None) == "normalize_then_sum"
    ):
        # Batch-wide reward std over TRL's gather would count each peer's copy (Bessel bias).
        raise NotImplementedError(
            "Unsloth: GRPO context parallelism needs per-group reward scaling "
            "(scale_rewards = 'group' or 'none', multi_objective_aggregation = 'sum_then_normalize')."
        )
    if not hasattr(self, "_generate"):
        raise NotImplementedError("Unsloth: GRPO context parallelism needs TRL >= 0.24.")
    if getattr(getattr(self, "accelerator", None), "split_batches", False):
        # Slices would hold part of a generation group, and TRL's reward gather would group peer copies together.
        raise NotImplementedError(
            "Unsloth: GRPO context parallelism does not support split_batches."
        )
    num_generations = getattr(args, "num_generations", None) or 1
    steps = getattr(args, "steps_per_generation", None) or args.gradient_accumulation_steps
    local = args.per_device_train_batch_size * steps
    if local % num_generations or (
        getattr(self, "eval_dataset", None) is not None and not _grpo_eval_groups_fit(args)
    ):
        # A group split across ranks would mix peer copies into its mean and std in TRL's reward gather.
        raise NotImplementedError(
            "Unsloth: GRPO context parallelism needs per_device_train_batch_size x "
            "steps_per_generation (and per_device_eval_batch_size) to be multiples of num_generations."
        )


# Read by the compiled GRPO trainer (models/rl_replacements.py _unsloth_rollout_copies).
_ROLLOUT_COPIES = "_unsloth_tp_rollout_copies"


def patch_rl_trainer(trainer_cls, kind: str) -> None:
    if trainer_cls.__dict__.get("__unsloth_context_parallel__"):
        return
    original_init = trainer_cls.__init__

    def _original(name):
        if name in trainer_cls.__dict__:
            return trainer_cls.__dict__[name]
        if getattr(trainer_cls, name, None) is None:
            return None

        @functools.wraps(getattr(trainer_cls, name))
        def inherited(self, *args, **kwargs):
            return getattr(super(trainer_cls, self), name)(*args, **kwargs)

        return inherited

    originals = {
        name: _original(name)
        for name in (
            "training_step",
            "prediction_step",
            "train",
            "evaluate",
            "predict",
            "evaluation_loop",
            "compute_loss",
            "_generate",
            "_prepare_inputs",
            "_get_per_token_logps",
            "_get_per_token_logps_and_entropies",
            "_get_train_sampler",
            "get_train_dataloader",
            "get_total_train_batch_size",
        )
    }
    # GRPO generates inside training_step, so CP is on only for logprob forwards and compute_loss to backward.
    activate_at_step = kind != "grpo_trainer"

    @functools.wraps(original_init)
    def patched_init(self, *args, **kwargs):
        if "args" not in kwargs and len(args) > 1:
            from .parallel_env import env_cp_size
            if env_cp_size() > 1 or _cp_requested(kwargs):
                # Bind positionals to names so None args gets default config, not cp kwargs.
                args, kwargs = _positional_config_to_keyword(
                    original_init, self, args, kwargs, require_args = False
                )
                if kwargs.get("args", 0) is None:
                    kwargs.pop("args")
        config = kwargs.get("args")
        if config is None:
            config = next((x for x in args if hasattr(x, "context_parallel_size")), None)
        try:
            requested = context_parallel_options(config)[0]
        except ValueError:
            requested = 1  # Raised again after the original __init__.
        # The config's position differs per trainer, so leave positional arguments past the model.
        if config is None and "args" not in kwargs and len(args) <= 1 and _cp_requested(kwargs):
            import sys

            # The generated Unsloth{X}Trainer builds Unsloth{X}Config() for args = None.
            config_cls = getattr(
                sys.modules.get(trainer_cls.__module__),
                trainer_cls.__name__.replace("Trainer", "Config"),
                None,
            )
            if config_cls is not None:
                config, args = _default_cp_config(config_cls, args, kwargs)
        requested = _inject_env_cp(config, kwargs, requested, trainer_cls.__name__)
        if requested > 1:
            _resolve_auto_backend(config, kwargs, requested, None, rl = True)
            _refuse_model_parallel_cp(
                requested,
                _trainer_model_argument((self,) + args, kwargs),
                type(self),
                _effective_config(config, kwargs),
                peft_config = kwargs.get("peft_config"),
                backend = kwargs.get("context_parallel_backend"),
            )
            # Before the original __init__, so instance wrappers made there capture the CP methods.
            _bind_instance_methods(self, cp_methods)
        try:
            original_init(self, *args, **kwargs)
        except BaseException:
            _unbind_instance_methods(self)
            raise
        self._context_parallel_manager = None
        try:
            _cp_init_tail(self)
        except BaseException:
            _unbind_instance_methods(self)
            raise

    def _cp_init_tail(self):
        _refuse_transformers_cp(
            self,
            "DPOConfig" if kind == "dpo_trainer" else "GRPOConfig",
            ", context_parallel_backend = 'ulysses'",
        )
        size, backend, _ = context_parallel_options(getattr(self, "args", None))
        backend = resolve_cp_backend(backend, size, rl = True)
        if size <= 1:
            _install_accelerator_state(self)
            _unbind_instance_methods(self)
            return
        if backend != "ulysses":
            raise NotImplementedError(
                "Unsloth: DPO / GRPO context parallelism needs context_parallel_backend = 'ulysses'."
            )
        _check_cp_runtime(self, size, backend)
        _refuse_router_aux_loss_after_init(self, size, backend, rl = True)
        _check_rl_config(self, kind)
        ref_model = getattr(self, "ref_model", None)
        layout = _composed_layout(size)
        # tensor parallel beside cp: the cp axis of the one root mesh
        composed = {} if layout is None else {"tp": layout.tp}
        _check_cp_trainer(self, size, backend, [self.model, ref_model], **composed)
        composed = {} if layout is None else {"layout": layout}
        manager = ContextParallelManager(size, backend, **composed)
        # Needed when only the config sets context_parallel_size (no UNSLOTH_CP_SIZE at import).
        from .nccl_env import apply_ulysses_graph_register_env

        apply_ulysses_graph_register_env(ulysses = True)
        self._context_parallel_manager = manager
        if "_unsloth_cp_bound_methods" not in self.__dict__:
            _bind_instance_methods(self, cp_methods)
        attach_rl_hooks(manager, self.model)
        if getattr(self.args, "neftune_noise_alpha", None):
            from .utils.packing import install_packed_neftune_alpha

            # DPO and GRPO shard at the decoder, after the outer model's pre-hooks.
            for decoder in _decoders(self.model):
                install_packed_neftune_alpha(decoder)
        _install_cp_router_aux(self, manager, rl = True)
        if kind == "grpo_trainer":
            # CP peers hold the same rollouts, so TRL's world gathers see each row size times: count it once.
            self.accelerator.__dict__.setdefault(
                _ROLLOUT_COPIES,
                size if getattr(manager, "layout", None) is None else _row_copies(manager),
            )
            # Under CP every peer runs the same forwards, so GRPO keeps the padded path.
            unwrap = getattr(getattr(self, "accelerator", None), "unwrap_model", None)
            for module in (self.model, unwrap(self.model) if unwrap else self.model):
                module._unsloth_seq_packing_grad_ok = False
                module._unsloth_seq_packing_nograd_ok = False
                module._unsloth_prefix_grouper_nograd_disabled = True
            try:
                from .models.rl_replacements import _unsloth_grpo_collective_notice
                _unsloth_grpo_collective_notice(self.model, "context parallel")
            except Exception:
                pass
        else:
            _gather_shared_row_scalars(self.accelerator, _row_copies(manager))
        if isinstance(ref_model, torch.nn.Module):
            attach_rl_hooks(manager, ref_model)
        print(f"Unsloth: Context parallelism enabled with size = {size} (ulysses, {kind}).")

    def _step_wrapper(name):
        original = originals[name]

        @functools.wraps(original)
        def wrapped(self, *args, **kwargs):
            manager = getattr(self, "_context_parallel_manager", None)
            if manager is None:
                return original(self, *args, **kwargs)
            for decoder in _decoders(self.model):
                decoder._unsloth_cp_rl_stack.clear()
            if name == "training_step":
                install_idle_expert_grad_hook(
                    getattr(self, "optimizer", None), self.model, window = _optimizer_window(self)
                )
            # Backward and its checkpoint recompute run Ulysses attention too, so the scope spans them.
            manager._clear_real_tokens()
            try:
                with _manager_scope(manager if activate_at_step else None):
                    return original(self, *args, **kwargs)
            finally:
                manager._clear_real_tokens()

        return wrapped

    def _scoped(name, sticky = False):
        original = originals[name]

        @functools.wraps(original)
        def wrapped(self, *args, **kwargs):
            manager = getattr(self, "_context_parallel_manager", None)
            if manager is None:
                return original(self, *args, **kwargs)
            if sticky:
                # Left on: training_step's scope restores it after backward.
                _activate(manager)
                return original(self, *args, **kwargs)
            with _manager_scope(manager):
                return original(self, *args, **kwargs)

        return wrapped

    def patched_generate(self, prompts, *args, **kwargs):
        manager = getattr(self, "_context_parallel_manager", None)
        if manager is None:
            return originals["_generate"](self, prompts, *args, **kwargs)
        _check_same_prompts(prompts, manager)
        device = self.accelerator.device
        share = _generation_share(self, prompts, args, kwargs, manager)
        # _generate gathers over every process: all data parallel groups split, or none do.
        if not _all_processes_agree(share is not None, device):
            share = None
        if share is not None:
            snapshot = _metrics_snapshot(self)
            # Peers generate own shares, so _generate's gathers see each row once (once per TP rank under cp x tp).
            copies = self.accelerator.__dict__.get(_ROLLOUT_COPIES)
            self.accelerator.__dict__[_ROLLOUT_COPIES] = _row_copies(manager) // manager.size
            row_tools = getattr(self, "_unsloth_batch_tools", None)
            self._unsloth_batch_tools = row_tools and row_tools[share]
            try:
                with _manager_scope(None):
                    result = originals["_generate"](self, prompts[share], *args, **kwargs)
            finally:
                self.accelerator.__dict__[_ROLLOUT_COPIES] = copies
                self._unsloth_batch_tools = row_tools
            sizes = [share.stop - share.start] * manager.size
            merged = _gather_generation_shares(result, manager, device, sizes)
            if _all_processes_agree(merged is not _UNMERGEABLE, device):
                return _recount_completion_tokens(self, merged)
            self._unsloth_cp_split_generation_off = True
            if dist.get_rank() == 0:
                print(
                    "Unsloth: context parallel peers could not merge their generations; rank 0 now "
                    "generates every completion for its peers."
                )
            _restore_metrics(self, snapshot)
        with _manager_scope(None):
            result = originals["_generate"](self, prompts, *args, **kwargs)
        result = _broadcast_from_group_root(result, manager, self.accelerator.device)
        return _recount_completion_tokens(self, result)

    @functools.wraps(originals["_prepare_inputs"])
    def patched_prepare_inputs(self, *args, **kwargs):
        inputs = originals["_prepare_inputs"](self, *args, **kwargs)
        manager = getattr(self, "_context_parallel_manager", None)
        if manager is None:
            return inputs
        # TRL shuffles the scored batch with the process RNG; peers must hold the same rows in the same order.
        synced = _broadcast_from_group_root(inputs, manager, self.accelerator.device)
        # Keep the synced dict buffered so compute_loss's in-place writes persist across num_iterations.
        buffered = getattr(self, "_buffered_inputs", None)
        if isinstance(buffered, list):
            for idx, item in enumerate(buffered):
                if item is inputs:
                    buffered[idx] = synced
                    break
        return synced

    @functools.wraps(originals["_get_train_sampler"])
    def patched_train_sampler(self, *args, **kwargs):
        sampler = originals["_get_train_sampler"](self, *args, **kwargs)
        manager = getattr(self, "_context_parallel_manager", None)
        # TRL sizes a generation batch for every process; CP peers share one data parallel slice.
        if manager is not None and hasattr(sampler, "mini_repeat_count"):
            sampler.batch_size = sampler.batch_size // _row_copies(manager)
        return sampler

    @functools.wraps(originals["train"])
    def patched_train(self, *args, **kwargs):
        if getattr(self, "_context_parallel_manager", None) is not None:
            _refuse_iterable_datasets(getattr(self, "train_dataset", None))
        with _cp_state_scope(self):
            return originals["train"](self, *args, **kwargs)

    @functools.wraps(originals["evaluate"])
    def patched_evaluate(self, *args, **kwargs):
        if getattr(self, "_context_parallel_manager", None) is not None:
            dataset = args[0] if args else kwargs.get("eval_dataset")
            if dataset is None or isinstance(dataset, str):
                current = getattr(self, "eval_dataset", None)
                dataset = (
                    current.get(dataset)
                    if isinstance(dataset, str) and isinstance(current, dict)
                    else current
                )
            _check_rl_eval_entry(self, kind, dataset)
        with _cp_state_scope(self):
            return originals["evaluate"](self, *args, **kwargs)

    def patched_predict(self, test_dataset, *args, **kwargs):
        if getattr(self, "_context_parallel_manager", None) is not None:
            _check_rl_eval_entry(self, kind, test_dataset)
        with _cp_state_scope(self):
            return originals["predict"](self, test_dataset, *args, **kwargs)

    @functools.wraps(originals["evaluation_loop"])
    def patched_evaluation_loop(self, *args, **kwargs):
        manager = getattr(self, "_context_parallel_manager", None)
        if manager is not None:
            self.gather_function = _cp_gather_for_metrics(self.accelerator, manager.size)
        return originals["evaluation_loop"](self, *args, **kwargs)

    def patched_get_train_dataloader(self, *args, **kwargs):
        if kind != "grpo_trainer":  # GRPO's RepeatSampler is resized by patched_train_sampler
            _share_rebalanced_batches(self)
        loader = originals["get_train_dataloader"](self, *args, **kwargs)
        return _seed_workers_by_data_rank(self, loader)

    def patched_get_total_train_batch_size(self, *args, **kwargs):
        total = originals["get_total_train_batch_size"](self, *args, **kwargs)
        manager = getattr(self, "_context_parallel_manager", None)
        # CP peers share one batch, but transformers counts every rank as data parallel.
        return total // _row_copies(manager) if manager is not None else total

    # Bound per CP-enabling trainer; trainers without CP keep the class's methods.
    cp_methods = {
        "training_step": _step_wrapper("training_step"),
        "prediction_step": _step_wrapper("prediction_step"),
        "train": patched_train,
        "evaluate": patched_evaluate,
        "evaluation_loop": patched_evaluation_loop,
    }
    if originals["predict"] is not None:
        cp_methods["predict"] = functools.wraps(originals["predict"])(patched_predict)
    if originals["get_train_dataloader"] is not None:
        cp_methods["get_train_dataloader"] = functools.wraps(originals["get_train_dataloader"])(
            patched_get_train_dataloader
        )
    if originals["get_total_train_batch_size"] is not None:
        cp_methods["get_total_train_batch_size"] = functools.wraps(
            originals["get_total_train_batch_size"]
        )(patched_get_total_train_batch_size)
    if kind == "grpo_trainer":
        cp_methods["compute_loss"] = _scoped("compute_loss", sticky = True)
        for name in ("_get_per_token_logps", "_get_per_token_logps_and_entropies"):
            if originals[name] is not None:
                cp_methods[name] = _scoped(name)
        if originals["_generate"] is not None:
            cp_methods["_generate"] = functools.wraps(originals["_generate"])(patched_generate)
        cp_methods["_prepare_inputs"] = patched_prepare_inputs
        if originals["_get_train_sampler"] is not None:
            cp_methods["_get_train_sampler"] = patched_train_sampler

    trainer_cls._unsloth_cp_methods = cp_methods
    trainer_cls.__init__ = patched_init
    trainer_cls.__unsloth_context_parallel__ = True


# RL trainers patched while this module was still importing (see models/rl.py).
for _trainer_cls, _kind in globals().pop("_DEFERRED_RL_TRAINERS", ()):
    patch_rl_trainer(_trainer_cls, _kind)
