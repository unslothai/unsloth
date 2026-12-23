# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Inside fsdp2_sharded_loading() or UNSLOTH_FSDP2_SHARDED_LOAD=1, each rank reads only its dim-0
chunk of nn.Linear / nn.Embedding weights (output head included) and 3-D MoE expert stacks; others whole. 16-bit
and pre-quantized bitsandbytes 4-bit checkpoints: a 4-bit weight's chunk is its byte range of the packed storage (the QuantState stays whole),
which FSDP2 shards the same way whatever float dtype later holds the packed bytes.

Quantizing on load (bitsandbytes 4-bit of a 16-bit or transformers-converted checkpoint, transformers 5): transformers
loads and quantizes every tensor as in a full load, and each rank keeps only its chunk of it right after it is set on
the model (packed 4-bit bytes, MoE expert stacks included; 16-bit nn.Linear / nn.Embedding rows), so a rank never
holds more than its chunks plus the tensor being converted. The chunks are the full load's bytes and QuantState."""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import functools
import math
import os

import torch
import torch.nn as nn

__all__ = [
    "fsdp2_sharded_loading",
    "load_fsdp2_sharded",
    "fsdp2_sharded_load_requested",
]

_PRELOAD = "_unsloth_fsdp2_preload"
_GUARD = "_unsloth_fsdp2_load_guard"
_STATS = "_unsloth_fsdp2_load_stats"
_ACTIVE = [0]

_QUANTIZED_HINT = (
    "QLoRA quantizing on load sharded needs a 4-bit BitsAndBytesConfig as quantization_config on transformers 5; "
    "8-bit, bare load_in_4bit / load_in_8bit kwargs and transformers 4.x load the full model on every rank: drop "
    "fsdp2_sharded_loading / UNSLOTH_FSDP2_SHARDED_LOAD for them, or load a pre-quantized bnb-4bit checkpoint."
)
_PREQUANTIZED_HINT = (
    "Load it without fsdp2_sharded_loading / UNSLOTH_FSDP2_SHARDED_LOAD (the full model on every rank), or "
    "load a 16-bit or pre-quantized bnb-4bit checkpoint."
)
_GGUF_HINT = (
    "A gguf_packed = True load over a 1-D mesh of 2+ ranks keeps only each rank's chunk of the packed blocks "
    "(unless UNSLOTH_FSDP2_GGUF_SHARDED_LOAD=0); otherwise drop fsdp2_sharded_loading / "
    "UNSLOTH_FSDP2_SHARDED_LOAD: native FSDP2 then shards the model after a full load."
)
# A 4-bit chunk is a byte range: equal for every float storage FSDP2 may view the packed bytes in (up to
# 4-byte float32) when the packed size divides by this many bytes per rank.
_PACKED_UNIT = 4


def _chunk_rows(rows, world, rank):
    """Rows [start, stop) of rank's torch.chunk piece; last ranks may hold fewer rows or none."""
    size = math.ceil(rows / world) if rows else 0
    start = min(rank * size, rows)
    return start, min(start + size, rows)


_DORA_REFUSAL = (
    "Unsloth: LoraConfig(use_dora = True) initializes DoRA's magnitude from the whole base weight, which "
    "native FSDP2 sharded loading holds only as this rank's rows; load the full model (drop "
    "fsdp2_sharded_loading / UNSLOTH_FSDP2_SHARDED_LOAD) to train DoRA under native FSDP2."
)


def _sharded_chunk(weight):
    info = _preload(weight)
    return info is not None and info["world"] > 1


def _guard_dora_init():
    """DoRA's magnitude init (peft DoraLinearLayer.update_layer, every PEFT version with DoRA) adds a full
    lora_B @ lora_A to the base weight: refuse it on a sharded-loaded chunk with a clear message instead of
    PEFT's shape mismatch. Installed once, inert for any other base layer."""
    try:
        from peft.tuners.lora import dora
    except Exception:
        return
    cls = getattr(dora, "DoraLinearLayer", None)
    update = getattr(cls, "update_layer", None)
    if update is None or getattr(update, "_unsloth_fsdp2_load_guard", False):
        return

    @functools.wraps(update)
    def update_layer(self, *args, **kwargs):
        base = kwargs.get("base_layer", args[0] if args else None)
        # A packed GGUF linear's weight property decodes a fresh tensor without the chunk marker.
        params = getattr(base, "_parameters", None) or {}
        if any(_sharded_chunk(p) for p in params.values()) or (
            "weight" not in params and _sharded_chunk(getattr(base, "weight", None))
        ):
            raise ValueError(_DORA_REFUSAL)
        return update(self, *args, **kwargs)

    update_layer._unsloth_fsdp2_load_guard = True
    cls.update_layer = update_layer


def _refuse_unsharded_forward(
    module,
    args,
    kwargs = None,
):
    raise RuntimeError(
        "Unsloth: this model was loaded with native FSDP2 sharded loading (each rank holds only its shard "
        "of the linear weights); shard it first (unsloth.models.fsdp2_native.shard_model(model), or let the "
        "Trainer do it under UNSLOTH_FSDP2=1) before running it."
    )


def _guard_expert_lora_shape():
    """PEFT sizes expert LoRA from the parameter's dim 0: give it the whole stack's expert count."""
    try:
        from peft.tuners.lora.layer import ParamWrapper
    except ImportError:
        return

    update = ParamWrapper.update_layer
    if getattr(update, _GUARD, False):
        return

    @functools.wraps(update)
    def full_shape(self, *args, **kwargs):
        info = _preload(self.get_param())
        if info is not None and len(info["shape"]) == 3:
            self.num_experts = info["shape"][0]
        return update(self, *args, **kwargs)

    setattr(full_shape, _GUARD, True)
    ParamWrapper.update_layer = full_shape


def _materialize(model, name, kwargs, mesh, plan, device):
    """Fill a meta model: Linear / Embedding weights and 3-D expert stacks as this rank's dim-0 chunk, the rest whole."""
    from .tp_native import _fill_from_checkpoint

    world, rank = mesh.size(), mesh.get_local_rank()
    ranks = mesh.mesh.tolist()
    linear = {
        id(m.weight)
        for m in model.modules()
        if isinstance(m, (nn.Linear, nn.Embedding))
        and isinstance(getattr(m, "weight", None), torch.Tensor)
    }
    experts = {
        id(p)
        for module_name, module in model.named_modules()
        if module_name.rsplit(".", 1)[-1] == "experts"
        for p in module.parameters(recurse = False)
        if p.ndim == 3
    }
    owners = {}

    def read_local(old, reader, key):
        if (id(old) not in linear and id(old) not in experts) or old.ndim < 2:
            return None
        module = reader.quant.module(old) if reader.quant is not None else None
        if module is not None:
            rows = reader.shape(key)[0]
            itemsize = reader.quant.packed_dtype(key).itemsize
            if (rows * itemsize) % (_PACKED_UNIT * world):
                return None  # read whole: fully_shard cuts it as from a full load
            start, stop = rank * rows // world, (rank + 1) * rows // world
            new = reader.quant.rows(key, start, stop, module, device)
            # Packed metadata counts bytes: a float quant storage holds itemsize bytes per stored row.
            shape, packed = (rows * itemsize, 1), True
            start, stop = start * itemsize, stop * itemsize
        else:
            rows = old.shape[0]
            start, stop = _chunk_rows(rows, world, rank)
            local = reader.rows_to(key, start, stop, old.dtype, device)
            new = nn.Parameter(local.contiguous(), requires_grad = old.requires_grad)
            shape, packed = tuple(old.shape), False
        setattr(
            new,
            _PRELOAD,
            {
                "shape": shape,
                "ranks": ranks,
                "world": world,
                "rank": rank,
                "rows": (start, stop),
                "packed": packed,
            },
        )
        owners[id(new)] = new
        return new

    reader, sharded_numel, full_numel = _fill_from_checkpoint(
        model,
        name,
        kwargs,
        device,
        read_local,
        label = "native FSDP2",
        fallback = "a full load, then shard_model",
        stacked_experts = True,
    )
    guards = [model.register_forward_pre_hook(_refuse_unsharded_forward)]
    for module in model.modules():
        if isinstance(module, nn.Linear) and id(module._parameters.get("weight")) in owners:
            guards.append(module.register_forward_pre_hook(_refuse_unsharded_forward))
    model.__dict__[_GUARD] = guards
    stats = {
        "world": world,
        "rank": rank,
        "sharded_tensors": len(owners),
        "sharded_numel": sharded_numel,
        "replicated_numel": full_numel,
        "read_bytes_full": reader.full_bytes,
        "read_bytes_sliced": reader.slice_bytes,
    }
    model.__dict__[_STATS] = stats
    if owners and world > 1:
        _guard_dora_init()
        _guard_resize()
    if experts:
        _guard_expert_lora_shape()
    return stats


@contextlib.contextmanager
def fsdp2_sharded_loading(mesh = None):
    """Every transformers `from_pretrained` inside reads only this rank's native FSDP2 shard of the linear
    and expert weights (see the module docstring). `mesh`: the 1-D DeviceMesh shard_model will use (default: the
    world, which is shard_model's default too)."""
    with _fsdp2_loading(mesh) as live:
        yield live


@contextlib.contextmanager
def _fsdp2_loading(mesh, auto = False):
    """fsdp2_sharded_loading; `auto`: only checkpoints larger than the GPU (native FSDP2 without the flag)."""
    from .tp_native import _sharded_from_pretrained

    if mesh is None:
        mesh = _default_load_mesh()
    state = {
        "mesh": mesh,
        "plan": None,
        "materialize": _materialize,
        "label": "native FSDP2",
        "quantized_hint": _QUANTIZED_HINT,
        "prequantized_hint": _PREQUANTIZED_HINT,
        "gguf_hint": _GGUF_HINT,
        "gguf_chunks": _load_gguf_chunks,
        "mesh_hint": "Unsloth: native FSDP2 sharded loading takes a 1-D mesh (HSDP / 2-D meshes load in full).",
        "auto": auto,
        "quantize_on_load": _load_quantizing,
        "prequantized_chunks": (
            _load_prequantized_chunks
            if os.environ.get("UNSLOTH_FSDP2_SHARDED_LOAD_PREQUANTIZED", "1").strip().lower()
            not in ("0", "false", "no", "off")
            else None
        ),
    }
    _ACTIVE[0] += 1
    try:
        with _sharded_from_pretrained(state) as live:
            yield live
    finally:
        _ACTIVE[0] -= 1


def bnb4_on_load(kwargs):
    """True when this from_pretrained call quantizes to bitsandbytes 4-bit on load through a 4-bit
    BitsAndBytesConfig (what Unsloth's loaders pass) on a transformers that sets each loaded tensor through
    core_model_loading.set_param_for_module (5.x); bare load_in_4bit kwargs, 8-bit and transformers 4.x keep
    the previous behaviour (whole load, or the refusal under explicit sharded loading)."""
    if kwargs.get("load_in_8bit") or kwargs.get("load_in_4bit"):
        return False
    asked = kwargs.get("quantization_config")
    if asked is None:
        return False
    try:
        from transformers import core_model_loading as loading
    except Exception:
        return False
    if not callable(getattr(loading, "set_param_for_module", None)):
        return False
    from .bnb_sharded_load import _as_dict

    try:
        qc = _as_dict(asked) or {}
    except Exception:
        return False
    method = qc.get("quant_method", "")
    method = str(getattr(method, "value", method)).lower()
    return (
        method == "bitsandbytes"
        and bool(qc.get("load_in_4bit") or qc.get("_load_in_4bit"))
        and not (qc.get("load_in_8bit") or qc.get("_load_in_8bit"))
    )


def quantized_load_bytes(index, kwargs):
    """Bytes one rank would hold after a whole bitsandbytes 4-bit load of the checkpoint `index` ({tensor:
    file}): 2-D linear weights at about 0.53 bytes per parameter (packed codes + absmax) unless the
    quantization_config skips their module, stacked 3-D MoE experts too, packed / fp8 tensors as stored,
    the rest in the 16-bit load dtype."""
    from safetensors import safe_open

    from ..parallel_auto import _DTYPE_BYTES, _is_quantizable
    from .bnb_sharded_load import _as_dict

    try:
        qc = _as_dict(kwargs.get("quantization_config")) or {}
    except Exception:
        qc = {}
    skip = [m for m in (qc.get("llm_int8_skip_modules") or ()) if isinstance(m, str)]
    dtype = kwargs.get("dtype", kwargs.get("torch_dtype"))
    dense = 4 if dtype in (torch.float32, "float32") else 2
    by_file = collections.defaultdict(list)
    for key, path in index.items():
        by_file[path].append(key)
    total = 0
    for path, keys in by_file.items():
        with safe_open(path, framework = "pt", device = "cpu") as f:
            for key in keys:
                piece = f.get_slice(key)
                dt, shape = str(piece.get_dtype()).upper(), tuple(piece.get_shape())
                numel = math.prod(shape) if shape else 1
                if not dt.startswith(("F", "BF")) or dt.startswith("F8"):
                    total += numel * _DTYPE_BYTES.get(dt, 1)
                    continue
                module = key[: -len(".weight")] if key.endswith(".weight") else key
                stacked = len(shape) == 3 and "expert" in key.lower()
                if (_is_quantizable(key, shape) or stacked) and not any(m in module for m in skip):
                    total += int(numel * 0.53)
                else:
                    total += numel * dense
    return total


_CT_ROW_PARAMS = ("weight", "weight_packed", "weight_scale", "weight_zero_point")
_CT_CHUNK = "_unsloth_fsdp2_ct_chunk"


def _ct_rows_plan(module, world, rank):
    """Rows a rank keeps per param of a compressed-tensors module; {} if it stays whole, None if not one."""
    scheme = getattr(module, "quantization_scheme", None)
    if scheme is None or getattr(scheme, "weights", None) is None:
        return None
    rows = getattr(module, "out_features", None)
    if not isinstance(rows, int) or rows < world:
        return {}
    start, stop = _chunk_rows(rows, world, rank)
    block = list(getattr(scheme.weights, "block_structure", None) or ())
    plan = {}
    for name, q in module._parameters.items():
        if q is None:
            continue
        info = _preload(q)
        shape = tuple(info["shape"]) if info is not None else tuple(q.shape)
        if name not in _CT_ROW_PARAMS:
            if math.prod(shape) == 1 or name == "bias":
                continue
            return {}
        if len(shape) == 2 and shape[0] == rows and not (name == "weight_scale" and block):
            plan[name] = (start, stop)
        elif (
            name == "weight_scale"
            and len(block) == 2
            and len(shape) == 2
            and shape[0] == -(-rows // int(block[0]))
            and all(
                _chunk_rows(shape[0], world, r)
                == (
                    _chunk_rows(rows, world, r)[0] // int(block[0]),
                    -(-_chunk_rows(rows, world, r)[1] // int(block[0])),
                )
                for r in range(world)
            )
        ):
            plan[name] = _chunk_rows(shape[0], world, rank)
        else:
            # A per-tensor or 1-D scale is reshaped by the FP8 route after the load: the module stays whole.
            return {}
    if "weight" not in plan and "weight_packed" not in plan:
        return {}
    return plan


def _keep_chunk(module, p, world, rank, ranks):
    """This rank's dim-0 chunk of a just-loaded param, tagged as sharded, for quantized Params4bit
    (packed [n, 1] bytes, QuantState whole), compressed-tensors codes/scales, or 16-bit Linear/Embedding; else None."""
    if not isinstance(p, torch.Tensor) or p.is_meta or _preload(p) is not None:
        return None
    is4 = any(c.__name__ == "Params4bit" for c in type(p).__mro__)
    plan = None if is4 else _ct_rows_plan(module, world, rank)
    if plan is not None:
        name = next((n for n, q in module._parameters.items() if q is p), None)
        if name not in plan:
            return None
        start, stop = plan[name]
        with torch.no_grad():
            local = p.data[start:stop].clone()
        new = nn.Parameter(local, requires_grad = False)
        shape, packed = tuple(p.shape), False
        module.__dict__[_CT_CHUNK] = {
            "rows": _chunk_rows(module.out_features, world, rank),
            "world": world,
            "rank": rank,
            "ranks": ranks,
        }
    elif is4:
        if not getattr(p, "bnb_quantized", False) or p.ndim != 2 or p.shape[1] != 1:
            return None
        if getattr(p, "quant_state", None) is None:
            return None
        rows, itemsize = p.shape[0], p.element_size()
        if (rows * itemsize) % (_PACKED_UNIT * world):
            return None  # kept whole: fully_shard cuts it as from a full load
        start, stop = rank * rows // world, (rank + 1) * rows // world
        with torch.no_grad():
            local = p.data[start:stop].clone()
        new = torch.Tensor._make_subclass(type(p), local, p.requires_grad)
        shape, packed = (rows * itemsize, 1), True
        start, stop = start * itemsize, stop * itemsize
    elif (
        isinstance(module, (nn.Linear, nn.Embedding))
        and p is module._parameters.get("weight")
        and p.ndim >= 2
        and p.is_floating_point()
    ):
        rows = p.shape[0]
        start, stop = _chunk_rows(rows, world, rank)
        with torch.no_grad():
            local = p.data[start:stop].clone()
        new = nn.Parameter(local, requires_grad = p.requires_grad)
        shape, packed = tuple(p.shape), False
    else:
        return None
    for attr, value in p.__dict__.items():
        new.__dict__[attr] = value
    setattr(
        new,
        _PRELOAD,
        {
            "shape": shape,
            "ranks": ranks,
            "world": world,
            "rank": rank,
            "rows": (start, stop),
            "packed": packed,
        },
    )
    return new


_ASYNC_LOAD_ENV = "HF_DEACTIVATE_ASYNC_LOAD"


def _kept_byte_count(
    model,
    device_map,
    hf_quantizer = None,
):
    """Bytes each device holds for the parameters in device_map, counted whole: what a pipeline stage retains.
    transformers' own get_total_byte_count (5.0-5.18) divides every parameter its tp_plan names by the world size
    once a process group is up, which undercounts a stage that keeps those weights unsplit. Tied weights count
    once and a DTensor counts its local shard, as upstream does."""
    tied = getattr(model, "all_tied_weights_keys", None) or {}
    counts = collections.defaultdict(int)
    for name, device in device_map.items():
        if name in tied:
            continue
        param = model.get_parameter_or_buffer(name)
        if hf_quantizer is not None:
            size = hf_quantizer.param_element_size(model, name, param)
        else:
            size = param.element_size()
        local = getattr(param, "_local_tensor", None)
        numel = local.numel() if isinstance(local, torch.Tensor) else param.numel()
        counts[device] += numel * size
    return counts


def _shard_allocator_warmup(world, keep = None):
    """transformers 5 reserves the whole (quantized) model on each GPU before loading (caching_allocator_warmup,
    capped by total, not free, memory), which can OOM a rank that only keeps part of it. For a sharded load size it
    to this rank's share: the parameters `keep(model, name)` accepts when given (a pipeline stage), else
    get_total_byte_count / world; skip it when that helper is missing. Returns the restore callable."""
    try:
        from transformers import modeling_utils as mu
    except Exception:
        return lambda: None
    warmup = mu.__dict__.get("caching_allocator_warmup")
    if not callable(warmup):
        return lambda: None
    counter = mu.__dict__.get("get_total_byte_count")
    if callable(counter):

        def per_rank(model, device_map, *args, **kwargs):
            if keep is not None:
                try:
                    kept = {n: d for n, d in device_map.items() if keep(model, n)}
                except Exception:
                    kept = None  # no stage plan for this model: the 1/world floor below
                if kept is not None:
                    return _kept_byte_count(model, kept, *args, **kwargs)
            counts = counter(model, device_map, *args, **kwargs)
            for device in list(counts):
                counts[device] = -(-int(counts[device]) // world)
            return counts

        mu.get_total_byte_count = per_rank

        def restore():
            mu.get_total_byte_count = counter

        return restore

    mu.caching_allocator_warmup = lambda *args, **kwargs: None

    def restore():
        mu.caching_allocator_warmup = warmup

    return restore


@contextlib.contextmanager
def sharded_load_memory(world, keep = None):
    """Around a sharded quantize-on-load (FSDP2, TP, PP): the allocator warmup sized to this rank's share
    (_shard_allocator_warmup) and synchronous materialization. transformers 5.0-5.3 materializes tensors on worker
    threads ahead of the setter loop even when quantizing on the fly, so the Futures hold whole full-precision
    tensors on the card; HF_DEACTIVATE_ASYNC_LOAD=1 unless the user set it. Both restored on exit."""
    restore_warmup = _shard_allocator_warmup(world, keep)
    forced_sync = _ASYNC_LOAD_ENV not in os.environ
    if forced_sync:
        os.environ[_ASYNC_LOAD_ENV] = "1"
    try:
        yield
    finally:
        if forced_sync:
            os.environ.pop(_ASYNC_LOAD_ENV, None)
        restore_warmup()


def _load_prequantized_chunks(original, cls, name, args, kwargs, mesh, state):
    return _load_quantizing(original, cls, name, args, kwargs, mesh, state, prequantized = True)


def _load_quantizing(
    original,
    cls,
    name,
    args,
    kwargs,
    mesh,
    state,
    prequantized = False,
):
    """A bitsandbytes 4-bit quantize-on-load under native FSDP2 sharded loading: transformers' own load, each
    parameter replaced by this rank's chunk as soon as transformers sets it (see the module docstring).
    transformers without core_model_loading.set_param_for_module (4.x) loads in full, as before."""
    try:
        from transformers import core_model_loading as loading
    except Exception:
        loading = None
    set_param = getattr(loading, "set_param_for_module", None)
    if not callable(set_param):
        return original(cls, name, *args, **kwargs)
    world, rank = mesh.size(), mesh.get_local_rank()
    ranks = mesh.mesh.tolist()
    owners = {}
    counts = {"kept_bytes": 0, "loaded_bytes": 0, "whole_bytes": 0}

    def set_and_chunk(model, target_name, param_value, *rest, **more):
        set_param(model, target_name, param_value, *rest, **more)
        module_path, _, pname = target_name.rpartition(".")
        try:
            module = model.get_submodule(module_path) if module_path else model
        except AttributeError:
            return
        p = module._parameters.get(pname)
        if not isinstance(p, torch.Tensor) or p.is_meta:
            return
        nbytes = p.numel() * p.element_size()
        counts["loaded_bytes"] += nbytes
        new = _keep_chunk(module, p, world, rank, ranks)
        if new is None:
            counts["whole_bytes"] += nbytes
            return
        module._parameters[pname] = new
        owners[id(new)] = new
        counts["kept_bytes"] += new.numel() * new.element_size()

    loading.set_param_for_module = set_and_chunk
    state["active"] = True
    try:
        with sharded_load_memory(world):
            loaded = original(cls, name, *args, **kwargs)
    finally:
        loading.set_param_for_module = set_param
        state["active"] = False
    model = loaded[0] if isinstance(loaded, tuple) else loaded
    live = {
        id(p) for p in model.parameters() if _preload(p) is not None
    }  # tied / re-set parameters drop out
    # Prepended so it runs before compressed-tensors' decompress-on-forward hook, which broadcasts rank 0's tensors.
    guards = [model.register_forward_pre_hook(_refuse_unsharded_forward, prepend = True)]
    for module in model.modules():
        if isinstance(module, nn.Linear) and any(
            id(q) in live for q in module._parameters.values() if q is not None
        ):
            guards.append(module.register_forward_pre_hook(_refuse_unsharded_forward))
    model.__dict__[_GUARD] = guards
    model.__dict__[_STATS] = {
        "world": world,
        "rank": rank,
        "quantized_on_load": not prequantized,
        "prequantized": prequantized,
        "sharded_tensors": len(live),
        **counts,
    }
    if live and world > 1:
        _guard_dora_init()
        _guard_resize()
    state["models"].append(model)
    return loaded


def _gguf_scaled_params(hf_quantizer):
    """Model parameter names a `.scale` tensor of the GGUF scales; None when they cannot be resolved (every
    parameter is then treated as scaled)."""
    if not getattr(hf_quantizer, "_unsloth_weight_scales", None):
        return frozenset()
    if "_unsloth_fsdp2_scaled_params" in hf_quantizer.__dict__:
        return hf_quantizer.__dict__["_unsloth_fsdp2_scaled_params"]
    try:
        from .gguf_packed import _weight_scale_targets
        names = frozenset(_weight_scale_targets(hf_quantizer)[0])
    except Exception:
        names = None
    hf_quantizer.__dict__["_unsloth_fsdp2_scaled_params"] = names
    return names


def _gguf_chunk_target(model, module_path, module, pname, p, hf_quantizer):
    if not isinstance(p, torch.Tensor) or p.is_meta or p.dtype != torch.uint8 or p.dim() < 2:
        return False
    if _preload(p) is not None:
        return False
    scaled = _gguf_scaled_params(hf_quantizer)
    if scaled is None or f"{module_path}.{pname}" in scaled:
        return False  # a GGUF weight scale is folded into the whole weight after the load
    if pname in (module.__dict__.get("_unsloth_gguf_expert_types") or {}):
        # Expert parallel loading reads its own expert range (gguf_packed._cut_expert_rows).
        return p.dim() == 3 and pname not in (module.__dict__.get("_unsloth_gguf_expert_cut") or {})
    try:
        from transformers.integrations.gguf.utils import GgufLinear
    except Exception:
        return False
    if not isinstance(module, GgufLinear) or pname != "weight" or p.dim() != 2:
        return False
    # The output head stays whole after the load: the same test as convert_gguf_packed_model's.
    return module is not model.get_output_embeddings() and not module_path.endswith("lm_head")


def _load_gguf_chunks(original, cls, name, args, kwargs, mesh, state):
    try:
        from transformers import core_model_loading as loading
    except Exception:
        loading = None
    set_param = getattr(loading, "set_param_for_module", None)
    if not callable(set_param):
        return original(cls, name, *args, **kwargs)
    import threading

    world, rank = mesh.size(), mesh.get_local_rank()
    ranks = mesh.mesh.tolist()
    counts = {"kept_bytes": 0, "loaded_bytes": 0, "whole_bytes": 0, "sharded_tensors": 0}
    experts, scaled = [False], [False]
    # The setter is process wide: cut only this load's model (this thread, this class, the first one set).
    thread, owner = threading.get_ident(), []

    def set_and_chunk(model, target_name, param_value, *rest, **more):
        set_param(model, target_name, param_value, *rest, **more)
        if threading.get_ident() != thread or not isinstance(model, cls):
            return
        if not owner:
            owner.append(model)
        if model is not owner[0]:
            return
        module_path, _, pname = target_name.rpartition(".")
        try:
            module = model.get_submodule(module_path) if module_path else model
        except AttributeError:
            return
        p = module._parameters.get(pname)
        if not isinstance(p, torch.Tensor) or p.is_meta:
            return
        nbytes = p.numel() * p.element_size()
        counts["loaded_bytes"] += nbytes
        quantizer = rest[1] if len(rest) > 1 else more.get("hf_quantizer")
        scaled[0] = scaled[0] or bool(getattr(quantizer, "_unsloth_weight_scales", None))
        if not _gguf_chunk_target(model, module_path, module, pname, p, quantizer):
            counts["whole_bytes"] += nbytes
            return
        start, stop = _chunk_rows(p.shape[0], world, rank)
        with torch.no_grad():
            local = p.data[start:stop].clone()
        new = nn.Parameter(local, requires_grad = False)
        for attr, value in p.__dict__.items():
            new.__dict__[attr] = value
        setattr(
            new,
            _PRELOAD,
            {
                "shape": tuple(p.shape),
                "ranks": ranks,
                "world": world,
                "rank": rank,
                "rows": (start, stop),
                "packed": False,
            },
        )
        module._parameters[pname] = new
        del p, param_value
        experts[0] = experts[0] or new.dim() == 3
        counts["kept_bytes"] += new.numel() * new.element_size()
        counts["sharded_tensors"] += 1

    loading.set_param_for_module = set_and_chunk
    state["active"] = True
    try:
        with sharded_load_memory(world):
            loaded = original(cls, name, *args, **kwargs)
    finally:
        loading.set_param_for_module = set_param
        state["active"] = False
    model = loaded[0] if isinstance(loaded, tuple) else loaded
    live = {id(p) for p in model.parameters() if _preload(p) is not None}
    if live:
        # Only with chunks: begin_shard (which drops the guards) returns early on a model without any.
        guards = [model.register_forward_pre_hook(_refuse_unsharded_forward, prepend = True)]
        for module in model.modules():
            if any(id(q) in live for q in module._parameters.values() if q is not None):
                guards.append(module.register_forward_pre_hook(_refuse_unsharded_forward))
        model.__dict__[_GUARD] = guards
    model.__dict__[_STATS] = {"world": world, "rank": rank, "gguf_packed": True, **counts}
    if live and world > 1:
        _guard_dora_init()
        _guard_resize()
    if live and experts[0]:
        _guard_expert_lora_shape()
    if scaled[0] and (not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0):
        print(
            "Unsloth: this GGUF has weight scales, which are folded into whole weights after the load, so native "
            "FSDP2 loads the scaled weights in full on every rank (and shards them afterwards)."
        )
    if live and (not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0):
        whole = counts["loaded_bytes"]
        print(
            f"Unsloth: native FSDP2 loads the packed GGUF blocks sharded: each rank keeps "
            f"{counts['kept_bytes'] / 2**30:.2f} GiB of its {counts['sharded_tensors']} block chunks plus "
            f"{counts['whole_bytes'] / 2**30:.2f} GiB of whole tensors, not the whole "
            f"{whole / 2**30:.2f} GiB model."
        )
    state["models"].append(model)
    return loaded


def _default_load_mesh():
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        from .fsdp2_native import (
            _ensure_process_group,
            _local_cuda_index,
            _refuse_gloo_gpu_on_windows_rocm,
        )

        index = _local_cuda_index() if torch.cuda.is_available() else None
        if torch.cuda.is_available() and index is None:
            index = torch.cuda.current_device()
        device = torch.device("cuda", index) if index is not None else torch.device("cpu")
        _refuse_gloo_gpu_on_windows_rocm(device)
        _ensure_process_group(device, None, None)  # sets this rank's CUDA device first
    from torch.distributed.device_mesh import init_device_mesh

    device_type = "cuda" if torch.cuda.is_available() else "cpu"
    return init_device_mesh(device_type, (dist.get_world_size(),))


def load_fsdp2_sharded(
    model_name,
    mesh = None,
    loader = None,
    **kwargs,
):
    """`loader(model_name, **kwargs)` under fsdp2_sharded_loading (default FastLanguageModel.from_pretrained,
    16-bit). Raises if no model went through the sharded path."""
    if loader is None:
        from unsloth import FastLanguageModel
        loader = FastLanguageModel.from_pretrained
        kwargs.setdefault("load_in_4bit", False)
    with fsdp2_sharded_loading(mesh) as state:
        out = loader(model_name, **kwargs)
    if not state["models"]:
        raise RuntimeError(
            "Unsloth: load_fsdp2_sharded's loader did not call transformers from_pretrained; nothing was "
            "loaded sharded."
        )
    return out


def fsdp2_sharded_load_requested():
    """UNSLOTH_FSDP2_SHARDED_LOAD=1 with native FSDP2 requested (UNSLOTH_FSDP2=1 under WORLD_SIZE > 1)."""
    if os.environ.get("UNSLOTH_FSDP2_SHARDED_LOAD", "0").strip().lower() not in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return False
    try:
        from .fsdp2_native import native_fsdp2_requested
        return bool(native_fsdp2_requested())
    except Exception:
        return False


def _auto_sharded_load():
    """Native FSDP2 outside the tensor / pipeline parallel environment (which loads itself), with
    UNSLOTH_FSDP2_SHARDED_LOAD unset: sharded loading for a checkpoint larger than the GPU only."""
    if os.environ.get("UNSLOTH_FSDP2_SHARDED_LOAD", "").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    try:
        from .fsdp2_native import native_fsdp2_requested
        from .tp_env import env_layout
        return bool(native_fsdp2_requested()) and env_layout() is None
    except Exception:
        return False


def sharded_load_env(loader):
    """Decorator for Unsloth's top-level from_pretrained: under UNSLOTH_FSDP2_SHARDED_LOAD=1 (+ native FSDP2)
    the outermost call runs inside fsdp2_sharded_loading; under native FSDP2 alone, a checkpoint larger than
    the GPU does (for a bitsandbytes 4-bit quantize-on-load: whose 4-bit load does not fit). 8-bit quantizing on
    load is refused there."""

    @functools.wraps(loader)
    def wrapper(*args, **kwargs):
        if _ACTIVE[0]:
            return loader(*args, **kwargs)
        if os.environ.get("UNSLOTH_PARALLEL", "").strip().lower() == "auto":
            # Before anything below (or inside the load) reads UNSLOTH_FSDP2: DDP or FSDP2 by size.
            from ..parallel_auto import resolve_for_load
            resolve_for_load(loader, args, kwargs)
        if fsdp2_sharded_load_requested():
            with fsdp2_sharded_loading():
                return loader(*args, **kwargs)
        if not _auto_sharded_load():
            return loader(*args, **kwargs)
        with _fsdp2_loading(None, auto = True):
            return loader(*args, **kwargs)

    return wrapper


# --------------------------------------------------------------------------------------------------
# shard_model side
# --------------------------------------------------------------------------------------------------


def _preload(p):
    return getattr(p, _PRELOAD, None) if isinstance(p, torch.Tensor) else None


def table_rows(weight):
    """Rows of the whole table, also where this rank holds only its chunk of them."""
    info = _preload(weight)
    return weight.shape[0] if info is None else info["shape"][0]


def local_row(weight, row):
    """Where a tensor keeps `row` of the whole table: `row` itself, or its place in this rank's chunk. None if absent."""
    info = _preload(weight)
    if info is None:
        return row if 0 <= row < weight.shape[0] else None
    start, stop = info["rows"]
    return row - start if start <= row < stop else None


def has_preloaded_shards(model):
    return any(_preload(p) is not None for p in model.parameters())


def _vocab_chunks(model):
    """This rank's chunks among the input embedding and output head (inside PEFT's modules_to_save wrapper too)."""
    chunks = []
    for getter in ("get_input_embeddings", "get_output_embeddings"):
        try:
            chunks += filter(_sharded_chunk, getattr(model, getter)().parameters())
        except Exception:
            continue
    return chunks


def has_sharded_vocab(model):
    """True when this rank holds only its rows of the input embedding or of the output head."""
    return bool(_vocab_chunks(model))


def _keep_sharded_embedding(model, tokenizer):
    """True when the input embedding holds only this rank's rows: the loader must not rebuild it, which would compare
    the tokenizer's length with those rows, grow them with uninitialized memory and drop the chunk's tag."""
    embedding = model.get_input_embeddings()
    weight = getattr(embedding, "weight", None)
    if not _sharded_chunk(weight):
        return False
    tokens, rows = len(getattr(tokenizer, "tokenizer", tokenizer) or ()), table_rows(weight)
    if tokens > rows:
        refuse_resize(model, tokens)
    # As the loader sets it on the embedding it rebuilds.
    pad = getattr(model.config, "pad_token_id", None)
    embedding.padding_idx = pad if isinstance(pad, int) and 0 <= pad < rows else None
    return True


def patch_loaded_model(model, tokenizer, **kwargs):
    """patch_model_and_tokenizer, leaving a sharded load's embedding alone."""
    from unsloth_zoo.patching_utils import (
        get_model,
        patch_model_and_tokenizer,
        verify_and_set_device,
    )

    sharded = _keep_sharded_embedding(model, tokenizer)
    model, tokenizer = patch_model_and_tokenizer(
        model, tokenizer, fix_embeddings = not sharded, **kwargs
    )
    if sharded:
        # The skipped part also records each layer's device; without it every rank reads cuda:0's RoPE tables.
        inner, found = get_model(model)
        for layer in inner.layers if found else ():
            verify_and_set_device(layer)
    return model, tokenizer


def refuse_resize(model, rows):
    """A table of which this rank holds only a part cannot be resized."""
    for weight in _vocab_chunks(model):
        if table_rows(weight) != rows:
            raise RuntimeError(
                f"Unsloth: the vocabulary has to be resized to {rows} rows, but the checkpoint has {table_rows(weight)} "
                "and native FSDP2 sharded loading gave this rank only a part of them. Set "
                "UNSLOTH_FSDP2_SHARDED_LOAD=0 to load the whole model on every rank first."
            )


def _guard_resize():
    """add_new_tokens and user code call resize_token_embeddings directly: refuse it on a chunk."""
    from transformers import PreTrainedModel

    resize = PreTrainedModel.resize_token_embeddings
    if getattr(resize, _GUARD, False):
        return

    @functools.wraps(resize)
    def resize_token_embeddings(
        self,
        new_num_tokens = None,
        pad_to_multiple_of = None,
        *args,
        **kwargs,
    ):
        if has_sharded_vocab(self):
            rows = new_num_tokens or table_rows(_vocab_chunks(self)[0])
            multiple = pad_to_multiple_of or 1
            refuse_resize(self, math.ceil(rows / multiple) * multiple)
            return self.get_input_embeddings()
        return resize(self, new_num_tokens, pad_to_multiple_of, *args, **kwargs)

    setattr(resize_token_embeddings, _GUARD, True)
    PreTrainedModel.resize_token_embeddings = resize_token_embeddings


def _refuse_weight_dependent_lora_init(model):
    configs = {}
    m, seen = model, 0
    while isinstance(m, nn.Module) and seen < 8:
        configs.update(getattr(m, "peft_config", None) or {})
        modules = m.__dict__.get("_modules") or {}
        m = modules.get("base_model") or modules.get("model")
        seen += 1
    # Random inits (True / "gaussian" / "orthogonal") read only the module's full in / out features and the
    # weight dtype, so a rank's rows give the one-process factors; the others read the weight itself.
    bad = {
        name: cfg.init_lora_weights
        for name, cfg in configs.items()
        if getattr(cfg, "init_lora_weights", True) not in (True, False, "gaussian", "orthogonal")
    }
    if any(getattr(cfg, "use_dora", False) for cfg in configs.values()) and any(
        _sharded_chunk(p) for p in model.parameters()
    ):
        raise ValueError(_DORA_REFUSAL)
    tokens = [
        name for name, cfg in configs.items() if getattr(cfg, "trainable_token_indices", None)
    ]
    if tokens and any(_sharded_chunk(p) for p in model.parameters()):
        raise ValueError(
            f"Unsloth: trainable_token_indices ({tokens}) copies rows of the embedding, which native FSDP2 sharded "
            "loading holds only as this rank's rows; load the full model (no sharded loading) to train them."
        )
    if bad:
        raise ValueError(
            f"Unsloth: init_lora_weights {bad} reads the base weight, which native FSDP2 sharded loading "
            "holds only as this rank's rows; use init_lora_weights = True / 'gaussian' / 'orthogonal', or load "
            "the full model (no sharded loading)."
        )


def _tag_modules_to_save_copies(model):
    """PEFT modules_to_save deep-copies a sharded-loaded linear, but Parameter.__deepcopy__ drops the chunk's
    tag: give each still-identical copy its original's, so it is sharded like the full load's copy."""
    for module in model.modules():
        original = getattr(module, "original_module", None)
        copies = getattr(module, "modules_to_save", None)
        if not isinstance(original, nn.Module) or not isinstance(copies, nn.ModuleDict):
            continue
        params = dict(original.named_parameters())
        for copy in copies.values():
            for name, q in copy.named_parameters():
                p = params.get(name)
                info = _preload(p)
                if info is not None and _preload(q) is None and q.shape == p.shape:
                    q.__dict__[_PRELOAD] = info


def _tag_decompressed_chunks(model):
    """Tag the row params a decompression leaves on a row-chunked module as their full tensors' rows."""
    for module in model.modules():
        chunk = module.__dict__.get(_CT_CHUNK)
        if chunk is None:
            continue
        start, stop = chunk["rows"]
        full = getattr(module, "out_features", None)
        for name, q in module._parameters.items():
            if q is None or _preload(q) is not None or q.dim() == 0:
                continue
            if q.shape[0] == full or q.numel() == 1:
                continue
            if name in _CT_ROW_PARAMS and q.shape[0] == stop - start:
                q.__dict__[_PRELOAD] = {
                    "shape": (full,) + tuple(q.shape[1:]),
                    "ranks": chunk["ranks"],
                    "world": chunk["world"],
                    "rank": chunk["rank"],
                    "rows": (start, stop),
                    "packed": False,
                }
                continue
            raise RuntimeError(
                f"Unsloth: native FSDP2 sharded loading holds this rank's rows of the compressed-tensors layer {type(module).__name__}, "
                f"but its '{name}' {tuple(q.shape)} lost the row tag after the load; load this model in full "
                "(UNSLOTH_FSDP2_SHARDED_LOAD_PREQUANTIZED=0 or no sharded loading)."
            )


def begin_shard(model, mesh, config):
    """Before shard_model's layout: check the preloaded chunks match `mesh`, drop the forward guards and
    replace every chunk by a meta Parameter of the full shape. Returns ({(id(module), name): (local, info)}
    (empty without preloaded chunks), config): FSDP2Config.ignored_params entries naming a chunk now name its
    placeholder (the caller's set is updated in place, a non-set copied), so gather_replicated keeps them whole."""
    _tag_modules_to_save_copies(model)
    _tag_decompressed_chunks(model)
    slots = {}
    for module in model.modules():
        for name, p in module._parameters.items():
            info = _preload(p)
            if info is not None:
                slots.setdefault(id(p), (p, info, []))[2].append((module, name))
    if not slots:
        return {}, config
    if mesh.ndim != 1:
        raise RuntimeError(
            "Unsloth: native FSDP2 sharded loading needs a 1-D shard mesh (the one it loaded over); this "
            f"FSDP2Config.mesh has {mesh.ndim} dims. Load in full for HSDP."
        )
    ranks = mesh.mesh.tolist()
    if config.shard_placement_fn is not None:
        raise RuntimeError(
            "Unsloth: native FSDP2 sharded loading holds dim-0 chunks; FSDP2Config.shard_placement_fn is "
            "not supported with it."
        )
    if config.cpu_offload:
        raise RuntimeError(
            "Unsloth: native FSDP2 sharded loading does not support cpu_offload yet; load in full for it."
        )
    for p, info, _ in slots.values():
        if info["ranks"] != ranks:
            raise RuntimeError(
                f"Unsloth: this model was sharded-loaded over ranks {info['ranks']}, but shard_model shards "
                f"over {ranks}; pass the same mesh to fsdp2_sharded_loading and FSDP2Config."
            )
    _refuse_weight_dependent_lora_init(model)
    for level in list(model.modules()):
        for handle in level.__dict__.pop(_GUARD, None) or ():
            handle.remove()
        # PEFT modules_to_save deep-copies a guarded linear, hook included, with no handle on the root.
        hooks = level.__dict__.get("_forward_pre_hooks") or {}
        for key in [k for k, fn in hooks.items() if fn is _refuse_unsharded_forward]:
            del hooks[key]
    pending, swap = {}, {}
    for p, info, where in slots.values():
        shape = info["shape"]
        if info.get("packed"):
            # Bytes in the checkpoint; the load may already hold them as float storage (prepare_fsdp2_qlora).
            shape = (shape[0] // p.element_size(), 1)
        empty = torch.empty(shape, dtype = p.dtype, device = "meta")
        if info.get("packed") or (type(p) is not nn.Parameter and isinstance(p, nn.Parameter)):
            # The packed 4-bit weight's full shape, still a Params4bit: the QLoRA wrap repacks it as float storage.
            meta = torch.Tensor._make_subclass(type(p), empty, p.requires_grad)
        else:
            meta = nn.Parameter(empty, requires_grad = p.requires_grad)
        for attr, value in p.__dict__.items():
            if attr != _PRELOAD:
                meta.__dict__[attr] = value
        meta.__dict__["_unsloth_fsdp2_pending"] = True
        local = p.detach()
        swap[id(p)] = meta
        for module, name in where:
            module._parameters[name] = meta
            pending[(id(module), name)] = (local, info)
    ignored = config.ignored_params
    if ignored and any(id(q) in swap for q in ignored):
        if isinstance(ignored, set):
            for q in [q for q in ignored if id(q) in swap]:
                ignored.discard(q)
                ignored.add(swap[id(q)])
        else:
            config = dataclasses.replace(
                config, ignored_params = {swap.get(id(q), q) for q in ignored}
            )
    return pending, config


def _as_storage(local, info, dtype):
    """A chunk in the dtype of its placeholder: packed 4-bit bytes are reinterpreted, never converted."""
    if not info.get("packed") or local.dtype == dtype:
        return local.to(dtype)
    return local.contiguous().reshape(-1).view(torch.uint8).view(dtype).reshape(-1, 1)


_BYTE_GATHER_DTYPES = tuple(
    getattr(torch, n)
    for n in (
        "float8_e4m3fn",
        "float8_e5m2",
        "float8_e8m0fnu",
        "float8_e4m3fnuz",
        "float8_e5m2fnuz",
    )
    if hasattr(torch, n)
)

# Rows per all-gather slice of a replicated chunk: about this many bytes received per slice, all ranks together.
_GATHER_SLICE_BYTES = 64 << 20


def _take_chunk(holder):
    """The chunk out of a one-element list (the caller's only reference), or `holder` itself."""
    if isinstance(holder, list):
        return holder.pop()
    return holder


def _release_cached(device):
    """Free cached blocks so a whole-table allocation is not reserved next to them."""
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _full_from_chunks(
    local,
    info,
    mesh,
    dtype,
    device = None,
):
    """All-gather dim-0 chunks into one full tensor on `device`, slice by slice (a whole-chunk gather held 5x
    the chunk and OOMed a T4). `local` may be a one-element list holding the caller's only reference to the
    chunk: a chunk of at least one slice on an accelerator is then moved to host memory before the full tensor
    is allocated, so the chunk and the full tensor never share the GPU (bytes unchanged)."""
    import torch.distributed as dist

    if info.get("packed"):
        chunk = _take_chunk(local)
        raw = [chunk.contiguous().reshape(-1).view(torch.uint8).reshape(-1, 1)]
        del chunk
        full = _full_from_chunks(
            raw if isinstance(local, list) else raw[0],
            dict(info, packed = False),
            mesh,
            torch.uint8,
            device,
        )
        return _as_storage(full, info, dtype)
    handed_over = isinstance(local, list)
    local = _take_chunk(local)
    if local.dtype in _BYTE_GATHER_DTYPES:
        # float8 codes / scales (one byte each): gathered as uint8, no collective needs a float8 dtype.
        out_dtype = local.dtype
        raw = local.contiguous().view(torch.uint8)
        del local
        full = _full_from_chunks([raw] if handed_over else raw, info, mesh, torch.uint8, device)
        return full.view(out_dtype) if dtype == out_dtype else full.view(out_dtype).to(dtype)
    rows, world = info["shape"][0], info["world"]
    size = math.ceil(rows / world)
    tail = tuple(info["shape"][1:])
    row_bytes = max(1, math.prod(tail) * local.element_size())
    # Budget the world pieces together, not each rank's piece (8 ranks held 8 x 64 MiB beside the full table).
    step = max(1, min(size, _GATHER_SLICE_BYTES // (row_bytes * world))) if size else 1
    comm = local.device  # the group's device: every slice is gathered there
    target = comm if device is None else torch.device(device)
    if (
        handed_over
        and comm.type != "cpu"
        and local.numel() * local.element_size() >= _GATHER_SLICE_BYTES
    ):
        # The caller's chunk is the last reference: keep it on the host while the full tensor is built.
        local = local.to("cpu")
        _release_cached(comm)
    full = torch.empty((rows,) + tail, dtype = local.dtype, device = target)
    group = mesh.get_group()
    # NCCL's list all_gather stages through its own flat buffer: gather straight into one.
    packed = comm.type == "cuda" and "nccl" in str(dist.get_backend(group))
    # torch 2.14 deprecates all_gather_into_tensor for all_gather_single.
    gather_into = getattr(dist, "all_gather_single", None) or dist.all_gather_into_tensor
    for start in range(0, size, step):
        n = min(step, size - start)
        piece = torch.zeros((n,) + tail, dtype = local.dtype, device = comm)
        have = max(0, min(n, local.shape[0] - start))
        if have:
            piece[:have].copy_(local[start : start + have])
        if packed:
            pieces = piece.new_empty((world * n,) + tail)
            gather_into(pieces, piece, group = group)
            pieces = pieces.split(n)
        else:
            pieces = [torch.empty_like(piece) for _ in range(world)]
            dist.all_gather(pieces, piece, group = group)
        for r, got in enumerate(pieces):
            first = r * size + start
            keep = min(n, rows - first)
            if keep > 0:
                full[first : first + keep].copy_(got[:keep])
        # Before the next slice is allocated: rebinding alone holds two slices' buffers at once.
        del piece, pieces, got
    return full if full.dtype == dtype else full.to(dtype)


def gather_replicated(
    model,
    pending,
    replicated,
    mesh,
    also = (),
    device = None,
):
    """Gather replicated (non-FSDP2) chunks whole onto `device`. Collective: every rank passes the same set."""
    if not pending:
        return 0
    keep = {id(p) for p in replicated}
    done = {}
    names = collections.Counter(id(local) for local, _ in pending.values())
    for module in model.modules():
        for name, p in list(module._parameters.items()):
            key = (id(module), name)
            if key not in pending or id(p) not in keep:
                continue
            entry = pending.pop(key)
            info = entry[1]
            names[id(entry[0])] -= 1
            if id(p) not in done:
                # Hand the chunk over unless another entry (a shared parameter) still names it.
                chunk = entry[0] if names[id(entry[0])] > 0 else [entry[0]]
                del entry
                with torch.no_grad():
                    full = _full_from_chunks(chunk, info, mesh, p.dtype, device)
                del chunk
                if info.get("packed") or (
                    type(p) is not nn.Parameter and isinstance(p, nn.Parameter)
                ):
                    new = torch.Tensor._make_subclass(type(p), full, p.requires_grad)
                else:
                    new = nn.Parameter(full, requires_grad = p.requires_grad)
                for attr, value in p.__dict__.items():
                    if attr != "_unsloth_fsdp2_pending":
                        new.__dict__[attr] = value
                done[id(p)] = (p, new)
            module._parameters[name] = done[id(p)][1]
    if done:
        swap = {id(old): new for old, new in done.values()}
        for params in (replicated, *also):
            for p in list(params):
                if id(p) in swap:
                    params.discard(p)
                    params.add(swap[id(p)])
    return len(done)


def finish_shard(model, pending):
    """After fully_shard: each pending chunk becomes its FSDPParam's local shard (padded like fully_shard)."""
    if not pending:
        return 0
    from .fsdp2_native import _fsdp_module_class

    FSDPModule = _fsdp_module_class()
    installed = 0
    for module in model.modules():
        if not isinstance(module, FSDPModule):
            continue
        state = module._get_fsdp_state()
        group = getattr(state, "_fsdp_param_group", None)
        for fsdp_param in getattr(group, "fsdp_params", None) or ():
            info = fsdp_param._module_info
            entry = pending.pop((id(info.module), info.param_name), None)
            if entry is None:
                continue
            for shared, shared_name in zip(info.shared_modules, info.shared_param_names):
                pending.pop((id(shared), shared_name), None)
            local, chunk = entry
            old = fsdp_param.sharded_param
            if chunk.get("packed"):
                with torch.no_grad():
                    local = _as_storage(local, chunk, old.dtype)
            if tuple(local.shape) != tuple(fsdp_param.sharded_size):
                raise RuntimeError(
                    f"Unsloth: native FSDP2 sharded loading read {tuple(local.shape)} rows for "
                    f"'{info.param_name}', but fully_shard keeps {tuple(fsdp_param.sharded_size)} on this rank."
                )
            with torch.no_grad():
                local = local.to(dtype = old.dtype)
            new = nn.Parameter(
                fsdp_param.to_sharded_dtensor(local), requires_grad = old.requires_grad
            )
            for attr, value in old.__dict__.items():
                if attr != "_unsloth_fsdp2_pending":
                    new.__dict__[attr] = value
            fsdp_param._setattr_on_modules(new)
            fsdp_param.reset_sharded_param()
            installed += 1
    if pending:
        names = sorted({name for (_, name) in pending})
        raise RuntimeError(
            f"Unsloth: native FSDP2 sharded loading left {len(pending)} chunks ({names[:4]}) outside every "
            "FSDP2 unit; load this model in full."
        )
    return installed
