# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""Native fully_shard FSDP2 for all Unsloth models, applied before the optimizer exists; opt-in
UNSLOTH_FSDP2=1 under torchrun; no second wrap, no DDP; UNSLOTH_FSDP2_BACKEND=accelerate keeps
accelerate path."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import math
import os
import re
import sys
import types
from typing import Callable, Optional, Union

import torch

from ._cache_kwarg import get_cache_kwarg
import torch.nn as nn


def _resume_torch_load(path, **kwargs):
    from ..import_fixes import refuse_pickle_checkpoint_on_old_torch
    refuse_pickle_checkpoint_on_old_torch(path)
    return torch.load(path, weights_only = True, **kwargs)


def _load_full_optimizer_state(path):
    """The full optimizer.pt on the CPU, memory-mapped: every rank reads the whole file and keeps only its
    shards, so an eager load costs each rank an anonymous copy of the full state (ranks x file size of host
    RAM). Mapped pages are file-backed and shared by the ranks through the page cache. A file object, or a
    file torch cannot map (legacy non-zip serialization), loads eagerly as before."""
    if not isinstance(path, (str, os.PathLike)):
        return _resume_torch_load(path, map_location = "cpu")
    try:
        return _resume_torch_load(path, map_location = "cpu", mmap = True)
    except RuntimeError as e:
        if "mmap can only be used" not in str(e):
            raise
    return _resume_torch_load(path, map_location = "cpu")


__all__ = [
    "FSDP2Config",
    "STORAGE_DTYPE",
    "find_shard_units",
    "shard_model",
    "native_fsdp2_requested",
    "is_native_fsdp2",
    "install_native_fsdp2_hooks",
    "native_fsdp2_trainer_setup",
    "native_clip_grad_norm_",
    "native_full_state_dict",
    "native_fsdp2_unsharded",
    "register_shard_context",
    "check_shard_units",
    "native_save_optimizer",
    "native_load_optimizer",
    "native_load_model_checkpoint",
]

_PATCHED = "_unsloth_fsdp2_native_patched"
# Set once shard_model sharded a model in this process.
_SHARDED_ANY = False
_NATIVE_FLAG = "_unsloth_fsdp2_native"
# Leaf module types that are never a shard unit on their own, even when repeated in a ModuleList.
_LEAF_TYPES = (
    nn.Linear,
    nn.Embedding,
    nn.LayerNorm,
    nn.Conv1d,
    nn.Conv2d,
    nn.Conv3d,
    nn.Dropout,
    nn.Identity,
)


@dataclasses.dataclass
class FSDP2Config:
    param_dtype: Optional[torch.dtype] = None  # None = model compute dtype (bf16; fp16 on T4)
    reduce_dtype: torch.dtype = torch.float32
    # None = auto: frozen weights stay replicated if one GPU fits; else reshard all but last.
    reshard_after_forward: Optional[Union[bool, int]] = None
    cpu_offload: bool = False  # CPUOffloadPolicy
    # With cpu_offload: last N decoder units (root stays on GPU); None = all; "auto" = the fewest that fit the GPU.
    cpu_offload_units: Optional[Union[int, str]] = None
    # With cpu_offload on a GPU mesh: False keeps CPU shards pageable (hosts capping pinned memory, e.g. WSL2).
    cpu_offload_pin_memory: Optional[bool] = None
    mesh: Optional[object] = None  # DeviceMesh; None = 1-D over WORLD_SIZE
    # "cpu": shard on a CPU mesh (gloo) even with CUDA present (TrainingArguments(use_cpu = True)).
    device: Optional[Union[str, torch.device]] = None
    # Process group backend / timeout when shard_model has to create the group (Trainer setup passes
    # TrainingArguments.ddp_backend / ddp_timeout). None = NCCL for CUDA (gloo without NCCL), default.
    backend: Optional[str] = None
    timeout: Optional[object] = None  # datetime.timedelta
    # Knobs for perf tuning (defaults = the plan's contract behaviour).
    # The last unit's reshard_after_forward (backward re-gathers it first).
    reshard_last_block: bool = False
    # unit_reshard_after_forward(index, unit) -> bool | int | None (None = the default), per unit.
    unit_reshard_after_forward: Optional[Callable] = None
    # False: frozen weights (LoRA / QLoRA base) stay replicated and are never gathered. True: sharded.
    # None = auto (replicated when the model fits, see reshard_after_forward).
    shard_frozen: Optional[bool] = None
    # None = auto by device memory; True / False forces the fit / sharded layout (env UNSLOTH_FSDP2_LAYOUT).
    fit_layout: Optional[bool] = None
    # Extra parameters to leave replicated (trainable ones get their gradients averaged).
    ignored_params: Optional[set] = None
    # Explicit shard units instead of find_shard_units(model).
    units: Optional[list] = None
    # All-gather the next N units during a unit's forward (0 = FSDP2's implicit prefetch).
    forward_prefetch: int = 0
    # Prefetch the previous N units in backward (0 = FSDP2 default of 1).
    backward_prefetch: int = 0
    # Passed to fully_shard (per-parameter Shard(dim) placement).
    shard_placement_fn: Optional[Callable] = None
    # True: a small minority-dtype trainable group (Unsloth full FT's fp32 norms next to bf16 linears) stays
    # replicated in its own dtype with DDP-style gradient averaging (matches 1 GPU). False: every parameter
    # becomes a DTensor and mixed units get float32 masters (measured 0.25 loss drift vs 1 GPU by step 10).
    replicate_minority_dtype: bool = True
    # Root-level embedding tables (not the input / output embeddings) holding at least this fraction of all
    # parameters get their own unit (Gemma4 / Gemma3n `embed_tokens_per_layer`: ~40% of an E-model would sit
    # gathered in the root for the whole step). 0 disables.
    split_large_root_embeddings: float = 0.05
    # Keep frozen untied embed / head whole per rank, not in the never-resharding root. True = always, float =
    # min device fraction, False / 0 = never; env UNSLOTH_FSDP2_REPLICATE_IO_TABLES / UNSLOTH_FSDP2_EMBED_ON_CPU.
    replicate_io_tables: Union[bool, float] = True
    # Wrap `generate` so it runs inside native_fsdp2_unsharded (Unsloth's decode loops read layer weights
    # without calling the blocks; PeftModel.generate skips the root's hooks). Collective: every rank generates.
    wrap_generate: bool = True
    # args.optim as the Trainer builds it after the bnb switch; only sizes the cpu_offload_units="auto" plan.
    optim: Optional[str] = None
    # args.optim_args for that plan (AdamW4bit embedding_bits / min_4bit_numel, Muon momentum_8bit).
    optim_args: Optional[str] = None

    @classmethod
    def from_env(cls):
        """Defaults, overridden by UNSLOTH_FSDP2_PARAM_DTYPE (bfloat16 / float16 / float32 / storage =
        gather each weight in its own dtype / auto = the default), UNSLOTH_FSDP2_REDUCE_DTYPE, UNSLOTH_FSDP2_RESHARD_AFTER_FORWARD
        (0 / 1), UNSLOTH_FSDP2_CPU_OFFLOAD (0 / 1) and UNSLOTH_FSDP2_CPU_OFFLOAD_PIN_MEMORY (0 / 1)."""
        config = cls()
        dtypes = {
            "bfloat16": torch.bfloat16,
            "bf16": torch.bfloat16,
            "float16": torch.float16,
            "fp16": torch.float16,
            "float32": torch.float32,
            "fp32": torch.float32,
            "storage": STORAGE_DTYPE,
            "none": STORAGE_DTYPE,
        }
        value = os.environ.get("UNSLOTH_FSDP2_PARAM_DTYPE", "").strip().lower()
        if value and value != "auto":
            if value not in dtypes:
                raise ValueError(
                    f"Unsloth: UNSLOTH_FSDP2_PARAM_DTYPE={value} is not one of {sorted(dtypes)}."
                )
            config.param_dtype = dtypes[value]
        value = os.environ.get("UNSLOTH_FSDP2_REDUCE_DTYPE", "").strip().lower()
        if value:
            if value not in dtypes or dtypes[value] is STORAGE_DTYPE:
                raise ValueError(f"Unsloth: UNSLOTH_FSDP2_REDUCE_DTYPE={value} is not a dtype.")
            config.reduce_dtype = dtypes[value]
        value = os.environ.get("UNSLOTH_FSDP2_RESHARD_AFTER_FORWARD", "").strip().lower()
        if value and value != "auto":
            config.reshard_after_forward = value not in ("0", "false", "no", "off")
        value = os.environ.get("UNSLOTH_FSDP2_CPU_OFFLOAD", "").strip().lower()
        if value:
            config.cpu_offload = value in ("1", "true", "yes", "on")
        value = os.environ.get("UNSLOTH_FSDP2_CPU_OFFLOAD_PIN_MEMORY", "").strip().lower()
        if value and value != "auto":
            config.cpu_offload_pin_memory = value not in ("0", "false", "no", "off")
        value = os.environ.get("UNSLOTH_FSDP2_CPU_OFFLOAD_UNITS", "").strip().lower()
        if value == "auto":
            config.cpu_offload_units = "auto"
            config.cpu_offload = True
        elif value and value != "all":
            try:
                units = int(value)
            except ValueError:
                raise ValueError(
                    f"Unsloth: UNSLOTH_FSDP2_CPU_OFFLOAD_UNITS={value} is not a number of units."
                ) from None
            if units < 0:
                raise ValueError("Unsloth: UNSLOTH_FSDP2_CPU_OFFLOAD_UNITS must be 0 or more.")
            config.cpu_offload_units = units
            config.cpu_offload = config.cpu_offload or units > 0
        value = os.environ.get("UNSLOTH_FSDP2_SHARD_FROZEN", "").strip().lower()
        if value and value != "auto":
            config.shard_frozen = value not in ("0", "false", "no", "off")
        value = os.environ.get("UNSLOTH_FSDP2_LAYOUT", "").strip().lower()
        if value in ("fit", "sharded"):
            config.fit_layout = value == "fit"
        for name in ("forward_prefetch", "backward_prefetch"):
            value = os.environ.get(f"UNSLOTH_FSDP2_{name.upper()}", "").strip()
            if value:
                setattr(config, name, int(value))
        return config


# `FSDP2Config(param_dtype = STORAGE_DTYPE)`: no gather cast, each weight computes in its own dtype.
STORAGE_DTYPE = "storage"


def native_fsdp2_requested() -> bool:
    """UNSLOTH_FSDP2=1 (or "native") under WORLD_SIZE > 1. UNSLOTH_FSDP2_BACKEND=accelerate, or an
    `accelerate launch` FSDP config (ACCELERATE_USE_FSDP) with no explicit backend, keeps the
    accelerate path. Read from the launcher env only, so every rank agrees."""
    from ..fsdp2_launch import unsloth_fsdp2_native_requested
    return unsloth_fsdp2_native_requested()


def _fsdp_api():
    try:
        from torch.distributed.fsdp import FSDPModule, MixedPrecisionPolicy, fully_shard
    except ImportError:
        from torch.distributed._composable.fsdp import (  # torch 2.4 / 2.5
            FSDPModule,
            MixedPrecisionPolicy,
            fully_shard,
        )
    return FSDPModule, MixedPrecisionPolicy, fully_shard


def _fsdp_attr(name):
    """A public FSDP2 name (fully_shard, CPUOffloadPolicy, OffloadPolicy, MixedPrecisionPolicy,
    FSDPModule, register_fsdp_forward_method, ...): `torch.distributed.fsdp` on torch >= 2.6,
    `torch.distributed._composable.fsdp` on 2.4 / 2.5."""
    import importlib

    try:
        public = importlib.import_module("torch.distributed.fsdp")
        if hasattr(public, name):
            return getattr(public, name)
    except ImportError:
        pass
    composable = importlib.import_module("torch.distributed._composable.fsdp")  # torch 2.4 / 2.5
    return getattr(composable, name)


# FSDP2's private modules, by static import on either layout: torch.distributed.fsdp._fully_shard.<name>
# (torch >= 2.6) or torch.distributed._composable.fsdp.<name> (2.4 / 2.5).


def _load_fsdp_param():
    try:
        from torch.distributed.fsdp._fully_shard import _fsdp_param as module
    except ImportError:  # torch 2.4 / 2.5
        from torch.distributed._composable.fsdp import _fsdp_param as module
    return module


def _load_fsdp_state():
    try:
        from torch.distributed.fsdp._fully_shard import _fsdp_state as module
    except ImportError:  # torch 2.4 / 2.5
        from torch.distributed._composable.fsdp import _fsdp_state as module
    return module


def _load_fsdp_common():
    try:
        from torch.distributed.fsdp._fully_shard import _fsdp_common as module
    except ImportError:  # torch 2.4 / 2.5
        from torch.distributed._composable.fsdp import _fsdp_common as module
    return module


def _load_fsdp_param_group():
    try:
        from torch.distributed.fsdp._fully_shard import _fsdp_param_group as module
    except ImportError:  # torch 2.4 / 2.5
        from torch.distributed._composable.fsdp import _fsdp_param_group as module
    return module


def _load_fsdp_init():
    try:
        from torch.distributed.fsdp._fully_shard import _fsdp_init as module
    except ImportError:  # torch 2.4 / 2.5
        from torch.distributed._composable.fsdp import _fsdp_init as module
    return module


def _load_fsdp_collectives():
    try:
        from torch.distributed.fsdp._fully_shard import _fsdp_collectives as module
    except ImportError:  # torch 2.4 / 2.5
        from torch.distributed._composable.fsdp import _fsdp_collectives as module
    return module


def _load_fully_shard():
    try:
        from torch.distributed.fsdp._fully_shard import _fully_shard as module
    except (
        ImportError
    ):  # torch 2.4 / 2.5: the module is `fully_shard` (the package attribute is the function)
        import torch.distributed._composable.fsdp.fully_shard  # noqa: F401
        module = sys.modules["torch.distributed._composable.fsdp.fully_shard"]
    return module


_FSDP_PRIVATE_LOADERS = {
    "_fsdp_param": _load_fsdp_param,
    "_fsdp_state": _load_fsdp_state,
    "_fsdp_common": _load_fsdp_common,
    "_fsdp_param_group": _load_fsdp_param_group,
    "_fsdp_init": _load_fsdp_init,
    "_fsdp_collectives": _load_fsdp_collectives,
    "_fully_shard": _load_fully_shard,
}


def _fsdp_private(submodule):
    """FSDP2's private module `submodule` (_fsdp_param, _fsdp_state, _fsdp_common, _fsdp_param_group,
    _fsdp_init, _fsdp_collectives, _fully_shard) on either layout (see _FSDP_PRIVATE_LOADERS)."""
    loader = _FSDP_PRIVATE_LOADERS.get(submodule)
    if loader is None:
        raise ImportError(f"no FSDP2 module {submodule}")
    return loader()


def _fsdp_module_class():
    try:
        return _fsdp_api()[0]
    except ImportError:
        return None


def is_native_fsdp2(model) -> bool:
    if model is None:
        return False
    if getattr(model, _NATIVE_FLAG, False):
        return True
    for attr in ("module", "_orig_mod"):
        inner = getattr(model, attr, None)
        if isinstance(inner, nn.Module) and getattr(inner, _NATIVE_FLAG, False):
            return True
    return False


def _rank0():
    try:
        import torch.distributed as dist
        return not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0
    except Exception:
        return True


def _print_rank0(message):
    if _rank0():
        print(message, flush = True)


# --------------------------------------------------------------------------------------------------
# Unit discovery
# --------------------------------------------------------------------------------------------------


def _no_split_names(model):
    names = set()
    for module in model.modules():
        for name in getattr(module, "_no_split_modules", None) or ():
            if isinstance(name, str):
                names.add(name)
    return names


def _mro_names(module):
    return {c.__name__ for c in type(module).__mro__}


def _has_params(module):
    return next(module.parameters(), None) is not None


def _leafish(module):
    """A Linear / norm / Embedding-like module, also when PEFT wrapped it (lora.Linear keeps `base_layer`)."""
    if isinstance(module, _LEAF_TYPES) or not any(True for _ in module.children()):
        return True
    base = getattr(module, "base_layer", None)
    return isinstance(base, nn.Module) and _leafish(base)


def _is_block_list(container, no_split):
    """A ModuleList whose children are all blocks (modules with submodules and parameters). Classes may mix
    (Jamba, Zamba / Zamba2, OlmoHybrid, Mllama text); lists of bare Linear / norm modules (Gemma3n altup
    projections, also after PEFT wraps them) are not blocks."""
    # Pipeline parallel pass-throughs (layers another stage owns, no parameters) are not blocks.
    children = [c for c in container.children() if "_pp_index" not in c.__dict__]
    if not children:
        return False
    for child in children:
        if _leafish(child) or not _has_params(child):
            return False
    return True


def _frozen_table_params(model) -> set:
    """Frozen tensors named by a model's `_no_placement_params` (Qwen4Exp's PLE n-gram table, DeepSeek-V4.1's engram
    tables when loaded as parameters). Same rule as loader_utils.no_placement_matcher (not imported here: it pulls in
    the whole package): a dotted name matches by suffix, a bare one only a direct tensor of a `_no_split_modules`
    module."""
    out = set()
    for owner in model.modules():
        names = getattr(type(owner), "_no_placement_params", None)
        if not names or not hasattr(owner, "config"):
            continue
        dotted = [n for n in names if "." in n]
        bare = {n for n in names if "." not in n}
        no_split = set(getattr(owner, "_no_split_modules", None) or [])
        roots = (
            {path for path, m in owner.named_modules() if type(m).__name__ in no_split}
            if bare
            else set()
        )
        for name, p in owner.named_parameters():
            if p.requires_grad:
                continue
            base = name.replace(".base_layer.", ".")
            owner_path, _, leaf = base.rpartition(".")
            if any(base == n or base.endswith("." + n) for n in dotted) or (
                leaf in bare and owner_path in roots
            ):
                out.add(p)
    return out


def find_shard_units(model, ignored_params = ()) -> list:
    """Repeated decoder / vision / audio blocks in module order: every child of the outermost
    nn.ModuleLists of blocks (model.layers, language_model.layers, vision_tower.*.layers, ...); never a
    unit inside a unit (MoE experts, fused-LoRA Linears stay in their block's unit). Only when no such list
    exists, the existing `_no_split_modules` instances."""
    no_split = _no_split_names(model)
    units = []
    unit_ids = set()
    inside = set()  # ids of modules inside a chosen unit

    def _take(module):
        units.append(module)
        unit_ids.add(id(module))
        for sub in module.modules():
            inside.add(id(sub))

    for _, module in model.named_modules():
        if id(module) in inside:
            continue
        if isinstance(module, nn.ModuleList) and _is_block_list(module, no_split):
            for child in module.children():
                if id(child) not in inside and "_pp_index" not in child.__dict__:
                    _take(child)
    if no_split and not units:
        # Fallback only when no block list exists: the existing `_no_split_modules` classes (transformers 5.x
        # merges children's names into the parent, so absent names are simply never matched).
        for _, module in model.named_modules():
            if id(module) in inside or module is model:
                continue
            if _mro_names(module) & no_split and _has_params(module):
                _take(module)
    # Module (pre-)order = forward order for the usual layouts; the fallback units are re-sorted in.
    order = {id(m): i for i, m in enumerate(model.modules())}
    units.sort(key = lambda m: order.get(id(m), 0))
    units, dropped = _drop_units_sharing_params(model, units, ignored_params)
    if dropped:
        _print_rank0(
            f"Unsloth: native FSDP2 keeps {len(dropped)} blocks ({', '.join(sorted(set(dropped)))}) in the "
            "root unit: they share parameters with other blocks or modules (Zamba2's shared transformer), "
            "which one FSDP2 unit each would silently untie."
        )
    check_shard_units(model, units, ignored_params)
    return units


def _units_sharing_params(
    model,
    units,
    ignored = (),
):
    """Indices of units sharing a parameter with another unit or an outside module: fully_shard(unit)
    would untie it. Counted per unit, so one module instance reused by two units is caught too."""
    skip = {id(p) for p in ignored}
    holders = {}
    for i, unit in enumerate(units):
        for p in unit.parameters():
            holders.setdefault(id(p), set()).add(i)
    unit_ids = {id(u) for u in units}
    outside = set()
    stack = [model]
    while stack:
        module = stack.pop()
        if id(module) in unit_ids:
            continue
        outside.update(id(p) for p in module.parameters(recurse = False))
        stack.extend(module.children())
    bad = []
    for i, unit in enumerate(units):
        for p in unit.parameters():
            if id(p) not in skip and (id(p) in outside or len(holders[id(p)]) > 1):
                bad.append(i)
                break
    return bad


def _drop_units_sharing_params(
    model,
    units,
    ignored_params = (),
):
    """Drop sharing units into the root, repeated: the root may then share with another unit."""
    dropped = []
    while True:
        bad = set(_units_sharing_params(model, units, ignored_params))
        if not bad:
            return units, dropped
        dropped += [type(units[i]).__name__ for i in bad]
        units = [u for i, u in enumerate(units) if i not in bad]


def _block_compiled(module):
    """Unsloth's block compile installs a compiled `forward` on the decoder-layer class (_block_compile)."""
    return bool(getattr(getattr(type(module), "forward", None), "_unsloth_block_compiled", False))


def check_shard_units(
    model,
    units,
    ignored_params = (),
):
    """No FSDP unit inside a compiled decoder block or another unit: FSDP2 hooks are dynamo disabled,
    so that is a graph break per block. Raises RuntimeError naming the offending unit."""
    blocks = set()
    for module in model.modules():
        if isinstance(module, nn.ModuleList) and _is_block_list(module, ()):
            blocks.update(id(child) for child in module.children())
        elif _block_compiled(module):
            blocks.add(id(module))
    parents = {}
    names = {}
    for name, module in model.named_modules(remove_duplicate = False):
        names.setdefault(id(module), name)
        for child in module.children():
            parents.setdefault(id(child), module)
    unit_ids = {id(u) for u in units}
    for unit in units:
        if unit is model:
            raise RuntimeError(
                "Unsloth: native FSDP2 shard units must not include the root module."
            )
        ancestor = parents.get(id(unit))
        while ancestor is not None and ancestor is not model:
            if id(ancestor) in unit_ids or id(ancestor) in blocks:
                kind = "shard unit" if id(ancestor) in unit_ids else "decoder block"
                raise RuntimeError(
                    f"Unsloth: native FSDP2 would make `{names.get(id(unit), type(unit).__name__)}` its own "
                    f"unit inside the {kind} `{names.get(id(ancestor), type(ancestor).__name__)}`. Units nested "
                    "in a compiled block break its graph (FSDP2 hooks are dynamo disabled); keep experts, "
                    "routers and LoRA inside their block's unit."
                )
            ancestor = parents.get(id(ancestor))
    if ignored_params is not None:
        _refuse_units_sharing_params(model, units, ignored_params, names)
    return True


def _refuse_units_sharing_params(
    model,
    units,
    ignored_params,
    names = None,
):
    shared = _units_sharing_params(model, units, ignored_params)
    if not shared:
        return
    unit = units[shared[0]]
    if names is None:
        names = {id(m): n for n, m in model.named_modules(remove_duplicate = False)}
    raise RuntimeError(
        f"Unsloth: native FSDP2 shard unit `{names.get(id(unit), type(unit).__name__)}` holds parameters "
        "that another unit or module also holds (tied / shared weights). One FSDP2 unit per holder would "
        "silently untie them: keep every holder of a shared parameter in one unit (or the root)."
    )


# --------------------------------------------------------------------------------------------------
# Sharding
# --------------------------------------------------------------------------------------------------


def _device_of(model):
    for p in model.parameters():
        if p.device.type != "meta":
            return p.device
    for b in model.buffers():
        if b.device.type != "meta":
            return b.device
    return torch.device("cpu")


def _offloaded_device_map(model):
    """cpu / disk entries of an accelerate device map (from_pretrained(device_map = ...)) anywhere
    in the model: the user placed those weights off the GPU on purpose."""
    found = []
    for module in model.modules():
        device_map = module.__dict__.get("hf_device_map", None)
        if isinstance(device_map, dict):
            found.extend(
                f"{k}: {v}" for k, v in device_map.items() if str(v).lower() in ("cpu", "disk")
            )
    return found


def _refuse_gpu_quantized_on_cpu_mesh(model):
    """A CPU mesh (use_cpu) does not replicate frozen weights, so fully_shard would move packed
    bitsandbytes storage off the GPU it was quantized on, away from its quantization state."""
    if any(p.device.type == "cuda" and _is_quantized_param(p) for p in model.parameters()):
        raise RuntimeError(
            "Unsloth: native FSDP2 was asked for a CPU mesh (use_cpu = True), but the model's "
            "bitsandbytes quantized weights are on the GPU; moving them would separate them from "
            "their quantization state. Train on the GPU (use_cpu = False), or load the model "
            "without load_in_4bit / load_in_8bit."
        )


def _shard_device(model, requested = None):
    """The device FSDP2 shards onto: the model's own, or this rank's GPU for an all-CPU model. CPU /
    disk offload and CPU 4-bit weights are refused; requested = "cpu" keeps the CPU mesh."""
    if requested is not None and torch.device(requested).type == "cpu":
        _refuse_gpu_quantized_on_cpu_mesh(model)
        return torch.device("cpu")
    if requested is not None and torch.device(requested).type != "cuda":
        _refuse_non_cuda(torch.device(requested).type)
    if str(os.environ.get("ACCELERATE_USE_CPU", "")).strip().lower() in ("1", "true", "yes", "on"):
        _refuse_gpu_quantized_on_cpu_mesh(model)
        return torch.device("cpu")
    elsewhere = sorted(
        {
            t.device.type
            for t in list(model.parameters()) + list(model.buffers())
            if t.device.type not in ("cpu", "cuda", "meta")
        }
    )
    if elsewhere:
        _refuse_non_cuda(elsewhere[0])
    offloaded = _offloaded_device_map(model)
    if offloaded:
        raise RuntimeError(
            "Unsloth: native FSDP2 got a model whose device_map offloads weights to the CPU or disk "
            f"(e.g. {offloaded[0]}). FSDP2 shards the whole model over the GPUs; load it without "
            "CPU / disk offload (device_map = None or each rank's GPU)."
        )
    device = _device_of(model)
    if not torch.cuda.is_available():
        accelerator = _non_cuda_accelerator()
        if accelerator is not None:
            # The Trainer / accelerate would run the batches on it while the mesh stays on the CPU.
            _refuse_non_cuda(accelerator)
        return device
    if device.type not in ("cpu", "cuda"):
        return device  # meta
    # Only an explicit CPU request keeps the CPU (above). A gloo process group alone does not: CUDA
    # builds without NCCL (Windows) and _ensure_process_group's fallback run gloo over CUDA tensors.
    tensors = [
        t for t in list(model.parameters()) + list(model.buffers()) if t.device.type != "meta"
    ]
    if any(t.device.type == "cuda" for t in tensors):
        return _placed_cuda_device(model, tensors, device)
    if any(_is_params4bit(p) for p in model.parameters()):
        raise RuntimeError(
            "Unsloth: native FSDP2 got a 4-bit model on the CPU; moving bitsandbytes weights would "
            "re-quantize them. Load it onto each rank's GPU (device_map = {'': local_rank})."
        )
    if any(_is_int8_param(p) for p in model.parameters()):
        raise RuntimeError(
            "Unsloth: native FSDP2 got an 8-bit model on the CPU; moving bitsandbytes Int8Params "
            "would leave their CB / SCB quantization state behind. Load it onto each rank's GPU "
            "(device_map = {'': local_rank})."
        )
    index = _local_cuda_index()
    if index is None:
        index = torch.cuda.current_device()
    _print_rank0(
        "Unsloth: native FSDP2 got a model on the CPU; it is sharded onto each rank's GPU "
        "(cuda:LOCAL_RANK)."
    )
    return torch.device("cuda", index)


def _non_cuda_accelerator():
    """The device type of an available accelerator other than CUDA / ROCm (xpu, mps, npu, hpu, ...),
    else None."""
    accelerator = getattr(torch, "accelerator", None)
    if accelerator is not None and hasattr(accelerator, "current_accelerator"):  # torch 2.6+
        try:
            device = accelerator.current_accelerator(check_available = True)
        except Exception:
            device = None
        return None if device is None or device.type == "cuda" else device.type
    for name in ("xpu", "npu", "hpu", "mlu", "musa"):
        try:
            if getattr(torch, name).is_available():
                return name
        except Exception:
            pass
    try:
        if torch.backends.mps.is_available():
            return "mps"
    except Exception:
        pass
    return None


def _refuse_non_cuda(device_type):
    raise RuntimeError(
        f"Unsloth: native FSDP2 (UNSLOTH_FSDP2=1) supports NVIDIA / AMD GPUs (CUDA / ROCm) and the CPU "
        f"only; this model or host uses {device_type}, which Unsloth's sharding, process group and "
        "memory planning do not handle. Unset UNSLOTH_FSDP2, or train on the CPU with "
        "TrainingArguments(use_cpu = True)."
    )


def _local_cuda_index():
    try:
        index = int(os.environ.get("LOCAL_RANK", ""))
    except ValueError:
        return None
    return index if 0 <= index < torch.cuda.device_count() else None


def _is_quantized_param(t):
    """bitsandbytes 4-bit / 8-bit weights: moving them re-quantizes (or loses their state)."""
    return any(c.__name__ in ("Params4bit", "Int8Params") for c in type(t).__mro__) or (
        getattr(t, "quant_state", None) is not None
    )


def _is_int8_param(t):
    """bitsandbytes LLM.int8() weight (Linear8bitLt): int8 data plus CB / SCB attributes."""
    return any(c.__name__ == "Int8Params" for c in type(t).__mro__)


def _int8_params(model):
    """bitsandbytes 8-bit weights stay replicated, never sharded: FSDP2 turns a parameter into a
    DTensor shard and gathers it back as a plain tensor, which drops the Int8Params CB / SCB state
    Linear8bitLt's forward reads. They are frozen (int8), so no gradient needs reducing."""
    found = {p for p in model.parameters() if _is_int8_param(p)}
    if found:
        _print_rank0(
            f"Unsloth: native FSDP2 keeps {len(found)} bitsandbytes 8-bit weights replicated (FSDP2 "
            "would drop their CB / SCB quantization state)."
        )
    return found


def _integer_coded_params(model):
    """Frozen integer-coded weights (zoo packed expert stacks, GGUF blocks) stay replicated: fully_shard
    cannot shard integer tensors, and gathering would drop the subclass and its block scales."""
    found = {
        p
        for p in model.parameters()
        if not (p.is_floating_point() or p.is_complex())
        and not _is_params4bit(p)
        and not _is_int8_param(p)
    }
    return found


PACKED_SHARD_STATS = {"params": 0, "bytes": 0}


def _shard_packed_requested():
    """1 shards every frozen packed weight it can, 0 none; unset: those sharded loading cut, plus GGUF blocks
    and frozen FP8 weights that would not fit replicated."""
    from .fsdp2_perf import _env_tristate
    return _env_tristate("UNSLOTH_FSDP2_SHARD_PACKED")


def _gguf_packed_codes(model):
    """uint8 blocks of gguf_packed Linears and expert stacks. Other packed formats are not auto-sharded (NVFP4
    reserved more sharded)."""
    found = set()
    for module in model.modules():
        gguf_linear = getattr(module, "_unsloth_gguf_packed_linear", False) is True
        for name, p in module._parameters.items():
            if p is None:
                continue
            if (gguf_linear and name == "weight_packed") or getattr(
                p, "packed_format", None
            ) == "gguf":
                found.add(p)
    return found


def _float8_packed_codes(model):
    """Frozen float8 codes of transformers' fine-grained FP8 (FP8Linear / FP8Experts). Not e8m0 scales, nor
    float8 scales beside integer codes (NVFP4 / MXFP4: not auto-sharded). torchao's Float8Tensor reports its high
    precision dtype."""
    codes = [t for t in _FLOAT8 if t != getattr(torch, "float8_e8m0fnu", None)]
    found = set()
    for module in model.modules():
        params = [p for p in module._parameters.values() if p is not None]
        if any(not (p.is_floating_point() or p.is_complex()) for p in params):
            continue
        for p in params:
            if p.dtype in codes and not p.requires_grad and type(p).__name__ != "DTensor":
                found.add(p)
    return found


# Sharding GGUF blocks adds an all-gather per unit and step (+5-7% on 2x T4 PCIe), so unset shards only above this
# fraction of usable memory. Not higher: the estimate assumes batch 1, and an OOM loses the run.
GGUF_SHARD_USABLE_FRACTION = 0.85


def gguf_shard_packed_decision(requested, replicated_need_bytes, usable_bytes, world):
    """An explicit `requested` wins; one rank or unknown memory keeps blocks whole."""
    if requested is not None:
        return bool(requested)
    if world <= 1 or not usable_bytes or replicated_need_bytes is None:
        return False
    return replicated_need_bytes > GGUF_SHARD_USABLE_FRACTION * usable_bytes


def _activation_bytes_estimate(model, itemsize = 2):
    """One max_seq_length sequence: every layer's checkpoint plus one recomputed layer. Deliberately high (Unsloth
    offloads checkpoints); where it dominates, sharding costs under 1% step time. 0 without a config."""
    config = getattr(model, "config", None)
    if config is not None and hasattr(config, "get_text_config"):
        try:
            config = config.get_text_config()
        except Exception:
            pass
    values = [getattr(config, k, None) for k in ("hidden_size", "num_hidden_layers")]
    if not all(isinstance(v, int) and v > 0 for v in values):
        return 0
    hidden, layers = values
    intermediate = getattr(config, "intermediate_size", None)
    intermediate = (
        intermediate if isinstance(intermediate, int) and intermediate > 0 else 4 * hidden
    )
    tokens = getattr(model, "max_seq_length", None)
    tokens = tokens if isinstance(tokens, int) and tokens > 0 else 2048
    return tokens * itemsize * (hidden * layers + 16 * hidden + 4 * intermediate)


def _gguf_replicated_need_bytes(
    model,
    gguf,
    replicated,
    units,
    world,
    gather_itemsize,
    off_device = (),
):
    """Peak bytes per rank with `gguf` replicated: static weights, gathered units held at once, one dequantized
    weight and its transpose, activations."""
    from .fsdp2_perf import _static_bytes, sharded_prefetch_depths

    whole = set(gguf) | set(replicated)
    off_device = set(off_device)
    static = 0
    seen = set()
    for p in model.parameters():
        if id(p) in seen or id(p) in off_device:
            continue
        seen.add(id(p))
        static += _static_bytes([p], 1 if p in whole else world)
    gathered = 0
    for unit in units:
        gathered = max(
            gathered,
            sum(p.numel() for p in unit.parameters() if p not in whole and p.is_floating_point()),
        )
    depth = max(sharded_prefetch_depths())
    static += (2 + depth) * gathered * gather_itemsize
    dequant = 0
    for module in model.modules():
        if getattr(module, "_unsloth_gguf_packed_linear", False) is True:
            dequant = max(dequant, module.in_features * module.out_features)
    for p in gguf:
        if p.dtype in _FLOAT8 and p.dim() >= 2:  # per expert for a stack
            dequant = max(dequant, p.shape[-1] * p.shape[-2])
    return static + 2 * 2 * dequant + _activation_bytes_estimate(model)


def _gguf_packed_shard_by_capacity(
    model,
    candidates,
    replicated,
    units,
    device,
    dist,
    mesh,
    config_mesh,
    param_dtype,
    off_device = (),
    extra = (),
):
    """All or none (sharded everywhere if any rank would not fit); load_in_fp8 `extra` is decided with GGUF."""
    from .fsdp2_perf import _device_free_bytes, _resident_bytes

    codes = _gguf_packed_codes(model)
    fp8 = _float8_packed_codes(model)
    extra = set(extra)
    gguf = _shardable_packed_params(model, (codes | fp8) & set(candidates), units) | extra
    if not gguf:
        return set(), set()
    has_gguf, has_fp8 = bool(gguf & codes), bool(gguf & (fp8 | extra))
    what = (
        "packed GGUF blocks and FP8 weights"
        if has_gguf and has_fp8
        else "packed GGUF blocks"
        if has_gguf
        else "frozen FP8 weights"
    )
    world = mesh.size(mesh.ndim - 1) if getattr(mesh, "ndim", 1) > 1 else mesh.size()
    gather_itemsize = param_dtype.itemsize if isinstance(param_dtype, torch.dtype) else 4
    need = _gguf_replicated_need_bytes(
        model, gguf, replicated, units, world, gather_itemsize, off_device = off_device
    )
    free = _device_free_bytes(device)
    usable = None if free is None else free + _resident_bytes(list(model.parameters()), device)
    fits = not gguf_shard_packed_decision(None, need, usable, world)
    (fits,) = _agree_over_ranks(dist, device, [fits], config_mesh)
    nbytes = sum(_float8_stored_bytes(p) or p.numel() * p.element_size() for p in gguf) / 2**30
    estimate = f"estimated peak {need / 2**30:.2f} GiB per rank with them whole" + (
        "" if usable is None else f", {usable / 2**30:.2f} GiB usable on this GPU"
    )
    if fits:
        _print_rank0(
            f"Unsloth: native FSDP2 keeps the {what} ({nbytes:.2f} GiB) whole on every rank: "
            f"{estimate}. UNSLOTH_FSDP2_SHARD_PACKED=1 shards them (less memory, an all-gather per block)."
        )
        return set(), gguf
    _print_rank0(
        f"Unsloth: native FSDP2 shards the {what} ({nbytes:.2f} GiB) over the ranks since they "
        f"would not fit whole: {estimate}. UNSLOTH_FSDP2_SHARD_PACKED=0 keeps them whole."
    )
    return gguf, gguf


def _shardable_packed_params(model, candidates, units):
    """Frozen packed weights FSDP2 can shard and gather back byte for byte within resharded units (see fsdp2_qlora)."""
    if not candidates:
        return set()
    from .fsdp2_qlora import float_storage_survives_wrap, patch_fsdp2_params4bit

    if not float_storage_survives_wrap(native = True) or not patch_fsdp2_params4bit()[0]:
        return set()
    inside = set()
    for u in units:
        if getattr(u, "_unsloth_reshard_after_forward", True) is False:
            continue
        inside.update(id(p) for p in u.parameters())
    dispatch = torch.Tensor.__torch_dispatch__
    picked = set()
    for p in candidates:
        cls = type(p)
        if (
            id(p) not in inside
            or p.requires_grad
            or (p.device.type == "meta" and not p.__dict__.get("_unsloth_fsdp2_pending"))
            or p.dim() == 0
            or not p.is_contiguous()
            or not issubclass(cls, nn.Parameter)
            or getattr(cls, "__torch_dispatch__", dispatch) is not dispatch
            or type(p).__name__ == "DTensor"
            or _is_params4bit(p)
            or _is_int8_param(p)
        ):
            continue
        picked.add(p)
    return picked


def _mark_packed_for_sharding(params):
    from .fsdp2_qlora import PACKED_META

    for p in params:
        meta = {k: v for k, v in p.__dict__.items() if not k.startswith("_unsloth_fsdp2")}
        p.__dict__[PACKED_META] = meta
    PACKED_SHARD_STATS["params"] = len(params)
    PACKED_SHARD_STATS["bytes"] = sum(p.numel() * p.element_size() for p in params)


def _drop_packed_state_caches(model, params):
    """`_unsloth_packed_state` and int8 codes prepared before sharding hold the whole weight _releasing_packed
    frees; dropping the int8 decision too makes the next prepare_gguf_int8 refuse the DTensor shard."""
    for module in model.modules():
        packed = module._parameters.get("weight_packed")
        if packed is not None and packed in params:
            module.__dict__.pop("_unsloth_packed_state", None)
            module.__dict__.pop("_unsloth_gguf_int8_codes", None)
            module.__dict__.pop("_unsloth_gguf_int8_ok", None)
            module.__dict__.pop("_unsloth_gguf_int8_auto_refused", None)
            # Offloaded before sharding: a rollout must not copy the GPU shard back to host RAM.
            module.__dict__.pop("_unsloth_gguf_packed_home", None)
            module.__dict__.pop("_unsloth_gguf_packed_host", None)
            # sys.modules, not an import: gguf_packed pulls in the device probe, which raises on CPU-only ranks.
            gguf_packed = sys.modules.get(__name__.rpartition(".")[0] + ".gguf_packed")
            if gguf_packed is not None:
                gguf_packed._GGUF_OFFLOADED_LAYERS.discard(module)


def _restore_offloaded_replicated(
    model,
    params,
    device,
    mesh = None,
):
    """Replicated packed GGUF layers (ignored by fully_shard) before _place_replicated moves them to the shard
    device. Offloaded blocks come back as the layer's own storage, straight on the shard device (home can be
    cuda:0 while the shard device is cuda:LOCAL_RANK or the CPU; copying through home would allocate the whole
    weight there from every rank). A host copy an earlier rollout kept is released (no offload follows in a
    multi-rank world). Returns the layers whose blocks change device, for _retag_replicated after placement.

    int8 codes (UNSLOTH_GGUF_LORA_INT8) are keyed on the device they were made on. One rule for every rank: when
    a layer's codes or blocks change device on any rank, every rank drops its codes and the int8 decision, so the
    next prepare_gguf_int8 decides again on each rank's own device. Otherwise rank 0 (home == shard device) kept
    int8 plus both copies of the weight while the other ranks ran the packed path, and a compiled forward on
    cuda:LOCAL_RANK read codes left on cuda:0."""
    # Packed GGUF layers exist only once gguf_packed is loaded; importing it here pulls in the kernel stack and
    # unsloth_zoo's device probe, which raises on CPU-only ranks.
    gguf_packed = sys.modules.get(__name__.rpartition(".")[0] + ".gguf_packed")
    if gguf_packed is None:
        return []
    _GGUF_OFFLOADED_LAYERS = gguf_packed._GGUF_OFFLOADED_LAYERS
    _restore_gguf_packed = gguf_packed._restore_gguf_packed
    ids = {id(p) for p in params}
    layers = []
    for module in model.modules():
        packed = module._parameters.get("weight_packed")
        # GGUF only: MXFP4 packed Linears also hold a uint8 weight_packed, without ggml_type.
        if (
            packed is not None
            and id(packed) in ids
            and getattr(module, "_unsloth_gguf_packed_linear", False) is True
        ):
            layers.append(module)
    changes = []
    for module in layers:
        home = module.__dict__.get("_unsloth_gguf_packed_home")
        old = home if home is not None else module._parameters["weight_packed"].device
        codes = module.__dict__.get("_unsloth_gguf_int8_codes")
        moved = not _same_device(old, device)
        stale = codes is not None and any(
            isinstance(t, torch.Tensor) and not _same_device(t.device, device) for t in codes[2:]
        )
        # A refusal resets too: one made on CPU or a full shared cuda:0 must not outlive the move.
        changes.append(moved or stale)
    changes = _any_rank(changes, device, mesh)
    # All codes go before any blocks return, as in drop_gguf_int8_codes.
    for module, change in zip(layers, changes):
        if change:
            for key in (
                "_unsloth_gguf_int8_codes",
                "_unsloth_packed_state",
                "_unsloth_gguf_int8_ok",
                "_unsloth_gguf_int8_auto_refused",
            ):
                module.__dict__.pop(key, None)
    retag = []
    for module in layers:
        packed = module._parameters["weight_packed"]
        home = module.__dict__.get("_unsloth_gguf_packed_home")
        if home is None or _same_device(home, device):
            # Same device: the single-device restore. No home: releases a kept host copy.
            _restore_gguf_packed(module)
        else:
            host = packed.data
            with torch.inference_mode(False), torch.no_grad():
                if device.type == "cpu":
                    # Pageable on a CPU mesh: the offload's pinned buffer would stay page-locked all run.
                    packed.data = torch.empty(host.shape, dtype = host.dtype, device = device).copy_(
                        host
                    )
                else:
                    packed.data = host.to(device)
            module.__dict__.pop("_unsloth_gguf_packed_home", None)
            module.__dict__.pop("_unsloth_gguf_packed_host", None)
            _GGUF_OFFLOADED_LAYERS.discard(module)
        if not _same_device(module._parameters["weight_packed"].device, device):
            retag.append(module)
        elif home is not None and not _same_device(home, device):
            retag.append(module)
    return retag


def _retag_replicated(layers):
    """Type tags and dynamic-dim marks follow the blocks' device (as UnslothGGUFLinear._apply re-applies them)."""
    if not layers:
        return
    from .gguf_packed import _set_type_tag

    for module in layers:
        _set_type_tag(module)


def _any_rank(
    flags,
    device,
    mesh = None,
):
    """Element-wise OR of a list of bools over the ranks of `mesh` (the world when None). Scoped to the mesh: under
    pipeline x data parallel each stage holds other layers, and only its data parallel peers share the list."""
    import torch.distributed as dist

    if (
        not flags
        or not (dist.is_available() and dist.is_initialized())
        or dist.get_world_size() <= 1
    ):
        return list(flags)
    return [
        v == 0 for v in _agree_min_over_ranks(dist, device, [0 if f else 1 for f in flags], mesh)
    ]


def _same_device(a, b):
    a, b = torch.device(a), torch.device(b)
    if a.type != b.type:
        return False
    if a.index == b.index:
        return True
    current = None
    if a.type == "cuda" and torch.cuda.is_available():
        current = torch.cuda.current_device()
    return (current if a.index is None else a.index) == (current if b.index is None else b.index)


def _releasing_packed(fully_shard_fn, model, packed):
    """Frees each whole packed weight once every holder has its shard; shard_model otherwise keeps them alive
    until it returns (1.5x packed bytes at peak)."""
    if not packed:
        return fully_shard_fn
    owners = {}
    for owner in model.modules():
        for name, p in owner._parameters.items():
            if p is not None and p in packed:
                owners.setdefault(id(p), (p, []))[1].append((owner, name))

    def shard(module, **kwargs):
        result = fully_shard_fn(module, **kwargs)
        for key, (p, holders) in list(owners.items()):
            if p.device.type != "meta" and all(o._parameters.get(n) is not p for o, n in holders):
                storage = p.untyped_storage()
                # Only a storage it owns alone: a view would free its neighbours, mmap cannot resize.
                if storage.resizable() and storage.nbytes() == p.numel() * p.element_size():
                    storage.resize_(0)
                del owners[key]
        return result

    return shard


def _placed_cuda_device(model, tensors, device):
    """A model already (partly) on CUDA shards onto this rank's GPU, cuda:LOCAL_RANK, not wherever its
    first weight sits: device_map = {"": 0} on every rank would put every rank's mesh on GPU 0 (NCCL
    duplicate device). Plain tensors elsewhere are moved by fully_shard / _place_replicated as they are
    sharded; quantized weights on another device, or a model split over several GPUs, are refused."""
    index = _local_cuda_index()
    if index is None:
        return device  # no launcher local rank: keep the model's own device
    target = torch.device("cuda", index)
    gpus = set()
    for module in model.modules():
        device_map = module.__dict__.get("hf_device_map", None)
        if isinstance(device_map, dict):
            gpus.update(
                str(torch.device(v) if not isinstance(v, int) else torch.device("cuda", v))
                for v in device_map.values()
            )
    if len(gpus) > 1:
        raise RuntimeError(
            f"Unsloth: native FSDP2 got a model split over several GPUs ({', '.join(sorted(gpus))}). "
            "FSDP2 shards a whole model per rank; load it onto each rank's own GPU "
            "(device_map = {'': local_rank})."
        )
    misplaced = [t for t in tensors if _is_quantized_param(t) and t.device != target]
    if misplaced:
        raise RuntimeError(
            f"Unsloth: native FSDP2 runs this rank on {target}, but the model's quantized weights are on "
            f"{misplaced[0].device}; moving them would re-quantize. Load it with device_map = "
            "{'': local_rank} so each rank's weights start on its own GPU."
        )
    if any(t.device != target for t in tensors):
        _print_rank0(
            "Unsloth: native FSDP2 shards onto each rank's GPU (cuda:LOCAL_RANK); weights loaded on "
            "another device are moved there as they are sharded."
        )
    return target


def _gloo_carries_cuda(backend):
    backend = str(backend or "").strip().lower()
    if ":" not in backend:
        return backend == "gloo"
    for entry in backend.split(","):
        kind, _, name = entry.strip().partition(":")
        if kind.strip() == "cuda":
            return name.strip() == "gloo"
    return False


def _refuse_gloo_gpu_on_windows_rocm(device, backend = None):
    """Windows ROCm has no NCCL / RCCL, so gloo carries GPU collectives and crashes the rank (0xC0000005)."""
    if getattr(device, "type", None) != "cuda" or sys.platform != "win32":
        return
    if not getattr(torch.version, "hip", None):
        return
    flag = str(os.environ.get("UNSLOTH_FSDP2_ALLOW_WINDOWS_ROCM_GLOO", "")).strip().lower()
    if flag in ("1", "true", "yes", "on"):
        return
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        try:
            backend = dist.get_backend()
        except Exception:
            return
    elif backend is None:
        backend = "nccl" if dist.is_available() and dist.is_nccl_available() else "gloo"
    if not _gloo_carries_cuda(backend):
        return
    raise RuntimeError(
        "Unsloth: native FSDP2 (UNSLOTH_FSDP2=1) on Windows with ROCm torch has no NCCL / RCCL, so it "
        "would run its collectives over gloo on GPU tensors, and torch's gloo crashes the process there "
        "(access violation 0xC0000005 in ProcessGroupGloo). Train on one GPU without native FSDP2 "
        "(unset UNSLOTH_FSDP2), or shard on the CPU with ACCELERATE_USE_CPU=1 / "
        "TrainingArguments(use_cpu = True)."
    )


def _ensure_process_group(
    device,
    backend = None,
    timeout = None,
):
    """The default process group, created here only when nothing created it yet (transformers 4.x sets
    it up lazily; Trainer setup first runs TrainingArguments' own device setup). An explicit `backend`
    (TrainingArguments.ddp_backend) and `timeout` (ddp_timeout) are used as given; only the default
    picks NCCL for CUDA and falls back to gloo when NCCL is missing (Windows CUDA builds)."""
    import torch.distributed as dist

    if dist.is_initialized():
        return dist
    if backend is None:
        backend = "nccl" if device.type == "cuda" and dist.is_nccl_available() else "gloo"
    if device.type == "cuda":
        torch.cuda.set_device(device)
    kwargs = {}
    if timeout is not None:
        kwargs["timeout"] = timeout
    from ..nccl_env import init_default_process_group

    init_default_process_group(backend, device = device, **kwargs)
    return dist


_NCCL2_WARNED = False
# GPUs at or below this size are where nccl2's extra per-rank memory is worth a warning.
_NCCL2_WARN_MAX_BYTES = 24 * 2**30


def _torch_minor():
    try:
        major, minor = (int(x) for x in torch.__version__.split(".")[:2])
    except Exception:
        return (0, 0)
    return (major, minor)


def _torch_nccl2_is_default():
    """torch 2.15 builds backend "nccl" as ProcessGroupNCCL2 unless TORCH_DIST_USE_NCCL2=0; 2.14 only
    with TORCH_DIST_USE_NCCL2=1."""
    return _torch_minor() >= (2, 15)


def _uses_nccl2(dist, device):
    """The nccl2 backend (ProcessGroupNCCL2). get_backend() reports "nccl" for it, so check the object."""
    try:
        group = dist.distributed_c10d._get_default_group()
        impl = type(group._get_backend(device)).__name__
        return impl == "ProcessGroupNCCL2"
    except Exception:
        pass
    try:
        name = str(dist.get_backend()).lower()
    except Exception:
        return False
    if name == "nccl2":
        return True
    if name != "nccl":
        return False
    # Mirrors torch's _register_builtin_nccl_backend. torch 2.16 OSS builds no legacy ProcessGroupNCCL
    # (the name is an alias of ProcessGroupNCCL2), so TORCH_DIST_USE_NCCL2=0 no longer selects it.
    if _torch_nccl2_is_default():
        return _torch_minor() >= (2, 16) or os.environ.get("TORCH_DIST_USE_NCCL2") != "0"
    return os.environ.get("TORCH_DIST_USE_NCCL2", "").strip() == "1"


def _warn_nccl2_memory(dist, device):
    """Under torch 2.14's opt-in nccl2 every rank seeing GPU 0 makes a CUDA context there (2 x T4: 102
    MiB per rank, plain nccl none), so small GPU 0 runs out first. torch 2.15's nccl2 is the default
    "nccl" and makes none (2 x T4: 207 / 207 MiB, 2.14 nccl2 309 / 207), so it is not warned about."""
    global _NCCL2_WARNED
    if _NCCL2_WARNED or device.type != "cuda" or _torch_nccl2_is_default():
        return
    try:
        if dist.get_world_size() < 2 or torch.cuda.device_count() < 2:
            return
        if torch.cuda.get_device_properties(device).total_memory > _NCCL2_WARN_MAX_BYTES:
            return
    except Exception:
        return
    if not _uses_nccl2(dist, device):
        return
    _NCCL2_WARNED = True
    _print_rank0(
        "Unsloth: the process group uses the nccl2 backend (backend = 'nccl2' or "
        "TORCH_DIST_USE_NCCL2=1). Under nccl2 every other rank also builds a CUDA context on GPU 0 "
        "(about 0.1 GiB each on 2 x T4, more on larger GPUs and grows with the number of ranks), so "
        "GPU 0 has less memory than the others. On GPUs of 24 GB or less prefer the default 'nccl' "
        "backend (unset TORCH_DIST_USE_NCCL2), or launch each rank with only its own GPU visible."
    )


def _default_mesh(device, dist):
    from torch.distributed.device_mesh import init_device_mesh
    return init_device_mesh(device.type, (dist.get_world_size(),))


def _floating(p):
    return p.is_floating_point() and p.dtype not in _FLOAT8 and not _is_params4bit(p)


def _is_params4bit(p):
    return any(c.__name__ == "Params4bit" for c in type(p).__mro__)


def _bf16_stored_weight_ids(model):
    return {
        id(m.weight)
        for m in model.modules()
        if type(m).__name__ == "Bf16StoredLinear" and getattr(m, "weight", None) is not None
    }


def _computes_4bit_in_float32(model):
    """Read from frozen weights only: TRL casts the LoRA weights of 4-bit models to bfloat16 whatever they compute in."""
    compute = {
        getattr(m, "compute_dtype", None)
        for m in model.modules()
        if _is_params4bit(getattr(m, "weight", None))
    } - {None}  # None: a LoRA layer, which shows its base layer's weight
    return compute == {torch.float32} and not any(
        p.dtype in (torch.bfloat16, torch.float16) and not p.requires_grad and not _is_params4bit(p)
        for p in model.parameters()
    )


def _compute_dtype(model):
    """bfloat16 / float16 the model computes in (its config / most common 16-bit weight)."""
    stored = _bf16_stored_weight_ids(model)
    if stored:
        # Stored-bf16 weights run in float32; counting them would give the head bf16 beside float32 hidden states.
        counts = {}
        for p in model.parameters():
            if (
                id(p) not in stored
                and p.dtype in (torch.bfloat16, torch.float16)
                and not _is_params4bit(p)
            ):
                counts[p.dtype] = counts.get(p.dtype, 0) + p.numel()
        return max(counts, key = counts.get) if counts else None
    if _computes_4bit_in_float32(model):
        return None
    for attr in ("config",):
        cfg = getattr(model, attr, None)
        for key in ("torch_dtype", "dtype"):
            value = getattr(cfg, key, None) if cfg is not None else None
            if isinstance(value, str):
                value = getattr(torch, value, None)
            if value in (torch.bfloat16, torch.float16):
                return value
    counts = {}
    for p in model.parameters():
        if p.dtype in (torch.bfloat16, torch.float16) and not _is_params4bit(p):
            counts[p.dtype] = counts.get(p.dtype, 0) + p.numel()
    for p in model.parameters():
        quant_state = getattr(p, "quant_state", None)
        dtype = getattr(quant_state, "dtype", None)
        if dtype in (torch.bfloat16, torch.float16):
            counts[dtype] = counts.get(dtype, 0) + p.numel()
    if counts:
        return max(counts, key = counts.get)
    return None


def _resolve_param_dtype(model, config):
    if config.param_dtype == STORAGE_DTYPE:
        return None
    if config.param_dtype is not None:
        return config.param_dtype
    compute = _compute_dtype(model)
    if compute == torch.float16 and any(
        p.requires_grad and p.dtype == torch.float32 for p in model.parameters()
    ):
        # A float16 gather overflows scaled grads: GradScaler skips steps; keep fp32 masters.
        return None
    return compute


def _fsdp2_checks_frozen_dtypes():
    """torch < 2.8 asserts one original dtype over every parameter of a unit, frozen ones included."""
    try:
        import inspect
        FSDPParamGroup = _fsdp_private("_fsdp_param_group").FSDPParamGroup
        return "requires_grad" not in inspect.getsource(FSDPParamGroup._init_mp_dtypes)
    except Exception:
        pass
    try:
        major, minor = (int(x) for x in torch.__version__.split(".")[:2])
        return (major, minor) < (2, 8)
    except Exception:
        return False


def _supports_ignored_params(fully_shard):
    import inspect
    try:
        return "ignored_params" in inspect.signature(fully_shard).parameters
    except (TypeError, ValueError):
        return False


# A minority dtype group up to this fraction of a unit's trainable elements stays replicated.
_REPLICATE_MINORITY_FRACTION = 0.10

# Computed in float32 by the modeling code (GDN / Mamba decay), beside `_keep_in_fp32_modules[_strict]`.
_ALWAYS_FLOAT32_PARAMS = ("A_log", "dt_bias")


def _float32_views_enter(module, args = None):
    """Forward pre-hook: the float32 weights of `module` (its own, or those of a LoRA layer's factors) read as plain
    local tensors until the outermost of the hooked forwards ends."""
    for owner in module.__dict__["_unsloth_fsdp2_float32_owners"]:
        state = owner.__dict__
        depth = state.get("_unsloth_fsdp2_float32_depth", 0)
        state["_unsloth_fsdp2_float32_depth"] = depth + 1
        if depth == 0:
            for name in state["_unsloth_fsdp2_float32_views"]:
                # An instance attribute shadows the Parameter; the gradient flows back into the DTensor.
                state[name] = owner._parameters[name].to_local()


def _float32_views_exit(
    module,
    args = None,
    output = None,
):
    for owner in module.__dict__["_unsloth_fsdp2_float32_owners"]:
        state = owner.__dict__
        depth = state.get("_unsloth_fsdp2_float32_depth", 0) - 1
        state["_unsloth_fsdp2_float32_depth"] = max(depth, 0)
        if depth <= 0:
            for name in state["_unsloth_fsdp2_float32_views"]:
                state.pop(name, None)


def _hook_float32_views(module, owners):
    hooked = module.__dict__.get("_unsloth_fsdp2_float32_owners", ())
    module.__dict__["_unsloth_fsdp2_float32_owners"] = (*hooked, *owners)
    if hooked:
        return
    module.register_forward_pre_hook(_float32_views_enter)
    # always_call: a checkpoint early stop ends the recompute by raising inside the forward.
    module.register_forward_hook(_float32_views_exit, always_call = True)


def _replicate_float32_kept(model, mesh, replicated):
    """The float32 params kept out of the 16-bit gather become Replicate DTensors on the FSDP mesh, so a
    user-built foreach optimizer sees only DTensors; each forward of their module reads the local tensor.
    Gradients stay per rank until reduce_unsharded_trainable_grads averages them."""
    try:
        from torch.distributed.tensor import DTensor, Replicate
    except ImportError:
        from torch.distributed._tensor import DTensor, Replicate
    done = {}
    for module in model.modules():
        names = []
        for name, p in list(module._parameters.items()):
            if p is None or not getattr(p, "_unsloth_fsdp2_float32_replicate", False):
                continue
            new = done.get(id(p))
            if new is None:
                local = DTensor.from_local(
                    p.detach(), mesh, [Replicate()] * mesh.ndim, run_check = False
                )
                new = nn.Parameter(local, requires_grad = p.requires_grad)
                new._unsloth_fsdp2_float32_replicate = True
                done[id(p)] = new
                if p in replicated:
                    replicated.discard(p)
                    replicated.add(new)
            module._parameters[name] = new
            names.append(name)
        if names:
            module.__dict__["_unsloth_fsdp2_float32_views"] = tuple(names)
            _hook_float32_views(module, [module])
    if done:
        # Unsloth's compiled LoRA forward (GPU) reads lora_A.weight without calling lora_A, so its hooks never ran.
        for layer in model.modules():
            if not isinstance(getattr(layer, "lora_A", None), nn.ModuleDict):
                continue
            owners = [
                m
                for name, child in layer.named_children()
                if name.startswith("lora_")
                for m in child.modules()
                if "_unsloth_fsdp2_float32_views" in m.__dict__
            ]
            if owners:
                _hook_float32_views(layer, owners)
    return len(done)


def _float32_kept_param_ids(model):
    """ids of params one GPU keeps in float32, matched on whole dotted path components."""
    names = set(_ALWAYS_FLOAT32_PARAMS)
    for module in model.modules():
        for attr in ("_keep_in_fp32_modules", "_keep_in_fp32_modules_strict"):
            value = getattr(module, attr, None)
            if isinstance(value, (list, tuple, set, frozenset)):
                names.update(v for v in value if isinstance(v, str) and v)
    keep = re.compile("|".join(rf"(^|\.){re.escape(name)}($|\.)" for name in sorted(names)))
    return {id(p) for name, p in model.named_parameters() if keep.search(name)}


def _frozen_dtype_mismatch(model, param_dtype):
    """Frozen floating dtype other than a 16-bit param_dtype holding over a minority of frozen elements, else None."""
    if param_dtype not in (torch.bfloat16, torch.float16):
        return None
    kept = _float32_kept_param_ids(model)
    total = 0
    other = {}
    for p in model.parameters():
        if p.requires_grad or not _floating(p) or _is_quantized_param(p) or id(p) in kept:
            continue
        total += p.numel()
        if p.dtype != param_dtype:
            other[p.dtype] = other.get(p.dtype, 0) + p.numel()
    if not other or sum(other.values()) <= _REPLICATE_MINORITY_FRACTION * total:
        return None
    return max(other, key = other.get)


def _unify_dtypes(
    model,
    units,
    param_dtype,
    can_ignore = True,
):
    """FSDP2 wants one original dtype per unit's trainable parameters. A small minority dtype group
    (norms) is left out (replicated, DDP-averaged); a large one gets float32 masters.
    Returns (ignored parameter set, number upcast)."""
    frozen_too = _fsdp2_checks_frozen_dtypes()
    groups = [list(u.parameters()) for u in units]
    inside = set()
    for u in units:
        for p in u.parameters():
            inside.add(id(p))
    groups.append([p for p in model.parameters() if id(p) not in inside])
    ignored = set()
    frozen_kept = []
    float32_kept = []
    float32_ids = (
        _float32_kept_param_ids(model)
        if can_ignore and param_dtype in (torch.bfloat16, torch.float16)
        else set()
    )
    n = 0
    seen = {id(p) for p in _expert_parallel_params(model)}  # not FSDP2's: they keep their dtype
    for params in groups:
        params = [p for p in params if id(p) not in seen and not seen.add(id(p))]
        trainable = [p for p in params if _floating(p) and p.requires_grad]
        by_dtype = {}
        for p in trainable:
            by_dtype[p.dtype] = by_dtype.get(p.dtype, 0) + p.numel()
        if len(by_dtype) > 1:
            majority = max(by_dtype, key = by_dtype.get)
            total = sum(by_dtype.values())
            minority = total - by_dtype[majority]
            if can_ignore and minority <= _REPLICATE_MINORITY_FRACTION * total:
                ignored.update(p for p in trainable if p.dtype != majority)
            else:
                for p in trainable:
                    if p.dtype != torch.float32 and type(p) is nn.Parameter:
                        p.data = p.data.to(torch.float32)
                        n += 1
        if float32_ids:
            # The 16-bit gather would round float32-computed masters; one GPU never does. Replicate small ones.
            floats = [p for p in params if _floating(p)]
            budget = _REPLICATE_MINORITY_FRACTION * sum(p.numel() for p in floats)
            picked = []
            for p in sorted(
                (
                    p
                    for p in trainable
                    if id(p) in float32_ids
                    and p.dtype == torch.float32
                    and p not in ignored
                    and getattr(p, "device_mesh", None) is None  # not a tensor parallel DTensor
                ),
                key = lambda p: p.numel(),
            ):
                if p.numel() > budget or len(picked) + 1 >= len(floats):
                    break
                budget -= p.numel()
                picked.append(p)
                p._unsloth_fsdp2_float32_replicate = True
            ignored.update(picked)
            float32_kept.extend(picked)
        if can_ignore and param_dtype in (torch.bfloat16, torch.float16):
            # Small frozen fp32 weights stay replicated: a gather would cast them to 16-bit.
            floats = [p for p in params if _floating(p)]
            frozen32 = [
                p
                for p in floats
                if not p.requires_grad and p.dtype == torch.float32 and p not in ignored
            ]
            total = sum(p.numel() for p in floats)
            if frozen32 and len(frozen32) < len(floats):
                if sum(p.numel() for p in frozen32) <= _REPLICATE_MINORITY_FRACTION * total:
                    ignored.update(frozen32)
                    frozen_kept.extend(frozen32)
        if frozen_too:
            checked = [p for p in params if _floating(p) and p not in ignored]
            if len({p.dtype for p in checked}) > 1:
                for p in checked:
                    if p.dtype != torch.float32 and type(p) is nn.Parameter:
                        p.data = p.data.to(torch.float32)
                        n += 1
    if n:
        _print_rank0(
            f"Unsloth: native FSDP2 needs one dtype per unit, so {n} 16-bit parameters are kept in "
            f"float32 and gathered in {str(param_dtype).replace('torch.', '')} for compute."
        )
    if frozen_kept:
        _print_rank0(
            f"Unsloth: native FSDP2 keeps {len(frozen_kept)} frozen float32 parameters "
            f"({sum(p.numel() for p in frozen_kept)} elements) replicated, so they are not cast to "
            f"{str(param_dtype).replace('torch.', '')} as one GPU never does."
        )
    if float32_kept:
        _print_rank0(
            f"Unsloth: native FSDP2 keeps {len(float32_kept)} trainable float32 parameters the model "
            f"computes in float32 (A_log / dt_bias, _keep_in_fp32_modules; "
            f"{sum(p.numel() for p in float32_kept)} elements) replicated, so the gather does not "
            f"round them to {str(param_dtype).replace('torch.', '')}."
        )
    float32_kept_ids = {id(p) for p in float32_kept}
    trainable_kept = [p for p in ignored if p.requires_grad and id(p) not in float32_kept_ids]
    if trainable_kept:
        ignored_trainable = trainable_kept
        _print_rank0(
            f"Unsloth: native FSDP2 keeps {len(ignored_trainable)} trainable "
            f"{'/'.join(sorted({str(p.dtype).replace('torch.', '') for p in ignored_trainable}))} parameters "
            f"({sum(p.numel() for p in ignored_trainable)} elements, e.g. norms) replicated in their own dtype, as one "
            "GPU trains them; their gradients are averaged over ranks."
        )
    return ignored, n


# Context-manager factories entered around the fully_shard calls, in order:
# factory(model, param_dtype = None) -> context manager yielding an info dict or None. The default is the
# bitsandbytes 4-bit context (fsdp2_native_quant: Params4bit FSDPParam patches, packed storage dtype).
_SHARD_CONTEXTS = {}


def register_shard_context(name, factory):
    """Register (or replace, same `name`) a context entered around every native fully_shard pass."""
    _SHARD_CONTEXTS[name] = factory
    return factory


def _qlora_context(model, param_dtype = None):
    """bitsandbytes 4-bit weights through the fully_shard calls (fsdp2_native_quant): packed bytes
    stored as `param_dtype`, QuantState and Params4bit class kept on the all-gathered weight, no
    accelerate source check (this wrap never upcasts the model)."""
    try:
        from .fsdp2_native_quant import native_quant_context
    except Exception:
        return contextlib.nullcontext(None)
    return native_quant_context(model, dtype = param_dtype)


register_shard_context("bnb_qlora", _qlora_context)


def _fully_shard(fully_shard, module, **kwargs):
    """fully_shard, placing FSDP<cls> in the model's own module so lookups by class still find its helpers."""
    modules = module if isinstance(module, (list, tuple)) else (module,)
    _forget_outdated_fsdp_classes(modules)
    sharded = _fully_shard_class(fully_shard, module, **kwargs)
    for m in modules:
        cls = type(m)
        if cls.__name__.startswith("FSDP") and len(cls.__bases__) == 2:  # (FSDPModule, <cls>)
            own = cls.__bases__[1].__module__
            # A name under torch.nn would pass a sharded layer off to torch.compile as torch's own.
            if not own.startswith("torch."):
                cls.__module__ = own
    return sharded


def _forget_outdated_fsdp_classes(modules):
    """torch keeps one FSDP<cls> per class, and transformers >= 5.23 fixes the forward that class runs when it is made.
    A later model can swap cls.forward (full finetuning runs transformers' own, LoRA runs ours): make a new one then."""
    made = getattr(_fsdp_private("_fully_shard"), "cls_to_fsdp_cls", None)
    if not made:
        return
    for cls in {type(m) for m in modules}:
        forward = vars(made.get(cls, object)).get("forward")
        fixed = getattr(forward, "__wrapped__", None)
        if fixed is not None and fixed is not cls.forward:
            del made[cls]


def _fully_shard_class(fully_shard, module, **kwargs):
    """fully_shard, retrying with an ABC-compatible FSDPModule for ABC-derived models on torch builds where the
    dynamic `FSDP<cls>` subclass hits a metaclass conflict (verl `maybe_patch_fsdp_module`)."""
    try:
        return fully_shard(module, **kwargs)
    except TypeError as exc:
        if "metaclass" not in str(exc):
            raise
    import abc

    # The module defining fully_shard (and FSDPModule) on this torch's layout: already imported.
    fully_shard_module = sys.modules.get(getattr(fully_shard, "__module__", ""), None)
    if fully_shard_module is None or not hasattr(fully_shard_module, "FSDPModule"):
        fully_shard_module = _fsdp_private("_fully_shard")

    original = fully_shard_module.FSDPModule

    class FSDPModuleABC(abc.ABC, original):
        pass

    fully_shard_module.FSDPModule = FSDPModuleABC
    try:
        return fully_shard(module, **kwargs)
    finally:
        fully_shard_module.FSDPModule = original


def _block_cudagraphs_requested():
    block_compile = sys.modules.get(f"{__package__}._block_compile") if __package__ else None
    options = getattr(block_compile, "_COMPILE_OPTIONS", None)
    if isinstance(options, dict):
        return bool(options.get("triton.cudagraphs"))
    return os.environ.get("UNSLOTH_BLOCK_CUDAGRAPHS", "0") == "1"


def _block_cudagraphs_auto():
    block_compile = sys.modules.get(f"{__package__}._block_compile") if __package__ else None
    return (
        getattr(block_compile, "_CUDAGRAPH_MODE", None) == "auto"
        and getattr(block_compile, "_AUTO_FSDP2", False) is True
        and callable(getattr(block_compile, "_auto_fsdp2_enroll", None))
    )


def _skip_free_unsharded_param():
    return None


def _enroll_block_cudagraphs(
    model,
    mesh,
    device,
    config,
    pp_stage = None,
):
    """Every input here is the same on every rank, so every rank attaches the agreement hook or none does."""
    if not _block_cudagraphs_auto():
        return
    if not any(p.requires_grad for p in model.parameters()):
        return  # a frozen reference / teacher never trains: the policy keeps its session
    block_compile = sys.modules.get(f"{__package__}._block_compile")
    why, group = None, None
    try:
        if pp_stage is not None:
            why = "pipeline parallel"
        elif getattr(mesh, "ndim", 1) != 1:
            why = "FSDP2 over a multi-dimensional mesh (HSDP / tensor parallel)"
        else:
            group = mesh.get_group()
    except Exception:
        why = "FSDP2 mesh unreadable"
    keep = model.__dict__.get("_unsloth_block_graph_keep")
    if why is None:
        if getattr(config, "cpu_offload", False):
            why = "FSDP2 CPU offload"
        elif getattr(model, "_unsloth_fsdp2_half_gather", 0):
            why = "FSDP2 half-precision gather"
        elif keep == "unsupported":
            why = "this torch's FSDP2 cannot keep gathered weights"
        elif keep == "over budget":
            why = "gathered block weights over UNSLOTH_BLOCK_CUDAGRAPHS_FSDP2_KEEP_GB"
    block_compile._auto_fsdp2_enroll(
        model,
        group,
        why = why,
        keep = keep.arm if isinstance(keep, _BlockWeightKeep) else None,
        device = device,
    )


def _block_never_graphed(module):
    """MoE, 8-bit and packed DoRA blocks never record graphs; keeping their gathered weights would hold them unsharded."""
    block_compile = sys.modules.get(f"{__package__}._block_compile") if __package__ else None
    for name in ("_graphs_unsafe_moe", "_graphs_unsafe_int8", "_graphs_unsafe_dora"):
        check = getattr(block_compile, name, None)
        if not callable(check):
            continue
        try:
            if check(module, note = False):
                return True
        except Exception:
            pass
    return False


def _compiled_block_modules(model, roots = None):
    """ids of modules inside graph-capable blocks _block_compile wrapped; `roots` collects id -> block."""
    inside = set()
    for module in model.modules():
        if id(module) in inside or not getattr(
            type(module).forward, "_unsloth_block_compiled", False
        ):
            continue
        if module.__dict__.get("_unsloth_block_mode", 1) == 0:
            continue
        if _block_never_graphed(module):
            continue
        for m in module.modules():
            inside.add(id(m))
            if roots is not None:
                roots[id(m)] = module
    return inside


def _block_cudagraphs_keep_budget():
    """Per rank bytes of gathered block weights kept for block CUDA graphs. LoRA keeps only the
    adapters (T4 Qwen3-0.6B: 0.04 GiB); a sharded full finetune keeps every block weight in fp32
    (1.64 GiB per rank there) for graphs that measured no faster."""
    try:
        return float(os.environ.get("UNSLOTH_BLOCK_CUDAGRAPHS_FSDP2_KEEP_GB", "0.5")) * 2**30
    except ValueError:
        return 0.5 * 2**30


def _gib(nbytes):
    # LoRA adapters are tens of MiB: "0.00 GiB" read as nothing kept.
    return f"{nbytes / 2**30:.2f} GiB" if nbytes >= 2**30 / 10 else f"{nbytes / 2**20:.1f} MiB"


def _hold_unsharded(fsdp_param, hold):
    if hold:
        fsdp_param.free_unsharded_param = _skip_free_unsharded_param
    else:
        fsdp_param.__dict__.pop("free_unsharded_param", None)
    fsdp_param._unsloth_keep_unsharded = hold


class _BlockWeightKeep:
    """Which compiled blocks keep gathered weights. Flex-only blocks (every call took a BlockMask) run
    ungraphed, so they hold nothing and leave the budget; one non-BlockMask call regraphs them."""

    def __init__(
        self,
        blocks,
        budget,
        armed = True,
    ):
        self.blocks = blocks  # [(block, [fsdp_param], nbytes)]
        self.budget = budget
        self.kept = None
        self.noted = False
        self.armed = armed

    def arm(self, on):
        self.armed = bool(on)
        keep, nbytes, _ = self.apply()
        if on and keep:
            _print_rank0(
                f"Unsloth: block CUDA graphs under native FSDP2 keep the gathered weights of the compiled "
                f"blocks allocated ({_gib(nbytes)} per rank) so the graphs replay; "
                "UNSLOTH_BLOCK_CUDAGRAPHS_FSDP2=0 keeps graphs off under FSDP2."
            )

    def apply(self):
        flex = [b.__dict__.get("_unsloth_block_flex_only") is True for b, _, _ in self.blocks]
        nbytes = sum(n for (_, _, n), f in zip(self.blocks, flex) if not f)
        keep = nbytes <= self.budget
        for (block, params, _), f in zip(self.blocks, flex):
            for fsdp_param in params:
                _hold_unsharded(fsdp_param, keep and not f and self.armed)
            if not f:
                block.__dict__["_unsloth_block_graphs_off"] = not keep
        self.kept = keep
        return keep, nbytes, sum(flex)

    def observe(self, block):
        was = self.kept
        keep, nbytes, flex = self.apply()
        if flex and not self.noted:
            self.noted = True
            # First flex block, before the others ran: no count.
            _print_rank0(
                "Unsloth: native FSDP2 frees the gathered weights of flex attention blocks "
                "again: they run without block CUDA graphs."
            )
        if keep != was and self.armed:
            _print_rank0(
                f"Unsloth: UNSLOTH_BLOCK_CUDAGRAPHS=1 under native FSDP2 now "
                + (
                    f"keeps {_gib(nbytes)} per rank of gathered block weights (graphed blocks only)."
                    if keep
                    else f"would keep {_gib(nbytes)} per rank (budget {_gib(self.budget)}); "
                    "blocks run without CUDA graphs."
                )
            )


def _keep_unsharded_for_block_cudagraphs(model):
    """FSDP2 frees gathered params at reshard, moving their addresses so block CUDA graphs re-record every
    step (2 x T4 Qwen3 LoRA: 6 records, 0 replays). Keep the storage; the next all-gather refills it in place.
    Only weights inside compiled blocks: the rest (embeddings, head, final norm) never enter a block graph.
    """
    auto = False
    if not _block_cudagraphs_requested():
        if not _block_cudagraphs_auto():
            return 0
        auto = True
        model.__dict__["_unsloth_block_graph_keep"] = None
    roots = {}
    blocks = _compiled_block_modules(model, roots)
    if not blocks:
        return 0
    per_block = {}
    seen = set()
    # Shared states and multi-group units: walk every state and group (the singular accessor raises).
    groups = [group for state in _fsdp_states(model) for group in _groups_of(state)]
    for group in groups:
        for fsdp_param in getattr(group, "fsdp_params", None) or ():
            if id(fsdp_param) in seen or getattr(fsdp_param, "_unsloth_keep_unsharded", False):
                continue
            seen.add(id(fsdp_param))
            info = getattr(fsdp_param, "_module_info", None)
            owner = id(getattr(info, "module", None))
            if owner not in blocks:
                continue
            if not callable(getattr(type(fsdp_param), "free_unsharded_param", None)):
                if auto:
                    model.__dict__["_unsloth_block_graph_keep"] = "unsupported"
                return 0  # a torch without this FSDP2 internal: graphs re-record as before
            block = roots[owner]
            entry = per_block.setdefault(id(block), [block, [], 0])
            entry[1].append(fsdp_param)
            try:
                # param_dtype / orig_dtype are set at FSDP2's lazy init (first forward), after this.
                dtype = (
                    getattr(fsdp_param, "param_dtype", None)
                    or getattr(getattr(group, "mp_policy", None), "param_dtype", None)
                    or fsdp_param.sharded_param.dtype
                )
                entry[2] += fsdp_param._orig_size.numel() * dtype.itemsize
            except Exception:
                pass
    if not per_block:
        return 0
    keeper = _BlockWeightKeep(
        [tuple(e) for e in per_block.values()], _block_cudagraphs_keep_budget(), armed = not auto
    )
    keep, nbytes, _ = keeper.apply()
    if auto:
        model.__dict__["_unsloth_block_graph_keep"] = keeper if keep else "over budget"
        for block, _, _ in keeper.blocks:
            block.__dict__["_unsloth_block_flex_observer"] = keeper.observe
        return 0
    for block, _, _ in keeper.blocks:
        block.__dict__["_unsloth_block_flex_observer"] = keeper.observe
    count = sum(len(params) for _, params, _ in keeper.blocks)
    if not keep:
        _print_rank0(
            f"Unsloth: UNSLOTH_BLOCK_CUDAGRAPHS=1 under native FSDP2 would keep {_gib(nbytes)} "
            f"per rank of gathered block weights allocated (budget {_gib(keeper.budget)}, "
            f"UNSLOTH_BLOCK_CUDAGRAPHS_FSDP2_KEEP_GB); {len(keeper.blocks)} blocks run without CUDA graphs."
        )
        return 0
    _print_rank0(
        f"Unsloth: UNSLOTH_BLOCK_CUDAGRAPHS=1 under native FSDP2 keeps the gathered weights of "
        f"{count} parameters allocated ({_gib(nbytes)} per rank) so the block CUDA graphs "
        "replay instead of re-recording every step."
    )
    return count


def _post_shard(
    model,
    units,
    device,
    root_only = False,
):
    """Unsloth-side bookkeeping shared with the accelerate path: fused LoRA gate, direct-read units,
    gradient averaging for anything FSDP2 left unmanaged."""
    FSDPModule = _fsdp_module_class()
    try:
        from . import fsdp2 as _acc

        parents = _acc._parents(model)
        shim = type("_Shim", (), {"device": device})()
        # Fused LoRA kernels exist only once llama.py patched the model; never import it here.
        if __package__ and f"{__package__}.llama" in sys.modules:
            if root_only:
                # One root unit = the outermost module the loop calls: its pre-forward gathers every
                # adapter before any block runs and keeps them gathered through backward.
                from .llama import _fused_lora_modules
                from .gguf_packed import drop_gguf_int8_outside_fused

                drop_gguf_int8_outside_fused(model)
                model._unsloth_fsdp2_fused_lora = len(_fused_lora_modules(model))
            else:
                _acc._gate_fused_lora(shim, model, parents, FSDPModule, units)
        model._unsloth_fsdp2_direct_read_units = _acc._gather_units_read_directly(
            model, units, parents, FSDPModule
        )
    except Exception as exc:  # pragma: no cover - diagnostics only
        _print_rank0(
            f"Unsloth: native FSDP2 post-shard step skipped ({type(exc).__name__}: {exc})."
        )
    _keep_unsharded_for_block_cudagraphs(model)
    try:
        from .fsdp2_save import reduce_unsharded_trainable_grads
        replicated = reduce_unsharded_trainable_grads(model)
    except Exception:
        replicated = []
    if replicated:
        _print_rank0(
            f"Unsloth: native FSDP2 leaves {len(replicated)} trainable parameters unsharded (e.g. "
            f"{replicated[0]}); their gradients are averaged over ranks like DDP."
        )


def _patch_accumulated_grad_guard():
    """torch's FSDPParam.to_accumulated_grad_if_needed reads `_unsharded_param`, which a unit never
    unsharded in this step lacks (a tower skipped on a text batch, a block an MoE route skipped), so float32
    reduce_dtype + accumulation without sync raises AttributeError. Same guard as upstream torch nightly,
    miles and NeMo Automodel; a wrapper, so torch's own logic runs otherwise. Native FSDP2 only."""
    try:
        import inspect
        FSDPParam = _fsdp_private("_fsdp_param").FSDPParam
    except Exception:
        return False
    original = getattr(FSDPParam, "to_accumulated_grad_if_needed", None)
    if original is None or getattr(original, _PATCHED, False):
        return original is not None
    try:
        if "getattr" in inspect.getsource(original):
            return True
    except (OSError, TypeError):
        pass

    @functools.wraps(original)
    def to_accumulated_grad_if_needed(self):
        if getattr(self, "_unsharded_param", None) is None:
            return None
        return original(self)

    setattr(to_accumulated_grad_if_needed, _PATCHED, True)
    FSDPParam.to_accumulated_grad_if_needed = to_accumulated_grad_if_needed
    return True


def _patch_mixed_dtype_accumulation_guard():
    """Upcast fresh grads to accumulated float32 before reducing: torch asserts on dtype mixes (pytorch#196996)."""
    try:
        FSDPParamGroup = _fsdp_private("_fsdp_param_group").FSDPParamGroup
    except Exception:
        return False
    original = getattr(FSDPParamGroup, "post_backward", None)
    if original is None or getattr(original, _PATCHED, False):
        return original is not None

    @functools.wraps(original)
    def post_backward(self, *args, **kwargs):
        if getattr(self, "reduce_grads", False):
            params = [
                p
                for p in getattr(self, "fsdp_params", ())
                if getattr(p, "_unsharded_param", None) is not None
            ]
            if any(getattr(p, "unsharded_accumulated_grad", None) is not None for p in params):
                for p in params:
                    if p.unsharded_accumulated_grad is None and p._unsharded_param.grad is not None:
                        p.to_accumulated_grad_if_needed()
        return original(self, *args, **kwargs)

    setattr(post_backward, _PATCHED, True)
    FSDPParamGroup.post_backward = post_backward
    return True


# Trainable params some ranks used in backward and others did not would hang the reduce-scatter (mismatched inputs).
# So unused params are zero-filled on every rank; one vote then drops grads no rank used (None, as in one process).
# Not torch 2.14's set_reduce_scatter_unused_params (zero grads, which AdamW moves; half-precision reduce off).
FSDP2_UNUSED_ZERO_FILLS = [0]
FSDP2_UNUSED_SKIPPED = [0]
FSDP2_UNUSED_VOTES = [0]
_UNUSED_FALSE = ("0", "false", "off", "no")
_UNUSED_ORDER = [0]  # marking order of param groups: the same on every rank
_UNUSED_PENDING = {}


def _env_off(*keys):
    return any(os.environ.get(k, "1").strip().lower() in _UNUSED_FALSE for k in keys)


def _mark_expert_groups(model):
    """Mark every FSDP2 param group with a trainable param for the zero fill (not only experts, despite the name)."""
    if _env_off("UNSLOTH_FSDP2_ZERO_UNUSED", "UNSLOTH_FSDP2_ZERO_UNUSED_EXPERTS"):
        return 0
    marked = 0
    for module in model.modules():
        get_state = getattr(module, "_get_fsdp_state", None)
        state = get_state() if callable(get_state) else None
        groups = getattr(state, "_fsdp_param_groups", None)
        if groups is None:
            groups = [getattr(state, "_fsdp_param_group", None)]
        for group in groups:
            if (
                group is None
                or getattr(group, "_unsloth_zero_unused", False)
                or not any(
                    getattr(getattr(fp, "sharded_param", None), "requires_grad", False)
                    for fp in getattr(group, "fsdp_params", ())
                )
            ):
                continue
            group._unsloth_zero_unused = True
            group._unsloth_unused_order = _UNUSED_ORDER[0]
            _UNUSED_ORDER[0] += 1
            marked += 1
    if marked:
        _patch_zero_unused_expert_grads()
    return marked


def _unused_vote_enabled():
    return not _env_off("UNSLOTH_FSDP2_UNUSED_VOTE", "UNSLOTH_FSDP2_UNUSED_EXPERTS_VOTE")


def _vote_pgs(group):
    mesh = getattr(group, "mesh_info", None)
    shard = getattr(mesh, "reduce_scatter_process_group", None) or getattr(
        mesh, "shard_process_group", None
    )
    return [pg for pg in (shard, getattr(mesh, "replicate_process_group", None)) if pg is not None]


def _take_unused_pending(params):
    """Pop unused-grad votes of `params`: flags (0.0 = unused here, else 1.0), local_unused; (None, False) if none."""
    if not _UNUSED_PENDING or not _unused_vote_enabled():
        return None, False
    by_param = {}
    for key, entry in _UNUSED_PENDING.items():
        sharded = getattr(entry[1], "sharded_param", None)
        if sharded is not None:
            by_param[id(sharded)] = key
    matched = [by_param.get(id(p)) for p in params]
    if not any(k is not None for k in matched):
        return None, False
    flags = []
    local_unused = False
    for key in matched:
        if key is None:
            flags.append(1.0)
            continue
        _, _, used, filled, was_none = _UNUSED_PENDING.pop(key)
        keep = bool(used or not filled or not was_none)
        flags.append(1.0 if keep else 0.0)
        if not keep:
            local_unused = True
    return flags, local_unused


def _finish_unused_vote():
    """Drop the zero-filled grad of params no data-parallel rank used; a grad accumulated before backward stays."""
    if not _UNUSED_PENDING:
        return 0
    keys = sorted(_UNUSED_PENDING)
    entries = [_UNUSED_PENDING[k] for k in keys]
    _UNUSED_PENDING.clear()
    if not _unused_vote_enabled():
        return 0
    import torch.distributed as dist

    if not dist.is_available() or not dist.is_initialized():
        return 0
    group = entries[0][0]
    pgs = _vote_pgs(group)
    if not pgs:
        return 0
    device = getattr(group, "device", None) or torch.device("cpu")
    used = torch.tensor([int(e[2]) for e in entries], dtype = torch.int32, device = device)
    for pg in pgs:
        dist.all_reduce(used, op = dist.ReduceOp.MAX, group = pg)
    FSDP2_UNUSED_VOTES[0] += 1
    dropped = 0
    for (_, fp, _, filled, was_none), any_used in zip(entries, used.tolist()):
        if any_used or not filled or not was_none:
            continue
        sharded = getattr(fp, "sharded_param", None)
        if sharded is not None and sharded.grad is not None:
            sharded.grad = None
            FSDP2_UNUSED_SKIPPED[0] += 1
            dropped += 1
    return dropped


def _patch_zero_unused_expert_grads():
    try:
        FSDPParamGroup = _fsdp_private("_fsdp_param_group").FSDPParamGroup
        FSDPState = _fsdp_private("_fsdp_state").FSDPState
    except Exception:
        return False
    original = getattr(FSDPParamGroup, "post_backward", None)
    final = getattr(FSDPState, "_root_post_backward_final_callback", None)
    if original is None or final is None:
        return False
    if not getattr(original, "_unsloth_zero_unused_patched", False):

        @functools.wraps(original)
        def post_backward(self, *args, **kwargs):
            if getattr(self, "_unsloth_zero_unused", False) and getattr(
                self, "reduce_grads", False
            ):
                order = getattr(self, "_unsloth_unused_order", 0)
                for i, p in enumerate(getattr(self, "fsdp_params", ())):
                    sharded = getattr(p, "sharded_param", None)
                    if sharded is None or not sharded.requires_grad:
                        continue
                    unsharded = getattr(p, "_unsharded_param", None)
                    used = unsharded is not None and (
                        unsharded.grad is not None
                        or getattr(p, "unsharded_accumulated_grad", None) is not None
                    )
                    filled = unsharded is not None and not used and unsharded.requires_grad
                    entry = _UNUSED_PENDING.get((order, i))
                    if entry is None:
                        _UNUSED_PENDING[(order, i)] = [self, p, used, filled, sharded.grad is None]
                    else:
                        entry[2] = entry[2] or used
                        entry[3] = entry[3] or filled
                    if filled:
                        unsharded.grad = torch.zeros_like(unsharded)
                        FSDP2_UNUSED_ZERO_FILLS[0] += 1
            return original(self, *args, **kwargs)

        post_backward._unsloth_zero_unused_patched = True
        FSDPParamGroup.post_backward = post_backward
    if not getattr(final, "_unsloth_zero_unused_patched", False):

        @functools.wraps(final)
        def root_post_backward_final_callback(self, *args, **kwargs):
            try:
                return final(self, *args, **kwargs)
            finally:
                _finish_unused_vote()

        root_post_backward_final_callback._unsloth_zero_unused_patched = True
        FSDPState._root_post_backward_final_callback = root_post_backward_final_callback
    # torch 2.15 manual finalization runs the deferred post_backwards here, after the callback above
    finalize = getattr(FSDPState, "finalize_backward", None)
    if finalize is not None and not getattr(finalize, "_unsloth_zero_unused_patched", False):

        @functools.wraps(finalize)
        def finalize_backward(self, *args, **kwargs):
            try:
                return finalize(self, *args, **kwargs)
            finally:
                _finish_unused_vote()

        finalize_backward._unsloth_zero_unused_patched = True
        FSDPState.finalize_backward = finalize_backward
    return True


def _recompute_skips_input_cast(original):
    """torch < 2.13: FSDPState._pre_forward returns early for an activation-checkpoint recompute (training
    state PRE_BACKWARD) without the mixed precision cast of the forward inputs."""
    import inspect

    try:
        source = inspect.getsource(original)
    except (OSError, TypeError):
        return False
    branch = source.split("TrainingState.PRE_BACKWARD:", 1)
    if len(branch) < 2:
        return False
    first_return = branch[1].split("return", 1)
    return len(first_return) == 2 and first_return[1].lstrip().startswith("args, kwargs")


def _patch_recompute_input_cast():
    """torch < 2.13 skips FSDP2's input cast on checkpoint recompute, so recompute sees uncast inputs and
    non-reentrant checkpointing raises CheckpointError. Cast there like torch 2.13 does. Must run before
    fully_shard registers the hook; UNSLOTH_FSDP2_RECOMPUTE_CAST=0 turns it off."""
    if os.environ.get("UNSLOTH_FSDP2_RECOMPUTE_CAST", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    try:
        _common = _fsdp_private("_fsdp_common")
        TrainingState, _cast_fp_tensor = _common.TrainingState, _common._cast_fp_tensor
        FSDPState = _fsdp_private("_fsdp_state").FSDPState
        from torch.distributed.utils import _apply_to_tensors
    except Exception:
        return False
    original = getattr(FSDPState, "_pre_forward", None)
    if original is None or getattr(original, _PATCHED, False):
        return original is not None
    if not _recompute_skips_input_cast(original):
        return False

    @functools.wraps(original)
    def _pre_forward(self, module, args, kwargs):
        recompute = self._training_state == TrainingState.PRE_BACKWARD
        args, kwargs = original(self, module, args, kwargs)
        mp = getattr(self, "_mp_policy", None)
        if recompute and mp is not None and mp.cast_forward_inputs and mp.param_dtype:
            cast = functools.partial(_cast_fp_tensor, mp.param_dtype)
            args, kwargs = _apply_to_tensors(cast, args), _apply_to_tensors(cast, kwargs)
        return args, kwargs

    disable = getattr(torch, "_disable_dynamo", None)
    if callable(disable):
        _pre_forward = functools.wraps(original)(disable(_pre_forward))
    setattr(_pre_forward, _PATCHED, True)
    FSDPState._pre_forward = _pre_forward
    return True


def _large_root_embeddings(model, units, fraction):
    """nn.Embedding tables outside every unit, other than the input / output embeddings (the fused CE reads
    lm_head.weight directly; tied tables must share one unit), holding >= `fraction` of all parameters. They
    are called as modules, so their own unit's hooks gather them."""
    if not fraction or fraction <= 0:
        return []
    total = sum(p.numel() for p in model.parameters())
    if total == 0:
        return []
    inside = set()
    for u in units:
        for p in u.parameters():
            inside.add(id(p))
    skip = set()
    for getter in ("get_input_embeddings", "get_output_embeddings"):
        try:
            module = getattr(model, getter)()
        except Exception:
            module = None
        if isinstance(module, nn.Module):
            skip.update(id(p) for p in module.parameters())
    owners = {}
    for module in model.modules():
        for p in module.parameters(recurse = False):
            owners.setdefault(id(p), set()).add(id(module))
    # Tables inside a decoder block (one kept in the root for sharing weights) would nest in it.
    in_block = set()
    for module in model.modules():
        if isinstance(module, nn.ModuleList) and _is_block_list(module, ()):
            for child in module.children():
                in_block.update(id(m) for m in child.modules())
    extra = []
    for _, module in model.named_modules():
        if not isinstance(module, nn.Embedding) or id(module) in in_block:
            continue
        params = list(module.parameters())
        if not params or any(id(p) in inside or id(p) in skip for p in params):
            continue
        if any(len(owners.get(id(p), ())) > 1 for p in params):  # tied elsewhere
            continue
        if sum(p.numel() for p in params) >= fraction * total:
            extra.append(module)
    return extra


INPUT_EMBEDDING_SPLITS = [0]
_SPLIT_COPY_ORIGINAL = "_unsloth_fsdp2_split_copy_original"


def _split_input_embedding_requested(env_tristate):
    forced = env_tristate("UNSLOTH_FSDP2_SPLIT_INPUT_EMBEDDING")
    if forced is not None:
        return forced
    # On by default: layer-major windows gather the split table once per step (see _layer_major_fsdp2).
    return True


def _trainable_input_embedding(model, units, fraction):
    """The trainable, untied input embedding table (or PEFT's trained modules_to_save copy) in the root holding
    >= `fraction` of all parameters, else None. The root stays gathered until the end of backward."""
    if not fraction or fraction <= 0:
        return None
    embed, head = _io_embedding_modules(model)
    if embed is None:
        return None
    candidates = [embed] if isinstance(embed, nn.Embedding) else []
    if not candidates:
        candidates = [
            m
            for m in embed.modules()
            if isinstance(m, nn.Embedding)
            and any(True for _ in m.parameters())
            and all(p.requires_grad for p in m.parameters())
        ]
        if len(candidates) != 1:
            return None
    table = candidates[0]
    params = list(table.parameters())
    if [n for n, _ in table.named_parameters()] != ["weight"] or not params[0].requires_grad:
        return None  # the unit skips its backward gather, so it may hold nothing but the table
    if any(
        type(p).__name__ == "DTensor" or isinstance(p, nn.parameter.UninitializedParameter)
        for p in params
    ):
        return None  # tensor parallel (vocab parallel) or unmaterialized tables keep today's root placement
    own = {id(p) for p in params}
    for u in units:
        if any(id(p) in own for p in u.parameters()):
            return None
    if head is not None and any(id(p) in own for p in head.parameters()):
        return None  # tied: lm_head runs first in backward from the root
    owners = {}
    for module in model.modules():
        for p in module.parameters(recurse = False):
            if id(p) in own:
                owners.setdefault(id(p), set()).add(id(module))
    if any(len(v) > 1 for v in owners.values()):
        return None
    total = sum(p.numel() for p in model.parameters())
    if total == 0 or sum(p.numel() for p in params) < fraction * total:
        return None
    return table


def _maybe_row_shard_input_embedding(table, mesh, mp_policy, config):
    """Row-shard the split input embedding when requested; every rank must decide alike (collectives)."""
    from .fsdp2_row_embedding import (
        install_row_sharded_embedding,
        row_sharded_embedding_problem,
        row_sharded_embedding_requested,
    )

    if not row_sharded_embedding_requested():
        return False
    # Partial offload keeps this unit on the GPU; unreadable FSDP2 state counts as offloaded.
    params = [p for g in _param_groups_or_empty(table) for p in getattr(g, "fsdp_params", ())]
    offloaded = bool(config.cpu_offload) and (
        not params or any(getattr(p, "offload_to_cpu", True) for p in params)
    )
    problem = row_sharded_embedding_problem(table, mesh, cpu_offload = offloaded)
    if problem is not None:
        _print_rank0(
            f"Unsloth: UNSLOTH_FSDP2_ROW_SHARDED_EMBEDDING=1 is ignored for the input embedding: {problem}."
        )
        return False
    lo, hi = install_row_sharded_embedding(
        table, mesh, param_dtype = getattr(mp_policy, "param_dtype", None)
    )
    _print_rank0(
        "Unsloth: native FSDP2 serves the trainable input embedding from each rank's rows (row sharded): no "
        "whole-table all-gather in forward and no whole-table gradient in backward."
    )
    return True


def _io_embedding_modules(model):
    """(input embedding, output embedding) modules, None where the model has none."""
    found = []
    for getter in ("get_input_embeddings", "get_output_embeddings"):
        try:
            module = getattr(model, getter)()
        except Exception:
            module = None
        found.append(module if isinstance(module, nn.Module) else None)
    return found[0], found[1]


def _frozen_root_io_tables(
    model,
    units,
    device_bytes,
    fraction,
    param_dtype = None,
):
    """[embed, head] to replicate instead of keeping in the root unit, or []. Both outside every unit, frozen,
    untied (fused CE reads lm_head.weight). The root is gathered all step, so whole never costs more."""
    from .fsdp2_perf import _env_tristate

    forced = _env_tristate("UNSLOTH_FSDP2_REPLICATE_IO_TABLES")
    always = fraction is True
    if forced is False or (
        forced is None
        and not always
        and (not fraction or isinstance(fraction, bool) or fraction <= 0)
    ):
        return []
    embed, head = _io_embedding_modules(model)
    if embed is None or head is None or embed is head:
        return []
    params = [list(embed.parameters()), list(head.parameters())]
    if not params[0] or not params[1]:
        return []
    ids = [{id(p) for p in group} for group in params]
    if ids[0] & ids[1] or any(p.requires_grad for group in params for p in group):
        return []
    if any(_is_quantized_param(p) or not _floating(p) for group in params for p in group):
        return []
    if param_dtype is not None and any(p.dtype != param_dtype for group in params for p in group):
        # Replicated they would skip the root's param_dtype cast (float32 head gets bfloat16 hidden states).
        return []
    inside = set()
    for u in units:
        inside.update(id(p) for p in u.parameters())
    if (ids[0] | ids[1]) & inside:
        return []
    if param_dtype is None and _fsdp2_checks_frozen_dtypes():
        # torch < 2.8 upcasts a mixed-dtype root to float32 (_unify_dtypes), tables included; keep that.
        rest = {
            p.dtype
            for p in model.parameters()
            if id(p) not in inside and id(p) not in ids[0] | ids[1] and _floating(p)
        }
        tables = {p.dtype for group in params for p in group}
        if len(rest | tables) > 1:
            return []
    owners = {}
    for module in model.modules():
        for p in module.parameters(recurse = False):
            owners.setdefault(id(p), set()).add(id(module))
    if any(len(owners.get(i, ())) > 1 for i in ids[0] | ids[1]):  # shared with another module
        return []
    if forced is None:
        if not device_bytes:  # CPU mesh: no device to relieve, layout unchanged
            return []
        nbytes = sum(p.numel() * p.element_size() for group in params for p in group)
        if not always and nbytes < fraction * device_bytes:
            return []
    return [embed, head]


def _serve_lookups_from_cpu(module):
    """Keep an embedding module on CPU, returning lookups to the ids' device."""
    if getattr(module, "_unsloth_fsdp2_cpu_lookup", False):
        return module
    module.to("cpu")
    original = module.forward

    def forward(input, *args, **kwargs):
        device = input.device
        weight = next(module.parameters())
        out = original(input.to(weight.device), *args, **kwargs)
        return out.to(device) if isinstance(out, torch.Tensor) else out

    module.forward = forward
    module._unsloth_fsdp2_cpu_lookup = True
    return module


def _offload_lookup_table(model, module):
    """Unsloth's offload_embedding path when importable, else the plain CPU lookup."""
    try:
        from .vision import offload_input_embedding
    except Exception:
        offload_input_embedding = None
    if offload_input_embedding is not None:
        try:
            offload_input_embedding(model, [module])
            return module
        except Exception as exc:
            _print_rank0(
                f"Unsloth: native FSDP2 embedding offload hooks unavailable ({type(exc).__name__}: {exc}); "
                "using a plain CPU lookup."
            )
    return _serve_lookups_from_cpu(module)


_FLOAT8 = tuple(
    getattr(torch, name)
    for name in (
        "float8_e4m3fn",
        "float8_e5m2",
        "float8_e4m3fnuz",
        "float8_e5m2fnuz",
        "float8_e8m0fnu",
    )
    if hasattr(torch, name)
)


def _is_torchao_float8_weight(t):
    """A torchao inference weight that fully_shard cannot shard: load_in_fp8's Float8Tensor, and likewise
    Int8Tensor / IntxUnpackedToInt8Tensor / AffineQuantizedTensor / MX / NVFP4. They report the high
    precision dtype, implement only the ops their linear needs (fully_shard's aten.new_zeros / slice fail),
    and implement no FSDP2 all-gather extension. torchao subclasses that do implement it (NF4Tensor, the
    int8 / BitNet quantized training weights, torchao.float8's training weights) go to fully_shard."""
    if not any(c.__module__.split(".")[0] == "torchao" for c in type(t).__mro__):
        return False
    return not hasattr(type(t), "fsdp_pre_all_gather")


def _float8_stored_bytes(p):
    from .fsdp2_perf import _float8_stored_bytes as stored
    return stored(p)


def _shard_world(mesh):
    try:
        return mesh.size(mesh.ndim - 1) if getattr(mesh, "ndim", 1) > 1 else mesh.size()
    except Exception:
        return 1


def _shardable_float8_tensors(model, fp8, units, world):
    """Shardable float8 params in resharding units; a unit kept gathered would only add the all-gather."""
    fp8 = [p for p in fp8 if _is_torchao_float8_weight(p)]
    if not fp8 or world <= 1:
        return set()
    try:
        from .fsdp2_float8 import float8_shard_problem
    except Exception:
        return set()
    inside = set()
    for u in units:
        if getattr(u, "_unsloth_reshard_after_forward", True) is False:
            continue
        inside.update(id(p) for p in u.parameters())
    return {p for p in fp8 if id(p) in inside and float8_shard_problem(p, world) is None}


def _float8_params(model, quiet = False):
    """FP8 weights: FSDP2's mixed precision would cast them to the gather dtype (a floating dtype), dropping
    the scale semantics, and a torchao Float8Tensor (load_in_fp8) cannot be sharded at all. Frozen ones stay
    replicated (every rank loads the same weights); trainable ones are refused."""
    found = [
        (n, p)
        for n, p in model.named_parameters()
        # torchao's Float8 training weights (torchao.float8, enable_fsdp_float8_all_gather) implement
        # FSDP2's all-gather hooks, so fully_shard keeps them.
        if p.dtype in _FLOAT8
        or (_is_torchao_float8_weight(p) and not type(p).__module__.startswith("torchao.float8"))
    ]
    trainable = [n for n, p in found if p.requires_grad]
    if trainable:
        raise NotImplementedError(
            f"Unsloth: native FSDP2 cannot shard trainable float8 parameters (e.g. {trainable[0]}); FSDP2's "
            "gather would cast them. Train LoRA on a frozen FP8 base, or load in 16-bit."
        )
    if found and not quiet:
        _print_rank0(
            f"Unsloth: native FSDP2 keeps {len(found)} frozen float8 weights replicated (FSDP2 would cast them "
            "to the gather dtype, or cannot shard them)."
        )
    return {p for _, p in found}


_GENERATE_DEPTH = [0]


def _eager_decode_scope(stream):
    """No CUDA graphs while streaming blocks: a captured graph holds NCCL all-gathers and hangs
    `destroy_process_group()` until the watchdog aborts."""
    if not stream:
        return contextlib.nullcontext()
    try:
        from ._decode_graphs import eager_scope
    except ImportError:
        return contextlib.nullcontext()
    return eager_scope()


def _generate_stream_installed(model):
    """A per-block generate stream is active on the model's decoder blocks."""
    layers = _language_decoder_layers(model)
    if layers is None:
        return False
    return isinstance(layers.__dict__.get("_unsloth_block_swap", None), _GenerateBlockStream)


def _wrap_generate(model):
    """Run `generate` (the root's and every inner module's that has one) inside native_fsdp2_unsharded."""
    import weakref

    root = weakref.ref(model)
    for module in model.modules():
        generate = getattr(module, "generate", None)
        if not callable(generate) or getattr(generate, _PATCHED, False):
            continue
        if not hasattr(type(module), "generate"):
            continue

        def wrapped(
            *args,
            _generate = generate,
            **kwargs,
        ):
            from .tp_native import is_tensor_parallel

            target = root()
            # Tensor parallel: tp_replica gathers these weights itself, once every rank has room for them.
            if target is None or _GENERATE_DEPTH[0] > 0 or is_tensor_parallel(target):
                return _generate(*args, **kwargs)
            _GENERATE_DEPTH[0] += 1
            try:
                stream, resident = _generate_gather_plan(
                    target, request_bytes = _generate_request_bytes(target, args, kwargs)
                )
                with native_fsdp2_unsharded(target, stream_blocks = stream, resident_blocks = resident):
                    # Eager only when blocks stream; resident blocks keep CUDA graphs on.
                    with torch.no_grad(), _eager_decode_scope(_generate_stream_installed(target)):
                        return _generate(*args, **kwargs)
            finally:
                _GENERATE_DEPTH[0] -= 1

        functools.update_wrapper(wrapped, generate)
        setattr(wrapped, _PATCHED, True)
        module.generate = wrapped


def _fsdp2_export_active():
    from . import tp_replica
    from .fsdp2_save import fsdp2_gather_active
    return fsdp2_gather_active() or bool(tp_replica._ACTIVE)


def _refuse_peft_unload(model):
    from .peft_unload_guard import refuse_peft_unload
    refuse_peft_unload(
        model,
        "native FSDP2",
        _fsdp2_export_active,
        advice = ", or gather the full weights with `native_full_state_dict(model)` (every rank)",
    )


def _all_trainable_float32(model):
    """Every trainable floating parameter is float32 (LoRA masters), none 16-bit (full FT, embeddings)."""
    trainable = [p for p in model.parameters() if p.requires_grad and _floating(p)]
    return bool(trainable) and all(p.dtype == torch.float32 for p in trainable)


def _fit_gathers_as_stored(model, config, param_dtype):
    """Replicated-frozen fit layout gathers float32 LoRA masters as stored (no 16-bit cast anywhere)."""
    return (
        config.param_dtype is None
        and param_dtype in (torch.bfloat16, torch.float16)
        and _all_trainable_float32(model)
    )


def _agree_over_ranks(
    dist,
    device,
    flags,
    mesh = None,
):
    """Every rank must pick the same layout (a per-rank memory heuristic could differ on mixed GPUs):
    elementwise AND of the boolean flags over the ranks of `mesh` (FSDP2Config.mesh; the world for
    the default mesh), so disjoint sub-meshes decide on their own and a sub-group shards without the
    other ranks calling in. At shard time only."""
    if not flags:
        return flags
    from .fsdp2_save import mesh_all_reduce

    t = torch.tensor([1 if f else 0 for f in flags], dtype = torch.int32, device = device)
    ranks = mesh_all_reduce(t, mesh, dist)
    return [int(v) == ranks for v in t.tolist()]


def _auto_cpu_offload_units(
    model,
    units,
    layout,
    ignored,
    device,
    dist,
    mesh,
    config_mesh,
    param_dtype,
    unit_reshard = None,
    prefetch = (0, 0),
    on_cpu = (),
    optim = None,
    optim_args = None,
):
    from .fsdp2_perf import auto_cpu_offload_units, optimizer_state_bytes

    def agree(n):
        t = torch.tensor([int(n)], dtype = torch.int64, device = device)
        if config_mesh is None:
            dist.all_reduce(t, op = dist.ReduceOp.MAX)
        else:
            for dim in range(config_mesh.ndim):
                dist.all_reduce(t, op = dist.ReduceOp.MAX, group = config_mesh.get_group(dim))
        return int(t.item())

    world = mesh.size(mesh.ndim - 1) if mesh is not None else dist.get_world_size()
    n, total, budget = auto_cpu_offload_units(
        model,
        units,
        layout,
        ignored,
        device,
        world,
        param_dtype,
        agree,
        unit_reshard,
        prefetch,
        on_cpu,
        optim,
        optim_args,
    )
    budget_note = (
        "no GPU budget" if budget is None else f"{budget / 2**30:.2f} GiB planned on this GPU"
    )
    if optimizer_state_bytes(model, optim) is not None:
        budget_note += f", {optim} state"
    _print_rank0(
        "Unsloth: native FSDP2 CPU offload auto: "
        + (f"the last {n} of {total} blocks" if n is not None else "every block and the root")
        + f" ({budget_note}; UNSLOTH_FSDP2_CPU_OFFLOAD_FRACTION scales it)."
    )
    return n


def _io_tables_agreed(
    dist,
    device,
    flag,
    mesh = None,
):
    """`flag` AND-reduced over the ranks of `mesh`."""
    from .fsdp2_save import mesh_all_reduce

    t = torch.tensor([1 if flag else 0], dtype = torch.int32, device = device)
    ranks = mesh_all_reduce(t, mesh, dist)
    return int(t.item()) == ranks


def _mesh_broadcast_from_first(tensor, mesh, dist):
    """Broadcast `tensor` in place from the mesh's first rank to every rank of `mesh` (the world when
    None): one broadcast per mesh dimension, each from its group's first rank."""
    if mesh is None:
        dist.broadcast(tensor, src = 0)
        return
    for dim in range(mesh.ndim):
        group = mesh.get_group(dim)
        dist.broadcast(tensor, src = dist.get_global_rank(group, 0), group = group)


_FINGERPRINT_CHUNK = (
    1 << 20
)  # 8 MiB per float64 buffer: a few of them before fully_shard, never a full copy


def _content_fingerprint(p):
    """Four float64 numbers that tell two ranks' copies of a tensor apart: sum, L1 norm, a sum weighted
    by a position-dependent cos(i * golden ratio) (so a permutation such as [1, -1] vs [-1, 1] differs),
    and the count of non-finite elements. Non-finite values are mapped to fixed finite stand-ins first,
    so a NaN cannot hide the other elements while identical NaN patterns still agree. Chunked, so no
    float64 copy of a large weight is made: each chunk holds a few 8 MiB float64 buffers."""
    flat = p.detach().reshape(-1)
    out = torch.zeros(4, dtype = torch.float64, device = flat.device)
    for start in range(0, flat.numel(), _FINGERPRINT_CHUNK):
        chunk = flat[start : start + _FINGERPRINT_CHUNK].to(torch.float64)
        bad = ~torch.isfinite(chunk)
        chunk = torch.nan_to_num(chunk, nan = 3.0, posinf = 5.0, neginf = -7.0)
        index = torch.arange(start, start + chunk.numel(), dtype = torch.float64, device = chunk.device)
        weight = torch.cos(index * 0.6180339887498949)
        out += torch.stack(
            (chunk.sum(), chunk.abs().sum(), (chunk * weight).sum(), bad.sum().double())
        )
    return out


def _is_strided_shard(placement):
    return any(c.__name__ in ("_StridedShard", "StridedShard") for c in type(placement).__mro__)


def _tp_local_view(p):
    """The local tensor of an Unsloth tensor parallel DTensor parameter; anything else unchanged."""
    to_local = getattr(p, "to_local", None)
    if to_local is not None and getattr(p, "device_mesh", None) is not None:
        return to_local()
    return p


def _sync_trainable_from_first_rank(
    model,
    dist,
    device,
    mesh = None,
):
    """Every rank must start from the same trainable weights. DDP broadcasts rank 0's parameters when
    it wraps the model; fully_shard keeps each rank's own slice instead, so a weight initialised
    without a seed on each rank (a LoRA adapter whose loader ignored random_state, a fresh head) became
    a mix of the ranks' values, and the ranks trained different models. Compares a content fingerprint per
    trainable tensor over the ranks of `mesh` and broadcasts the first rank's values of the tensors
    that differ (only those, so a full finetune is not re-sent). Returns how many were synced."""
    params = [
        p
        for p in model.parameters()
        if p.requires_grad
        and p.device.type != "meta"
        and _floating(p)
        and getattr(p, "_unsloth_ep", None) is None
    ]
    if not params or dist.get_world_size() == 1:
        return 0
    from .fsdp2_save import mesh_all_reduce

    # Unsloth tensor parallel DTensors: the ranks of this (data parallel) mesh hold the same tp slice,
    # so their local tensors are compared and broadcast.
    params = [_tp_local_view(p) for p in params]
    with torch.no_grad():
        local = torch.stack([_content_fingerprint(p).to(device) for p in params])
        first = local.clone()
        _mesh_broadcast_from_first(first, mesh, dist)
        differs = (local != first).any(dim = 1).to(torch.int32)
        mesh_all_reduce(differs, mesh, dist)
        index = [i for i, n in enumerate(differs.tolist()) if n]
        for i in index:
            p = params[i]
            data = p.data if p.device == device else p.data.to(device)
            _mesh_broadcast_from_first(data, mesh, dist)
            if data is not p.data:
                p.data.copy_(data)
    if index:
        _print_rank0(
            f"Unsloth: native FSDP2: {len(index)} trainable tensors differed across ranks before "
            "sharding (initialised without a common seed); every rank now starts from the first "
            "rank's values, as DDP does."
        )
    return len(index)


def _replicated_frozen_encoders(model, layout, config, pp_stage, device, dist, param_dtype):
    """Frozen encoders with no dummy input: replicated, they issue no collectives, so mixed micro-batches are safe."""
    from .fsdp2_perf import _env_tristate

    if (
        layout.replicate_frozen
        or config.shard_frozen is True
        or pp_stage is not None
        or _env_tristate("UNSLOTH_FSDP2_REPLICATE_FROZEN") is False
        or _env_tristate("UNSLOTH_FSDP2_REPLICATE_FROZEN_ENCODERS") is False
    ):
        return set()
    if not _supports_ignored_params(_fsdp_api()[2]):
        return set()
    try:
        from .fsdp2_vision import frozen_encoders_without_dummy
        modules = frozen_encoders_without_dummy(model)
    except Exception:
        modules = []
    params = {p for m in modules for p in m.parameters()}
    # Must already be placeable on this rank: no meta placeholders, no 4-bit weight off this device.
    if any(
        p.device.type == "meta" or (p.device != device and _is_quantized_param(p)) for p in params
    ):
        params = set()
    # Replicated they would skip the root's param_dtype cast (float32 conv gets bfloat16 features).
    if param_dtype is not None and any(
        _floating(p) and not _is_quantized_param(p) and p.dtype != param_dtype for p in params
    ):
        params = set()
    if not _agree_over_ranks(dist, device, [bool(params)], config.mesh)[0] or not params:
        return set()
    size = sum(p.numel() * p.element_size() for p in params)
    _print_rank0(
        f"Unsloth: native FSDP2 keeps the frozen {', '.join(type(m).__name__ for m in modules)} "
        f"({size / 2**30:.2f} GiB) whole on every rank: Unsloth has no dummy input for its modality, so "
        "sharded it would make micro-batches with that modality on only some ranks hang. "
        "UNSLOTH_FSDP2_REPLICATE_FROZEN_ENCODERS=0 shards it."
    )
    return params


def _place_replicated(params, device):
    """Parameters left out of FSDP (ignored_params) are never moved by it: they must already sit on this
    rank's device. Moves plain ones that do not; refuses meta (a meta / broadcast load must materialise
    them first) and bitsandbytes 4-bit weights (moving them would re-quantize)."""
    moved = 0
    for p in params:
        if p.device == device:
            continue
        if p.device.type == "meta" or _is_quantized_param(p):
            raise RuntimeError(
                f"Unsloth: native FSDP2 keeps this {tuple(p.shape)} parameter replicated, but it is on "
                f"{p.device}, not {device}. Load the model onto each rank's device first."
            )
        p.data = p.data.to(device)
        if not (p.is_floating_point() or p.is_complex()):
            for key, value in list(p.__dict__.items()):
                if isinstance(value, torch.Tensor) and value.device != device:
                    setattr(p, key, value.to(device))
        moved += 1
    return moved


def _refuse_block_swap(model):
    """Unsloth block swap (offload_layers = N or "auto", `_unsloth_block_swap`) keeps decoder layers in
    host RAM behind 0-element placeholders it rebinds each step; fully_shard would turn those into
    DTensors. Refused before any change. Every "auto" rank refuses, also one that swapped nothing, so
    no rank shards alone (the peers would hang)."""
    swapped = 0
    auto = False
    for module in model.modules():
        d = module.__dict__
        swapper = d.get("_unsloth_block_swap", None)
        if swapper is not None:
            swapped = max(swapped, len(getattr(swapper, "indices", None) or ()))
        auto = auto or bool(d.get("_unsloth_offload_layers_auto_ddp", False))
        auto = auto or d.get("_unsloth_offload_layers_auto", None) is not None
    if auto or swapped:
        what = "'auto'" if auto else str(swapped)
        raise ValueError(
            f"Unsloth: offload_layers = {what} (this rank swapped {swapped} decoder layers to host "
            "RAM) cannot be combined with native FSDP2 (UNSLOTH_FSDP2=1) once the layers are swapped: there "
            "is nothing left on the GPU to shard. Set UNSLOTH_FSDP2=1 (or UNSLOTH_PARALLEL) before loading, "
            "which shards first and offloads after, or launch without UNSLOTH_FSDP2."
        )


def _frozen_weights_are_vllm_engine_storage(model):
    """True if weights are views of a vLLM engine's (`llm.shared_weights`), found on the model or base_model.model."""
    seen = set()
    stack = [model]
    while stack:
        m = stack.pop()
        if m is None or id(m) in seen or not isinstance(m, torch.nn.Module):
            continue
        seen.add(id(m))
        if getattr(m.__dict__.get("vllm_engine"), "shared_weights", False):
            return True
        modules = m.__dict__.get("_modules", {})
        stack.extend(modules.get(name) for name in ("base_model", "model"))
    return False


def shard_model(model, config: Optional[FSDP2Config] = None):
    """fully_shard each unit of `find_shard_units`, then the root (embeddings, final norm, lm_head,
    leftovers). Pass the outermost module the loop calls (the PeftModel for LoRA). Idempotent."""
    if getattr(model, _NATIVE_FLAG, False):
        return model
    from .frozen_table_provenance import install as _install_table_provenance

    _install_table_provenance()  # adapter saves write frozen_tables.json when the model has frozen tables
    _refuse_block_swap(model)
    FSDPModule, MixedPrecisionPolicy, fully_shard = _fsdp_api()
    if isinstance(model, FSDPModule):
        raise RuntimeError(
            "Unsloth: this model is already wrapped by FSDP2 outside Unsloth; native FSDP2 will not "
            "wrap it again."
        )
    config = config or FSDP2Config.from_env()
    # Scored outside lm_head.forward, where FSDP2 doesn't gather it: shard it dense.
    for module in model.modules():
        if getattr(module, "_unsloth_packed_lm_head", False):
            from .gguf_packed_head import densify_packed_output_head
            densify_packed_output_head(module, reason = "FSDP2 shards it")
    if config.units is not None:
        # Sharing is checked once the replicated set is known (ignored and, if replicated, frozen params).
        check_shard_units(model, list(config.units), ignored_params = None)
    pp_stage = None
    if any(m.__dict__.get("_unsloth_pp") for m in model.modules()):
        # Unsloth pipeline parallel x FSDP2 data parallel (torchtitan order: split, then shard each stage over
        # the dp dimension of the same mesh). Checked before any change.
        from .pp_native import check_pp_dp_composition

        pp_stage = check_pp_dp_composition(model, config.mesh)
        if config.cpu_offload:
            # The stage's device (token counts, pipeline send / recv buffers) would follow the offloaded params.
            raise RuntimeError(
                "Unsloth: native FSDP2 cpu_offload is not supported on a pipeline parallel model yet; shard it "
                "without cpu_offload."
            )
        if config.reshard_after_forward is None:
            # torchtitan's PP default (distributed/fsdp.py get_fsdp_reshard_after_forward_policy): keep units
            # gathered after forward, else every micro-batch all-gathers them again.
            config = dataclasses.replace(config, reshard_after_forward = False)
    if _refuse_tensor_parallel_model(model, config.mesh, compose = True):
        # Unsloth tensor parallel x FSDP2 data parallel: the frozen weights are this rank's tp slices,
        # replicated over the data parallel mesh; FSDP2 shards only the trainable (LoRA) DTensors over it.
        if config.shard_frozen or config.cpu_offload:
            raise RuntimeError(
                "Unsloth: native FSDP2 over a tensor parallel model keeps the frozen tp shards replicated "
                "over the data parallel mesh; shard_frozen = True and cpu_offload are not supported there."
            )
        if not _supports_ignored_params(fully_shard):
            raise RuntimeError(
                "Unsloth: tensor parallel x native FSDP2 data parallel keeps the frozen tp shards out of FSDP2 "
                f"(fully_shard(ignored_params), torch 2.7+); this is torch {torch.__version__}."
            )
        config = dataclasses.replace(config, shard_frozen = False)
    if _is_unsloth_expert_parallel(model):  # also a rank that holds none of the experts
        if not _supports_ignored_params(fully_shard):
            raise RuntimeError(
                "Unsloth: expert parallel x native FSDP2 keeps every rank's own experts out of FSDP2 "
                f"(fully_shard(ignored_params), torch 2.7+); this is torch {torch.__version__}."
            )
        if config.mesh is not None:
            raise RuntimeError(
                "Unsloth: expert parallel x native FSDP2 shards the rest of the model over every rank; a mesh of "
                "your own is not supported there."
            )
        from .layout_offload import asked

        if config.cpu_offload or asked(model) is not None:
            raise RuntimeError(
                "Unsloth: native FSDP2 cpu_offload and offload_layers are not supported under expert parallel with "
                "FSDP2 yet: the experts stay on the GPU. Unset UNSLOTH_FSDP2_CPU_OFFLOAD, load with "
                "offload_layers = 0, or drop ep."
            )
        config = dataclasses.replace(
            config,
            ignored_params = set(config.ignored_params or ()) | _expert_parallel_params(model),
        )
    if (
        config.shard_frozen is None
        and _supports_ignored_params(fully_shard)
        and _frozen_weights_are_vllm_engine_storage(model)
    ):
        from .fsdp2_perf import _env_tristate as _replicate_env
        if _replicate_env("UNSLOTH_FSDP2_REPLICATE_FROZEN") is None:
            # Sharding engine-owned weights frees nothing and adds a shard per rank (3B GRPO OOMs on a T4).
            config = dataclasses.replace(config, shard_frozen = False)
            _print_rank0(
                "Unsloth: native FSDP2 keeps the frozen weights replicated: they are the vLLM engine's "
                "weights (fast_inference), so sharding them would copy them, not free them."
            )
    device = _shard_device(model, config.device)
    _refuse_gloo_gpu_on_windows_rocm(device, config.backend)
    dist = _ensure_process_group(device, config.backend, config.timeout)
    if device.type == "cuda":
        torch.cuda.set_device(device)
    _warn_nccl2_memory(dist, device)
    mesh = config.mesh if config.mesh is not None else _default_mesh(device, dist)
    from . import layout_offload
    from .fsdp2_load import begin_shard, finish_shard, gather_replicated

    # offload_layers: who moves the layers, the same on every rank.
    config = layout_offload.fsdp2_config(
        model, config, lambda ok: _agree_over_ranks(dist, device, [ok], config.mesh)[0]
    )
    # fsdp2_sharded_loading chunks -> full-shape meta placeholders until fully_shard (empty otherwise).
    pending, config = begin_shard(model, mesh, config)
    _sync_trainable_from_first_rank(model, dist, device, config.mesh)
    param_dtype = _resolve_param_dtype(model, config)
    mp_policy = MixedPrecisionPolicy(param_dtype = param_dtype, reduce_dtype = config.reduce_dtype)
    _patch_recompute_input_cast()  # before any fully_shard registers FSDPState._pre_forward
    from .adafactor_sharded import install_sharded_adafactor

    install_sharded_adafactor()
    offload_policy = None
    if config.cpu_offload:
        offload_policy = _cpu_offload_policy(config, device)
        if device.type == "cuda":
            _install_offload_step_threads(None, True)  # also an optimizer built outside the Trainer
    from .fsdp2_perf import (
        _env_tristate,
        plan_fsdp2_layout,
        resolve_reshard_after_forward,
        shard_model_layout,
    )

    layout = plan_fsdp2_layout(
        model,
        param_dtype = param_dtype,
        reshard_after_forward = config.reshard_after_forward,
        device = device,  # a CPU mesh has no GPU capacity: the per-block sharded layout
        cpu_offload = config.cpu_offload,
        fits = config.fit_layout,
        replicate_frozen = None if config.shard_frozen is None else not config.shard_frozen,
        allow_root_only = config.units is None,
    )
    if (
        layout.replicate_frozen
        and config.shard_frozen is None
        and _env_tristate("UNSLOTH_FSDP2_REPLICATE_FROZEN") is not True
        and not _supports_ignored_params(fully_shard)
    ):
        # Automatic fit layout on a torch whose fully_shard has no ignored_params (2.6): shard the
        # frozen weights too. An explicit replication request still fails below. Before the agreement,
        # which every rank then reaches with the same answer.
        layout.replicate_frozen = False
        layout.root_only = False
        layout.reasons.append("replicate_frozen=False (fully_shard has no ignored_params)")
    mismatched = (
        _frozen_dtype_mismatch(model, param_dtype)
        if layout.replicate_frozen and not _fit_gathers_as_stored(model, config, param_dtype)
        else None
    )
    if mismatched is not None:
        # Replicated weights skip the gather's param_dtype cast, so a float32 base meets 16-bit activations.
        if (
            config.shard_frozen is None
            and _env_tristate("UNSLOTH_FSDP2_REPLICATE_FROZEN") is not True
        ):
            layout.replicate_frozen = False
            layout.root_only = False
            layout.reasons.append(
                f"replicate_frozen=False (frozen weights are {mismatched}, param_dtype {param_dtype})"
            )
        else:
            raise ValueError(
                f"Unsloth: native FSDP2 cannot keep the frozen weights replicated: they are {mismatched} "
                f"but compute runs in {param_dtype}. Load the model in {param_dtype}, or shard them "
                "(shard_frozen = True / UNSLOTH_FSDP2_REPLICATE_FROZEN=0)."
            )
    from .fsdp2_reduce import half_transport_mode

    transport_mode = half_transport_mode()
    (
        layout.fits,
        layout.replicate_frozen,
        layout.root_only,
        layout.prefetch,
        transport_allowed,
        transport_forced,
    ) = _agree_over_ranks(
        dist,
        device,
        [
            layout.fits,
            layout.replicate_frozen,
            layout.root_only,
            layout.prefetch,
            transport_mode != "off",
            transport_mode == "on",
        ],
        config.mesh,
    )
    half_transport = "on" if transport_forced else ("auto" if transport_allowed else "off")
    # reshard_after_forward is derived from `fits` (when not set by config / env): derive it again from
    # the agreed value, or a rank that fit alone keeps its blocks gathered while the others reshard, and
    # their backward collectives no longer match.
    resolve_reshard_after_forward(layout, config.reshard_after_forward, note = False)
    # Units after the layout: frozen weights it replicates may be shared by blocks that keep their own unit.
    ignored_params = set(config.ignored_params or ())
    if layout.replicate_frozen and _supports_ignored_params(fully_shard):
        ignored_params.update(p for p in model.parameters() if not p.requires_grad)
    tables = _frozen_table_params(model)
    if tables:
        # A frozen lookup table (UNSLOTH_FROZEN_TABLE=gpu) stays whole on every rank in every layout: sharding it
        # would all-gather the whole table each step. Disk / ram tables hold no parameter and never get here.
        if not _supports_ignored_params(fully_shard):
            raise RuntimeError(
                "Unsloth: native FSDP2 keeps frozen lookup tables (_no_placement_params) out of sharding with "
                f"fully_shard(ignored_params) (torch 2.7+); this is torch {torch.__version__}. Load with "
                "UNSLOTH_FROZEN_TABLE=disk (or ram) instead."
            )
        ignored_params.update(tables)
    encoders = _replicated_frozen_encoders(
        model, layout, config, pp_stage, device, dist, param_dtype
    )
    if encoders:
        ignored_params.update(encoders)
        tables = set(tables) | encoders  # whole on every rank like frozen tables, placed with them
    units = (
        list(config.units) if config.units is not None else find_shard_units(model, ignored_params)
    )
    extra_units = (
        _large_root_embeddings(model, units, config.split_large_root_embeddings)
        if config.units is None
        else []
    )
    input_table = None
    if (
        config.units is None
        and not layout.root_only
        and pp_stage is None
        and layout.reshard_after_forward
        and _split_input_embedding_requested(_env_tristate)
    ):
        input_table = _trainable_input_embedding(
            model, units + extra_units, config.split_large_root_embeddings
        )
        if input_table is not None:
            extra_units = [*extra_units, input_table]
            embed = _io_embedding_modules(model)[0]
            if embed is not input_table:
                # Frozen modules_to_save original: _mostly_trainable_units must not count it against the root.
                # Marked on the module since fully_shard replaces the parameter objects.
                for m in embed.modules():
                    params = list(m.parameters(recurse = False))
                    if params and not any(p.requires_grad for p in params):
                        m.__dict__[_SPLIT_COPY_ORIGINAL] = True
    # io tables stay whole unless offload is "all"; "auto" may offload all, so split tables stay offloaded.
    root_offloaded = config.cpu_offload and config.cpu_offload_units is None
    split_offloaded = config.cpu_offload and not isinstance(config.cpu_offload_units, int)
    frozen_split = []
    if (
        extra_units
        and config.shard_frozen is not True
        and not split_offloaded
        and _env_tristate("UNSLOTH_FSDP2_REPLICATE_FROZEN") is not False
        and _supports_ignored_params(fully_shard)
    ):
        # Frozen split tables (Gemma4 / Gemma3n, 4.4 GiB) stay whole: no per-step all-gather.
        frozen_split = [m for m in extra_units if not any(p.requires_grad for p in m.parameters())]
        if frozen_split:
            extra_units = [m for m in extra_units if not any(m is f for f in frozen_split)]
            tables = set(tables)
            for m in frozen_split:
                tables.update(m.parameters())
    io_tables = []
    cpu_tables = []
    if (
        config.units is None
        and not layout.root_only
        and not layout.replicate_frozen
        and config.shard_frozen is not True
        and not root_offloaded
        and pp_stage is None
        and _env_tristate("UNSLOTH_FSDP2_REPLICATE_FROZEN") is not False
        and _supports_ignored_params(fully_shard)
    ):
        io_tables = _frozen_root_io_tables(
            model,
            units + extra_units,
            layout.device_bytes,
            config.replicate_io_tables,
            param_dtype = param_dtype,
        )
        # Device sizes may differ across ranks; the replicated set decides the collectives below.
        if not _io_tables_agreed(dist, device, bool(io_tables), config.mesh):
            io_tables = []
    if io_tables:
        tables = set(tables)
        for m in io_tables:
            tables.update(m.parameters())
        if device.type == "cuda" and _env_tristate("UNSLOTH_FSDP2_EMBED_ON_CPU") is not False:
            cpu_tables = [io_tables[0]]
        _print_rank0(
            "Unsloth: native FSDP2 keeps the frozen input / output embeddings "
            f"({sum(p.numel() * p.element_size() for m in io_tables for p in m.parameters()) / 2**30:.2f} GiB) "
            "whole on every rank instead of all-gathering them in the root unit for the whole step"
            + ("; input embedding lookups run from CPU memory." if cpu_tables else ".")
        )
    if extra_units:
        check_shard_units(model, units + extra_units, ignored_params = None)
    gather_dtype = param_dtype
    if layout.replicate_frozen and _fit_gathers_as_stored(model, config, param_dtype):
        # Fit layout: only trainable params are sharded; gather float32 LoRA masters as they are (a
        # 16-bit gather moves grad norms off one GPU); the 4-bit storage stays 16-bit.
        gather_dtype = None
        mp_policy = MixedPrecisionPolicy(param_dtype = None, reduce_dtype = config.reduce_dtype)
    if not units and not layout.root_only:
        _print_rank0(
            "Unsloth: native FSDP2 found no repeated blocks in this model; only the root is sharded "
            "(every forward gathers all weights)."
        )
    with contextlib.ExitStack() as stack:
        infos = {
            name: stack.enter_context(factory(model, param_dtype = param_dtype))
            for name, factory in _SHARD_CONTEXTS.items()
        }
        qlora = infos.get("bnb_qlora")
        ignored, _ = _unify_dtypes(
            model,
            # Root only: every trainable param is in the root group. Otherwise split root embedding
            # tables are their own units; frozen ones stay whole, never upcast with the root.
            ([] if layout.root_only else units + list(extra_units)) + frozen_split + io_tables,
            param_dtype,
            can_ignore = config.replicate_minority_dtype and _supports_ignored_params(fully_shard),
        )
        ignored = set(ignored)
        float8 = _float8_params(model, quiet = True)
        ignored.update(float8)
        int8 = _int8_params(model)
        if int8 and not _supports_ignored_params(fully_shard):
            raise RuntimeError(
                "Unsloth: native FSDP2 keeps bitsandbytes 8-bit (load_in_8bit) weights replicated, which "
                f"needs torch with fully_shard(ignored_params) (2.7+); this is torch {torch.__version__}. "
                "Upgrade torch, or load the model in 4-bit or 16-bit."
            )
        ignored.update(int8)
        packed = _integer_coded_params(model)
        if packed and not _supports_ignored_params(fully_shard):
            raise RuntimeError(
                "Unsloth: native FSDP2 keeps packed (NVFP4 / MXFP8 / MXFP4 / GGUF) weights replicated, "
                f"which needs torch with fully_shard(ignored_params) (2.7+); this is torch {torch.__version__}. "
                "Upgrade torch, or load the model in 16-bit or bitsandbytes 4-bit."
            )
        PACKED_SHARD_STATS.update(params = 0, bytes = 0)
        shard_packed = _shard_packed_requested()
        gguf_decided = set()
        released_packed = set()
        if shard_packed is not False and not layout.replicate_frozen and not layout.root_only:
            # Frozen FP8 weights are packed codes too (their float8 scales ride along).
            fp8 = {p for p in float8 if not p.requires_grad}
            torchao_fp8 = _shardable_float8_tensors(
                model, fp8, units + list(extra_units), _shard_world(mesh)
            ) - set(config.ignored_params or ())
            if config.shard_placement_fn is not None:
                # ShardableFloat8Tensor only splits dim 0.
                torchao_fp8 = {
                    p for p in torchao_fp8 if getattr(config.shard_placement_fn(p), "dim", 0) == 0
                }
            fp8 = {p for p in fp8 if not _is_torchao_float8_weight(p)}
            candidates = packed | fp8
            if shard_packed is None:
                # Chunks a sharded load kept are sharded whatever the estimate: decide (and count) the rest.
                preloaded = {p for p in candidates if p.__dict__.get("_unsloth_fsdp2_pending")}
                gguf, gguf_decided = _gguf_packed_shard_by_capacity(
                    model,
                    candidates - preloaded,
                    (ignored | packed | set(tables)) - preloaded,
                    units + list(extra_units),
                    device,
                    dist,
                    mesh,
                    config.mesh,
                    param_dtype,
                    off_device = {id(p) for m in cpu_tables for p in m.parameters()},
                    extra = torchao_fp8,
                )
                candidates = {
                    p for p in candidates if p in gguf or p.__dict__.get("_unsloth_fsdp2_pending")
                }
                torchao_fp8 = {p for p in torchao_fp8 if p in gguf}
            if torchao_fp8:
                from .fsdp2_float8 import make_float8_shardable

                nbytes = sum(_float8_stored_bytes(p) or 0 for p in torchao_fp8)
                make_float8_shardable(model, torchao_fp8)
                ignored.difference_update(torchao_fp8)
                announce = not torchao_fp8 <= gguf_decided
                # Drop every reference to the old parameters: each holds its whole codes until wrapped.
                gguf_decided = gguf_decided - torchao_fp8
                float8 = float8 - torchao_fp8
                gguf = None
                if announce:
                    _print_rank0(
                        f"Unsloth: native FSDP2 shards {len(torchao_fp8)} frozen load_in_fp8 weights "
                        f"({nbytes / 2**30:.2f} GiB) over the ranks, gathered code for code per unit "
                        "(UNSLOTH_FSDP2_SHARD_PACKED=0 keeps them replicated)."
                    )
                torchao_fp8 = set()  # drop the old parameter objects: they hold the whole codes
            sharded_packed = _shardable_packed_params(model, candidates, units + list(extra_units))
            if sharded_packed:
                from .fsdp2_qlora import nonfloat_param_guard

                _mark_packed_for_sharding(sharded_packed)
                _drop_packed_state_caches(model, sharded_packed)
                released_packed = sharded_packed & _gguf_packed_codes(model)
                stack.enter_context(nonfloat_param_guard())
                packed = packed - sharded_packed
                ignored.difference_update(sharded_packed)
                if not sharded_packed <= gguf_decided:
                    _print_rank0(
                        f"Unsloth: native FSDP2 shards {len(sharded_packed)} frozen packed weights "
                        f"({PACKED_SHARD_STATS['bytes'] / 2**30:.2f} GiB) over the ranks "
                        "gathered byte for byte per unit (UNSLOTH_FSDP2_SHARD_PACKED=0 keeps them replicated)."
                    )
        float8 = {p for p in float8 if p in ignored}
        if float8:
            _print_rank0(
                f"Unsloth: native FSDP2 keeps {len(float8)} frozen float8 weights replicated (FSDP2 would cast "
                "them to the gather dtype, or cannot shard them)."
            )
        float8 = set()
        if packed - gguf_decided:
            _print_rank0(
                f"Unsloth: native FSDP2 keeps {len(packed - gguf_decided)} frozen packed (integer-coded) weights "
                "replicated (UNSLOTH_FSDP2_SHARD_PACKED=1 shards them where a unit reshards after forward)."
            )
        ignored.update(packed)
        ignored.update(
            tables
        )  # frozen lookup tables: whole on every rank, never sharded / gathered / reduced
        if config.ignored_params:
            ignored.update(config.ignored_params)
        replicated = set(ignored)
        if layout.replicate_frozen:
            replicated.update(p for p in model.parameters() if not p.requires_grad)
        _refuse_units_sharing_params(model, units + list(extra_units), replicated)
        # The caller's ignored_params set follows a gathered chunk to its whole parameter, as the full
        # load's set names the live one.
        user_ignored = config.ignored_params if isinstance(config.ignored_params, set) else set()
        on_cpu = set()
        for m in cpu_tables:
            # Gather to host before any GPU gather.
            own = set(m.parameters())
            gather_replicated(
                model,
                pending,
                own,
                mesh,
                also = (replicated, ignored, user_ignored),
                device = torch.device("cpu"),
            )
            m.to("cpu")
            on_cpu.update(id(p) for p in m.parameters())
        gather_replicated(model, pending, replicated, mesh, also = (ignored, user_ignored))
        for m in cpu_tables:
            _offload_lookup_table(model, m)
        if replicated:
            if not _supports_ignored_params(fully_shard):
                raise RuntimeError(
                    f"Unsloth: native FSDP2 needs torch with fully_shard(ignored_params) (2.7+) to keep "
                    f"parameters replicated; this is torch {torch.__version__}."
                )
            placed = [p for p in replicated if id(p) not in on_cpu]
            retag = _restore_offloaded_replicated(model, placed, device, mesh)
            _place_replicated(placed, device)
            _retag_replicated(retag)
        offload_units = config.cpu_offload_units if config.cpu_offload else None
        if offload_units == "auto":
            offload_units = _auto_cpu_offload_units(
                model,
                units,
                layout,
                ignored,
                device,
                dist,
                mesh,
                config.mesh,
                param_dtype,
                config.unit_reshard_after_forward,
                (config.forward_prefetch or 0, config.backward_prefetch or 0),
                on_cpu = {id(p) for m in cpu_tables for p in m.parameters()},
                optim = config.optim,
                optim_args = config.optim_args,
            )
        wrapped = shard_model_layout(
            model,
            units,
            mp_policy,
            layout,
            mesh = mesh,
            offload_policy = offload_policy,
            offload_units = offload_units,
            ignored_params = ignored,
            extra_units = extra_units,
            fully_shard_fn = _releasing_packed(
                functools.partial(_fully_shard, fully_shard), model, released_packed
            ),
            reshard_last_block = config.reshard_last_block,
            unit_reshard_after_forward = config.unit_reshard_after_forward,
            forward_prefetch = config.forward_prefetch,
            backward_prefetch = config.backward_prefetch,
            shard_kwargs = (
                {"shard_placement_fn": config.shard_placement_fn}
                if config.shard_placement_fn is not None
                else None
            ),
        )
        finish_shard(model, pending)
        _replicate_float32_kept(model, mesh, replicated)
        for m in cpu_tables:
            m.to("cpu")  # fully_shard(root) moved its buffers (Gemma's embed_scale)
        if (
            io_tables
            and device.type == "cuda"
            and _env_tristate("UNSLOTH_FSDP2_UNSHARD_ASYNC_OP") is not False
            and hasattr(model, "_set_unshard_async_op")
        ):
            # FSDP2's own all-gather stream pool cannot reuse compute-stream frees (OOMed a T4): gather on the
            # current stream and keep overlap via explicit prefetch. Two units ahead: one ahead left the PCIe
            # all-gathers exposed on 2x T4 (Qwen3-8B 16-bit LoRA sharded: 21.0 -> 19.3 s/step at two, +0.36 GiB).
            # UNSLOTH_FSDP2_PREFETCH_FWD / _BWD set the depths (1 = the previous one-ahead prefetch).
            model._set_unshard_async_op(True)
            if (
                len(wrapped) > 1
                and not config.forward_prefetch
                and not config.backward_prefetch
                and not layout.prefetch
            ):
                from .fsdp2_perf import apply_fsdp2_prefetch, sharded_prefetch_depths
                forward_depth, backward_depth = sharded_prefetch_depths()
                apply_fsdp2_prefetch(
                    wrapped,
                    forward_depth = forward_depth,
                    backward_depth = backward_depth,
                    model = model,
                )
        model._unsloth_reshard_after_forward = False
    setattr(model, _NATIVE_FLAG, True)
    for param in model.parameters():
        # An optimizer over these is a native one even before (or without) its model is prepared.
        try:
            param._unsloth_fsdp2_native_param = True
        except Exception:
            pass
    model._unsloth_fsdp2_blocks = len(wrapped)
    model._unsloth_fsdp2_units = wrapped
    model._unsloth_fsdp2_extra_units = [u for u in extra_units if isinstance(u, FSDPModule)]
    if (input_table is None or not isinstance(input_table, FSDPModule)) and _env_tristate(
        "UNSLOTH_FSDP2_ROW_SHARDED_EMBEDDING"
    ):
        _print_rank0(
            "Unsloth: UNSLOTH_FSDP2_ROW_SHARDED_EMBEDDING=1 is ignored: the model has no trainable, untied input "
            "embedding in its own unit (sharded layout, UNSLOTH_FSDP2_SPLIT_INPUT_EMBEDDING not 0)."
        )
    if input_table is not None and isinstance(input_table, FSDPModule):
        input_table.__dict__["_unsloth_fsdp2_input_embedding_unit"] = True
        if hasattr(input_table, "set_unshard_in_backward"):
            # Embedding backward needs only ids + output grad (torchtitan's tok_embeddings).
            input_table.set_unshard_in_backward(False)
        INPUT_EMBEDDING_SPLITS[0] += 1
        _maybe_row_shard_input_embedding(input_table, mesh, mp_policy, config)
    model._unsloth_fsdp2_root_only = layout.root_only
    if config.wrap_generate and pp_stage is None:  # a pipeline stage refuses generate itself
        _wrap_generate(model)
    model._unsloth_fsdp2_mp_policy = mp_policy
    _wrap_zero_grad(model)
    _refuse_peft_unload(model)
    model._unsloth_fsdp2_replicated = sum(1 for p in model.parameters() if p in replicated)
    # The replicated-gradient average and the media agreement run over this mesh's ranks only.
    model.__dict__["_unsloth_fsdp2_mesh"] = mesh
    _post_shard(model, units, device, root_only = layout.root_only)
    if device.type != "cpu":
        from .fsdp2_half_gather import install_half_gather
        model._unsloth_fsdp2_half_gather = install_half_gather(
            model,
            param_dtype,
            agree = lambda flag: _agree_over_ranks(dist, device, [flag], config.mesh)[0],
        )
        if model._unsloth_fsdp2_half_gather:
            _print_rank0(
                f"Unsloth: native FSDP2 all-gathers {model._unsloth_fsdp2_half_gather} float32 decoder Linear "
                "weights as float16 under float16 autocast (half the bytes, bitwise the same training); "
                "UNSLOTH_FSDP2_HALF_GATHER=0 turns it off."
            )
    _patch_accumulated_grad_guard()
    _patch_mixed_dtype_accumulation_guard()
    _mark_expert_groups(model)  # before half transport binds group.post_backward per instance
    from .fsdp2_reduce import install_half_transport_reduce

    model._unsloth_fsdp2_half_transport = install_half_transport_reduce(
        [*wrapped, *model._unsloth_fsdp2_extra_units, model], enabled = half_transport
    )
    from .fsdp2_vision import install_vision_dummy

    install_vision_dummy(model)  # mixed image / text ranks
    from .fsdp2_save import install_dcp_frozen_table_state_dict

    install_dcp_frozen_table_state_dict()  # Trainer / DCP checkpoints never hold a frozen lookup table
    if qlora is not None:
        # Trainer / DCP checkpoints of the sharded 4-bit weights (fsdp2_save).
        from .fsdp2_save import install_dcp_bnb_state_dict
        install_dcp_bnb_state_dict()
    install_native_fsdp2_hooks()
    if pp_stage is not None:
        # The pipeline stage module becomes the outer FSDP2 root: one gradient reduce-scatter per step.
        pp_stage._attach_data_parallel(mesh, mp_policy)
    _enroll_block_cudagraphs(model, mesh, device, config, pp_stage)
    global _SHARDED_ANY
    _SHARDED_ANY = True  # fsdp2_launch then leaves a custom loop's Accelerator alone
    classes = sorted({type(u).__name__.removeprefix("FSDP") for u in wrapped})
    note = ""
    if qlora is not None:
        note = f", {qlora.get('params4bit', 0)} 4-bit weights packed as {'/'.join(qlora.get('storage', []))}"
    model._unsloth_fsdp2_cpu_offload_units = offload_units if config.cpu_offload else None
    if config.cpu_offload and offload_units is not None:
        offloaded = min(len(wrapped), offload_units) if not layout.root_only else 0
        note += f", CPU offload of the last {offloaded} of {len(wrapped)} blocks (the rest and the root on the GPU)"
    if layout.fits:
        shape = (
            "trainable params in one root unit"
            if layout.root_only
            else f"{len(wrapped)} blocks ({', '.join(classes) or 'none'}) + root, kept gathered"
        )
        frozen = "frozen weights replicated (never gathered)" if layout.replicate_frozen else ""
        what = f"(the model fits one GPU) {shape}{', ' + frozen if frozen else ''}"
    else:
        what = f"{len(wrapped)} blocks ({', '.join(classes) or 'none'}) + root"
    _print_rank0(
        f"Unsloth: native FSDP2 sharded {what}, over {dist.get_world_size()} ranks; gather dtype "
        f"{str(gather_dtype).replace('torch.', '') if gather_dtype is not None else 'as stored'}, reduce dtype "
        f"{str(config.reduce_dtype).replace('torch.', '')}{note}."
    )
    if not layout.fits and not config.cpu_offload:
        from .ep_native import fsdp2_offload_hint
        hint = fsdp2_offload_hint(model)
        if hint is not None:
            _print_rank0(hint)
    layout_offload.install(model)  # x tensor / pipeline parallel: this rank's whole frozen weights
    return model


# --------------------------------------------------------------------------------------------------
# Training-loop pieces: grad clipping, grad accumulation, full state dict
# --------------------------------------------------------------------------------------------------


def _group_reduces_cpu(dist, group = None):
    from torch.distributed import distributed_c10d as c10d
    try:
        pg = group if group is not None else c10d._get_default_group()
        get = getattr(pg, "_get_backend", None)
        if get is not None:
            get(torch.device("cpu"))
            return True
    except Exception:
        return False
    return dist.get_backend(group) != "nccl"


def native_clip_grad_norm_(
    parameters,
    max_norm,
    norm_type = 2.0,
):
    """Global gradient norm over DTensor (sharded) and plain gradients; clips in place and returns a
    plain tensor (the same value on every rank), matching torch.nn.utils.clip_grad_norm_ dtypes.
    Shard norms are gathered and combined by vector_norm, not summed as p-th powers: a float16
    power sum overflows from a norm of 256 where one GPU's vector_norm does not."""
    import torch.distributed as dist

    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        from torch.distributed._tensor import DTensor
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    params = [p for p in parameters if p is not None and p.grad is not None]
    norm_type = float(norm_type)
    device = None
    sharded, replicated = [], []
    # Per (mesh, mesh dims the gradient is sharded over): a user mesh may be 2-D (HSDP: replicate x
    # shard) or a submesh, and a local shard repeats along Replicate dims, so its partial norm reduces
    # over the Shard dims' groups only (what DTensor's own norm does, _NormPartial).
    groups = {}
    for p in params:
        g = p.grad
        if isinstance(g, DTensor):
            # to_local() adds an autograd op per call.
            local = getattr(g, "_local_tensor", None)
            if local is None:
                local = g.to_local()
            # FSDP2 over a tensor parallel DTensor shards it as (_)StridedShard, which newer torch does not
            # report as is_shard().
            dims = tuple(
                i for i, pl in enumerate(g.placements) if pl.is_shard() or _is_strided_shard(pl)
            )
            groups.setdefault((g.device_mesh, dims), []).append(local)
            sharded.append(local)
            device = device or local.device
        else:
            replicated.append(g)
            device = device or g.device
    if device is None:
        return torch.tensor(0.0)
    initialized = dist.is_available() and dist.is_initialized()
    if device.type == "cpu" and torch.cuda.is_available() and initialized:
        # Probe for a CPU backend, not the backend string: NCCL-only groups can't reduce host tensors.
        reduce_groups = [None] + [mesh.get_group(dim) for mesh, dims in groups for dim in dims]
        if not all(_group_reduces_cpu(dist, group) for group in reduce_groups):
            device = torch.device("cuda", torch.cuda.current_device())
    p = norm_type

    def _per_tensor(grads):
        """Per-tensor norms in each gradient's dtype, one 1-D tensor per dtype. An empty local shard
        gets the combine identity (0, or +inf for p < 0); vector_norm refuses empty tensors."""
        by_dtype = {}
        for i, g in enumerate(grads):
            by_dtype.setdefault(g.dtype, []).append(i)
        chunks = []
        for dtype, idx in by_dtype.items():
            live = [k for k, i in enumerate(idx) if grads[i].numel()]
            norms = []
            if live:
                tensors = [grads[idx[k]].detach() for k in live]
                try:
                    norms = list(torch._foreach_norm(tensors, p))
                except Exception:
                    norms = [torch.linalg.vector_norm(g, p) for g in tensors]
                if len({n.device for n in norms}) > 1:
                    norms = [n.to(device) for n in norms]
            if len(live) == len(idx):
                values = torch.stack(norms).to(device)
            else:
                # complex grads give real norms; every rank must gather the same dtype.
                norm_dtype = dtype.to_real() if dtype.is_complex else dtype
                # Host-side interleave: torch.tensor(live, device = cuda) was a blocking H2D copy per step.
                fill = torch.full((), math.inf if p < 0 else 0.0, device = device, dtype = norm_dtype)
                slots = [fill] * len(idx)
                for k, n in zip(live, norms):
                    slots[k] = n.to(device = device, dtype = norm_dtype)
                values = torch.stack(slots)
            chunks.append(values)
        return chunks

    def _over_shards(chunks, mesh, dims):
        """Full-tensor norms from local shard norms (all-gather per shard dim, then vector_norm)."""
        out = []
        for values in chunks:
            rows = values.unsqueeze(0)
            if initialized:
                for dim in dims:
                    group = mesh.get_group(dim)
                    parts = [torch.empty_like(rows) for _ in range(dist.get_world_size(group))]
                    dist.all_gather(parts, rows, group = group)
                    rows = torch.cat(parts, dim = 0)
            out.append(torch.linalg.vector_norm(rows, p, dim = 0))
        return out

    norms = _per_tensor(replicated)
    for (mesh, dims), grads in groups.items():
        norms.extend(_over_shards(_per_tensor(grads), mesh, dims))
    total = torch.linalg.vector_norm(torch.cat(norms), p)
    clip_coef = float(max_norm) / (total + 1e-6)
    clip_coef = torch.clamp(clip_coef, max = 1.0)
    grads = sharded + replicated
    if grads:
        by_device = {}
        for g in grads:
            by_device.setdefault((g.device, g.dtype), []).append(g)
        for (dev, _), group in by_device.items():
            torch._foreach_mul_(group, clip_coef.to(dev))
    return total


def _frozen_table_modules(model):
    """(name, module) of every bound parameter-free frozen lookup table (unsloth_zoo UnslothFrozenTableEmbedding:
    UNSLOTH_FROZEN_TABLE=ram / disk)."""
    return [
        (name, m)
        for name, m in model.named_modules()
        if type(m).__name__ == "UnslothFrozenTableEmbedding"
        and getattr(m, "frozen_table_store", None) is not None
    ]


def _no_table_export(destination, prefix, keep_vars):
    return None


@contextlib.contextmanager
def frozen_tables_hidden(model):
    """While collecting a state dict with torch.distributed.checkpoint.state_dict: a frozen table exports zero-copy
    views of its checkpoint files under the checkpoint's names, which are not attributes of its module, so
    get_model_state_dict (which resolves every key to an attribute) raises, and a DCP save would write the whole table.
    Inside, the tables export nothing; full_frozen_table_state adds them back where a full save needs them."""
    tables = [m for _, m in _frozen_table_modules(model)]
    for m in tables:
        m.__dict__["_save_to_state_dict"] = _no_table_export
    try:
        yield tables
    finally:
        for m in tables:
            m.__dict__.pop("_save_to_state_dict", None)


def full_frozen_table_state(model):
    """The frozen tables' exported views (no copy) under the model's state dict names, for a full save."""
    out = {}
    for name, m in _frozen_table_modules(model):
        name = _clean_fqn(
            name
        )  # the names get_model_state_dict gives the other weights (no `_orig_mod.`)
        m._save_to_state_dict(out, f"{name}." if name else "", False)
    return out


def native_full_state_dict(
    model,
    trainable_only = False,
    cpu_offload = True,
):
    """Collective over the model's mesh. Full state dict on the writer (fsdp2_save.mesh_writer_rank),
    {} on the others."""
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict

    if _is_unsloth_expert_parallel(model):
        raise NotImplementedError(
            "Unsloth: native_full_state_dict / accelerator.get_state_dict under expert parallel would hold only one "
            "rank's experts. Call model.save_pretrained(directory) or trainer.save_model(directory) on every rank, "
            "which gather them."
        )
    from .fsdp2_save import mesh_writer_rank

    writer_rank = mesh_writer_rank(model) if cpu_offload else 0
    options = StateDictOptions(
        full_state_dict = writer_rank == 0,
        cpu_offload = cpu_offload and writer_rank == 0,
        ignore_frozen_params = bool(trainable_only),
    )
    with frozen_tables_hidden(model):
        state = get_model_state_dict(model, options = options)
    if writer_rank != 0:
        state = _gather_to_writer(state, writer_rank)
    from .fsdp2_float8 import plain_float8_state

    state = plain_float8_state(state)
    if not trainable_only:
        # The tables, read from their own files where the full state dict is (never gathered): the writer, or
        # every rank without cpu_offload (full_state_dict then returns the whole state everywhere).
        dist = torch.distributed
        is_writer = (
            not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == writer_rank
        )
        if is_writer or not cpu_offload:
            state.update(full_frozen_table_state(model))
    return state


def _gather_to_writer(state, writer_rank):
    """StateDictOptions(full_state_dict, cpu_offload) for `writer_rank` instead of rank 0, which a
    sub-mesh may not contain."""
    from torch.distributed._state_dict_utils import _gather_state_dict
    return _gather_state_dict(state, cpu_offload = True, ranks_only = (writer_rank,))


def _reshard_after_forward_off(unit):
    """Keep `unit` gathered after forward: post-forward mesh None, as set_reshard_after_forward(False)
    writes. By hand since that setter is missing on torch 2.6 / 2.7 and refuses int values on restore."""
    state = unit._get_fsdp_state()
    groups = getattr(state, "_fsdp_param_groups", None)
    if groups is None:  # torch < 2.13: at most one param group
        group = getattr(state, "_fsdp_param_group", None)
        groups = [] if group is None else [group]
    previous = [(group, group.post_forward_mesh_info) for group in groups]
    auto = getattr(state, "_auto_reshard_after_forward", None)
    for group in groups:
        group.post_forward_mesh_info = None
    if auto is not None:
        state._auto_reshard_after_forward = False
    return state, auto, previous


def _reshard_after_forward_restore(unit, saved):
    state, auto, previous = saved
    for group, info in previous:
        group.post_forward_mesh_info = info
    if auto is not None:
        state._auto_reshard_after_forward = auto


def _unit_param_groups(unit):
    state = unit._get_fsdp_state()
    groups = getattr(state, "_fsdp_param_groups", None)
    if groups is None:  # torch < 2.13: at most one param group
        group = getattr(state, "_fsdp_param_group", None)
        groups = [] if group is None else [group]
    return groups


def _rebind_swapped_modules(model, units):
    """Point FSDP2 at modules swapped in after sharding. torchao's QATConfig(step = "convert")
    replaces each FakeQuantizedLinear with a new nn.Linear holding the same Parameter
    (`new.weight = old.weight`), but FSDPParam keeps the dropped module, so unshard() writes the
    gathered weight there and the live module keeps the sharded DTensor ("mixed torch.Tensor and
    DTensor"). Rebind each FSDPParam to the modules that hold its parameter now. A no-op unless a
    module was swapped."""
    owners = {}
    for module in model.modules():
        for name, param in module._parameters.items():
            if param is not None:
                owners.setdefault(id(param), []).append((module, name))
    for unit in units:
        try:
            groups = _unit_param_groups(unit)
        except Exception:
            continue
        for group in groups:
            for fsdp_param in getattr(group, "fsdp_params", None) or ():
                info = getattr(fsdp_param, "_module_info", None)
                if info is None:
                    continue
                current = []
                for attr in ("sharded_param", "_unsharded_param"):
                    param = getattr(fsdp_param, attr, None)
                    for pair in owners.get(id(param), ()) if param is not None else ():
                        if not any(pair[0] is m and pair[1] == n for m, n in current):
                            current.append(pair)
                if not current:
                    continue
                known = [(info.module, info.param_name)]
                known += list(zip(info.shared_modules, info.shared_param_names))
                if all(any(m is km and n == kn for km, kn in known) for m, n in current):
                    continue
                # Keep the original primary module when it is still in the model.
                current.sort(key = lambda pair: pair[0] is not info.module)
                fsdp_param._module_info = dataclasses.replace(
                    info,
                    module = current[0][0],
                    param_name = current[0][1],
                    shared_modules = [m for m, _ in current[1:]],
                    shared_param_names = [n for _, n in current[1:]],
                )


def _lazy_init_root(root, units):
    """FSDP2 roots at the first unit to run forward; a decode loop calling blocks would make a block root."""
    top = root if isinstance(root, _fsdp_module_class()) else next(iter(units), None)
    state = getattr(top, "_get_fsdp_state", None)
    if not callable(state):
        return
    state = state()
    if getattr(state, "_is_root", None) is None:
        state._lazy_init()


_GENERATE_GATHER_MODES = ("auto", "all", "block")


def _generate_gather_mode():
    """UNSLOTH_FSDP2_GENERATE_GATHER: "all" gathers every unit for the whole generate (no collective
    per decode step), "block" gathers one decoder block at a time, "auto" (default) gathers all
    when every rank has the free device memory for it, else keeps as many decoder blocks gathered
    as fit (the same blocks on every rank) and streams only the rest."""
    value = os.environ.get("UNSLOTH_FSDP2_GENERATE_GATHER", "auto").strip().lower() or "auto"
    if value in ("layer", "blocks", "stream"):
        value = "block"
    if value not in _GENERATE_GATHER_MODES:
        raise ValueError(
            f"Unsloth: UNSLOTH_FSDP2_GENERATE_GATHER={value} is not one of {list(_GENERATE_GATHER_MODES)}."
        )
    return value


def _unit_gathered_bytes(unit):
    """Bytes `unit.unshard()` allocates for the unit's own parameters (nested units excluded)."""
    total = 0
    for group in _unit_param_groups(unit):
        for fsdp_param in getattr(group, "fsdp_params", ()):
            size = getattr(fsdp_param, "_orig_size", None)
            sharded = getattr(fsdp_param, "sharded_param", None)
            if size is None and sharded is None:
                continue
            numel = math.prod(size) if size is not None else sharded.numel()
            dtype = getattr(fsdp_param, "param_dtype", None) or getattr(
                fsdp_param, "orig_dtype", None
            )
            if dtype is None:
                dtype = sharded.dtype
            total += numel * dtype.itemsize
    return total


def _synchronized_empty_cache():
    """`torch.cuda.empty_cache()` after a device synchronize. Under expandable segments every stream owns its own
    segment and releasing a page waits only on THAT stream, while FSDP2 allocates gathered weights and reduced
    gradients on its side streams and the default stream reads them. A grad freed by `zero_grad()` (or a weight
    freed by `reshard()`) while an optimizer / decode kernel reading it is still queued on the default stream
    (no host sync since the step, e.g. `logging_steps > 1`) could be unmapped under that kernel. Only called
    where an empty_cache runs anyway, so it adds no per-step sync."""
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def _generate_resident_override():
    """UNSLOTH_FSDP2_GENERATE_RESIDENT=N: decoder blocks kept gathered for a streamed generate. Under
    "block" exactly N (default 0: every block streams); under "auto" at most N (0 = stream every block
    whenever the whole gather does not fit, the behaviour before partial residency). Unset = None.
    Never raises: a value that is not a non-negative integer warns and counts as 0, so one rank's typo
    cannot leave its peers waiting in the plan's agreement or in a weight all-gather."""
    value = os.environ.get("UNSLOTH_FSDP2_GENERATE_RESIDENT", "").strip()
    if not value:
        return None
    try:
        n = int(value)
    except ValueError:
        n = -1
    if n < 0:
        import warnings
        warnings.warn(
            "Unsloth: UNSLOTH_FSDP2_GENERATE_RESIDENT must be a non-negative integer; keeping no decoder "
            "block resident (every block streams).",
            stacklevel = 2,
        )
        return 0
    return n


_GENERATE_PLAN_STATS = {"generates": 0, "resident_blocks": 0, "streamed_blocks": 0}


def _generate_streams_blocks(model):
    """True when generate should gather decoder blocks one at a time (see _generate_gather_plan)."""
    return _generate_gather_plan(model)[0]


def _agree_min_over_ranks(
    dist,
    device,
    values,
    mesh = None,
):
    """Elementwise MIN of a list of ints over the ranks of `mesh` (the world when None). The callers
    always pass the same fixed number of values, whatever the rank's own settings, so the reduction
    lines up on every rank. gloo groups reduce on the host."""
    group = mesh.get_group(0) if mesh is not None else None
    try:
        backend = str(dist.get_backend(group))
    except Exception:
        backend = ""
    if backend == "gloo":
        device = torch.device("cpu")
    t = torch.tensor([int(v) for v in values], dtype = torch.int64, device = device)
    if mesh is None:
        dist.all_reduce(t, op = dist.ReduceOp.MIN)
    else:
        for dim in range(mesh.ndim):
            dist.all_reduce(t, op = dist.ReduceOp.MIN, group = mesh.get_group(dim))
    return [int(v) for v in t.tolist()]


def _param_groups_or_empty(unit):
    try:
        return _unit_param_groups(unit)
    except Exception:
        return []


def _units_offload_to_cpu(units):
    """Any unit keeps its shards on the host (CPUOffloadPolicy)."""
    return any(
        getattr(fsdp_param, "offload_to_cpu", False)
        for unit in units
        for group in _param_groups_or_empty(unit)
        for fsdp_param in getattr(group, "fsdp_params", ())
    )


def _forward_prefetch_depth(units):
    """Most units any unit all-gathers ahead in its pre-forward (explicit forward prefetch, including
    the lookahead the recompute hook restores)."""
    depth = 0
    for unit in units:
        n = len(getattr(unit, "_unsloth_forward_prefetch", None) or ())
        try:
            state = unit._get_fsdp_state()
            n = max(n, len(getattr(state, "_states_to_forward_prefetch", None) or ()))
        except Exception:
            pass
        depth = max(depth, n)
    return depth


def _unsloth_fast_decode(model):
    """The model decodes through Unsloth's paged fast path (pre_patch runs it only on marked modules)."""
    if getattr(model, "_unsloth_fast_path", False):
        return True
    modules = getattr(model, "modules", None)
    if not callable(modules):
        return False
    try:
        return any(getattr(m, "_unsloth_fast_path", False) for m in modules())
    except Exception:
        return True  # cannot tell: count the larger, two-cache peak


def _generate_request_bytes(model, args, kwargs):
    """Upper estimate of the device memory one generate call allocates besides the weights: the KV cache
    as Unsloth's decode allocator sizes it (KV_CACHE_INCREMENT rows past the prompt even for a short
    generation, its growth steps and graph BUCKET rounding, plus one growth increment of headroom; this
    also covers HF generate's prompt + max_new_tokens cache) and the per-layer attention score buffer
    for batch x beams x return sequences, one decoder layer's prefill activations and the last-token
    logits (plus any scores / logits generate returns per token), times 1.25. A supplied past_key_values
    counts toward the cache length. On Unsloth's fast decode path the prefill cache, still held while the
    first decode step fills the paged one, is counted next to it. Prefill extras the call can trigger are counted too: full prompt logits
    for an explicit logits_to_keep=0 (or a model that cannot slice them), the [batch, heads, prompt, keys]
    score matrices of eager attention (also requested by output_attentions), and the routed token copies of
    a mixture-of-experts layer. None when the request's shape, the cache length, the retained outputs or
    the model's dimensions are unknown, and for vision / audio inputs, whose tower activations are not
    sized here."""
    try:
        ids = kwargs.get("input_ids")
        if ids is None:
            ids = kwargs.get("inputs")
        if ids is None and args and isinstance(args[0], torch.Tensor):
            ids = args[0]
        if ids is None:
            ids = kwargs.get("inputs_embeds")
        if not isinstance(ids, torch.Tensor) or ids.dim() < 2:
            return None
        batch, prompt = int(ids.shape[0]), int(ids.shape[1])
        # An uncached first step prefills from inputs_embeds even when shorter ids ride along.
        embeds = kwargs.get("inputs_embeds")
        if (
            isinstance(embeds, torch.Tensor)
            and embeds.dim() >= 2
            and get_cache_kwarg(kwargs) is None
        ):
            prompt = max(prompt, int(embeds.shape[1]))
        # Media prompts run a vision / audio tower in prefill whose activations depend on the media
        # shape and the tower config: decline (no block stays resident) instead of under-counting.
        for name, value in kwargs.items():
            if value is not None and (
                name.startswith(("pixel_values", "image_", "video_", "audio_"))
                or name in ("input_features", "input_values", "images", "videos")
            ):
                return None
        gen = kwargs.get("generation_config")
        if gen is None and len(args) > 1:  # generate(inputs, generation_config, ...)
            gen = args[1]
        if gen is None:
            gen = getattr(model, "generation_config", None)

        def pick(name):
            value = kwargs.get(name)
            return value if value is not None else getattr(gen, name, None)

        # Without a cache every step forwards the whole growing sequence: decline instead of under-counting.
        if pick("use_cache") is False:
            return None
        # Caches hold unseen history: count it for decode sizing, or decline if unreadable.
        cached = 0
        past = get_cache_kwarg(kwargs)
        if past is not None:
            if hasattr(past, "get_seq_length"):
                cached = int(past.get_seq_length())
            elif isinstance(past, (tuple, list)) and past and isinstance(past[0][0], torch.Tensor):
                cached = int(past[0][0].shape[-2])
            else:
                return None
        new = pick("max_new_tokens")
        if new is None:
            max_length = pick("max_length")
            if max_length is None:
                return None
            # new = max_length - prompt; cached history counts in cache rows below, not here.
            new = max(0, int(max_length) - prompt)
        # Scores: fp32 batch x vocab per token; attentions and hidden states: decline.
        retained_per_token = 0
        if pick("return_dict_in_generate"):
            if pick("output_attentions") or pick("output_hidden_states"):
                return None
            retained_per_token = int(bool(pick("output_scores"))) + int(bool(pick("output_logits")))
        batch *= max(1, int(pick("num_beams") or 1)) * max(
            1, int(pick("num_return_sequences") or 1)
        )
        config = getattr(model, "config", None)
        if config is not None and hasattr(config, "get_text_config"):
            config = config.get_text_config()
        layers = getattr(config, "num_hidden_layers", None)
        hidden = getattr(config, "hidden_size", None)
        heads = getattr(config, "num_attention_heads", None)
        vocab = getattr(config, "vocab_size", None)
        if not all(isinstance(v, int) and v > 0 for v in (layers, hidden, heads, vocab)):
            return None
        from ..utils.per_layer_config import kv_heads_and_head_dim

        kv_heads, head_dim = kv_heads_and_head_dim(config, heads, hidden)
        inter = getattr(config, "intermediate_size", None) or 4 * hidden
        dtype = getattr(config, "torch_dtype", None) or getattr(config, "dtype", None)
        width = dtype.itemsize if isinstance(dtype, torch.dtype) else 4
        from ._decode_graphs import decode_cache_rows

        rows = decode_cache_rows(cached + prompt, int(new))
        # Per layer: the paged K / V cache [rows, 2, batch, kv_heads, head_dim] and the scores
        # [batch, heads, 1, rows] alloc_decode_buffers allocates next to it.
        kv = layers * batch * rows * (2 * kv_heads * head_dim + heads) * width
        # Unsloth's fast decode path (modules marked _unsloth_fast_path) copies the prefill cache into the
        # paged one layer by layer on the first decode step while generate still holds the prefill
        # cache [batch, kv_heads, history + prompt, head_dim] per layer, so both are live at once there.
        # HF's own decode path keeps a single cache, already covered by the paged size.
        if _unsloth_fast_decode(model):
            kv += layers * batch * (cached + prompt) * 2 * kv_heads * head_dim * width
        act = batch * prompt * (4 * hidden + 3 * inter) * width
        # Prefill logits rows: generate passes logits_to_keep = 1 unless the caller set it (0 = every
        # prompt position) or the model cannot slice them. One row is inside the 2 below.
        keep = kwargs.get("logits_to_keep", kwargs.get("num_logits_to_keep"))
        supports = getattr(model, "_supports_logits_to_keep", None)
        if keep is None and callable(supports):
            try:
                keep = None if supports() else 0
            except Exception:
                keep = None
        if isinstance(keep, torch.Tensor):
            keep_rows = prompt  # positions or a mask: at most every prompt position
        elif keep is None:
            keep_rows = 1
        else:
            keep_rows = prompt if int(keep) <= 0 else int(keep)
        keep_rows = max(1, min(prompt, keep_rows))
        # Eager attention: prefill scores in model dtype, float32 softmax, then cast back.
        attn = getattr(config, "_attn_implementation", None)
        if attn == "eager" or pick("output_attentions"):
            act += batch * heads * prompt * (cached + prompt) * (2 * width + 4)
        # Prefill builds a dense [batch, 1, prompt, keys] mask (_prepare_4d_causal_attention_mask_for_sdpa)
        # unless it can be elided: an all-ones 2D mask, no cached history and keys inside the window.
        # Count the mask and its construction copies (expanded, inverted, filled) plus bool temporaries.
        mask = kwargs.get("attention_mask")
        keys = cached + prompt
        window = getattr(config, "sliding_window", None)
        dense = isinstance(mask, torch.Tensor) and (mask.dim() != 2 or not bool(mask.all()))
        dense = dense or (cached > 0 and prompt > 1)
        dense = dense or (isinstance(window, int) and window > 0 and keys >= window - 1)
        if dense:
            act += batch * prompt * keys * (3 * width + 2)
        # MoE: token copied per top-k expert (input, gate/up/act, output); fp32 router logits.
        experts = 0
        for name in ("num_experts", "num_local_experts", "n_routed_experts"):
            value = getattr(config, name, None)
            if isinstance(value, int) and value > 1:
                experts = value
                break
        if experts:
            top_k = experts
            for name in ("num_experts_per_tok", "num_experts_per_token", "moe_topk"):
                value = getattr(config, name, None)
                if isinstance(value, int) and value > 0:
                    top_k = value
                    break
            moe_inter = getattr(config, "moe_intermediate_size", None) or inter
            act += batch * prompt * (top_k * (2 * hidden + 3 * moe_inter) * width + experts * 4)
        logits = (2 + keep_rows - 1 + retained_per_token * int(new)) * batch * vocab * 4
        return int(1.25 * (kv + act + logits))
    except Exception:
        return None


def _generate_gather_plan(model, request_bytes = None):
    """(stream, resident): stream = generate gathers decoder blocks one at a time; resident = how many of
    them (the first, in decode order) stay gathered for the whole call anyway. Collective on CUDA in
    "auto" mode and whenever "block" runs distributed. Gathering every unit at once needs the whole
    model's weights on each rank next to its shards (a 12B 4-bit model after training on 2x 16 GB ran
    out of memory there), so "auto" streams unless every rank has the free memory for the whole gather;
    when streaming it keeps the longest prefix of blocks gathered that fits on every rank.

    Every rank computes its own cap and its own fits locally (nothing here raises on a bad setting),
    then one all_reduce MIN of two ints ([whole gather fits, resident blocks]) picks the plan, so ranks
    with different free memory, caps or request sizes still pick the same blocks. A prefix is counted
    as fitting only when every shorter one does, so the minimum fits on every rank. Budget for keeping
    k blocks: the larger of the up-front gather's peak (each unit's all-gather output next to its copied
    weights while the earlier ones stay held) and decode's (the k blocks plus the streamed block, its
    all-gather output and the forward-prefetch lookahead), plus a workspace of the request estimate
    (`request_bytes`, KV cache etc.; at least 1 GiB). With no estimate, "auto" keeps no block resident
    unless UNSLOTH_FSDP2_GENERATE_RESIDENT caps it explicitly. CPU-offloaded models always stream every
    block."""
    FSDPModule = _fsdp_module_class()
    if FSDPModule is None or not is_native_fsdp2(model):
        return False, 0
    mode = _generate_gather_mode()
    if mode == "all":
        return False, 0
    override = _generate_resident_override()
    units = [m for m in model.modules() if isinstance(m, FSDPModule)]
    block_lists = _stream_block_lists(model, units) if units else []
    # Decode order: the executor walks the lists in order and keeps each list's lowest indices.
    ordered = [found[i] for _, found in block_lists for i in sorted(found)]
    groups = _param_groups_or_empty(units[0]) if units else []
    mesh_info = getattr(groups[0], "mesh_info", None) if groups else None
    mesh = getattr(mesh_info, "mesh", None)
    device = getattr(groups[0], "device", None) if groups else None
    import torch.distributed as dist

    distributed = device is not None and dist.is_available() and dist.is_initialized()
    offloaded = bool(units) and _units_offload_to_cpu(units)
    if mode == "block":
        cap = 0 if offloaded else min(override or 0, len(ordered))
        if distributed:
            cap = _agree_min_over_ranks(dist, device, [0, cap], mesh)[1]
        return True, cap
    if not ordered:
        return False, 0
    if device is None or torch.device(device).type != "cuda":
        return False, 0  # host memory: keep the single gather
    if not distributed:
        return False, 0
    sizes = [_unit_gathered_bytes(unit) for unit in units]
    scratch = 1 << 30  # decode scratch
    need = sum(sizes) + max(sizes) + scratch  # gathered weights + one all-gather buffer + scratch
    limit = len(ordered) - 1  # all of them is the whole gather above
    if offloaded:
        cap = 0
    elif override is not None:
        cap = min(override, limit)
    else:
        cap = 0 if request_bytes is None else limit
    workspace = max(scratch, int(request_bytes or 0))
    size_of = {id(unit): size for unit, size in zip(units, sizes)}
    block_sizes = [size_of.get(id(unit), 0) for unit in ordered]
    fixed = sum(
        size for unit, size in zip(units, sizes) if id(unit) not in {id(b) for b in ordered}
    )
    depth = _forward_prefetch_depth(units)
    needs = []
    for k in range(cap + 1):
        streamed = {id(unit) for unit in ordered[k:]}
        held = setup = 0
        for unit, size in zip(units, sizes):
            if id(unit) in streamed:
                continue
            setup = max(setup, held + 2 * size)  # all-gather output + copied-out weights
            held += size
        ahead = min(depth, len(ordered) - k - 1)
        decode = fixed + sum(block_sizes[:k]) + (2 + ahead) * max(block_sizes[k:])
        needs.append(max(setup, decode) + workspace)
    _synchronized_empty_cache()  # follows the last step's zero_grad() with no host sync in between
    free = torch.cuda.mem_get_info(device)[0]
    resident = -1
    for k, n in enumerate(needs):
        if free < n:
            break
        resident = k
    whole, resident = _agree_min_over_ranks(dist, device, [free >= need, max(0, resident)], mesh)
    if whole:
        return False, 0
    return True, resident


def _publish_gathered_device(layer):
    """Republish the layer's execution device (`_per_layer_device`, read by per_layer_device) from its
    gathered weights. A stale cuda:0 published at load is otherwise kept when the shards sit on the
    host (CPU offload), where refresh_moved_layer_devices sees another device type and skips."""
    device = next((p.device for p in layer.parameters() if p.device.type != "meta"), None)
    d = layer.__dict__
    if device is None or d.get("_per_layer_device") == device:
        return
    d["_per_layer_device"] = device
    d["_per_layer_device_index"] = device.index if device.index is not None else device.type


class _GenerateBlockStream:
    """Stands in as `layers._unsloth_block_swap` during generate: the decode loops call enter(i) /
    leave(i) around block i, which read its weights without calling it, so the block is gathered there
    and resharded right after. No block lives on the host (`indices` is empty), so the decode loops
    still repair stale per-layer devices (refresh_moved_layer_devices) under it."""

    indices = ()
    keeps_weights_on_device = True

    def __init__(self, units):
        self.units = units  # {block index: FSDP unit}
        # CPU-offloaded shards stay on host: decode loops must not repair devices from them.
        self.keeps_weights_on_device = not _units_offload_to_cpu(units.values())

    def enter(self, index):
        unit = self.units.get(index)
        if unit is not None:
            unit.unshard()
            _publish_gathered_device(unit)

    def leave(self, index):
        unit = self.units.get(index)
        if unit is not None:
            unit.reshard()


_DECODER_PATH_ATTRS = ("model", "base_model", "transformer", "language_model", "text_model")


def _language_decoder_layers(model):
    """The language model's decoder-block ModuleList, found the way Unsloth's block swap finds it
    (unsloth_zoo.block_swap.find_decoder_layers): follow model / base_model / transformer /
    language_model to the first module with `.layers`. Registered children only (PeftModel forwards
    unknown attributes). None when there is none: vision / audio tower block lists are never picked,
    since ranks may run different towers in one generate (image prompt on one rank, text on another)."""
    current = model
    for _ in range(8):
        children = getattr(current, "_modules", None) or {}
        layers = children.get("layers")
        if isinstance(layers, nn.ModuleList):
            return layers
        nxt = next(
            (
                children[attr]
                for attr in _DECODER_PATH_ATTRS
                if isinstance(children.get(attr), nn.Module) and children[attr] is not current
            ),
            None,
        )
        if nxt is None:
            return None
        current = nxt
    return None


def _stream_block_lists(model, units):
    """[(ModuleList, {index: unit})] for the language model's decoder blocks that are FSDP units.
    Only those are streamed; every other unit (towers, projectors, embeddings, and image-only blocks
    such as Mllama's cross-attention layers, which text-only ranks skip) is gathered up front."""
    from .fsdp2_vision import _image_only_modules

    layers = _language_decoder_layers(model)
    if layers is None:
        return []
    unit_ids = {id(unit) for unit in units}
    image_only = {id(m) for m in _image_only_modules(layers)}
    blocks = {
        i: m
        for i, m in enumerate(layers)
        if id(m) in unit_ids and not any(id(s) in image_only for s in m.modules())
    }
    return [(layers, blocks)] if blocks else []


def _reshard_after_forward_on(unit):
    """Reshard `unit` after each forward (post-forward mesh = its mesh, as reshard_after_forward=True)."""
    state = unit._get_fsdp_state()
    groups = _unit_param_groups(unit)
    previous = [(group, group.post_forward_mesh_info) for group in groups]
    auto = getattr(state, "_auto_reshard_after_forward", None)
    for group in groups:
        group.post_forward_mesh_info = group.mesh_info
    if auto is not None:
        state._auto_reshard_after_forward = False
    return state, auto, previous


@contextlib.contextmanager
def native_fsdp2_unsharded(
    model,
    stream_blocks = False,
    resident_blocks = 0,
):
    """Collective (every rank must enter): gather every unit's whole weights and keep them gathered,
    for code that reads weights without calling the blocks (Unsloth's decode loop, `PeftModel.generate`,
    which skips the root's hooks, merges). Resharded on exit. A no-op for a model not sharded natively.
    stream_blocks (generate): decoder-block units stay sharded and are gathered one at a time, except
    the first `resident_blocks` of them, which are gathered up front like every other unit."""
    FSDPModule = _fsdp_module_class()
    if FSDPModule is None or not is_native_fsdp2(model):
        yield model
        return
    # Re-entrant: only the outermost enter gathers and the outermost exit reshards, per root.
    root = _native_root(model)
    depth = root.__dict__.get("_unsloth_unsharded_depth", 0)
    root.__dict__["_unsloth_unsharded_depth"] = depth + 1
    if depth > 0:
        try:
            yield model
        finally:
            root.__dict__["_unsloth_unsharded_depth"] -= 1
        return
    units = [m for m in model.modules() if isinstance(m, FSDPModule)]
    saved = {}
    streams = []
    streamed = set()
    resident_ids = set()
    try:
        _rebind_swapped_modules(root, units)
        _lazy_init_root(root, units)
        if stream_blocks:
            keep = max(0, int(resident_blocks or 0))
            for layers, blocks in _stream_block_lists(model, units):
                if layers.__dict__.get("_unsloth_block_swap", None) is not None:
                    continue
                order = sorted(blocks)
                kept, keep = order[:keep], keep - min(keep, len(order))
                resident_ids.update(id(blocks[i]) for i in kept)
                blocks = {i: blocks[i] for i in order[len(kept) :]}
                _GENERATE_PLAN_STATS["resident_blocks"] += len(kept)
                _GENERATE_PLAN_STATS["streamed_blocks"] += len(blocks)
                if not blocks:
                    continue
                streams.append(layers)
                layers.__dict__["_unsloth_block_swap"] = _GenerateBlockStream(blocks)
                streamed.update(id(unit) for unit in blocks.values())
            _GENERATE_PLAN_STATS["generates"] += 1
        # Streamed blocks may still be gathered (a forward that kept them); reshard them first.
        for unit in units:
            if id(unit) in streamed:
                unit.reshard()
        # Unshard before clearing reshard_after_forward: FSDP2 all-gathers a post-forward sharded unit over that mesh.
        for unit in units:
            if id(unit) not in streamed:
                unit.unshard()
                if id(unit) in resident_ids:
                    _publish_gathered_device(unit)  # as a streamed block does on enter
        for unit in units:
            if id(unit) in streamed:
                saved[id(unit)] = _reshard_after_forward_on(unit)
            else:
                saved[id(unit)] = _reshard_after_forward_off(unit)
        yield model
    finally:
        root.__dict__["_unsloth_unsharded_depth"] = 0
        for layers in streams:
            layers.__dict__.pop("_unsloth_block_swap", None)
        errors = []
        for unit in units:
            try:
                unit.reshard()
            except Exception as exc:
                errors.append(exc)
        for unit in units:
            if id(unit) in saved:
                _reshard_after_forward_restore(unit, saved[id(unit)])
        if streams and torch.cuda.is_available():
            _synchronized_empty_cache()  # the next whole-root gather needs its buffer in one piece
        if errors:
            raise errors[0]


def _ga_mode(model = None):
    """What non-final gradient accumulation micro-batches (Trainer / accelerate no_sync) do,
    `UNSLOTH_FSDP2_GA_SYNC`:
    "skip" = no reduce-scatter; units resharded after each backward and gathered again next micro-batch;
    "defer" = no reduce-scatter and units kept unsharded until the last micro-batch (torchtitan
      fsdp_defer_gradient_reduction): no re-all-gather, gradients bitwise equal to "skip", the gathered
      weights stay resident (sharded layout: + one compute-dtype copy of the trainable weights);
    "each" = reduce-scatter every micro-batch (torchtitan's default): no unsharded fp32 gradient
      accumulators held across micro-batches, the leanest and the slowest;
    "auto" (default) = "defer" for the fit layout (its units already stay gathered from forward to
      backward, so keeping them gathered adds no peak memory); "each" for the sharded full fine-tune
      ("skip" would hold every whole fp32 gradient on every rank, ~100 GiB for 27B); else "skip", except
      that units whose own parameters are mostly trainable (the root holding trainable embed_tokens /
      lm_head, ~4 GiB of whole fp32 gradients for a Llama-8B vocab) still reduce-scatter every
      micro-batch. An explicit "skip" skips every unit."""
    mode = os.environ.get("UNSLOTH_FSDP2_GA_SYNC", "auto").strip().lower() or "auto"
    if mode in ("skip", "defer", "each"):
        return mode
    layout = getattr(model, "_unsloth_fsdp2_layout", None) if model is not None else None
    if not isinstance(layout, dict):
        return "skip"
    if layout.get("fits"):
        return "defer"
    return "each" if _mostly_trainable(model) else "skip"


def _mostly_trainable(model):
    trainable = frozen = 0
    for p in model.parameters():
        if p.requires_grad and _floating(p):
            trainable += p.numel()
        else:
            frozen += p.numel()
    return trainable > frozen


def _mostly_trainable_units(model):
    """FSDP units of `model` whose own parameters (not those of nested units) are mostly trainable."""
    FSDPModule = _fsdp_module_class()
    if FSDPModule is None:
        return []
    found = []
    for unit in (m for m in model.modules() if isinstance(m, FSDPModule)):
        nested = set()  # parameters owned by this unit's descendant units
        for child in unit.modules():
            if child is not unit and isinstance(child, FSDPModule):
                nested.update(id(p) for p in child.parameters())
        for child in unit.modules():
            if child.__dict__.get(_SPLIT_COPY_ORIGINAL, False):
                nested.update(id(p) for p in child.parameters(recurse = False))
        trainable = frozen = 0
        for p in unit.parameters():
            if id(p) in nested:
                continue
            if p.requires_grad and _floating(p):
                trainable += p.numel()
            else:
                frozen += p.numel()
        # modules_to_save keeps a frozen original next to each trainable copy: half and half.
        if trainable and trainable * 2 >= frozen:
            found.append(unit)
    return found


def _fsdp_states(model):
    seen, states = set(), []
    for module in model.modules():
        get = getattr(module, "_get_fsdp_state", None)
        if get is None:
            continue
        try:
            state = get()
        except Exception:
            continue
        if state is not None and id(state) not in seen:
            seen.add(id(state))
            states.append(state)
    return states


def _groups_of(state):
    groups = getattr(state, "_fsdp_param_groups", None)
    if groups is None:  # torch <= 2.9: one group per state
        group = getattr(state, "_fsdp_param_group", None)
        groups = [] if group is None else [group]
    return list(groups)


def _idle_state():
    try:
        return _fsdp_private("_fsdp_common").TrainingState.IDLE
    except Exception:
        return None


def _iteration_dirty(model):
    """True when an aborted forward / backward left FSDP2 mid-iteration."""
    idle = _idle_state()
    for state in _fsdp_states(model):
        ctx = getattr(state, "_state_ctx", None)
        if ctx is not None and (
            getattr(ctx, "post_backward_final_callback_queued", False)
            or getattr(ctx, "iter_forward_root", None) is not None
        ):
            return True
        for group in _groups_of(state):
            if idle is not None and getattr(group, "_training_state", idle) != idle:
                return True
            for fsdp_param in getattr(group, "fsdp_params", ()):
                if getattr(fsdp_param, "unsharded_accumulated_grad", None) is not None:
                    return True
                unsharded = getattr(fsdp_param, "_unsharded_param", None)
                if getattr(unsharded, "grad", None) is not None:
                    return True
    return False


def _reset_native_iteration(model):
    """Drop an abandoned gradient accumulation window. Otherwise the root stays gathered (zero_grad
    misses the sharded grads) and partial unsharded grads are reduced into the next step. torch's
    reset_iter_state leaves those grads in place, so they are freed here too."""
    states = _fsdp_states(model)
    if not states:
        return False
    root = states[0]
    reset = getattr(root, "_reset_iter_state", None)
    done = False
    if callable(reset) and _TORCH_RESET_ITER_STATE:
        try:
            reset()
            done = True
        except Exception:
            done = False
    idle = _idle_state()
    for state in states:
        if not done:
            modules_to_run = getattr(state, "_modules_to_run_forward", None)
            if modules_to_run is not None:
                modules_to_run.clear()
            if idle is not None:
                state._training_state = idle
        for group in _groups_of(state):
            for fsdp_param in getattr(group, "fsdp_params", ()):
                try:
                    fsdp_param.unsharded_accumulated_grad = None
                except AttributeError:  # torch 2.15+: a read-only view of the unsharded grad
                    pass
                unsharded = getattr(fsdp_param, "_unsharded_param", None)
                if unsharded is not None:
                    unsharded.grad = None
            if done:
                continue
            gathered = getattr(group, "_all_gather_result", None)
            work = getattr(gathered, "all_gather_work", None)
            if callable(getattr(work, "wait", None)):
                try:
                    work.wait()  # an in-flight all-gather must not write into freed memory
                except Exception:
                    pass
            for name in ("_all_gather_result", "_post_reduce_event", "_partial_reduce_output"):
                if hasattr(group, name):
                    setattr(group, name, None)
            post_forward = getattr(group, "_post_forward_indices", None)
            if post_forward is not None:
                post_forward.clear()
            if idle is not None:
                group._training_state = idle
            to_sharded = getattr(group, "_to_sharded", None)
            try:
                to_sharded() if callable(to_sharded) else group.reshard()
            except Exception:
                pass
    if not done:
        ctx = getattr(root, "_state_ctx", None)
        if ctx is not None:
            ctx.iter_forward_root = None
            ctx.post_backward_final_callback_queued = False
        comm = getattr(root, "_comm_ctx", None)
        order = getattr(comm, "post_forward_order", None)
        if order is not None:
            order.clear()
    FSDP2_GA_RESETS[0] += 1
    return True


# torch >= 2.13 ships FSDPModule.reset_iter_state; False forces the manual path (tests).
_TORCH_RESET_ITER_STATE = True
FSDP2_GA_RESETS = [0]


def _wrap_zero_grad(model):
    """zero_grad after an aborted step (auto_find_batch_size retry, caught error) resets it first.
    Patched on the root's per-class FSDP subclass, native roots only."""
    cls = type(model)
    original = cls.zero_grad
    if not getattr(original, _PATCHED, False):

        @functools.wraps(original)
        def zero_grad(self, *args, **kwargs):
            if getattr(self, _NATIVE_FLAG, False) and _iteration_dirty(self):
                _reset_native_iteration(self)
            return original(self, *args, **kwargs)

        setattr(zero_grad, _PATCHED, True)
        cls.zero_grad = zero_grad
    # unsloth_zoo fast_grad_params binds an instance zero_grad on loaded models, shadowing the class patch.
    # Rebound as a method of model so deepcopy rebinds it to the copy instead of resetting the original.
    bound = model.__dict__.get("zero_grad")
    inner = getattr(bound, "__func__", None)
    if (
        inner is not None
        and getattr(bound, "__self__", None) is model
        and not getattr(inner, _PATCHED, False)
    ):

        @functools.wraps(inner)
        def instance_zero_grad(self, *args, **kwargs):
            if getattr(self, _NATIVE_FLAG, False) and _iteration_dirty(self):
                _reset_native_iteration(self)
            return inner(self, *args, **kwargs)

        setattr(instance_zero_grad, _PATCHED, True)
        model.__dict__["zero_grad"] = types.MethodType(instance_zero_grad, model)


@contextlib.contextmanager
def _no_grad_sync(model):
    mode = _ga_mode(model)
    if mode == "each":
        yield
        return
    defer = mode == "defer" and hasattr(model, "set_reshard_after_backward")
    model.set_requires_gradient_sync(False)
    if mode == "skip" and os.environ.get("UNSLOTH_FSDP2_GA_SYNC", "auto").strip().lower() in (
        "",
        "auto",
    ):
        # Skipping a mostly trainable unit holds its whole fp32 gradient on every rank between
        # micro-batches; reduce-scattering it each time keeps only the 1 / world shard (same sum).
        for unit in _mostly_trainable_units(model):
            try:
                unit.set_requires_gradient_sync(True, recurse = False)
            except TypeError:  # no per-unit switch on this torch: skip it like the rest
                break
    if defer:
        model.set_reshard_after_backward(False)
        if hasattr(model, "set_is_last_backward"):
            model.set_is_last_backward(False)
    model.__dict__["_unsloth_ga_no_sync"] = True  # fsdp2_save._fsdp_grad_sync_deferred
    try:
        yield
    except BaseException:
        try:
            _reset_native_iteration(model)
        except Exception:
            pass
        raise
    finally:
        model.__dict__.pop("_unsloth_ga_no_sync", None)
        model.set_requires_gradient_sync(True)
        if defer:
            model.set_reshard_after_backward(True)
            if hasattr(model, "set_is_last_backward"):
                model.set_is_last_backward(True)


def _native_models(accelerator):
    return [m for m in getattr(accelerator, "_models", []) if is_native_fsdp2(m)]


# Set by Trainer.create_accelerator_and_postprocess on the accelerator a Trainer owns.
_TRAINER_ACCELERATOR = "_unsloth_fsdp2_trainer_accelerator"

_CUSTOM_LOOP_REFUSAL = (
    "Unsloth: native FSDP2 (UNSLOTH_FSDP2=1 / shard_model) supports the Hugging Face / TRL Trainer, "
    "and plain PyTorch loops over shard_model(model) with the native helpers "
    "(unsloth.models.fsdp2_native: native_clip_grad_norm_, native_full_state_dict, "
    "native_save_optimizer, native_load_model_checkpoint, native_load_optimizer). "
    "accelerator.prepare() of a natively sharded model or its optimizer outside a Trainer is not "
    "supported: accelerate would treat the sharded model as unsharded (FP8 conversion, save_state / "
    "load_state, device placement). Drop accelerator.prepare for the model and optimizer, or use "
    "UNSLOTH_FSDP2_BACKEND=accelerate for an accelerate-managed FSDP2 loop."
)


def _native_object(obj):
    """A natively sharded model (or a wrapper of one), an optimizer over its parameters, or an LR
    scheduler over such an optimizer."""
    if isinstance(obj, nn.Module):
        return is_native_fsdp2(obj)
    if isinstance(obj, torch.optim.Optimizer) or hasattr(obj, "param_groups"):
        return _native_optimizer(obj)
    inner = getattr(obj, "optimizer", None)
    return inner is not None and hasattr(inner, "param_groups") and _native_optimizer(inner)


def _accelerator_fp8(accelerator):
    """accelerate converts Linear layers to FP8 (Transformer Engine / torchao / MS-AMP) inside
    Accelerator.prepare, before prepare_model."""
    if str(getattr(accelerator, "mixed_precision", "no") or "no").lower() == "fp8":
        return True
    try:
        backend = accelerator.fp8_backend
    except Exception:
        return False
    backend = getattr(backend, "value", backend)
    return backend is not None and str(backend).strip().upper() not in ("", "NO", "NONE")


def _refuse_untrusted_accelerator(accelerator, objects):
    """Native objects are prepared only by a Trainer's accelerator, never with FP8 conversion."""
    if not any(_native_object(obj) for obj in objects):
        return
    if not getattr(accelerator, _TRAINER_ACCELERATOR, False):
        raise RuntimeError(_CUSTOM_LOOP_REFUSAL)
    if _accelerator_fp8(accelerator):
        raise RuntimeError(
            "Unsloth: native FSDP2 cannot train with accelerate's FP8 (mixed_precision = 'fp8' or "
            "ACCELERATE_FP8_BACKEND): accelerate converts the layers after Unsloth sharded them. Use "
            "bf16 / fp16, or UNSLOTH_FSDP2_BACKEND=accelerate."
        )


def split_param_groups(params_or_groups):
    """Optimizer parameter groups for a natively sharded model: foreach / fused optimizer kernels cannot
    take DTensor (sharded) and plain (replicated) tensors in one list, so each group comes back as one
    group per kind with the same hyperparameters. Takes `model.parameters()` (or any iterable of
    tensors) or a list of group dicts. Build the optimizer from this before an LR scheduler:
    `torch.optim.AdamW(split_param_groups(p for p in model.parameters() if p.requires_grad), lr = ...)`."""
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        from torch.distributed._tensor import DTensor
    items = list(params_or_groups)
    if items and not isinstance(items[0], dict):
        items = [{"params": items}]
    out = []
    for group in items:
        params = list(group["params"])
        sharded = [p for p in params if isinstance(p, DTensor)]
        plain = [p for p in params if not isinstance(p, DTensor)]
        rest = {k: v for k, v in group.items() if k != "params"}
        out.extend({**rest, "params": kind} for kind in (sharded, plain) if kind)
        if not params:
            out.append({**rest, "params": []})
    return out


def _mixed_param_groups(optimizer):
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        from torch.distributed._tensor import DTensor
    groups = getattr(_inner_optimizer(optimizer), "param_groups", None) or []
    return sum(
        1
        for g in groups
        if any(isinstance(p, DTensor) for p in g["params"])
        and any(not isinstance(p, DTensor) for p in g["params"])
    )


def _split_mixed_param_groups(optimizer):
    """Split mixed DTensor / plain groups in place (split_param_groups). Before the first step only,
    and only where no LR scheduler was built yet (the Trainer refuses a prebuilt pair)."""
    groups = getattr(optimizer, "param_groups", None)
    if not groups or getattr(optimizer, "state", None):
        return 0
    splits = _mixed_param_groups(optimizer)
    if splits:
        optimizer.param_groups[:] = split_param_groups(groups)
    return splits


def _install_accelerate_hooks():
    try:
        from accelerate import Accelerator
    except Exception:
        return False
    if getattr(Accelerator, _PATCHED, False):
        return True

    original_prepare = Accelerator.prepare

    @functools.wraps(original_prepare)
    def prepare(self, *args, **kwargs):
        # Before accelerate's FP8 conversion, which runs here ahead of prepare_model.
        _refuse_untrusted_accelerator(self, args)
        return original_prepare(self, *args, **kwargs)

    original_prepare_model = Accelerator.prepare_model

    @functools.wraps(original_prepare_model)
    def prepare_model(
        self,
        model,
        device_placement = None,
        evaluation_mode = False,
    ):
        if not is_native_fsdp2(model):
            return original_prepare_model(
                self, model, device_placement = device_placement, evaluation_mode = evaluation_mode
            )
        _refuse_untrusted_accelerator(self, [model])
        # Sharded by Unsloth: skip placement and DDP / FSDP wrap; keep autocast on forward.
        if getattr(model, "_is_accelerate_prepared", False):
            if model not in self._models:
                self._models.append(model)
            return model
        return original_prepare_model(self, model, device_placement = False, evaluation_mode = True)

    original_no_sync = Accelerator.no_sync

    @contextlib.contextmanager
    def no_sync(self, model):
        target = model
        if not is_native_fsdp2(target):
            with original_no_sync(self, model):
                yield
            return
        root = (
            getattr(target, "module", None) if not getattr(target, _NATIVE_FLAG, False) else target
        )
        root = root if root is not None else target
        with _no_grad_sync(root):
            yield

    no_sync.__doc__ = original_no_sync.__doc__

    original_clip = Accelerator.clip_grad_norm_

    @functools.wraps(original_clip)
    def clip_grad_norm_(
        self,
        parameters,
        max_norm,
        norm_type = 2,
    ):
        if not _native_models(self):
            return original_clip(self, parameters, max_norm, norm_type = norm_type)
        self.unscale_gradients()
        return native_clip_grad_norm_(list(parameters), max_norm, norm_type)

    original_prepare_optimizer = Accelerator.prepare_optimizer

    @functools.wraps(original_prepare_optimizer)
    def prepare_optimizer(self, optimizer, *args, **kwargs):
        # Optimizer params too: prepare(optimizer, model) can run before _models lists it.
        native = bool(_native_models(self)) or _native_optimizer(optimizer)
        if native:
            _refuse_untrusted_accelerator(self, [optimizer] if _native_optimizer(optimizer) else [])
            _refuse_bnb_optimizer_instance(optimizer)
            from .fsdp2_torchao_optim import prepare_torchao_dtensor_optimizer

            prepare_torchao_dtensor_optimizer(optimizer)
        if native and _mixed_param_groups(optimizer):
            if getattr(_inner_optimizer(optimizer), "state", None):
                # Split drops per-parameter state; a mixed group breaks foreach / fused steps.
                raise RuntimeError(_MIXED_GROUPS_REFUSAL)
        if native and _split_mixed_param_groups(getattr(optimizer, "optimizer", optimizer)):
            _print_rank0(
                "Unsloth: native FSDP2 split optimizer groups mixing sharded and replicated parameters "
                "after the optimizer was built; an LR scheduler built before this keeps the old groups."
            )
        return original_prepare_optimizer(self, optimizer, *args, **kwargs)

    original_get_state_dict = Accelerator.get_state_dict

    @functools.wraps(original_get_state_dict)
    def get_state_dict(
        self,
        model,
        unwrap = True,
    ):
        if not is_native_fsdp2(model):
            return original_get_state_dict(self, model, unwrap = unwrap)
        # accelerate's non-FSDP branch would return this rank's DTensor shards. Collective: the full
        # state dict on rank 0, {} elsewhere (save_model writes from the main process only).
        return native_full_state_dict(_native_root(model))

    def _refuse_state(name, original):
        @functools.wraps(original)
        def wrapped(self, *args, **kwargs):
            if _native_models(self) or any(
                _native_optimizer(o) for o in getattr(self, "_optimizers", [])
            ):
                raise RuntimeError(
                    f"Unsloth: accelerator.{name}() would save / load each natively sharded model and "
                    "optimizer as this rank's DTensor shards (accelerate treats the model as unsharded). "
                    "Use unsloth.models.fsdp2_native.native_full_state_dict / native_save_optimizer and "
                    "native_load_model_checkpoint / native_load_optimizer (collective), "
                    "accelerator.save_model / get_state_dict (full weights), or Trainer checkpoints."
                )
            return original(self, *args, **kwargs)

        return wrapped

    Accelerator.get_state_dict = get_state_dict
    Accelerator.save_state = _refuse_state("save_state", Accelerator.save_state)
    Accelerator.load_state = _refuse_state("load_state", Accelerator.load_state)
    Accelerator.prepare = prepare
    Accelerator.prepare_model = prepare_model
    Accelerator.prepare_optimizer = prepare_optimizer
    Accelerator.no_sync = no_sync
    Accelerator.clip_grad_norm_ = clip_grad_norm_
    setattr(Accelerator, _PATCHED, True)
    return True


# --------------------------------------------------------------------------------------------------
# Checkpoint resume: optimizer state and model weights of a sharded model
# --------------------------------------------------------------------------------------------------

_OPTIMIZER_NAME = "optimizer.pt"
_SCHEDULER_NAME = "scheduler.pt"


def _native_root(model):
    """The module shard_model wrapped (the Trainer may hold it directly, under `.module`, or under
    torch.compile's `_orig_mod`). Wrappers are peeled by their registered child, not by attribute
    lookup: OptimizedModule (and PeftModel) forward unknown attributes, so the wrapper itself would
    answer the native flag."""
    current = model
    for _ in range(8):
        children = getattr(current, "_modules", None) or {}
        inner = next(
            (
                children[attr]
                for attr in ("_orig_mod", "module")
                if isinstance(children.get(attr), nn.Module)
                and getattr(children[attr], _NATIVE_FLAG, False)
            ),
            None,
        )
        if inner is None:
            break
        current = inner
    return current


def _inner_optimizer(optimizer):
    """accelerate's AcceleratedOptimizer wraps the torch optimizer as `.optimizer`."""
    while isinstance(getattr(optimizer, "optimizer", None), torch.optim.Optimizer):
        optimizer = optimizer.optimizer
    return optimizer


@contextlib.contextmanager
def _host_state_gatherable(optimizer):
    """UNSLOTH_OFFLOAD_OPTIMIZER_STATE keeps a DTensor state's local shard in host memory under its original
    (device) wrapper. torch's full state gather moves a DTensor to its mesh's device only when the wrapper
    reports another device, so it would hand NCCL a host tensor. For the gather each such state is wrapped
    with its host device instead: torch then moves it to the device one tensor at a time, and the offloaded
    state (the objects the offloader tracks) is put back afterwards."""
    from .fsdp2_save import _dtensor_class

    DTensor = _dtensor_class()
    swapped = []
    if DTensor is not None:
        for state in list(getattr(optimizer, "state", {}).values()):
            if not isinstance(state, dict):
                continue
            for key, value in list(state.items()):
                if isinstance(value, DTensor) and value._local_tensor.device != value.device:
                    state[key] = DTensor(
                        value._local_tensor, value._spec, requires_grad = value.requires_grad
                    )
                    swapped.append((state, key, value))
    try:
        yield
    finally:
        for state, key, value in swapped:
            state[key] = value


def _wait_packed_state(state):
    """Rebuild each packed (torchao) state whose inner tensors the full gather left as unwaited
    AsyncCollectiveTensors: nothing waits them, and torch.load(weights_only = True) refuses the file."""
    try:
        from torch.distributed._functional_collectives import AsyncCollectiveTensor
    except ImportError:
        return 0
    rebuilt = 0
    for entry in ((state or {}).get("state") or {}).values():
        if not isinstance(entry, dict):
            continue
        for key, value in list(entry.items()):
            flatten = getattr(value, "__tensor_flatten__", None)
            if (
                not isinstance(value, torch.Tensor)
                or flatten is None
                or isinstance(value, AsyncCollectiveTensor)
            ):
                continue
            names, attributes = flatten()
            inner = {name: getattr(value, name) for name in names}
            if not any(isinstance(t, AsyncCollectiveTensor) for t in inner.values()):
                continue
            inner = {
                name: t.wait() if isinstance(t, AsyncCollectiveTensor) else t
                for name, t in inner.items()
            }
            entry[key] = type(value).__tensor_unflatten__(
                inner, attributes, value.shape, value.stride()
            )
            rebuilt += 1
    return rebuilt


def _uneven_dtensor(value):
    sizes = list(value.shape)
    for axis, placement in enumerate(value.placements):
        # fully_shard over a TP-sharded weight gives _StridedShard, which is_shard() misses.
        if placement.is_shard() or _is_strided_shard(placement):
            ways = value.device_mesh.size(axis)
            if sizes[placement.dim] % ways:
                return True
            sizes[placement.dim] //= ways
    return False


def _float32_uneven_torchao_moments(optimizer, state_dict):
    """Packing depends on local element count, so unevenly split torchao moments reach the gather as float32."""
    from torch.distributed.tensor import DTensor
    from .portable_resume import _TORCHAO_MOMENTS, _dense

    changed = {}
    for index, entry in (state_dict.get("state") or {}).items():
        if not isinstance(entry, dict):
            continue
        for key in _TORCHAO_MOMENTS.keys() & entry.keys():
            value = entry[key]
            if (
                isinstance(value, DTensor)
                and type(value._local_tensor) is not torch.Tensor
                and _uneven_dtensor(value)
            ):
                changed.setdefault(index, dict(entry))[key] = _dense(value)
    if changed:
        return {**state_dict, "state": {**state_dict["state"], **changed}}
    return None


@contextlib.contextmanager
def _torchao_full_export(optimizer):
    from .portable_resume import _torchao_low_bit
    if not _torchao_low_bit(optimizer):
        yield
        return
    with optimizer.register_state_dict_post_hook(_float32_uneven_torchao_moments):
        yield


def native_save_optimizer(
    model,
    optimizer,
    path = None,
    should_save = None,
):
    """Collective (every rank must call): the full, unsharded optimizer state keyed by parameter FQN
    (`get_optimizer_state_dict(full_state_dict, cpu_offload)`), written to `path` by
    fsdp2_save.mesh_writer_rank. A plain `optimizer.state_dict()` on rank 0 holds only rank 0's
    DTensor shards, so a resume from it is wrong."""
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_optimizer_state_dict

    model = _native_root(model)
    optimizer = _inner_optimizer(optimizer)
    from .fsdp2_save import _dist, _wait_for_writer, mesh_writer_rank

    writer_rank = mesh_writer_rank(model)
    from .fsdp2_bnb_optim import full_cpu_state_export

    export = full_cpu_state_export(optimizer, writer_rank)
    with export, _host_state_gatherable(optimizer), _torchao_full_export(optimizer):
        state = get_optimizer_state_dict(
            model,
            optimizer,
            options = StateDictOptions(
                full_state_dict = writer_rank == 0, cpu_offload = writer_rank == 0
            ),
        )
        if writer_rank != 0:
            state = _gather_to_writer(state, writer_rank)
    _wait_packed_state(state)
    # Keep the standard dense Adam entries portable. Only an AdamW4bit restart on matching
    # shards needs the extra float per block to undo roundoff in the first-moment scale.
    scales = {
        name: entry.pop("_unsloth_m_scale")
        for name, entry in ((state or {}).get("state") or {}).items()
        if isinstance(entry, dict) and "_unsloth_m_scale" in entry
    }
    if scales:
        state["_unsloth_m_scale"] = scales
    dist = _dist()
    if should_save is None or writer_rank != 0:
        # Only the sub-mesh writer holds the state; a global-rank-0 should_save would write nothing.
        should_save = dist is None or dist.get_rank() == writer_rank
    if path is None:
        return state
    writer = bool(should_save)
    failure = None
    try:
        if writer:
            # Through a temp file: a failed write (full disk) leaves the previous optimizer.pt whole.
            from .tp_native import _atomic_torch_save
            _atomic_torch_save(state, path)
    except BaseException as exc:
        failure = exc
        raise
    finally:
        if dist is not None:
            # The other ranks wait for the write, so no later collective overtakes it. A store key,
            # not a barrier: a large full-finetuning state can take longer to write than the
            # collective timeout. Every rank passes the same path (the Trainer does). A failed
            # write raises on every rank.
            _wait_for_writer(dist, writer, writer_rank, failed = failure)
    return state


def _has_shardable_optimizer_state(state):
    """True if any per-parameter tensor is non-scalar (Adam moments, SGD momentum); `step` stays whole."""
    for entry in (state.get("state") or {}).values():
        values = entry.values() if isinstance(entry, dict) else (entry,)
        if any(isinstance(v, torch.Tensor) and v.dim() > 0 for v in values):
            return True
    return False


def _dense_packed_moments(state):
    """(copy of `state` with packed (torchao) moments as float32, {name: {key: packed}})."""
    entries = state.get("state") if isinstance(state, dict) else None
    if not isinstance(entries, dict):
        return state, {}
    from .portable_resume import _dense

    out, packed = None, {}
    for name, entry in entries.items():
        if not isinstance(entry, dict):
            continue
        for key, value in entry.items():
            if not isinstance(value, torch.Tensor) or type(value) is torch.Tensor:
                continue
            dense = _dense(value)
            if dense is value:
                continue
            if out is None:
                out = dict(entries)
            if out[name] is entry:
                out[name] = dict(entry)
            out[name][key] = dense
            packed.setdefault(name, {})[key] = value
    return (state if out is None else {**state, "state": out}), packed


def _restore_packed_slices(root, optimizer, packed):
    """Copy this rank's Shard(0) slice of each saved packed moment into its packed state: requantizing the
    float32 copy moves the block scales. States torchao keeps float32 here keep the float32 load."""
    if not packed:
        return 0
    from torch.distributed.tensor import DTensor

    try:
        from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
    except ImportError:
        return 0
    params = {}
    for name, param in root.named_parameters(remove_duplicate = False):
        params.setdefault(_clean_fqn(name), param)
    restored = 0
    for name, saved in packed.items():
        param = params.get(name)
        entry = optimizer.state.get(param) if param is not None else None
        if not entry:
            continue
        for key, whole in saved.items():
            target = entry.get(key)
            local = target.to_local() if isinstance(target, DTensor) else target
            if type(local) is not type(whole) or not hasattr(local, "__tensor_flatten__"):
                continue
            piece = whole
            if isinstance(param, DTensor):
                if not all(p.is_replicate() or p.is_shard(0) for p in param.placements):
                    continue
                shape, offset = compute_local_shape_and_global_offset(
                    param.shape, param.device_mesh, param.placements
                )
                try:
                    piece = whole[offset[0] : offset[0] + shape[0]]
                except ValueError:  # not on a quantization block boundary
                    continue
            names, _ = local.__tensor_flatten__()
            if any(getattr(local, n).shape != getattr(piece, n).shape for n in names):
                continue
            with torch.no_grad():
                for n in names:
                    getattr(local, n).copy_(getattr(piece, n))
            restored += 1
    return restored


def _tensor_devices(values):
    return {
        v.device
        for v in values
        if isinstance(v, torch.Tensor) and v.dim() > 0 and v.device.type != "meta"
    }


def _distribute_like(value, target):
    if not isinstance(value, torch.Tensor):
        return value
    if value.dim() == 0:
        return value.cpu()
    if target is None or not isinstance(target, torch.Tensor):
        return value
    from torch.distributed.tensor import DTensor, distribute_tensor

    if isinstance(target, DTensor):
        if isinstance(value, DTensor):
            return value
        return distribute_tensor(
            value.detach().to(target.to_local().device), target.device_mesh, target.placements
        )
    return value.detach().to(target.device)


def _model_tensors_by_fqn(root):
    out = {}
    for name, value in root.named_parameters(remove_duplicate = False):
        out.setdefault(_clean_fqn(name), value)
    for name, value in root.named_buffers(remove_duplicate = False):
        out.setdefault(_clean_fqn(name), value)
    return out


def _mixed_device_model(root):
    tensors = _model_tensors_by_fqn(root)
    return tensors if len(_tensor_devices(tensors.values())) > 1 else None


def _mixed_device_optimizer_state(root, optimizer):
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_optimizer_state_dict

    local = get_optimizer_state_dict(
        root, optimizer, options = StateDictOptions(full_state_dict = False)
    )
    values = [
        v
        for entry in (local.get("state") or {}).values()
        for v in (entry.values() if isinstance(entry, dict) else (entry,))
    ]
    return local if len(_tensor_devices(values)) > 1 else None


def _local_slice_of(
    value,
    like,
    dtype = None,
):
    try:
        from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
    except ImportError:
        from torch.distributed._tensor._utils import compute_local_shape_and_global_offset
    from ..optimizers import muon as _muon

    local = like.to_local()
    shape, offset = compute_local_shape_and_global_offset(
        like.shape, like.device_mesh, like.placements
    )
    if tuple(shape) != tuple(local.shape):
        return None
    index = tuple(slice(o, o + n) for o, n in zip(offset, shape))
    piece = (
        value[index]
        .to(device = local.device, dtype = like.dtype if dtype is None else dtype)
        .contiguous()
    )
    return _muon._dtensor_from_local(
        piece, like.device_mesh, like.placements, like.shape, like.stride()
    )


def _place_full_momentum(
    inner,
    root = None,
    state = None,
):
    """Drop the zero 8-bit codes torch's full-state load keeps beside the momentum, or the step restarts at zero."""
    if not hasattr(inner, "momentum_8bit"):
        return
    from ..optimizers import muon as _muon

    eight = bool(inner.__dict__.get("momentum_8bit", False))
    floor = _muon._muon_8bit_min_numel() if eight else 0
    sr = inner.__dict__.get("_unsloth_sr_muon") if eight else None
    muon_ids = (
        {
            id(p)
            for group in inner.param_groups
            if group.get("use_muon", False)
            for p in group["params"]
        }
        if eight
        else ()
    )
    saved_steps = set()
    if eight and root is not None and isinstance(state, dict):
        saved_state = state.get("state") or {}
        for name, param in root.named_parameters():
            saved_entry = saved_state.get(_clean_fqn(name))
            if isinstance(saved_entry, dict) and "momentum_8bit_step" in saved_entry:
                saved_steps.add(id(param))
    for param, entry in inner.state.items():
        full = entry.get("momentum_buffer") if isinstance(entry, dict) else None
        if full is None:
            continue
        for key in ("momentum_q", "momentum_absmax", "momentum_8bit_index"):
            entry.pop(key, None)
        if id(param) not in saved_steps:
            entry.pop("momentum_8bit_step", None)
        if (
            type(full) is torch.Tensor
            and _muon._is_dtensor(param)
            and tuple(full.shape) == tuple(param.shape)
        ):
            keep_fp32 = (
                eight
                and id(param) in muon_ids
                and full.dtype == torch.float32
                and _muon._q8_eligible(param, floor, sr)
            )
            placed = _local_slice_of(full, param, dtype = torch.float32 if keep_fp32 else None)
            if placed is not None:
                entry["momentum_buffer"] = placed


def _q8_full_momentum_for_targets(root, inner, state):
    """Decode whole-saved 8-bit momentum for full-momentum targets; torch's full-state load can't place the codes."""
    if not hasattr(inner, "momentum_8bit"):
        return state
    from ..optimizers import muon as _muon
    from ..optimizers.muon_8bit import q8_dequantize

    eight = bool(inner.__dict__.get("momentum_8bit", False))
    floor = _muon._muon_8bit_min_numel()
    sr = inner.__dict__.get("_unsloth_sr_muon")
    params = _model_tensors_by_fqn(root)
    changed = {}
    for fqn, entry in (state.get("state") or {}).items():
        if not isinstance(entry, dict):
            continue
        codes, absmax, param = (
            entry.get("momentum_q"),
            entry.get("momentum_absmax"),
            params.get(fqn),
        )
        if type(codes) is not torch.Tensor or type(absmax) is not torch.Tensor or param is None:
            continue
        if tuple(codes.shape) != tuple(param.shape):
            continue
        if eight and _muon._q8_eligible(param, floor, sr):
            continue
        entry = {
            k: v
            for k, v in entry.items()
            if k
            not in ("momentum_q", "momentum_absmax", "momentum_8bit_step", "momentum_8bit_index")
        }
        entry["momentum_buffer"] = q8_dequantize(codes, absmax, param.dtype)
        changed[fqn] = entry
    if not changed:
        return state
    return {**state, "state": {**state["state"], **changed}}


def _agree_on_optimizer_format(model, path, sharded):
    """Collective: every rank reads `path` the same way. A rank that sees a sharded directory and
    one that does not (node-local storage) would otherwise enter different collectives and hang."""
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return
    group, usable = _dcp_group(_native_root(model))
    if not usable:
        return
    every, none = _all_ranks_agree([sharded, not sharded], group)
    if not (every or none):
        raise RuntimeError(
            f"Unsloth: some ranks see a complete sharded optimizer checkpoint at {path} and others "
            "do not (node-local storage?); every rank must read one directory on storage all nodes "
            "share."
        )


def _match_saved_groups(
    optimizer,
    state,
    root = None,
    align_keys = False,
):
    """Saved lr / initial_lr in the live group's type (torchao refuses a float lr, torch's foreach AdamW a
    tensor one); align_keys also drops keys the live group lacks (torch AdamW's maximize, foreach, ...) and
    fills missing ones. DCP maps saved groups to live ones by parameter name, so the counts may differ."""
    from .portable_resume import _saved_hyper

    saved_groups = state.get("param_groups") or []
    live_groups = optimizer.param_groups
    if not live_groups:
        return
    group_of = {}
    if root is not None:
        index_of = {id(p): i for i, g in enumerate(live_groups) for p in g["params"]}
        for fqn, tensor in _model_tensors_by_fqn(root).items():
            if id(tensor) in index_of:
                group_of.setdefault(fqn, live_groups[index_of[id(tensor)]])
    for position, saved in enumerate(saved_groups):
        if not isinstance(saved, dict):
            continue
        live = next((group_of[n] for n in saved.get("params") or [] if n in group_of), None)
        if live is None:
            live = live_groups[min(position, len(live_groups) - 1)]
        if align_keys:
            for key in [k for k in saved if k != "params" and k not in live]:
                del saved[key]
            for key, value in live.items():
                if key != "params" and key not in saved:
                    saved[key] = value
        for key in ("lr", "initial_lr"):
            if key in saved and key in live:
                saved[key] = _saved_hyper(live[key], saved[key])


def _is_adamw_bf16(optimizer):
    return (
        type(optimizer).__name__ == "AdamWBF16"
        and getattr(optimizer, "_unsloth_moment_dtype", None) == torch.float32
    )


def _strip_adamw_bf16_keys(optimizer, state):
    """Drop AdamWBF16's sr_seed state and seed key (torch's load refuses them); return whether any was dropped."""
    if _is_adamw_bf16(optimizer) or not isinstance(state, dict):
        return False
    stripped = False
    torch_adam = isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW))
    for entry in (state.get("state") or {}).values():
        if isinstance(entry, dict) and "sr_seed" in entry:
            del entry["sr_seed"]
            stripped = True
            step = entry.get("step")
            if torch_adam and torch.is_tensor(step) and not step.is_floating_point():
                entry["step"] = step.to(torch.float32)
    if stripped and not any("seed" in g for g in optimizer.param_groups):
        for group in state.get("param_groups") or []:
            if isinstance(group, dict):
                group.pop("seed", None)
    return stripped


def _unsplit_adam_groups(optimizer):
    from .portable_resume import _is_bnb_adam, _torchao_low_bit
    return (
        type(optimizer) in (torch.optim.Adam, torch.optim.AdamW)
        or _torchao_low_bit(optimizer)
        or _is_bnb_adam(optimizer)
        or _is_adamw_bf16(optimizer)
    )


def _embedding_load_state(root, optimizer, state):
    optimizer.__dict__.pop("_unsloth_embedding_origins", None)
    saved = state.get("param_groups", [])
    if _unsplit_adam_groups(optimizer):
        if not _marks_32(saved) and not _dropped_empty_group(saved, optimizer.param_groups):
            return state
    else:
        if not getattr(optimizer, "_embedding_numels", ()):
            return state
        from ..optimizers.adamw_4bit import AdamW4bitFromTrainer
        if not isinstance(optimizer, AdamW4bitFromTrainer):
            return state
    live_split = any(g.get("optim_bits") == 32 for g in optimizer.param_groups)
    # embedding_bits = 32 also drops the Trainer's empty groups, even when no embedding trains.
    same_split = any(g.get("optim_bits") == 32 for g in saved) == live_split
    dropped = _dropped_empty_group(saved, optimizer.param_groups)
    if same_split and len(saved) == len(optimizer.param_groups) and not dropped:
        return state
    from .portable_resume import _check_merged_groups

    params = _model_tensors_by_fqn(root)
    names, source, index_of = {}, {}, {}
    for index, group in enumerate(saved):
        # param_names describe the saved group, not the merged one.
        options = {k: v for k, v in group.items() if k not in ("optim_bits", "param_names")}
        for name in group["params"]:
            if name not in params:
                return state
            names[id(params[name])] = name
            source[name] = options
            index_of[name] = index
    if not saved:
        return state
    groups, origin = [], []
    for live in optimizer.param_groups:
        if any(id(p) not in names for p in live["params"]):
            return state
        keys = [names[id(p)] for p in live["params"]]
        # An empty group (the Trainer's no-decay group when only embeddings train) has no saved
        # counterpart: follow saved group 0's schedule, keep its own weight decay.
        index = index_of[keys[0]] if keys else 0
        first = (
            source[keys[0]]
            if keys
            else {k: v for k, v in saved[0].items() if k not in ("optim_bits", "param_names")}
        )
        if any(source[k].get("initial_lr") != first.get("initial_lr") for k in keys):
            raise RuntimeError(
                "Unsloth: cannot merge embedding groups with different initial learning rates."
            )
        _check_merged_groups(keys, source, first)
        group = dict(first, params = keys)
        if not keys:
            group["weight_decay"] = live.get("weight_decay", group.get("weight_decay"))
        if "param_names" in live:
            group["param_names"] = live["param_names"]
        if "optim_bits" in live:
            group["optim_bits"] = live["optim_bits"]
        groups.append(group)
        origin.append(index)
    # Picked up by _record_saved_group_origins, which cannot place an empty group by name.
    optimizer.__dict__["_unsloth_embedding_origins"] = (origin, len(saved))
    return dict(state, param_groups = groups)


def _marks_32(groups):
    return any(isinstance(g, dict) and g.get("optim_bits") == 32 for g in groups or ())


def _dropped_empty_group(saved, live):
    if all(g["params"] for g in live):
        return False
    # Sharded checkpoint metadata has no parameter names, so named is False there.
    named = all(isinstance(g.get("params"), (list, tuple)) for g in saved)
    return len(saved) < len(live) or (
        named and (len(saved) > len(live) or all(g["params"] for g in saved))
    )


def _regroup_positional_embeddings(trainer, inner, state, numels):
    """One GPU's positional optimizer.pt across an AdamW4bit embedding_bits = 32 split change: rebuild the saved
    layout from the Trainer's (unsplit) groups, then lay the saved ids over the live groups by parameter identity,
    which also covers live groups split by DTensor / plain kind. Returns (state, saved group per live group)."""
    from .portable_resume import _check_merged_groups

    saved = state.get("param_groups") or []
    live = inner.param_groups

    def signature(groups):
        return [(len(g["params"]), g.get("optim_bits") == 32) for g in groups]

    if signature(saved) == signature(live):
        return state, None
    # Only an embedding split change: other layouts (custom groups) keep the size based positional path.
    if _marks_32(saved) == _marks_32(live) and not _dropped_empty_group(saved, live):
        return state, None
    if any("param_names" in g or "unsloth_embedding_split" in g for g in (*saved, *live)):
        return state, None
    decay = set(trainer.get_decay_parameter_names(trainer.model))
    plain = [[], []]
    for name, p in trainer.model.named_parameters():
        if p.requires_grad:
            plain[int(name not in decay)].append(p)
    layout = [(g, False) for g in plain]
    if _marks_32(saved):
        layout = [
            (part, emb)
            for emb in (False, True)
            for g in plain
            for part in [[p for p in g if (p.numel() in numels) == emb]]
            if part
        ]
    if [(len(ps), emb) for ps, emb in layout] != signature(saved):
        layout = [(ps, emb) for ps, emb in layout if ps]
        if [(len(ps), emb) for ps, emb in layout] != signature(saved):
            return state, None
    slots = {
        id(p): (i, k)
        for i, ((ps, _), g) in enumerate(zip(layout, saved))
        for p, k in zip(ps, g["params"])
    }
    source = [{k: v for k, v in g.items() if k != "optim_bits"} for g in saved]
    groups, origin = [], []
    for group in live:
        ids = [id(p) for p in group["params"]]
        if any(i not in slots for i in ids):
            return state, None
        if len({repr(source[slots[i][0]].get("initial_lr")) for i in ids}) > 1:
            return state, None
        index = slots[ids[0]][0] if ids else 0
        _check_merged_groups(ids, {i: source[slots[i][0]] for i in ids}, source[index])
        out = dict(source[index], params = [slots[i][1] for i in ids])
        if not ids:
            out["weight_decay"] = group.get("weight_decay", out.get("weight_decay"))
        if "optim_bits" in group:
            out["optim_bits"] = group["optim_bits"]
        groups.append(out)
        origin.append(index)
    return dict(state, param_groups = groups), (origin, len(saved))


@contextlib.contextmanager
def _keep_torchao_float32_moments(enabled):
    """Keep torchao's float32 moments uncast (load_state_dict casts to param.dtype: fp16 underflows, bf16 truncates)."""
    if not enabled:
        yield
        return
    from .portable_resume import _TORCHAO_MOMENTS

    original = vars(torch.optim.Optimizer).get("_process_value_according_to_param_policy")
    if not isinstance(original, staticmethod):
        yield
        return
    policy = original.__func__

    def _keep_fp32(
        param,
        value,
        param_id,
        param_groups,
        key = None,
    ):
        if (
            key in _TORCHAO_MOMENTS
            and isinstance(value, torch.Tensor)
            and value.is_floating_point()
            and param.is_floating_point()
            and param.dtype in (torch.float16, torch.bfloat16)
            and value.dtype == torch.float32
        ):
            stand_in = torch.empty(0, dtype = torch.float32, device = param.device)
            return policy(stand_in, value, param_id, param_groups, key)
        return policy(param, value, param_id, param_groups, key)

    torch.optim.Optimizer._process_value_according_to_param_policy = staticmethod(_keep_fp32)
    try:
        yield
    finally:
        torch.optim.Optimizer._process_value_according_to_param_policy = original


def native_load_optimizer(
    model,
    optimizer,
    path_or_state,
    *,
    trainer = None,
):
    """Collective: every rank reads the full optimizer state (CPU) and keeps only its own shards. A
    directory written by native_save_optimizer_sharded is read sharded instead."""
    from torch.distributed.checkpoint.state_dict import StateDictOptions, set_optimizer_state_dict

    state = path_or_state
    if isinstance(state, (str, os.PathLike)):
        # A sharded directory, or the complete copy a save that stopped mid-swap left beside it.
        resolved = _resolve_dcp_dir(state) if not os.path.isfile(state) else None
        _agree_on_optimizer_format(model, state, resolved is not None)
        if resolved is not None:
            return native_load_optimizer_sharded(model, optimizer, resolved)
    if not isinstance(state, dict):
        state = _load_full_optimizer_state(state)
    from .fsdp2_bnb_optim import rename_optimizer_state_for
    from .portable_resume import (
        _adamw_4bit,
        _is_bnb_adam,
        _is_named,
        _torchao_low_bit,
        as_named_state,
    )

    root = _native_root(model)
    inner = _inner_optimizer(optimizer)
    scales = state.get("_unsloth_m_scale")
    positional_origins = None
    if not _is_named(state):
        numels = ()
        if isinstance(inner, _adamw_4bit().AdamW4bitFromTrainer):
            numels = inner._embedding_numels
        elif trainer is not None and (
            isinstance(inner, (torch.optim.Adam, torch.optim.AdamW))
            or _is_bnb_adam(inner)
            or _torchao_low_bit(inner)
            or _is_adamw_bf16(inner)
        ):
            numels = _adamw_4bit().embedding_numels(trainer.model)
        if trainer is not None and numels:
            state, positional_origins = _regroup_positional_embeddings(
                trainer, inner, state, numels
            )
        saved = state.get("param_groups") or []
        named = saved and all(isinstance(g.get("param_names"), list) for g in saved)
        if not named and _marks_32(saved) != _marks_32(inner.param_groups):
            # Positions would name the wrong parameters: the groups no longer line up one to one.
            raise RuntimeError(
                "Unsloth: this one-GPU optimizer.pt splits the embeddings into their own group "
                "(adamw_4bit_unsloth embedding_bits = 32) differently from this run, and its groups could "
                "not be matched to this run's parameters; resume with the same optimizer settings."
            )
    # One GPU's optimizer.pt (keyed by position, bitsandbytes 8-bit codes) keyed by FQN, float32 Adam moments.
    positional_packed = {}
    state = as_named_state(root, inner, state, packed_out = positional_packed)
    if any(
        isinstance(e, dict) and "momentum_absmax" in e for e in (state.get("state") or {}).values()
    ):
        from ..optimizers.muon_8bit import q8_row_absmax_state

        # Muon 8-bit momentum saved before row-blocked absmax: the shards need one absmax row per weight row.
        state = q8_row_absmax_state(state)
        state = _q8_full_momentum_for_targets(root, _inner_optimizer(optimizer), state)
    # torch cannot shard whole packed moments (no aten.split): load float32, repack, restore saved codes below.
    state, packed = _dense_packed_moments(state)
    packed.update(positional_packed)
    if isinstance(inner, (torch.optim.Adam, torch.optim.AdamW)) or _is_adamw_bf16(inner):
        # AdamW4bit's full save keeps replicated weights packed: torch Adam would start them from zero.
        _decode_dcp_adamw4bit(root, state)
        _fill_amsgrad_max(state)
    from_bf16 = _strip_adamw_bf16_keys(inner, state)
    # A checkpoint from torch's AdamW resumed into a local-shard bitsandbytes Adam, or back.
    rename_optimizer_state_for(inner, state)
    from .portable_resume import _TORCHAO_MOMENTS

    # DCP matches flattened group keys before sharding: torchao lacks torch AdamW's maximize, foreach, ...
    _match_saved_groups(inner, state, root, align_keys = _torchao_low_bit(inner))
    unstepped = _unstepped_optimizer_params(root, inner, state)
    # Nothing to shard: torch's full-state load raises "Expected device to be set"; load it as local state.
    full = _has_shardable_optimizer_state(state)
    # Torch refuses trainable params without state; requires_grad off keeps them stateless.
    try:
        for param in unstepped:
            param.requires_grad_(False)
        local = _mixed_device_optimizer_state(root, inner) if full else None
        if local is not None:
            # torch's full load puts the whole state on one device: place each tensor like its local counterpart.
            local_state = local.get("state") or {}
            params = _model_tensors_by_fqn(root)

            def _like(fqn, key, value):
                # A saved key the fresh state lacks (AMSGrad's max_exp_avg_sq resumed with amsgrad = False):
                # placed like a same-shape moment or the parameter, as _match_saved_optimizer_keys does.
                entry = local_state.get(fqn) or {}
                if key in entry or not isinstance(value, torch.Tensor) or value.dim() == 0:
                    return entry.get(key)
                return next(
                    (
                        t
                        for t in (*entry.values(), params.get(fqn))
                        if isinstance(t, torch.Tensor) and t.shape == value.shape
                    ),
                    None,
                )

            state = dict(state)
            state["state"] = {
                fqn: (
                    {k: _distribute_like(v, _like(fqn, k, v)) for k, v in entry.items()}
                    if isinstance(entry, dict)
                    else entry
                )
                for fqn, entry in (state.get("state") or {}).items()
            }
            full = False
        load = _embedding_load_state(root, inner, state)
        if isinstance(inner, _adamw_4bit().AdamW4bit) or _is_adamw_bf16(inner) or from_bf16:
            # A torch AdamW file carries amsgrad, maximize, ...: the flattened load needs the live keys.
            _match_saved_groups(inner, load, root, align_keys = True)
        with _keep_torchao_float32_moments(_torchao_low_bit(inner)):
            set_optimizer_state_dict(
                root,
                inner,
                load,
                options = StateDictOptions(full_state_dict = full),
            )
    finally:
        for param in unstepped:
            param.requires_grad_(True)
    for param in unstepped:
        inner.state.pop(param, None)
    _place_full_momentum(inner, root = root, state = load)

    if _torchao_low_bit(inner):
        # as_named_state dequantized torchao's moments: repack them, or it steps float32 Adam.
        for param, entry in inner.state.items():
            for key in _TORCHAO_MOMENTS.keys() & entry.keys():
                value = entry[key]
                if type(getattr(value, "_local_tensor", value)) is not torch.Tensor:
                    continue
                buffer = inner._new_buffer(param, _TORCHAO_MOMENTS[key])
                if type(getattr(buffer, "_local_tensor", buffer)) is not torch.Tensor:
                    buffer.copy_(value.float() if value.is_floating_point() else value)
                    entry[key] = buffer
                elif (
                    param.is_floating_point()
                    and value.is_floating_point()
                    and value.dtype != param.dtype
                ):
                    entry[key] = value.to(dtype = param.dtype)
    _restore_packed_slices(root, inner, packed)
    if isinstance(scales, dict) and isinstance(inner, _adamw_4bit().AdamW4bit):
        adam = _adamw_4bit()
        params = _model_tensors_by_fqn(root)
        for name, saved in scales.items():
            p = params.get(name)
            entry = inner.state.get(p, {})
            if not torch.is_tensor(saved) or adam._full_m_scale_shape(p, entry) != saved.shape:
                continue
            scale = entry["m_scale"]
            exact = saved[adam._shard_ordinal(p), : scale.numel()].to(scale)
            # Dense moments stay authoritative if edited or requantized differently.
            close = (scale - exact).abs() <= exact.abs() * torch.finfo(scale.dtype).eps
            scale.copy_(torch.where(close, exact, scale))
    _repack_legacy_lora_b_optimizer(inner)
    if positional_origins is not None:
        inner.__dict__["_unsloth_embedding_origins"] = positional_origins
    return state


def _record_saved_group_origins(root, optimizer, state):
    """Record each live group's saved group (by parameter name) for portable_resume.remap_scheduler_state."""
    optimizer.__dict__.pop("_unsloth_portable_groups", None)
    preset = optimizer.__dict__.pop("_unsloth_embedding_origins", None)
    if preset is not None:
        optimizer.__dict__["_unsloth_portable_groups"] = preset
        return preset[0]
    saved = state.get("param_groups") if isinstance(state, dict) else None
    if not isinstance(saved, list) or not saved:
        return None
    group_of = {}
    for index, group in enumerate(saved):
        params = group.get("params") if isinstance(group, dict) else None
        for name in params or []:
            if isinstance(name, str):
                group_of.setdefault(name, index)
    if not group_of:
        return None
    names = {}
    for name, param in root.named_parameters(remove_duplicate = False):
        names.setdefault(id(param), []).append(_clean_fqn(name))
    origin = []
    for group in optimizer.param_groups:
        index = next(
            (group_of[n] for p in group["params"] for n in names.get(id(p), ()) if n in group_of),
            None,
        )
        if index is None:
            return None
        origin.append(index)
    optimizer.__dict__["_unsloth_portable_groups"] = (origin, len(saved))
    return origin


def _unstepped_optimizer_params(root, optimizer, state):
    """Trainable parameters listed in the saved param groups but with no saved state (never got a
    gradient). Raises for one not listed at all: another model's optimizer."""
    saved_state = state.get("state") or {}
    if not isinstance(saved_state, dict) or all(isinstance(k, int) for k in saved_state):
        return []  # not keyed by FQN: torch loads it as given
    try:
        from torch.distributed.checkpoint.state_dict import _get_fqns
    except ImportError:
        _get_fqns = None
    fqns = {}
    for name, param in root.named_parameters(remove_duplicate = False):
        names = _get_fqns(root, name) if _get_fqns is not None else {name}
        fqns.setdefault(param, set()).update(names)
    listed = {f for g in state.get("param_groups") or [] for f in (g.get("params") or [])}
    saved = set(saved_state)
    unstepped, seen, unknown = [], set(), []
    for group in optimizer.param_groups:
        for param in group["params"]:
            names = fqns.get(param)
            if not param.requires_grad or not names or names & saved:
                continue
            if names & listed:
                if id(param) not in seen:
                    seen.add(id(param))
                    unstepped.append(param)
            else:
                unknown.append(sorted(names)[0])
    if unknown:
        raise RuntimeError(
            f"Unsloth: the optimizer checkpoint has no entry for {unknown[0]} ({len(unknown)} "
            "parameters), so it was not saved from this model's optimizer."
        )
    return unstepped


# Sharded (torch.distributed.checkpoint) optimizer directory, opt-in via UNSLOTH_FSDP2_DCP_OPTIM=1.
_OPTIMIZER_DCP_DIR = "optimizer_dcp"


def _env_on(name, default):
    value = os.environ.get(name, "").strip().lower()
    if not value:
        return default
    return value not in ("0", "false", "no", "off")


def _is_dcp_dir(path):
    return os.path.isdir(path) and os.path.isfile(os.path.join(path, ".metadata"))


def _dcp_group(root):
    """(DCP process group, usable): world (None) when all parameter meshes together span it, the group of
    a 1-D sub-mesh holding every mesh, else unusable. FSDP2 x TP mixes dp and dp x tp meshes."""
    import torch.distributed as dist

    if not (dist.is_available() and dist.is_initialized()):
        return None, False
    from torch.distributed.tensor import DTensor

    meshes = []
    for p in root.parameters():
        if isinstance(p, DTensor) and not any(p.device_mesh is m for m in meshes):
            meshes.append(p.device_mesh)
    if not meshes:
        return None, True
    ranks = set()
    for m in meshes:
        ranks.update(m.mesh.flatten().tolist())
    if len(ranks) == dist.get_world_size():
        return None, True
    largest = max(meshes, key = lambda m: m.size())
    if largest.ndim == 1 and all(
        set(m.mesh.flatten().tolist()) <= set(largest.mesh.flatten().tolist()) for m in meshes
    ):
        return largest.get_group(0), True
    return None, False


def _all_ranks_agree(flags, group):
    """Collective: True only when a flag holds on every rank of `group` (environment, files and
    checkpoint metadata are read per rank; every rank must take the same path). `flags` is one bool
    or a list of them (one all_reduce for all)."""
    import torch.distributed as dist

    single = not isinstance(flags, (list, tuple))
    values = [flags] if single else list(flags)
    backend = str(dist.get_backend(group))
    device = "cpu"
    if "gloo" not in backend and "nccl" in backend:
        device = torch.device("cuda", torch.cuda.current_device())
    t = torch.tensor([1 if f else 0 for f in values], dtype = torch.int32, device = device)
    dist.all_reduce(t, op = dist.ReduceOp.MIN, group = group)
    out = [bool(v) for v in t.tolist()]
    return out[0] if single else out


def _raise_agreed_failure(error, group, what):
    import torch.distributed as dist

    summary = None if error is None else f"{type(error).__name__}: {error}"[:1000]
    summaries = [None] * dist.get_world_size(group)
    dist.all_gather_object(summaries, (dist.get_rank(), summary), group = group)
    if error is not None:
        raise error
    rank, message = next(((r, m) for r, m in summaries if m is not None), (None, "unknown error"))
    raise RuntimeError(f"{what}: rank {rank} failed ({message}).")


def _dcp_siblings(directory):
    """(previous copy, temp copies) next to a sharded optimizer directory: what a save that stopped
    between its renames leaves behind."""
    import glob

    directory = os.fspath(directory).rstrip("/\\") or os.fspath(directory)
    temps = glob.glob(glob.escape(directory) + ".tmp-*")
    return directory + ".old", sorted(t for t in temps if os.path.isdir(t))


def _resolve_dcp_dir(directory):
    """The complete sharded optimizer directory to read for `directory`, or None. A save writes a
    sibling `<dir>.tmp-<step>` and swaps it in through `<dir>.old`; one that stopped between the two
    renames leaves no `<dir>`. The temp copy is then the newer, complete save (the swap only starts
    once every rank wrote it), else the previous copy."""
    if _is_dcp_dir(directory):
        return os.fspath(directory)
    old, temps = _dcp_siblings(directory)
    if os.path.lexists(os.fspath(directory)):
        return None  # something else (an incomplete directory) is in the way: never guess past it
    complete = [t for t in temps if _is_dcp_dir(t)]
    if complete:
        return max(complete, key = _dcp_temp_step)
    return old if _is_dcp_dir(old) else None


def _dcp_temp_step(path):
    try:
        return int(path.rsplit(".tmp-", 1)[1])
    except (IndexError, ValueError):
        return -1


def _remove_tree(path):
    import shutil
    if os.path.isdir(path) and not os.path.islink(path):
        shutil.rmtree(path)
    elif os.path.lexists(path):
        os.remove(path)


def _fsync_parent(path):
    try:  # directories cannot be opened on Windows
        fd = os.open(os.path.dirname(os.path.abspath(path)) or ".", os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


# Every shard file and its size, so a copy that lost or truncated one reads as incomplete (Studio's resume
# check). dcp.load reads only `.metadata` and the shards it names.
DCP_INVENTORY = "unsloth_dcp_files.json"


def _write_dcp_inventory(temp):
    import json

    path = os.path.join(temp, DCP_INVENTORY)
    files = {}
    with os.scandir(temp) as entries:
        for entry in entries:
            if (
                entry.is_file()
                and entry.name != ".metadata"
                and not entry.name.startswith(DCP_INVENTORY)
            ):
                files[entry.name] = entry.stat().st_size
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding = "utf-8") as f:
        json.dump({"files": files}, f)
    os.replace(tmp, path)


def _commit_dcp_dir(temp, directory):
    """Swaps a fully written `temp` into `directory`: `directory` -> `.old`, `temp` -> `directory`,
    then `.old` and other temp leftovers go. At every point one complete copy exists, which
    _resolve_dcp_dir finds. Without `temp` a writer sharing this filesystem already swapped it."""
    if not os.path.isdir(temp):
        return
    _write_dcp_inventory(temp)
    old, _ = _dcp_siblings(directory)
    if os.path.lexists(directory):
        if os.path.lexists(old):
            _remove_tree(old)
        os.rename(directory, old)
    os.rename(temp, directory)
    _fsync_parent(directory)
    _, temps = _dcp_siblings(directory)
    for leftover in [old] + temps:
        _remove_tree(leftover)


def _clear_dcp_temp(temp, directory):
    if not os.path.lexists(temp):
        return
    if _resolve_dcp_dir(directory) == temp:
        _commit_dcp_dir(temp, directory)
    else:
        _remove_tree(temp)


def _dcp_dir_gaps(path):
    """What this rank's view of a written DCP directory lacks: `.metadata`, or a file it indexes
    (missing, or shorter than the bytes indexed in it). Empty when the copy is complete."""
    from torch.distributed.checkpoint import FileSystemReader

    if not os.path.isfile(os.path.join(path, ".metadata")):
        return [".metadata"]
    try:
        storage = FileSystemReader(path).read_metadata().storage_data or {}
    except Exception as exc:
        return [f".metadata ({type(exc).__name__}: {exc})"]
    ends = {}
    for info in storage.values():
        name = getattr(info, "relative_path", None)
        if name is not None:
            ends[name] = max(ends.get(name, 0), int(info.offset) + int(info.length))
    gaps = []
    for name, end in sorted(ends.items()):
        try:
            size = os.path.getsize(os.path.join(path, name))
        except OSError:
            gaps.append(f"{name} (absent)")
            continue
        if size < end:
            gaps.append(f"{name} ({size} of {end} bytes)")
    return gaps


def _node_id():
    """Ranks reporting the same id share a filesystem; the lowest rank of each id renames."""
    import socket
    return socket.gethostname()


_DCP_SAVE_COUNTER = {}


def native_save_optimizer_sharded(
    model,
    optimizer,
    directory,
    step = None,
):
    """Collective: every rank writes only its own optimizer shards to `directory` with
    torch.distributed.checkpoint (get_optimizer_state_dict(full_state_dict = False) + dcp.save), so no
    rank holds the full optimizer state. Read back with native_load_optimizer(model, opt, directory);
    DCP reshards to another world size.

    The shards go to a sibling `<directory>.tmp-<step>` first; only once every rank wrote its part
    does the lowest rank of each node swap it in. A failed save leaves the previous `directory`
    untouched.

    Every rank must see the same directory (shared storage). DCP writes `.metadata` on the
    coordinator only and spreads replicated entries (param groups, step counters) over all ranks'
    files, and every rank's load reads both, so a node-local directory never holds a resumable copy.
    With several hosts each node's lowest rank checks it sees the whole copy (`.metadata` and every
    file it indexes, at full length) before any node swaps; otherwise every rank raises and the
    previous `directory` is kept."""
    import torch.distributed as dist
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_optimizer_state_dict

    root = _native_root(model)
    group, usable = _dcp_group(root)
    if not usable:
        raise RuntimeError(
            "Unsloth: the sharded optimizer checkpoint needs a process group spanning the model's mesh."
        )
    with _dcp_export(_inner_optimizer(optimizer)):
        state = get_optimizer_state_dict(
            root,
            _inner_optimizer(optimizer),
            options = StateDictOptions(full_state_dict = False),
        )
    directory = os.fspath(directory).rstrip("/\\") or os.fspath(directory)
    distributed = dist.is_available() and dist.is_initialized()
    if step is None:
        # Same count on every rank: the save is collective.
        _DCP_SAVE_COUNTER[directory] = _DCP_SAVE_COUNTER.get(directory, 0) + 1
        step = _DCP_SAVE_COUNTER[directory]
    temp = f"{directory}.tmp-{int(step)}"
    if not distributed:
        _clear_dcp_temp(temp, directory)
        dcp.save(state, checkpoint_id = temp, process_group = group)
        _commit_dcp_dir(temp, directory)
        return state
    from .fsdp2_save import WriterFailed, _writers_in_turn
    from .tp_native import _flag_device

    ranks = (
        dist.get_process_group_ranks(group) if group is not None else range(dist.get_world_size())
    )
    nodes = [None] * len(ranks)
    dist.all_gather_object(nodes, _node_id(), group = group)
    leaders = sorted({node: rank for rank, node in reversed(list(zip(ranks, nodes)))}.values())
    leader = dist.get_rank() in leaders
    # A temp copy at this step left by an earlier save goes first (in turn, also the barrier before
    # any rank writes into it); one that is the only complete copy is swapped in instead.
    _writers_in_turn(
        dist,
        leaders,
        lambda: _clear_dcp_temp(temp, directory),
        group = group,
        name = "unsloth_fsdp2_dcp_clear",
    )
    failure = None
    try:
        dcp.save(state, checkpoint_id = temp, process_group = group)
    except BaseException as exc:  # CheckpointException is a BaseException
        failure = exc
    # dcp.save ends in a collective, so every rank is here: one flag says whether all wrote.
    flag = torch.tensor([int(failure is not None)], dtype = torch.int32, device = _flag_device(group))
    dist.all_reduce(flag, op = dist.ReduceOp.MAX, group = group)
    if flag.item():
        if leader:
            import shutil
            shutil.rmtree(temp, ignore_errors = True)
        if failure is not None:
            raise failure
        raise WriterFailed(
            f"Unsloth: the sharded optimizer save to {directory} failed on another rank (rank "
            f"{dist.get_rank()} wrote its shards); the previous checkpoint is kept, see that rank's error."
        )
    if len(leaders) > 1:
        # Several hosts: a node that does not see the whole copy (node-local storage, a lagging
        # mount) would publish one no rank can resume, so all nodes agree before any swaps.
        gaps = _dcp_dir_gaps(temp) if leader else []
        error = None
        if gaps:
            error = RuntimeError(
                f"Unsloth: the sharded optimizer checkpoint {directory} is incomplete on host "
                f"{_node_id()} (missing or short: {', '.join(gaps[:4])}). Every rank must save to "
                "one directory all nodes can read: torch.distributed.checkpoint writes `.metadata` on "
                "one rank and spreads shared entries over all ranks' files, so node-local storage "
                "cannot be resumed. The previous checkpoint is kept."
            )
        if not _all_ranks_agree(error is None, group):
            if leader:
                import shutil
                shutil.rmtree(temp, ignore_errors = True)
            _raise_agreed_failure(
                error, group, f"Unsloth: the sharded optimizer save to {directory} failed"
            )
    # Every rank wrote its shards: swap the copy in, one node after another (a shared filesystem
    # sees the swap once; the later writers find no temp copy).
    _writers_in_turn(
        dist,
        leaders,
        lambda: _commit_dcp_dir(temp, directory),
        group = group,
        name = "unsloth_fsdp2_dcp_commit",
    )
    return state


def _q8_sharded_load_targets(root, optimizer, state, directory):
    """Without this, a weight with no fresh codes reads its absmax as a plain tensor and momentum
    restarts at zero."""
    if not hasattr(optimizer, "momentum_8bit"):
        return []
    from ..optimizers import muon as _muon
    from ..optimizers.muon_8bit import BLOCK, q8_blocks

    metadata = _read_dcp_metadata(directory)
    params = {_clean_fqn(n): p for n, p in root.named_parameters()}
    eight = bool(optimizer.__dict__.get("momentum_8bit", False))
    floor = _muon._muon_8bit_min_numel()
    sr = optimizer.__dict__.get("_unsloth_sr_muon")
    decode = []
    for fqn, entry in (state.get("state") or {}).items():
        param = params.get(fqn)
        codes_md = metadata.get(f"state.{fqn}.momentum_q")
        absmax_md = metadata.get(f"state.{fqn}.momentum_absmax")
        if (
            not isinstance(entry, dict)
            or not _muon._is_dtensor(param)
            or getattr(codes_md, "size", None) is None
            or getattr(absmax_md, "size", None) is None
            or tuple(codes_md.size) != tuple(param.shape)
            or len(absmax_md.size) != 2
            or absmax_md.size[0] not in (1, param.shape[0])
        ):
            continue
        absmax_shape = tuple(absmax_md.size)
        if eight and _muon._q8_eligible(param, floor, sr):
            nb = (
                q8_blocks(param.shape[-2] * param.shape[-1])
                if param.ndim == 3
                else param.shape[1] // BLOCK
            )
            if absmax_shape == (param.shape[0], nb):
                local = param.to_local()
                entry["momentum_q"] = torch.empty_like(param, dtype = torch.int8)
                entry["momentum_absmax"] = _muon._dtensor_from_local(
                    torch.empty((local.shape[0], nb), dtype = torch.float32, device = local.device),
                    param.device_mesh,
                    param.placements,
                    torch.Size((param.shape[0], nb)),
                    (nb, 1),
                )
                continue
        entry["momentum_q"] = torch.empty_like(param, dtype = torch.int8)
        entry["momentum_absmax"] = torch.empty(absmax_shape, dtype = torch.float32)
        decode_dtype = (
            torch.float32 if (eight and _muon._q8_eligible(param, floor, sr)) else param.dtype
        )
        decode.append((entry, param, decode_dtype))
    return decode


def _q8_local_dequantize(codes, absmax, dtype):
    """Dequantize this rank's codes against the whole absmax (k, blocks): k is per row/matrix or 1 (whole tensor)."""
    from torch.distributed.tensor import DTensor

    try:
        from torch.distributed.tensor._utils import compute_local_shape_and_global_offset
    except ImportError:
        from torch.distributed._tensor._utils import compute_local_shape_and_global_offset
    from ..optimizers.muon_8bit import _LEVELS, BLOCK, q8_blocks, q8_dequantize

    local = codes.to_local()
    shape = tuple(codes.shape)
    local_shape, offset = compute_local_shape_and_global_offset(
        codes.shape, codes.device_mesh, codes.placements
    )
    if tuple(local_shape) != tuple(local.shape):
        raise RuntimeError(
            "Unsloth: cannot place this rank's 8-bit Muon momentum shard "
            f"(local {tuple(local.shape)}, expected {tuple(local_shape)})."
        )
    if not local.numel():
        return torch.zeros(local.shape, dtype = dtype, device = local.device)
    per_row = absmax.shape[0] == shape[0] and absmax.shape[0] != 1
    if len(shape) in (2, 3) and tuple(local.shape[1:]) == shape[1:]:
        # Whole rows / experts cover a contiguous run of scale blocks: block decode, no per-code index gather.
        row_numel = math.prod(shape[1:])
        if per_row:
            scales = absmax.narrow(0, offset[0], local.shape[0])[:, : q8_blocks(row_numel)]
            return q8_dequantize(local, scales.to(local.device), dtype)
        start = offset[0] * row_numel
        if start % BLOCK == 0:
            scales = absmax.narrow(1, start // BLOCK, q8_blocks(local.numel()))
            return q8_dequantize(local, scales.to(local.device), dtype)
    absmax = absmax.to(local.device)
    first = 1 if per_row else 0
    inner = torch.zeros((), dtype = torch.long, device = local.device)
    stride = 1
    for d in range(len(shape) - 1, first - 1, -1):
        index = torch.arange(local.shape[d], device = local.device) + offset[d]
        inner = inner + (index * stride).view(*([-1] + [1] * (len(shape) - 1 - d)))
        stride *= shape[d]
    blocks = inner // BLOCK
    if per_row:
        rows = (torch.arange(local.shape[0], device = local.device) + offset[0]).view(
            -1, *([1] * (len(shape) - 1))
        )
        scale = absmax[rows, blocks]
    else:
        scale = absmax[0][blocks]
    return (local.to(torch.float32) * (scale / _LEVELS)).to(dtype)


def _q8_sharded_decode(state, decode):
    if not decode:
        return
    from ..optimizers import muon as _muon
    for item in decode:
        if len(item) == 3:
            entry, param, dtype = item
        else:
            entry, param = item
            dtype = param.dtype
        codes, absmax = entry.pop("momentum_q"), entry.pop("momentum_absmax")
        entry.pop("momentum_8bit_index", None)
        if dtype != torch.float32:
            entry.pop("momentum_8bit_step", None)
        values = _q8_local_dequantize(codes, absmax, dtype)
        entry["momentum_buffer"] = _muon._dtensor_from_local(
            values, param.device_mesh, param.placements, param.shape, param.stride()
        )


@contextlib.contextmanager
def _dcp_export(optimizer):
    optimizer._unsloth_dcp_export = True
    try:
        yield
    finally:
        optimizer._unsloth_dcp_export = False


def _decode_dcp_adamw4bit(
    root,
    state,
    torchao = None,
):
    entries = state.get("state", {})
    if not any(
        isinstance(e, dict) and ("m_codes" in e or "absmax1" in e) for e in entries.values()
    ):
        return
    from ..optimizers.adamw_4bit import AdamW4bit, _is_dtensor, _table
    from ..optimizers.cpu_offload_step import (
        _is_q4_entry,
        _is_q8_blockwise_entry,
        _q8_blockwise_dense,
        float_moments,
    )

    params = _model_tensors_by_fqn(root)
    codebook = _table()
    for group in state["param_groups"]:
        eps = group["eps"]
        for name in group["params"]:
            entry, p = entries.get(name), params.get(name)
            if p is None:
                continue
            if _is_q4_entry(entry) and entry["m_codes"].dim() == 2:
                # Sharded save: each row span keeps its own column scales.
                entry = AdamW4bit._import_packed(p, entry, eps, codebook)
                if not _is_dtensor(p) and "m_codes" in entry:
                    entry = float_moments(entry, p.shape, eps)
            elif _is_q4_entry(entry):
                entry = float_moments(entry, p.shape, eps)
            elif _is_q8_blockwise_entry(entry):
                # Replicated save: a sharded target reads these codes as DTensors; gather them first.
                entry = {k: v.full_tensor() if _is_dtensor(v) else v for k, v in entry.items()}
                entry = _q8_blockwise_dense(entry, p.shape)
            else:
                continue
            if _is_dtensor(p):
                if "exp_avg" in entry and tuple(entry["exp_avg"].shape) == tuple(p.shape):
                    from torch.distributed.tensor._utils import (
                        compute_local_shape_and_global_offset,
                    )

                    size, offset = compute_local_shape_and_global_offset(
                        p.shape, p.device_mesh, p.placements
                    )
                    rows = tuple(slice(o, o + n) for o, n in zip(offset, size))
                    for key in ("exp_avg", "exp_avg_sq"):
                        entry[key] = entry[key][rows]
                entry = AdamW4bit._export_shard(p, entry, group, codebook)
            if torchao is not None:
                for key in ("exp_avg", "exp_avg_sq"):
                    buffer = torchao._new_buffer(p, key == "exp_avg")
                    buffer.copy_(entry[key])
                    entry[key] = buffer
            entries[name] = entry


def _fill_amsgrad_max(state):
    """AdamW4bit saves no AMSGrad max, which torch indexes when amsgrad is on: seed it from exp_avg_sq."""
    entries = state.get("state", {})
    for group in state.get("param_groups", []):
        if not group.get("amsgrad"):
            continue
        for name in group["params"]:
            entry = entries.get(name)
            if isinstance(entry, dict) and "exp_avg_sq" in entry and "max_exp_avg_sq" not in entry:
                entry["max_exp_avg_sq"] = entry["exp_avg_sq"].clone()


def _per_shard_load_targets(optimizer, state, directory):
    keys = getattr(optimizer, "_unsloth_dcp_per_shard_keys", ())
    if not keys:
        return
    metadata = _read_dcp_metadata(directory)
    for fqn, entry in (state.get("state") or {}).items():
        for key in keys:
            value, md = entry.get(key), metadata.get(f"state.{fqn}.{key}")
            size = getattr(md, "size", None)
            dtype = getattr(getattr(md, "properties", None), "dtype", None)
            if torch.is_tensor(value) and size is not None and tuple(value.shape) != tuple(size):
                entry[key] = torch.empty(tuple(size), dtype = dtype or value.dtype)


def _dcp_embedding_group_targets(optimizer, state, directory):
    """Target the saved groups after an embedding_bits 32 <-> 8 / 4 change: dcp.load reads only its target's groups."""
    unsplit = _unsplit_adam_groups(optimizer)
    if not unsplit:
        if not getattr(optimizer, "_embedding_numels", ()):
            return
        from ..optimizers.adamw_4bit import AdamW4bitFromTrainer
        if not isinstance(optimizer, AdamW4bitFromTrainer):
            return
    saved = {}
    for key, entry in _read_dcp_metadata(directory).items():
        if not key.startswith("param_groups."):
            continue
        _, index, field = key.split(".", 2)
        if not index.isdigit() or "." in field:
            return
        # TorchAO saves lr as a tensor; _tensor_saved_group_targets allocates it once the group count is restored.
        if hasattr(entry, "size") and field not in ("lr", "initial_lr"):
            return
        saved.setdefault(int(index), {})[field] = None
    if sorted(saved) != list(range(len(saved))) or any("params" not in g for g in saved.values()):
        return
    if unsplit and not (
        any("optim_bits" in g for g in saved.values())
        or _dropped_empty_group(list(saved.values()), optimizer.param_groups)
    ):
        return
    live_split = any(g.get("optim_bits") == 32 for g in state.get("param_groups") or [])
    same_split = any("optim_bits" in g for g in saved.values()) == live_split
    if not saved or (same_split and len(saved) == len(optimizer.param_groups)):
        return
    state["param_groups"] = [saved[i] for i in range(len(saved))]


def _torchao_dcp_copy_mode(optimizer):
    """torchao's cross-format copy_ needs a float32 plain source: dequantize packed ones; move plain ones to the
    destination's device (its quantizing copy_ indexes qmap / scales with them) and upcast (fp16 underflow -> NaN)."""
    from .portable_resume import _torchao_low_bit

    if not _torchao_low_bit(optimizer):
        return contextlib.nullcontext()
    from torch.utils._python_dispatch import TorchDispatchMode

    from .fsdp2_torchao_optim import _STATE_CLASSES

    # A state tensor's class module is loaded by the time one exists, so read the classes from sys.modules.
    state_types = tuple(
        cls
        for module_name, class_name in _STATE_CLASSES
        if isinstance(cls := getattr(sys.modules.get(module_name), class_name, None), type)
    )
    if not state_types:
        return contextlib.nullcontext()

    class _CopyMoments(TorchDispatchMode):
        def __torch_dispatch__(
            self,
            func,
            types,
            args = (),
            kwargs = None,
        ):
            if func is torch.ops.aten.copy_.default:
                dst, src = args[:2]
                if type(dst) in state_types:
                    # Same-class copy_ also requires identical scale block boundaries.
                    if type(src) in state_types and (
                        type(src) is not type(dst) or src.block_size != dst.block_size
                    ):
                        args = (dst, src.dequantize().to(dst.device, torch.float32), *args[2:])
                    elif type(src) is torch.Tensor and (
                        src.device != dst.device
                        or (src.is_floating_point() and src.dtype != torch.float32)
                    ):
                        dtype = torch.float32 if src.is_floating_point() else src.dtype
                        args = (dst, src.to(device = dst.device, dtype = dtype), *args[2:])
            return func(*args, **(kwargs or {}))

    return _CopyMoments()


def native_load_optimizer_sharded(model, optimizer, directory):
    """Collective: each rank reads only its own slices of a native_save_optimizer_sharded directory."""
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import (
        StateDictOptions,
        get_optimizer_state_dict,
        set_optimizer_state_dict,
    )

    root = _native_root(model)
    optimizer = _inner_optimizer(optimizer)
    group, usable = _dcp_group(root)
    if not usable:
        raise RuntimeError(
            f"Unsloth: {directory} is a sharded optimizer checkpoint, which needs a process group "
            "spanning the model's mesh."
        )
    options = StateDictOptions(full_state_dict = False)
    error = None
    try:
        with _dcp_export(optimizer):
            state = get_optimizer_state_dict(root, optimizer, options = options)
        unstepped = _match_saved_optimizer_keys(state, directory, root, optimizer)
        _per_shard_load_targets(optimizer, state, directory)
        _dcp_embedding_group_targets(optimizer, state, directory)
        # Missing hyperparameter keys keep this optimizer's values; dcp.load would refuse them.
        unsaved = _drop_unsaved_group_keys(state, directory)
        _tensor_saved_group_targets(state, directory)
        decode = _q8_sharded_load_targets(root, optimizer, state, directory)
    except Exception as exc:
        error = exc
    # Vote before dcp.load (collective planning): a failed rank would otherwise stall its peers.
    if not _all_ranks_agree(error is None, group):
        _raise_agreed_failure(
            error, group, f"Unsloth: cannot prepare the sharded optimizer checkpoint {directory}"
        )
    with _torchao_dcp_copy_mode(optimizer):
        dcp.load(state, checkpoint_id = os.fspath(directory), process_group = group)
    _q8_sharded_decode(state, decode)
    from_bf16 = _strip_adamw_bf16_keys(optimizer, state)
    # dcp.load put the saved lr's type (torch AdamW's float, torchao's tensor) into the group.
    _match_saved_groups(optimizer, state)
    for index, key, value in unsaved:
        state["param_groups"][index].setdefault(key, value)
    if unstepped:
        # Never-stepped params are listed in groups; other stateless params are foreign.
        saved = {f for g in state.get("param_groups", []) for f in (g.get("params") or [])}
        unknown = [f for f in unstepped if f not in saved]
        if unknown:
            raise RuntimeError(
                f"Unsloth: {directory} has no optimizer entry for {unknown[0]} "
                f"({len(unknown)} parameters), so it was not saved from this model's optimizer."
            )
        # torch's strict check refuses a trainable parameter without state; these were never stepped.
        options = StateDictOptions(full_state_dict = False, strict = False)
    from .fsdp2_bnb_optim import is_local_shard_bnb_optimizer, rename_optimizer_state_for
    from .portable_resume import _torchao_low_bit

    # As the optimizer.pt path: torch Adam keys to the local-shard bitsandbytes keys, or back.
    if isinstance(optimizer, (torch.optim.Adam, torch.optim.AdamW)) or _is_adamw_bf16(optimizer):
        _decode_dcp_adamw4bit(root, state)
        _fill_amsgrad_max(state)
    elif (
        is_local_shard_bnb_optimizer(optimizer)
        and getattr(optimizer, "optimizer_name", None) == "adam"
    ):
        # Packed AdamW4bit codes have no state1 / state2; bitsandbytes would keep the step and zero both moments.
        _decode_dcp_adamw4bit(root, state)
    elif _torchao_low_bit(optimizer):
        _decode_dcp_adamw4bit(root, state, torchao = optimizer)
    rename_optimizer_state_for(optimizer, state)
    # The saved groups stay in state for the scheduler remap.
    load = _embedding_load_state(root, optimizer, state)
    if (
        (load is not state and _unsplit_adam_groups(optimizer))
        or _is_adamw_bf16(optimizer)
        or from_bf16
    ):
        # Saved groups replaced the live targets or carry another optimizer's keys (seed, amsgrad): align to ours.
        _match_saved_groups(optimizer, load, root, align_keys = True)
    set_optimizer_state_dict(root, optimizer, load, options = options)
    _repack_legacy_lora_b_optimizer(optimizer)
    return state


def _read_dcp_metadata(directory):
    """state_dict_metadata of a torch.distributed.checkpoint directory. torch 2.15 records tensor strides
    in it (TensorProperties pickles 6 fields), which torch <= 2.14 cannot unpickle ("too many values to
    unpack (expected 5)"), so name the cause instead of the raw error."""
    from torch.distributed.checkpoint import FileSystemReader
    try:
        return FileSystemReader(os.fspath(directory)).read_metadata().state_dict_metadata
    except ValueError as exc:
        if "unpack" not in str(exc):
            raise
        raise RuntimeError(
            f"Unsloth: cannot read the sharded optimizer checkpoint {directory} with torch "
            f"{torch.__version__}: it was written by a newer torch (2.15+ stores tensor strides in "
            "the checkpoint metadata, which older torch cannot read). Resume with torch 2.15 or newer, "
            "or save with UNSLOTH_FSDP2_DCP_OPTIM=0 (the full optimizer.pt, readable by any torch)."
        ) from exc


def _tensor_saved_group_targets(state, directory):
    """dcp.load refuses a tensor-saved lr (torchao) into a float target (torch AdamW): read it into a tensor."""
    from torch.distributed.checkpoint.metadata import TensorStorageMetadata

    metadata = _read_dcp_metadata(directory)
    for index, group in enumerate(state.get("param_groups") or []):
        for key in ("lr", "initial_lr"):
            saved = metadata.get(f"param_groups.{index}.{key}")
            if (
                isinstance(group, dict)
                and key in group
                and isinstance(saved, TensorStorageMetadata)
            ):
                if not isinstance(group[key], torch.Tensor):
                    group[key] = torch.zeros(saved.size, dtype = saved.properties.dtype)


def _drop_unsaved_group_keys(state, directory):
    """Removes (and returns as (group index, key, value)) the param group entries of the dcp.load
    target that the checkpoint does not hold."""
    metadata = _read_dcp_metadata(directory)
    dropped = []
    for index, group in enumerate(state.get("param_groups") or []):
        prefix = f"param_groups.{index}."
        if not isinstance(group, dict) or not any(k.startswith(prefix) for k in metadata):
            continue  # not flattened per key: leave it to dcp.load
        for key in [k for k in group if k != "params"]:
            if prefix + key not in metadata:
                dropped.append((index, key, group.pop(key)))
    return dropped


def _match_saved_optimizer_keys(
    state,
    directory,
    root = None,
    optimizer = None,
):
    """dcp.load fills exactly the keys of its target, and the target comes from this optimizer's own
    (fresh) state, which get_optimizer_state_dict initialises for every trainable parameter. Match it
    to the checkpoint in both directions:
    - a parameter the saved run never stepped (no gradient yet: an unused expert or branch) has no
      saved state, so its entries are dropped and it stays without state, as it was when saved;
    - a per-parameter tensor the saved run kept and this one does not (AMSGrad's max_exp_avg_sq when
      the saved group had amsgrad = True, or SGD's momentum_buffer resumed into momentum = 0, whose
      fresh state is empty) is added, shaped from the checkpoint metadata: like the parameter's other
      state, or the parameter (same sharding), when the global shape matches, else a plain tensor
      read whole.
    Returns the parameters left without state."""
    from .fsdp2_bnb_optim import _AUX_KEYS

    metadata = _read_dcp_metadata(directory)
    per_param = state.setdefault("state", {})
    unstepped = []
    # History is one vector per rank: saved at another world size it can't be resharded, so it's dropped.
    resized = set()
    for fqn, entry in per_param.items():
        for name in _AUX_KEYS:
            value, md = entry.get(name), metadata.get(f"state.{fqn}.{name}")
            size = getattr(md, "size", None)
            if (
                isinstance(value, torch.Tensor)
                and size is not None
                and tuple(value.shape) != tuple(size)
            ):
                resized.add(f"state.{fqn}.{name}")
    from .portable_resume import _torchao_low_bit

    torchao = _torchao_low_bit(optimizer)
    for fqn in list(per_param):
        entry = per_param[fqn]
        if torchao and "exp_avg" in entry and "exp_avg_sq" in entry:
            # Saved float32 state1 / state2 (local-shard bnb): load torchao's exp_avg targets under those names.
            prefix = f"state.{fqn}."
            if (
                all(
                    getattr(getattr(metadata.get(prefix + key), "properties", None), "dtype", None)
                    == torch.float32
                    for key in ("state1", "state2")
                )
                and prefix + "exp_avg" not in metadata
            ):
                entry["state1"] = entry.pop("exp_avg")
                entry["state2"] = entry.pop("exp_avg_sq")
        for name in [
            n for n in entry if f"state.{fqn}.{n}" not in metadata or f"state.{fqn}.{n}" in resized
        ]:
            del entry[name]
        for name, value in list(entry.items()):
            # Torch AdamW tensor steps are read as tensors; the rename converts them to int.
            md = metadata[f"state.{fqn}.{name}"]
            size = getattr(md, "size", None)
            dtype = getattr(getattr(md, "properties", None), "dtype", None)
            if not isinstance(value, torch.Tensor) and size is not None and dtype is not None:
                entry[name] = torch.empty(tuple(size), dtype = dtype)
            elif (
                name in ("m_codes", "v_codes", "m_scale", "v_scale")
                and isinstance(value, torch.Tensor)
                and value.dim() == 1
                and size is not None
                and len(size) == 2
                and dtype == value.dtype
                and math.prod(size) == value.numel()
            ):
                # Flat DCP target: restore the saved row axes so _import_packed can slice rows.
                entry[name] = value.view(size)
            elif (
                name in ("state1", "state2")
                and dtype == torch.uint8
                and isinstance(value, torch.Tensor)
                and value.dtype != torch.uint8
                and size is not None
            ):
                # Saved 8-bit codes into a float placeholder (local-shard bitsandbytes) would be cast to code
                # values; read them as bytes so the decoder dequantizes them.
                entry[name] = torch.empty(tuple(size), dtype = torch.uint8)
        if not entry:
            del per_param[fqn]
            unstepped.append(fqn)
    # Keyed as get_optimizer_state_dict keys the state: a compiled submodule's `_orig_mod.` dropped.
    params = {_clean_fqn(n): p for n, p in root.named_parameters()} if root is not None else {}
    for key in metadata:
        if key.startswith("state.") and "." in key[len("state.") :]:
            fqn = key[len("state.") :].rsplit(".", 1)[0]
            if fqn not in per_param and fqn in params:
                per_param[fqn] = {}
    for fqn, entry in per_param.items():
        prefix = f"state.{fqn}."
        like = next(
            (v for v in entry.values() if isinstance(v, torch.Tensor) and v.dim() > 0),
            params.get(fqn),
        )
        for key, md in metadata.items():
            if not key.startswith(prefix) or key in resized:
                continue
            name = key[len(prefix) :]
            size = getattr(md, "size", None)
            dtype = getattr(getattr(md, "properties", None), "dtype", None)
            if "." in name or name in entry or size is None or dtype is None:
                continue
            if like is not None and tuple(like.shape) == tuple(size):
                entry[name] = torch.empty_like(like, dtype = dtype)
            elif (
                name in ("m_codes", "v_codes", "m_scale", "v_scale")
                and len(size) == 2
                and hasattr(like, "placements")
                and size[0] == like.shape[0]
                and all(p.is_replicate() or p.is_shard(0) for p in like.placements)
            ):
                from torch.distributed.tensor import empty as dtensor_empty
                entry[name] = dtensor_empty(
                    size, dtype = dtype, device_mesh = like.device_mesh, placements = like.placements
                )
            else:
                entry[name] = torch.empty(tuple(size), dtype = dtype)
    return unstepped


def _hf_reader_class():
    """torch >= 2.9 HuggingFaceStorageReader(path, thread_count) (2.8's public one has another
    signature, 2.7's is private), probed by feature; None when absent or switched off
    (UNSLOTH_FSDP2_DCP_RESUME=0)."""
    if not _env_on("UNSLOTH_FSDP2_DCP_RESUME", True):
        return None
    try:
        import inspect
        import torch.distributed.checkpoint as dcp

        reader = getattr(dcp, "HuggingFaceStorageReader", None)
        if reader is None or "thread_count" not in inspect.signature(reader.__init__).parameters:
            return None
    except Exception:
        return None
    return reader


def _hf_safetensors_files(checkpoint):
    """The safetensors files the full-model load would read (same precedence as
    _read_checkpoint_weights), or None when that load would read something else (an adapter, a .bin).
    The HF reader lists every *.safetensors in the directory, so a stray one also means None."""
    import json

    files = None
    for name in _WEIGHT_FILES:
        if os.path.isfile(os.path.join(checkpoint, name)):
            files = [name] if name == "model.safetensors" else None
            break
    else:
        index = os.path.join(checkpoint, "model.safetensors.index.json")
        if not os.path.isfile(index):
            return None
        with open(index, encoding = "utf-8") as f:
            files = sorted(set(json.load(f)["weight_map"].values()))
    if not files:
        return None
    present = sorted(
        f
        for f in os.listdir(checkpoint)
        if f.endswith(".safetensors") and os.path.isfile(os.path.join(checkpoint, f))
    )
    return files if present == files else None


def _clean_fqn(name):
    # get_model_state_dict drops these wrapper segments from its keys.
    skip = ("_orig_mod", "_checkpoint_wrapped_module", "_fsdp_wrapped_module")
    return ".".join(part for part in name.split(".") if part not in skip)


def _match_hf_state(root, state, metadata):
    """`state` (get_model_state_dict, sharded) restricted to what the checkpoint holds, or None when
    the checkpoint does not match the model one to one (different key names, as a transformers weight
    conversion would write; a parameter it lacks; a shape or dtype that differs; a non-tensor entry).
    Tied parameters are read once, under a name the checkpoint has; a buffer the checkpoint lacks
    keeps its value (as the full load does)."""
    groups = {}
    for name, param in root.named_parameters(remove_duplicate = False):
        groups.setdefault(id(param), []).append(_clean_fqn(name))
    param_keys = set()
    for names in groups.values():
        keys = [k for k in dict.fromkeys(names) if k in state]
        param_keys.update(keys)
        if len(keys) < 2:
            continue
        keep = next((k for k in keys if k in metadata), None)
        if keep is None:
            return None
        for k in keys:
            if k != keep:
                state.pop(k)
    for key in list(state):
        if key not in metadata:
            if key in param_keys:
                return None
            state.pop(key)
            continue
        value = state[key]
        md = metadata[key]
        properties = getattr(md, "properties", None)
        if (
            not isinstance(value, torch.Tensor)
            or getattr(md, "size", None) is None
            or tuple(md.size) != tuple(value.shape)
            or getattr(properties, "dtype", None) != value.dtype
        ):
            return None
    return state if state else None


def _native_load_hf_sharded(root, checkpoint):
    """Collective: a full-model safetensors checkpoint whose keys, shapes and dtypes equal the model's
    sharded state dict is read with dcp.load + HuggingFaceStorageReader, so each rank reads only its
    own slices (no rank holds the full model on the host). Returns the number of tensors loaded, or
    None, on every rank alike, when the full load must run instead. Not for PEFT or quantized models."""
    # The mesh is the same on every rank of it, so this needs no vote (and has no group to vote on).
    group, usable = _dcp_group(root)
    if not usable:
        return None
    # Rest is read per rank and voted on: no rank full-loads while another waits in dcp.load.
    state = reader = None
    try:
        reader_cls = _hf_reader_class()
        if (
            reader_cls is not None
            and not _is_peft(root)
            and not any(_is_quantized_param(p) for p in root.parameters())
            and _hf_safetensors_files(checkpoint) is not None
        ):
            from torch.distributed.checkpoint.state_dict import (
                StateDictOptions,
                get_model_state_dict,
            )

            reader = reader_cls(checkpoint, thread_count = max(1, min(4, os.cpu_count() or 1)))
            metadata = reader.read_metadata().state_dict_metadata
            with frozen_tables_hidden(root):  # read from their own files, never loaded through DCP
                state = get_model_state_dict(root, options = StateDictOptions(full_state_dict = False))
            state = _match_hf_state(root, state, metadata)
    except Exception:
        state = None
    if not _all_ranks_agree(state is not None, group):
        return None
    import torch.distributed.checkpoint as dcp
    from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict

    try:
        from torch.distributed.checkpoint.api import CheckpointException
    except Exception:
        CheckpointException = Exception
    error = None
    try:
        dcp.load(state, storage_reader = reader, process_group = group)
    except (Exception, CheckpointException) as exc:
        # CheckpointException is a BaseException, so `except Exception` alone would miss it.
        error = exc
    # The fallback is voted on too: the full load rewrites every tensor this one may have touched.
    if not _all_ranks_agree(error is None, group):
        _print_rank0(
            f"Unsloth: native FSDP2 sharded resume from {checkpoint} failed "
            f"({type(error).__name__ if error is not None else 'on another rank'}); loading the "
            "full checkpoint on every rank instead."
        )
        return None
    n_loaded = len(state)
    set_model_state_dict(root, state, options = StateDictOptions(full_state_dict = False, strict = False))
    return n_loaded


_WEIGHT_FILES = (
    "adapter_model.safetensors",
    "adapter_model.bin",
    "model.safetensors",
    "pytorch_model.bin",
)
_WEIGHT_INDEXES = ("model.safetensors.index.json", "pytorch_model.bin.index.json")


def _read_checkpoint_weights(checkpoint):
    import json

    def _read(path):
        if path.endswith(".safetensors"):
            from safetensors.torch import load_file
            return load_file(path, device = "cpu")
        return _resume_torch_load(path, map_location = "cpu")

    for name in _WEIGHT_FILES:
        path = os.path.join(checkpoint, name)
        if os.path.isfile(path):
            return _read(path), name.startswith("adapter_")
    for name in _WEIGHT_INDEXES:
        path = os.path.join(checkpoint, name)
        if os.path.isfile(path):
            with open(path, encoding = "utf-8") as f:
                files = sorted(set(json.load(f)["weight_map"].values()))
            state = {}
            for shard in files:
                state.update(_read(os.path.join(checkpoint, shard)))
            return state, False
    raise ValueError(f"Unsloth: native FSDP2 found no model or adapter weights in {checkpoint}.")


def _peft_saved_key(key, adapter):
    """PEFT's own model-key -> checkpoint-key rule (_remove_adapter_name_from_state_dict_key): a
    ParameterDict entry (lora_embedding_A.<adapter>) drops the terminal `.<adapter>`, a module-backed
    one (lora_A.<adapter>.weight) the `.<adapter>` before the last segment, never one mid-path."""
    if "." not in key:
        return key
    if key.endswith(f".{adapter}"):
        return key[: -len(adapter) - 1]
    head, _, suffix = key.rpartition(".")
    if head.endswith(f".{adapter}"):
        head = head[: -len(adapter) - 1]
    key = f"{head}.{suffix}"
    if key.endswith(".lora_magnitude_vector.weight"):
        # LoraModel._get_adapter_state_dict: DoRA's magnitude (a DoraLinearLayer's weight since the
        # ParameterDict -> ModuleDict refactor) is still saved without ".weight".
        key = key[: -len(".weight")]
    return key


def _peft_save_keys(root, adapter):
    """model key -> checkpoint key for `adapter`, inverted from PEFT's own save path using placeholder
    tensors matched by identity; {} when PEFT cannot be asked."""
    try:
        from peft.utils import get_peft_model_state_dict
    except Exception:
        return {}
    import warnings

    names = [n for n, _ in root.named_parameters()] + [n for n, _ in _persistent_buffers(root)]
    placeholders = {n: torch.empty(0) for n in names}
    by_id = {id(t): n for n, t in placeholders.items()}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out = get_peft_model_state_dict(
                root,
                state_dict = dict(placeholders),
                adapter_name = adapter,
                save_embedding_layers = False,
            )
    except Exception:
        return {}
    return {by_id[id(v)]: k for k, v in out.items() if id(v) in by_id}


def _has_checkpoint_weights(directory):
    return any(
        os.path.isfile(os.path.join(directory, name)) for name in _WEIGHT_FILES + _WEIGHT_INDEXES
    )


def _adapter_owner(root, adapters):
    """name -> the adapter a parameter belongs to, or None: PEFT keys adapter weights by name under
    a tuner layer's `adapter_layer_names` (lora_A.<adapter>.weight, lora_embedding_A.<adapter>) and
    under modules_to_save.<adapter>. Matching only those segments keeps a module path that merely
    equals an adapter name (layers.0, mlp) from counting."""
    containers = {"modules_to_save"}
    for module in root.modules():
        names = getattr(module, "adapter_layer_names", None)
        if isinstance(names, (list, tuple)):
            containers.update(n for n in names if isinstance(n, str))
    adapters = set(adapters)

    def owner(name):
        parts = name.split(".")
        for i in range(len(parts) - 1):
            if parts[i] in containers and parts[i + 1] in adapters:
                return parts[i + 1]
        return None

    return owner


def _persistent_buffers(root):
    out = []
    for module_name, module in root.named_modules():
        skip = getattr(module, "_non_persistent_buffers_set", ())
        for name, buf in module.named_buffers(recurse = False):
            if buf is not None and name not in skip:
                out.append((f"{module_name}.{name}" if module_name else name, buf))
    return out


def _peft_trained_layout(root, saved, adapter):
    """Zoo's wrapped get_peft_model_state_dict saves expert LoRA in vanilla PEFT's layout (swapped
    factors for flagged expert classes, a legacy [out, E, R] lora_B) and its wrapped
    set_peft_model_state_dict undoes that on every PEFT load; this direct copy has to as well.
    Shape-checked: a file already in the trained layout and every non-expert adapter pass as is."""
    try:
        from unsloth_zoo.temporary_patches.moe_lora_factor_swap import _from_vanilla
    except Exception:  # noqa: BLE001 - Zoo before 2026.11.1 saves the trained layout
        return saved
    from .ep_native import _whole_expert_counts

    # The swap reshapes by num_experts, the per-rank count under EP; saved tensors hold every expert.
    with _whole_expert_counts(root):
        return _from_vanilla(root, saved, adapter)


def _legacy_lora_b_configs(root, directories):
    """Collective: {adapter: adapter_config.json} for fused expert LoRA adapters, so a grouped_by_expert
    lora_B can be repacked after load as Zoo's PEFT path does. Unreadable config raises on every rank."""
    try:
        from unsloth_zoo.temporary_patches.moe_utils import (
            _has_fused_expert_lora,
            convert_legacy_lora_b,  # noqa: F401
        )
    except Exception:  # noqa: BLE001 - Zoo before the rank_major lora_B packing has one layout
        return {}
    if os.environ.get("UNSLOTH_MOE_LORA_B_LAYOUT"):
        return {}
    import json

    configs, error = {}, None
    directories = [(a, d) for a, d in directories if _has_fused_expert_lora(root, a)]
    if not directories:
        return {}
    for adapter, directory in directories:
        path = os.path.join(directory, "adapter_config.json")
        try:
            with open(path, "r", encoding = "utf-8") as f:
                configs[adapter] = json.load(f)
        except Exception as exc:  # noqa: BLE001
            error = (
                f"Unsloth: native FSDP2 resume cannot read {path} ({type(exc).__name__}: {exc}), so "
                f"the fused MoE expert lora_B layout of adapter {adapter!r} is unknown; set "
                f"UNSLOTH_MOE_LORA_B_LAYOUT to the layout it was saved in."
            )
            break
    group, usable = _dcp_group(root)
    if usable and not _all_ranks_agree(error is None, group):
        raise ValueError(
            error or "Unsloth: another rank could not read this checkpoint's expert LoRA layout."
        )
    if error is not None:
        raise ValueError(error)
    return configs


def _repack_legacy_lora_b(root, configs):
    """Repack loaded grouped_by_expert lora_B to rank_major in place; returns tensors moved."""
    if not configs:
        return 0
    from torch.distributed.tensor.experimental import implicit_replication
    from unsloth_zoo.temporary_patches.moe_utils import convert_legacy_lora_b

    with implicit_replication():  # Zoo's plain permutation index against the sharded lora_B
        return sum(
            convert_legacy_lora_b(root, adapter, config) for adapter, config in configs.items()
        )


def _repack_legacy_lora_b_optimizer(optimizer):
    """Permute restored optimizer state of repacked lora_B to match (the native hook bypasses Zoo's
    Trainer resume wrapper). Consumes the marker, so a second call is a no-op. Returns (moved, reset)."""
    if not any(
        getattr(p, "_unsloth_lora_b_repacked", None) is not None
        for group in getattr(optimizer, "param_groups", ())
        for p in group["params"]
    ):
        return 0, 0
    from torch.distributed.tensor.experimental import implicit_replication
    from unsloth_zoo.temporary_patches.moe_utils import repack_optimizer_state_for_legacy_lora_b

    with implicit_replication():
        moved, reset = repack_optimizer_state_for_legacy_lora_b(optimizer)
    if moved or reset:
        _print_rank0(
            f"Unsloth: native FSDP2 resume moved the optimizer state of {moved} repacked fused MoE "
            f"expert lora_B tensors to the rank_major column order"
            + (f"; {reset} reset (8-bit state cannot be permuted)." if reset else ".")
        )
    return moved, reset


def _check_checkpoint_tables(root, checkpoint):
    """Collective: the frozen table provenance of a Trainer checkpoint's adapters (frozen_tables.json at the
    checkpoint for "default", in <checkpoint>/<name> for the others) against the model's tables, before anything is
    read. A mismatch warns (UNSLOTH_FROZEN_TABLE_PROVENANCE=strict: raises on every rank, nothing loaded)."""
    from .frozen_table_provenance import check_provenance

    directories = [checkpoint]
    peft_config = getattr(root, "peft_config", None) if _is_peft(root) else None
    if isinstance(peft_config, dict):
        directories += [
            os.path.join(checkpoint, name)
            for name in peft_config
            if name != "default" and os.path.isdir(os.path.join(checkpoint, name))
        ]
    error = None
    try:
        for directory in directories:
            check_provenance(root, directory)
    except ValueError as exc:
        error = str(exc)
    group, usable = _dcp_group(root)
    if usable and not _all_ranks_agree(error is None, group):
        raise ValueError(
            error or "Unsloth: another rank refused this checkpoint's frozen lookup tables."
        )
    if error is not None:
        raise ValueError(error)


def _converted_checkpoint_by_name(root, saved, unmatched):
    names = {name for name, _ in root.named_parameters()} | set(root.state_dict().keys())
    extra = [key for key in saved if key not in names]
    if not extra:
        return {}
    try:
        from ..import_fixes import converted_checkpoint_values
    except Exception:
        return {}
    # Conversion needs 1-GPU shapes; EP local shards (tagged "_unsloth_ep") lack them, so they stay unmatched.
    unmatched = {
        name: t for name, t in unmatched.items() if getattr(t, "_unsloth_ep", None) is None
    }
    shapes = {name: tuple(tensor.shape) for name, tensor in unmatched.items()}
    return converted_checkpoint_values(root, list(unmatched), extra, saved.__getitem__, shapes)


def checkpoint_state_by_name(root, checkpoint):
    """(mapped, legacy_lora_b, is_adapter): a Trainer checkpoint's weights (PEFT adapter or full model, as
    save_model wrote them) keyed by `root`'s parameter / persistent buffer names, full (1-GPU) tensors on the
    CPU. PEFT's saved keys drop the adapter name; it is put back for each trainable parameter. Raises if a
    trainable parameter has no saved tensor (the resume would silently keep the fresh value)."""
    adapters = []
    active = getattr(root, "active_adapters", None)
    if isinstance(active, (list, tuple)):
        adapters = [a for a in active if isinstance(a, str)]
    elif isinstance(getattr(root, "active_adapter", None), str):
        adapters = [root.active_adapter]
    peft_config = getattr(root, "peft_config", None) if _is_peft(root) else None
    absent = []
    if isinstance(peft_config, dict) and peft_config:
        # PeftModel.save_pretrained writes every adapter in peft_config: "default" at the checkpoint
        # root, every other one under <checkpoint>/<adapter>/; each file drops its adapter's name from
        # the keys. Active adapters first, so shared tensors (resized embeddings) come from them.
        active_names = [a for a in adapters if a in peft_config]
        adapters = active_names + [a for a in peft_config if a not in active_names]
        sources, directories = [], []
        for adapter in adapters:
            directory = checkpoint if adapter == "default" else os.path.join(checkpoint, adapter)
            if adapter not in active_names and not _has_checkpoint_weights(directory):
                absent.append(adapter)  # an inactive adapter this checkpoint did not save
                continue
            saved = _read_checkpoint_weights(directory)[0]
            sources.append((adapter, _peft_trained_layout(root, saved, adapter)))
            directories.append((adapter, directory))
        legacy_lora_b = _legacy_lora_b_configs(root, directories)
        is_adapter = True
    else:
        saved, is_adapter = _read_checkpoint_weights(checkpoint)
        sources = [(adapter, saved) for adapter in adapters] or [(None, saved)]
        legacy_lora_b = {}
    owner_of = _adapter_owner(root, adapters)
    loaded = {adapter for adapter, _ in sources}
    save_keys = (
        {adapter: _peft_save_keys(root, adapter) for adapter, _ in sources if adapter is not None}
        if _is_peft(root)
        else {}
    )

    mapped = {}
    missing = []
    unmatched = {}
    # Persistent buffers too (e.g. DeepSeek's routing correction bias): the state dict holds them.
    tensors = list(root.named_parameters()) + _persistent_buffers(root)
    for name, param in tensors:
        owner = owner_of(name)
        if owner in absent:
            continue
        key = None
        # An adapter's own tensors come only from that adapter's file; shared ones (resized
        # embeddings, buffers) from the first file holding them.
        for adapter, saved in sources:
            if owner is not None and adapter != owner:
                continue
            candidates = [name]
            if save_keys.get(adapter, {}).get(name) is not None:
                candidates.insert(0, save_keys[adapter][name])
            if adapter is not None:
                candidates.append(name.replace(f".modules_to_save.{adapter}.", "."))
                candidates.append(_peft_saved_key(name, adapter))
            key = next((c for c in candidates if c in saved), None)
            if key is not None:
                mapped[name] = saved[key]
                break
        if key is None:
            unmatched[name] = param
        # A saved adapter must restore all its tensors, frozen (inactive) ones included.
        if key is None and (param.requires_grad or (owner is not None and owner in loaded)):
            missing.append(name)
    if unmatched and not is_adapter and len(sources) == 1:
        # transformers 5 full checkpoints hold the original per-expert layout; map back as the Trainer's resume does.
        recovered = _converted_checkpoint_by_name(root, sources[0][1], unmatched)
        mapped.update(recovered)
        missing = [name for name in missing if name not in recovered]
    if absent:
        _print_rank0(
            f"Unsloth: native FSDP2 resume: {checkpoint} holds no weights for the inactive adapters "
            f"{absent}; they keep their current values."
        )
    if missing:
        raise RuntimeError(
            f"Unsloth: native FSDP2 resume found no saved tensor for {len(missing)} parameters "
            f"(e.g. {missing[0]}) in {checkpoint}."
        )
    return mapped, legacy_lora_b, is_adapter


def native_load_model_checkpoint(model, checkpoint):
    """Collective: load a Trainer checkpoint's weights (PEFT adapter or full model, as save_model wrote
    them) into a natively sharded model with `set_model_state_dict(full_state_dict)`. PEFT's saved keys
    drop the adapter name; it is put back for each trainable parameter. Raises if a trainable parameter
    has no saved tensor (the resume would silently keep the fresh value)."""
    from torch.distributed.checkpoint.state_dict import StateDictOptions, set_model_state_dict

    root = _native_root(model)
    _check_checkpoint_tables(
        root, checkpoint
    )  # before any read: a refused checkpoint changes nothing
    n_loaded = _native_load_hf_sharded(root, checkpoint)
    if n_loaded is not None:
        _print_rank0(
            f"Unsloth: native FSDP2 resumed {n_loaded} tensors from {checkpoint} (sharded read)."
        )
        return n_loaded
    mapped, legacy_lora_b, is_adapter = checkpoint_state_by_name(root, checkpoint)
    n_loaded = len(mapped)  # set_model_state_dict may add entries to the dict it is given
    tensors = _mixed_device_model(root)
    if tensors is not None:
        # torch's full load fails across devices (e.g. CPU input embedding): place each tensor like its parameter.
        mapped = {
            name: _distribute_like(value, tensors.get(name)) for name, value in mapped.items()
        }
    set_model_state_dict(
        root,
        mapped,
        options = StateDictOptions(full_state_dict = tensors is None, strict = False),
    )
    repacked = _repack_legacy_lora_b(root, legacy_lora_b)
    if repacked:
        _print_rank0(
            f"Unsloth: native FSDP2 resume repacked {repacked} fused MoE expert lora_B tensors saved "
            f"grouped_by_expert to PEFT's rank_major layout."
        )
    _print_rank0(
        f"Unsloth: native FSDP2 resumed {n_loaded} {'adapter ' if is_adapter else ''}tensors from "
        f"{checkpoint}."
    )
    return n_loaded


def _save_unwrapped(
    trainer,
    root,
    output_dir,
    state_dict = None,
):
    """Trainer._save with `trainer.model` set to the sharded root for the call: on a wrapper (a
    torch.compile OptimizedModule) _save would take `self.model.state_dict()`, whose `_orig_mod.`
    keys PEFT's adapter selection does not match, and write an empty adapter."""
    held = trainer.model
    trainer.model = root
    try:
        with _writes_as_main_process(trainer.args):
            if state_dict is None:
                trainer._save(output_dir)
            else:
                trainer._save(output_dir, state_dict = state_dict)
    finally:
        trainer.model = held


@contextlib.contextmanager
def _writes_as_main_process(args):
    """Only the writer calls _save_unwrapped, which off global rank 0 (a sub-mesh writer) has should_save
    False. transformers >= 5.23's Trainer._save returns before writing on such a rank and passes
    is_main_process = should_save to save_pretrained, so for the call should_save reads True on this
    rank. Patched on the class (one process per rank): the training_args.bin it pickles stays loadable."""
    cls = type(args)
    if (
        args is None
        or getattr(args, "should_save", True)
        or not isinstance(getattr(cls, "should_save", None), property)
    ):
        yield
        return
    own = cls.__dict__.get("should_save", _MISSING_ATTR)
    cls.should_save = property(lambda self: True)
    try:
        yield
    finally:
        if own is _MISSING_ATTR:
            del cls.should_save
        else:
            cls.should_save = own


_MISSING_ATTR = object()


def _trainer_save_writer(trainer, root):
    """(writes, writer_rank) for a Trainer save of `root`: should_save, unless the mesh leaves out
    rank 0, then its own first rank (else nobody writes and the mesh waits forever)."""
    from .fsdp2_save import _dist, mesh_writer_rank

    writer_rank = mesh_writer_rank(root)
    if writer_rank == 0:
        return bool(trainer.args.should_save), 0
    dist = _dist()
    return dist is not None and dist.get_rank() == writer_rank, writer_rank


def _install_trainer_hooks():
    try:
        from transformers import Trainer
    except Exception:
        return False
    if getattr(Trainer, _PATCHED, False):
        return True
    original_save_model = Trainer.save_model

    @functools.wraps(original_save_model)
    def save_model(
        self,
        output_dir = None,
        _internal_call = False,
    ):
        model = getattr(self, "model", None)
        if not is_native_fsdp2(model) or getattr(self, "is_fsdp_enabled", False):
            return original_save_model(self, output_dir, _internal_call = _internal_call)
        if output_dir is None:
            output_dir = self.args.output_dir
        # Every rank gathers from the sharded root (not a compile/DDP wrapper): no key prefix.
        root = _native_root(model)
        if _is_peft(root):
            # The adapter save also writes frozen tensors (resized embeddings, inactive adapters,
            # modules_to_save): gather those with the trainable ones, PEFT picks what it writes.
            from .fsdp2_save import fsdp2_gathered
            from ..save import _fsdp2_peft_saved_frozen

            include = _fsdp2_peft_saved_frozen(root, {})
            with fsdp2_gathered(root, trainable_only = True, include = include) as writer:
                if writer is not False and _trainer_save_writer(self, root)[0]:
                    _save_unwrapped(self, root, output_dir)
        elif getattr(getattr(type(root), "save", None), "_unsloth_fsdp2_collective", False):
            # A SentenceTransformer (FastSentenceTransformer): its trainer's _save ignores a state_dict
            # and calls model.save_pretrained, so gather here; the collective save then just writes.
            from .fsdp2_save import fsdp2_gathered
            from .sentence_transformer import fsdp2_st_usage_snippet
            with fsdp2_st_usage_snippet(root), fsdp2_gathered(root) as writer:
                if writer is not False and _trainer_save_writer(self, root)[0]:
                    _save_unwrapped(self, root, output_dir)
        else:
            from .fsdp2_save import _dist, _wait_for_writer, writes_off_rank0

            state_dict = native_full_state_dict(root)
            writer, writer_rank = _trainer_save_writer(self, root)
            failure = None
            try:
                if writer:
                    with writes_off_rank0(root, writer_rank):
                        _save_unwrapped(self, root, output_dir, state_dict = state_dict)
            except BaseException as exc:
                failure = exc
                raise
            finally:
                # As in fsdp2_gathered: the other ranks wait for the (possibly multi-GB) write
                # through the store, so they cannot run ahead into the optimizer save's or the next
                # step's collectives and hit their timeout while rank 0 is still writing.
                dist = _dist()
                if dist is not None:
                    _wait_for_writer(dist, writer, writer_rank, failed = failure)
        if getattr(self.args, "push_to_hub", False) and not _internal_call:
            self.push_to_hub(commit_message = "Model save", revision = self.args.hub_revision)

    original_move = getattr(Trainer, "_move_model_to_device", None)

    if original_move is not None:

        @functools.wraps(original_move)
        def _move_model_to_device(self, model, device):
            # shard_model already put every shard and replicated tensor on the mesh device (or keeps
            # the shards on the CPU under CPUOffloadPolicy); Trainer.__init__ only skips this placement
            # for is_fsdp_enabled, which native FSDP2 leaves False. `.to(device)` would move offloaded
            # shards to the GPU.
            if is_native_fsdp2(model):
                return None
            return original_move(self, model, device)

        Trainer._move_model_to_device = _move_model_to_device

    original_create_optimizer = Trainer.create_optimizer

    @functools.wraps(original_create_optimizer)
    def create_optimizer(self, *args, **kwargs):
        if (
            is_native_fsdp2(getattr(self, "model", None))
            and getattr(self, "optimizer", None) is None
        ):
            # Eval/predict before train leave units gathered: the optimizer must bind shards, not copies.
            from .fsdp2_save import _reshard_units, fsdp2_units
            _reshard_units(fsdp2_units(self.model))
        optimizer = original_create_optimizer(self, *args, **kwargs)
        if is_native_fsdp2(getattr(self, "model", None)):
            # Before the LR scheduler records one base LR per group.
            _split_mixed_param_groups(getattr(optimizer, "optimizer", optimizer))
            # A bnb optimizer that cannot step local shards is refused here, not in step one.
            _refuse_bnb_optimizer_instance(optimizer)
            from .fsdp2_torchao_optim import prepare_torchao_dtensor_optimizer

            prepare_torchao_dtensor_optimizer(optimizer)
        return optimizer

    original_create_scheduler = Trainer.create_scheduler

    @functools.wraps(original_create_scheduler)
    def create_scheduler(
        self,
        num_training_steps,
        optimizer = None,
        *args,
        **kwargs,
    ):
        # A subclass create_optimizer that builds its own optimizer (UnslothTrainer with
        # embedding_learning_rate / loraplus_lr_ratio, DecisionTrainer) never reaches the base hook
        # above, and transformers 4.x builds the scheduler before Accelerator.prepare splits the
        # groups. Split here, before the scheduler records one base LR (and lambda) per group.
        target = optimizer if optimizer is not None else getattr(self, "optimizer", None)
        if is_native_fsdp2(getattr(self, "model", None)):
            _refuse_bnb_optimizer_instance(target)  # a subclass create_optimizer's bitsandbytes one
        if (
            target is not None
            and getattr(self, "lr_scheduler", None) is None
            and is_native_fsdp2(getattr(self, "model", None))
            and _split_mixed_param_groups(_inner_optimizer(target))
        ):
            _print_rank0(
                "Unsloth: native FSDP2 split optimizer groups mixing sharded and replicated "
                "parameters (each kind needs its own foreach / fused group) before the LR scheduler."
            )
        return original_create_scheduler(self, num_training_steps, optimizer, *args, **kwargs)

    original_save_optimizer = Trainer._save_optimizer_and_scheduler

    @functools.wraps(original_save_optimizer)
    def _save_optimizer_and_scheduler(self, output_dir):
        model = getattr(self, "model", None)
        if not is_native_fsdp2(model) or getattr(self, "is_fsdp_enabled", False):
            return original_save_optimizer(self, output_dir)
        # Collective full optimizer state (the original saves rank 0's shards only), then the scheduler.
        # UNSLOTH_FSDP2_DCP_OPTIM=1: each rank writes its own shards instead. A stale file of the
        # other format in a reused directory is removed once the new one is written (a failed save
        # keeps it), so a resume cannot read it.
        # The flag is read per rank: every rank writes the format they all asked for (a mixed
        # choice would pair dcp.save's collectives with the full gather's), before any cleanup.
        should_save, writer_rank = _trainer_save_writer(self, _native_root(model))
        group, usable = _dcp_group(_native_root(model))
        sharded = usable and _all_ranks_agree(_env_on("UNSLOTH_FSDP2_DCP_OPTIM", False), group)
        dcp_dir = os.path.join(output_dir, _OPTIMIZER_DCP_DIR)
        stale = [os.path.join(output_dir, _OPTIMIZER_NAME)] if sharded else [dcp_dir]
        if sharded:
            step = getattr(getattr(self, "state", None), "global_step", None)
            native_save_optimizer_sharded(model, self.optimizer, dcp_dir, step = step)
        else:
            native_save_optimizer(
                model,
                self.optimizer,
                os.path.join(output_dir, _OPTIMIZER_NAME),
                should_save = should_save,
            )
        scheduler = getattr(self, "lr_scheduler", None)
        from .fsdp2_save import _dist, _wait_for_writer
        from .tp_native import _atomic_torch_save

        dist = _dist()
        failure = None
        try:
            if should_save:
                if scheduler is not None:
                    _atomic_torch_save(
                        scheduler.state_dict(), os.path.join(output_dir, _SCHEDULER_NAME)
                    )
                if not sharded:
                    # Also what a sharded save that stopped mid-swap left, which a resume would read.
                    old, temps = _dcp_siblings(dcp_dir)
                    stale += [old] + temps
                for path in stale:
                    _remove_tree(path)
        except BaseException as exc:
            failure = exc
            raise
        finally:
            if dist is not None:
                # A failed scheduler write raises on every rank, as a failed optimizer write does.
                _wait_for_writer(dist, should_save, writer_rank, failed = failure)

    original_load_optimizer = Trainer._load_optimizer_and_scheduler

    @functools.wraps(original_load_optimizer)
    def _load_optimizer_and_scheduler(self, checkpoint, *args, **kwargs):
        model = getattr(self, "model", None)
        if (
            checkpoint is None
            or not is_native_fsdp2(model)
            or getattr(self, "is_fsdp_enabled", False)
        ):
            return original_load_optimizer(self, checkpoint, *args, **kwargs)
        from .adafactor_sharded import refuse_adafactor_on_another_layout

        refuse_adafactor_on_another_layout(self, checkpoint)
        local = [
            _resolve_dcp_dir(os.path.join(checkpoint, _OPTIMIZER_DCP_DIR)) is not None,
            os.path.isfile(os.path.join(checkpoint, _OPTIMIZER_NAME)),
            os.path.isfile(os.path.join(checkpoint, _SCHEDULER_NAME)),
        ]
        group, usable = _dcp_group(_native_root(model))
        if usable:
            # Each rank's node-local view is voted on: all read one format or skip together.
            sharded, full, scheduler, none_saved, no_scheduler = _all_ranks_agree(
                local + [not (local[0] or local[1]), not local[2]], group
            )
        else:
            # A multi-dimensional sub-mesh has no one group to vote on; it only reads optimizer.pt.
            sharded, full, scheduler = False, local[1], local[2]
            none_saved, no_scheduler = not full, not scheduler
        if none_saved or no_scheduler:
            return original_load_optimizer(self, checkpoint, *args, **kwargs)
        if not scheduler or not (sharded or full):
            raise RuntimeError(
                f"Unsloth: native FSDP2 resume: the ranks see different optimizer / scheduler files "
                f"in {checkpoint} (node-local storage?); every rank must read the same checkpoint."
            )
        # Whichever format the checkpoint holds (the sharded directory when both are present).
        loaded = native_load_optimizer(
            model,
            self.optimizer,
            os.path.join(checkpoint, _OPTIMIZER_DCP_DIR if sharded else _OPTIMIZER_NAME),
            trainer = self,
        )
        from .portable_resume import remap_scheduler_state

        # _split_mixed_param_groups can turn one saved group into two; the scheduler keeps one entry per saved group.
        _record_saved_group_origins(_native_root(model), _inner_optimizer(self.optimizer), loaded)
        self.lr_scheduler.load_state_dict(
            remap_scheduler_state(
                self.optimizer, _resume_torch_load(os.path.join(checkpoint, _SCHEDULER_NAME))
            )
        )

    original_load_from_checkpoint = Trainer._load_from_checkpoint

    @functools.wraps(original_load_from_checkpoint)
    def _load_from_checkpoint(
        self,
        resume_from_checkpoint,
        model = None,
    ):
        target = model if model is not None else getattr(self, "model", None)
        if not is_native_fsdp2(target) or getattr(self, "is_fsdp_enabled", False):
            return original_load_from_checkpoint(self, resume_from_checkpoint, model)
        # Copying full tensors into DTensor parameters (load_state_dict / PEFT load_adapter) cannot work.
        native_load_model_checkpoint(target, resume_from_checkpoint)

    original_load_best_model = getattr(Trainer, "_load_best_model", None)

    if original_load_best_model is not None:

        @functools.wraps(original_load_best_model)
        def _load_best_model(self, *args, **kwargs):
            model = getattr(self, "model", None)
            if not is_native_fsdp2(model) or getattr(self, "is_fsdp_enabled", False):
                return original_load_best_model(self, *args, **kwargs)
            # load_best_model_at_end: the same native load as a resume (collective, every rank).
            native_load_model_checkpoint(model, self.state.best_model_checkpoint)

        Trainer._load_best_model = _load_best_model

    original_mixed_mesh = getattr(Trainer, "_has_mixed_mesh_grads", None)
    if original_mixed_mesh is not None:

        @functools.wraps(original_mixed_mesh)
        def _has_mixed_mesh_grads(self, model):
            # _mixed_mesh_grad_norm skips our clip + fp16 unscale and sums 16-bit norms in 16 bits;
            # native FSDP2 mixes replicated and sharded grads, so stay on the accelerator path.
            if (
                is_native_fsdp2(model)
                or is_native_fsdp2(getattr(self, "model", None))
                or _native_models(getattr(self, "accelerator", None))
            ):
                return False
            return original_mixed_mesh(self, model)

        Trainer._has_mixed_mesh_grads = _has_mixed_mesh_grads

    original_create_accelerator = getattr(Trainer, "create_accelerator_and_postprocess", None)
    if original_create_accelerator is not None:

        @functools.wraps(original_create_accelerator)
        def create_accelerator_and_postprocess(self, *args, **kwargs):
            out = original_create_accelerator(self, *args, **kwargs)
            accelerator = getattr(self, "accelerator", None)
            if accelerator is not None:
                # The Trainer owns this accelerator: its prepare / save paths are the supported ones.
                setattr(accelerator, _TRAINER_ACCELERATOR, True)
            return out

        Trainer.create_accelerator_and_postprocess = create_accelerator_and_postprocess
    Trainer.save_model = save_model
    Trainer.create_optimizer = create_optimizer
    Trainer.create_scheduler = create_scheduler
    Trainer._save_optimizer_and_scheduler = _save_optimizer_and_scheduler
    Trainer._load_optimizer_and_scheduler = _load_optimizer_and_scheduler
    Trainer._load_from_checkpoint = _load_from_checkpoint
    setattr(Trainer, _PATCHED, True)
    return True


def _is_peft(model):
    model = _native_root(model)
    try:
        from peft import PeftModel
        return isinstance(model, PeftModel)
    except Exception:
        return False


def install_native_fsdp2_hooks():
    """Idempotent: accelerate treats a native FSDP2 model as prepared (no DDP / FSDP wrap), no_sync
    turns gradient reduction off for accumulation, clip_grad_norm_ handles DTensor gradients, and
    Trainer.save_model gathers collectively."""
    a = _install_accelerate_hooks()
    t = _install_trainer_hooks()
    from .fsdp2_save import install_custom_object_save_unwrap

    install_custom_object_save_unwrap()
    return a and t


def _has_cpu_tensors(optimizer, grads = False):
    for group in optimizer.param_groups:
        for p in group["params"]:
            t = p.grad if grads else p
            if t is not None and t.device.type == "cpu":
                return True
    return False


def _local_grads_if_mixed(optimizer):
    """Swap DTensor grads for their local shards when DTensor and plain grads mix: one foreach unscale
    takes one tensor kind ("got mixed torch.Tensor and DTensor"), or when a DTensor grad is on the CPU
    (CPUOffloadPolicy): DTensor's found_inf reduce would need a CPU collective a NCCL-only group lacks.
    Elementwise, so the shard result is the same; ShardedGradScaler.unscale_ agrees found_inf over ranks."""
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        return optimizer
    groups, dtensor, plain, cpu_dtensor = [], False, False, False
    for group in optimizer.param_groups:
        params = []
        for p in group["params"]:
            grad = p.grad
            if isinstance(grad, DTensor):
                dtensor = True
                cpu_dtensor = cpu_dtensor or grad.device.type == "cpu"
                p = types.SimpleNamespace(grad = grad._local_tensor)
            elif grad is not None:
                plain = True
            # Plain grads keep their parameter: upstream reassigns a coalesced float16 sparse grad to it.
            params.append(p)
        groups.append({"params": params})
    if not ((dtensor and plain) or cpu_dtensor):
        return optimizer
    return types.SimpleNamespace(param_groups = groups)


def _scaler_for_native(trainer):
    """float16: the GradScaler's inf check must agree over ranks, or one rank skips a step the
    others take. ShardedGradScaler all-reduces it."""
    accelerator = getattr(trainer, "accelerator", None)
    scaler = getattr(accelerator, "scaler", None)
    if scaler is None:
        return False
    try:
        import torch.distributed as dist
        from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
    except ImportError:
        return False
    if isinstance(scaler, ShardedGradScaler):
        return False

    class _ShardedGradScaler(ShardedGradScaler):
        # Fused optimizers fail on found_inf [1] from unscale_; keep it 0-dim like GradScaler.
        def unscale_(self, optimizer):
            super().unscale_(optimizer)
            if not self.is_enabled():
                return
            self._one_flag(optimizer)

        def _check_inf_per_device(self, optimizer):
            # Unscale-free steps skip all-reduce; overflow skips diverge, so agree over ranks.
            super()._check_inf_per_device(optimizer)
            state = self._per_optimizer_states[id(optimizer)]
            works, copies = [], []
            for found_inf in state["found_inf_per_device"].values():
                if self._device != "cpu" and found_inf.device.type == "cpu":
                    on_device = found_inf.to(self._device)
                    copies.append((found_inf, on_device))
                    found_inf = on_device
                works.append(dist.all_reduce(found_inf, async_op = True, group = self.process_group))
            for work in works:
                work.wait()
            for found_inf, on_device in copies:
                found_inf.copy_(on_device)
            self._one_flag(optimizer)
            return state["found_inf_per_device"]

        def _unscale_grads_(
            self,
            optimizer,
            inv_scale,
            found_inf,
            allow_fp16 = True,
        ):
            # CPU grads get non_blocking copies of CUDA inv_scale / found_inf, read before they land.
            if inv_scale.device.type != "cpu" and _has_cpu_tensors(optimizer, grads = True):
                inv_scale, found_inf = inv_scale.cpu(), found_inf.cpu()
            return super()._unscale_grads_(
                _local_grads_if_mixed(optimizer), inv_scale, found_inf, allow_fp16
            )

        def step(self, optimizer, *args, **kwargs):
            # Same race for a fused optimizer's grad_scale / found_inf on CPU parameters: use host copies.
            if not (
                self.is_enabled()
                and getattr(optimizer, "_step_supports_amp_scaling", False)
                and (self._device == "cpu" or _has_cpu_tensors(optimizer))
            ):
                return super().step(optimizer, *args, **kwargs)
            had = "step" in optimizer.__dict__
            previous = optimizer.__dict__.get("step")
            real = optimizer.step

            def step_with_host_flags(*a, **k):
                for name in ("grad_scale", "found_inf"):
                    t = getattr(optimizer, name, None)
                    if isinstance(t, torch.Tensor) and t.device.type != "cpu":
                        setattr(optimizer, name, t.cpu())
                # Fused optimizers step on inf grads (advancing lr); skip here too (host found_inf,
                # no sync). CPU offload switches adamw_torch to fused, one lr step ahead.
                found_inf = getattr(optimizer, "found_inf", None)
                if isinstance(found_inf, torch.Tensor) and bool(found_inf.sum() > 0):
                    return None
                return real(*a, **k)

            optimizer.step = step_with_host_flags
            try:
                return super().step(optimizer, *args, **kwargs)
            finally:
                if had:
                    optimizer.step = previous
                else:
                    del optimizer.step

        def _one_flag(self, optimizer):
            # Fused kernels skip only on == 1: one 0/1 flag on device 0, zeros elsewhere.
            state = self._per_optimizer_states[id(optimizer)]
            found = state["found_inf_per_device"]
            if not found:
                return
            first = next(iter(found.values()))
            total = sum(t.reshape(()).to(first.device) for t in found.values()).clamp(max = 1.0)
            state["found_inf_per_device"] = {
                d: total if i == 0 else torch.zeros((), dtype = t.dtype, device = t.device)
                for i, (d, t) in enumerate(found.items())
            }

    kwargs = {}
    handler = getattr(accelerator, "scaler_handler", None)
    if handler is not None and hasattr(handler, "to_kwargs"):
        kwargs = handler.to_kwargs()
    kwargs.setdefault("device", getattr(scaler, "_device", "cuda"))
    # Loss scales by world size, so fp16 overflows; divide init_scale by it unless user-set.
    world = _loss_scale_ranks(trainer)
    if world > 1 and "init_scale" not in kwargs:
        kwargs["init_scale"] = 2.0**16 / world
    accelerator.scaler = _ShardedGradScaler(**kwargs)
    return True


def _loss_scale_ranks(trainer):
    """How many times one GPU's per-token loss gradient a rank's backward carries: the Trainer multiplies
    each rank's loss by accelerator.num_processes (its token mean over the world), divided by the tensor
    parallel size (tp peers share a batch whose tokens the gathered count repeats). That is the world, not
    the FSDP2 mesh: on two disjoint 2-rank sub-meshes of 4 ranks it is 4. Context parallel peers share a
    batch but CP divides the gathered count by cp, so CP = 2, DP = 1 is the world (2) too."""
    accelerator = getattr(trainer, "accelerator", None)
    model = getattr(trainer, "model", None)
    ranks = getattr(accelerator, "num_processes", None)
    if not isinstance(ranks, int) or ranks < 1:
        ranks = None
        try:
            import torch.distributed as dist
            if dist.is_available() and dist.is_initialized():
                ranks = int(dist.get_world_size())
        except Exception:
            pass
        if ranks is None:
            return _data_parallel_size(model)
    pc = getattr(accelerator, "parallelism_config", None)
    tp = int(getattr(pc, "tp_size", 1) or 1) if pc is not None else 1
    tp_native = sys.modules.get(f"{__package__}.tp_native") if __package__ else None
    if tp == 1 and tp_native is not None and model is not None:
        try:
            if tp_native.is_tensor_parallel(model):
                tp_mesh = tp_native._tp_meshes(model)[0]
                tp = int(tp_mesh.size()) if tp_mesh is not None else 1
        except Exception:
            tp = 1
    return max(1, ranks // max(1, tp))


def _data_parallel_size(model):
    mesh = getattr(model, "__dict__", {}).get("_unsloth_fsdp2_mesh") if model is not None else None
    try:
        if mesh is not None:
            return int(mesh.size())
    except Exception:
        pass
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized():
            return int(dist.get_world_size())
    except Exception:
        pass
    return 1


def _native_optimizer(optimizer):
    """Whether an optimizer steps parameters shard_model produced (marked on each of them)."""
    groups = getattr(_inner_optimizer(optimizer), "param_groups", None) or []
    return any(
        getattr(p, "_unsloth_fsdp2_native_param", False) is True
        for g in groups
        for p in g["params"]
    )


# bitsandbytes optimizers (transformers' OptimizerNames) step plain tensors through custom ops with no
# DTensor sharding strategy. Adam / AdamW, Lion and AdEMAMix (elementwise updates) step each DTensor's
# local shard (fsdp2_bnb_optim), keeping their 8-bit state as on one GPU; the others with a torch
# equivalent are switched to it (as are Adam / AdamW with UNSLOTH_FSDP2_BNB_LOCAL=0); the rest are refused
# (Lion / AdEMAMix too when the local shards cannot be stepped).
_BNB_LOCAL_SHARD_OPTIMS = (
    "adamw_8bit",
    "adamw_bnb_8bit",
    "paged_adamw_8bit",
    "paged_adamw_32bit",
    "lion_8bit",
    "lion_32bit",
    "paged_lion_8bit",
    "paged_lion_32bit",
    "ademamix",
    "ademamix_8bit",
    "paged_ademamix_32bit",
    "paged_ademamix_8bit",
)
_BNB_OPTIMS = {
    "adamw_8bit": "adamw_torch_fused",
    "adamw_bnb_8bit": "adamw_torch_fused",
    "paged_adamw_8bit": "adamw_torch_fused",
    "paged_adamw_32bit": "adamw_torch_fused",
    "rmsprop_bnb": "rmsprop",
    "rmsprop_bnb_8bit": "rmsprop",
    "rmsprop_bnb_32bit": "rmsprop",
}
_BNB_UNSUPPORTED = (
    "lion_8bit",
    "lion_32bit",
    "paged_lion_8bit",
    "paged_lion_32bit",
    "ademamix",
    "ademamix_8bit",
    "paged_ademamix_32bit",
    "paged_ademamix_8bit",
)


def _swap_bnb_optimizer(training_args, cpu_shards = False):
    """bitsandbytes' optimizers step plain CUDA tensors; native FSDP2 parameters are DTensors. Adam /
    AdamW, Lion and AdEMAMix step the local shards instead, unless UNSLOTH_FSDP2_BNB_LOCAL=0 or the shards
    sit on the CPU (CPU offload, a CPU mesh) and this bitsandbytes cannot step CPU tensors: then Adam /
    AdamW switch to torch's AdamW and Lion / AdEMAMix are refused. CPU-offloaded
    shards also get their step's thread count sized (_install_offload_step_threads)."""
    _install_offload_step_threads(training_args, cpu_shards)
    optim = getattr(training_args, "optim", None)
    if optim is None:
        return False
    name = str(getattr(optim, "value", optim)).strip().lower()
    local = name in _BNB_LOCAL_SHARD_OPTIMS and _bnb_local_shards_available(cpu_shards)
    if name in _BNB_UNSUPPORTED and not local:
        raise ValueError(
            f"Unsloth: native FSDP2 shards parameters as DTensors, and bitsandbytes cannot step this "
            f"run's local shards (optim = '{name}'; UNSLOTH_FSDP2_BNB_LOCAL=0, or CPU shards this "
            f"bitsandbytes cannot step), and torch has no equivalent to switch to. Use optim = "
            f"'adamw_torch' (or 'adamw_torch_fused'), or build a DTensor-compatible optimizer after "
            f"`unsloth.models.fsdp2_native.shard_model(model)` and pass it to the Trainer."
        )
    if cpu_shards and _fused_cpu_adamw(training_args, name):
        return True
    if local:
        off = "torch's AdamW" if name in _BNB_OPTIMS else "refusing this optim"
        _print_rank0(
            f"Unsloth: native FSDP2 keeps optim = '{name}': bitsandbytes steps each rank's local shard "
            f"of the DTensor parameters (8-bit state per shard; UNSLOTH_FSDP2_BNB_LOCAL=0 switches to {off})."
        )
        return False
    target = _BNB_OPTIMS.get(name)
    if target is None:
        return False
    # Fused AdamW steps CPU shards fine; a non-CUDA accelerator mesh keeps adamw_torch.
    if target == "adamw_torch_fused" and not torch.cuda.is_available() and not cpu_shards:
        target = "adamw_torch"
    _print_rank0(
        f"Unsloth: native FSDP2 shards parameters as DTensors, which bitsandbytes' optimizers cannot "
        f"step. Switching optim = '{name}' to '{target}'."
    )
    try:
        from transformers.training_args import OptimizerNames
        training_args.optim = OptimizerNames(target)
    except Exception:
        training_args.optim = target
    return True


def _fused_cpu_adamw(
    training_args,
    name,
    label = "native FSDP2",
):
    """optim = 'adamw_torch' leaves torch's AdamW to pick foreach / fused itself, and foreach only covers
    accelerator tensors: CPU shards (UNSLOTH_FSDP2_CPU_OFFLOAD, a CPU mesh) step one tensor at a time,
    2.6-4.9x slower than the fused CPU kernel (torch >= 2.4) for the same update (fp32, within 1 ulp).
    Switch to adamw_torch_fused, unless optim_args is set (FlashAdamW keys off it) or
    UNSLOTH_CPU_FUSED_ADAMW=0. True when switched."""
    if name != "adamw_torch" or getattr(training_args, "optim_args", None):
        return False
    if os.environ.get("UNSLOTH_CPU_FUSED_ADAMW", "1").strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    _print_rank0(
        f"Unsloth: {label} keeps the trainable shards on the CPU, where torch's AdamW would step one "
        "tensor at a time. Switching optim = 'adamw_torch' to 'adamw_torch_fused' (fused CPU kernel, same "
        "update; UNSLOTH_CPU_FUSED_ADAMW=0 keeps adamw_torch)."
    )
    try:
        from transformers.training_args import OptimizerNames
        training_args.optim = OptimizerNames("adamw_torch_fused")
    except Exception:
        training_args.optim = "adamw_torch_fused"
    return True


# torchrun (nproc > 1) and accelerate launch export OMP_NUM_THREADS=1, so the optimizer step over
# CPU-offloaded shards runs on one core per rank. These hooks raise torch's intra-op threads for that
# step only. The cap matches unsloth_zoo's CPU trainer.
_OFFLOAD_STEP_HOOKS = None
_OFFLOAD_THREAD_CAP = 16


def _launcher_set_one_thread():
    """OMP_NUM_THREADS=1 next to torchrun's (nproc > 1) or accelerate launch's markers is the launcher's
    default, not the user's."""
    if os.environ.get("OMP_NUM_THREADS", "").strip() != "1":
        return False
    if os.environ.get("MKL_NUM_THREADS", "").strip():
        return False
    try:
        local = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))
    except ValueError:
        local = 1
    if os.environ.get("TORCHELASTIC_RUN_ID") and local > 1:
        return True
    return "ACCELERATE_MIXED_PRECISION" in os.environ


def _offload_step_threads():
    """Intra-op threads for an optimizer step over CPU-offloaded shards, or None to leave torch's pool
    alone. UNSLOTH_CPU_THREADS sets the count. Otherwise only a launcher's OMP_NUM_THREADS=1 is
    undone: a rank gets its share of the process's physical cores (split over the node's local ranks
    unless the launcher bound each rank to its own CPUs), at most 16."""
    explicit = os.environ.get("UNSLOTH_CPU_THREADS", "").strip()
    if explicit:
        try:
            return max(1, int(explicit))
        except ValueError:
            return None
    if not _launcher_set_one_thread():
        return None
    try:
        local = max(1, int(os.environ.get("LOCAL_WORLD_SIZE", "1")))
    except ValueError:
        local = 1
    cores, split = None, False
    try:
        from unsloth_zoo.cpu.runtime import cpu_compute_cores, _affinity_split_per_rank
        cores = cpu_compute_cores()
        split = bool(_affinity_split_per_rank(local))
    except Exception:
        pass
    if cores is None:
        try:
            cores = len(os.sched_getaffinity(0))
        except (AttributeError, OSError):
            cores = os.cpu_count() or 1
        try:
            # Logical CPUs: count one per physical core when SMT is on.
            with open("/sys/devices/system/cpu/smt/active", encoding = "utf-8") as f:
                if f.read().strip() == "1":
                    cores = max(1, cores // 2)
        except OSError:
            pass
    threads = min(_OFFLOAD_THREAD_CAP, cores if split else cores // local)
    return threads if threads > 1 else None


def _offload_step_pre_hook(optimizer, args, kwargs):
    state = optimizer.__dict__
    on_cpu = state.get("_unsloth_offload_on_cpu")
    if on_cpu is None:
        on_cpu = state["_unsloth_offload_on_cpu"] = _optimizer_on_cpu(optimizer)
    if not on_cpu or state.get("_unsloth_offload_threads_prev") is not None:
        return None
    target = state.get("_unsloth_offload_threads")
    if target is None:
        target = state["_unsloth_offload_threads"] = _offload_step_threads() or 0
    current = torch.get_num_threads()
    # Only a launcher's single thread is raised; a user's torch.set_num_threads(n > 1) is kept.
    if (
        not target
        or target == current
        or (current != 1 and "UNSLOTH_CPU_THREADS" not in os.environ)
    ):
        return None
    torch.set_num_threads(target)
    state["_unsloth_offload_threads_prev"] = current
    if not state.get("_unsloth_offload_threads_said"):
        state["_unsloth_offload_threads_said"] = True
        _print_rank0(
            f"Unsloth: native FSDP2 steps the CPU-offloaded optimizer on {target} threads per rank "
            f"(was {current}: torchrun / accelerate launch set OMP_NUM_THREADS=1); UNSLOTH_CPU_THREADS "
            "sets the count."
        )
    return None


def _offload_step_post_hook(optimizer, args, kwargs):
    previous = optimizer.__dict__.pop("_unsloth_offload_threads_prev", None)
    if previous is not None:
        torch.set_num_threads(previous)


def _offload_pin_memory(config, device):
    if device.type != "cuda":
        return False
    return config.cpu_offload_pin_memory is None or bool(config.cpu_offload_pin_memory)


def _cpu_offload_policy(config, device):
    """CPUOffloadPolicy for `config`; before pinned shards, ask for exact-size pinned blocks
    (torch 2.14+ CUDA; else a no-op), which only the other offload paths requested so far."""
    pin_memory = _offload_pin_memory(config, device)
    if pin_memory:
        try:
            from unsloth_zoo.gradient_checkpointing import _maybe_enable_exact_pinned
            _maybe_enable_exact_pinned()
        except Exception:
            pass
    return _fsdp_attr("CPUOffloadPolicy")(pin_memory = pin_memory)


def _install_offload_step_threads(training_args, cpu_shards):
    """Size torch's thread pool around optimizer steps over CPU-offloaded shards (CPUOffloadPolicy on a
    GPU mesh; a CPU Trainer sizes its own pool). Global optimizer hooks, installed once."""
    global _OFFLOAD_STEP_HOOKS
    if not cpu_shards or _OFFLOAD_STEP_HOOKS is not None:
        return False
    if _trainer_uses_cpu(training_args) or not torch.cuda.is_available():
        return False
    try:
        from torch.optim.optimizer import (
            register_optimizer_step_post_hook,
            register_optimizer_step_pre_hook,
        )
    except ImportError:
        return False
    _OFFLOAD_STEP_HOOKS = (
        register_optimizer_step_pre_hook(_offload_step_pre_hook),
        register_optimizer_step_post_hook(_offload_step_post_hook),
    )
    return True


def _bnb_local_shards_available(cpu_shards = False):
    from .fsdp2_bnb_optim import (
        bnb_local_shards_enabled,
        bnb_steps_cpu_tensors,
        supports_local_shards,
    )

    if not bnb_local_shards_enabled():
        return False
    if cpu_shards and not bnb_steps_cpu_tensors():
        return False
    try:
        from bitsandbytes.optim import AdamW8bit
    except Exception:
        return False
    return supports_local_shards(AdamW8bit)


def _optimizer_on_cpu(optimizer):
    """Whether any parameter's local shard (or the parameter itself) is a CPU tensor."""
    for group in getattr(optimizer, "param_groups", None) or []:
        for p in group["params"]:
            local = getattr(p, "_local_tensor", p)
            if getattr(local, "device", None) is not None and local.device.type == "cpu":
                return True
    return False


def _native_shards_on_cpu(model, training_args):
    """Where native FSDP2 keeps (or will keep) the trainable shards: on the CPU with
    UNSLOTH_FSDP2_CPU_OFFLOAD, a CPU Trainer (use_cpu) or no CUDA device."""
    if model is not None and is_native_fsdp2(model):
        return any(
            getattr(p, "_local_tensor", p).device.type == "cpu"
            for p in model.parameters()
            if p.requires_grad
        )
    if _trainer_uses_cpu(training_args) or not torch.cuda.is_available():
        return True
    try:
        return bool(FSDP2Config.from_env().cpu_offload)
    except Exception:
        return False


def _localize_bnb_optimizer(optimizer):
    """A bitsandbytes Adam / AdamW (built by the Trainer from args.optim, or passed in) steps the local
    shards of its DTensor parameters (fsdp2_bnb_optim). True when it now does."""
    if optimizer is None:
        return False
    inner = _inner_optimizer(optimizer)
    if not _is_bnb_optimizer_class(type(inner)):
        return False
    if not _bnb_local_shards_available(_optimizer_on_cpu(inner)):
        return False
    from .fsdp2_bnb_optim import localize_bnb_optimizer

    return localize_bnb_optimizer(inner)


# Trainer.__init__ order (transformers 4.57 and 5.x) for wrappers without functools.wraps.
_TRAINER_INIT_ORDER = (
    "model",
    "args",
    "data_collator",
    "train_dataset",
    "eval_dataset",
    "processing_class",
    "model_init",
    "compute_loss_func",
    "compute_metrics",
    "callbacks",
    "optimizers",
)


def native_fsdp2_trainer_init_arguments(init, args, kwargs):
    """`model`, `args`, `model_init` and `optimizers` of a Trainer.__init__(self, *args, **kwargs)
    call, passed by keyword or by position (read from the signature of `init`)."""
    import inspect

    names = ()
    try:
        params = list(inspect.signature(init).parameters.values())
        kinds = (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        names = tuple(p.name for p in params if p.kind in kinds)
        if names and names[0] == "self":
            names = names[1:]
    except (TypeError, ValueError):
        pass
    if "model" not in names:
        names = _TRAINER_INIT_ORDER
    wanted = ("model", "args", "model_init", "optimizers", "optimizer_cls_and_kwargs")
    out = {name: kwargs.get(name) for name in wanted}
    for name, value in zip(names, args):
        if name in out and name not in kwargs:
            out[name] = value
    return out


def _trainer_fsdp_requested(training_args):
    """TrainingArguments(fsdp = ...): transformers 5 keeps it on the arguments (`fsdp`,
    `fsdp_plugin_args`) and the Trainer builds accelerate's FSDP plugin from them; 4.x also exports
    ACCELERATE_USE_FSDP from __post_init__."""
    if training_args is None:
        return False
    return bool(getattr(training_args, "fsdp", None)) or (
        getattr(training_args, "fsdp_plugin_args", None) is not None
    )


def native_fsdp2_defers_to_trainer_fsdp(training_args):
    """TrainingArguments(fsdp = ...) asks for accelerate's FSDP. With no UNSLOTH_FSDP2_BACKEND that
    request wins, as an `accelerate launch` FSDP config does (fsdp2_launch): True, nothing is sharded
    natively. With UNSLOTH_FSDP2_BACKEND=native the two requests conflict: refused before any model
    change (accelerate would wrap the natively sharded model again)."""
    if not _trainer_fsdp_requested(training_args):
        return False
    backend = os.environ.get("UNSLOTH_FSDP2_BACKEND", "").strip().lower()
    if backend in ("native", "unsloth", "torch"):
        raise RuntimeError(
            "Unsloth: UNSLOTH_FSDP2_BACKEND=native shards the model with Unsloth's own FSDP2, but "
            "TrainingArguments(fsdp = ...) also asks accelerate to wrap it. Pick one: drop `fsdp` "
            "(and `fsdp_config`) from the TrainingArguments, or set UNSLOTH_FSDP2_BACKEND=accelerate."
        )
    _print_rank0(
        "Unsloth: TrainingArguments(fsdp = ...) selects accelerate's FSDP, so Unsloth's native FSDP2 "
        "sharding is skipped (set UNSLOTH_FSDP2_BACKEND=native and drop `fsdp` to use it)."
    )
    return True


def _trainer_uses_cpu(training_args):
    """TrainingArguments(use_cpu = True) (4.x `no_cuda`, copied to use_cpu in __post_init__) or
    ACCELERATE_USE_CPU: the Trainer's accelerator runs on the CPU. Read without `args.device`, whose
    first access sets up the distributed state."""
    if getattr(training_args, "use_cpu", False) or getattr(training_args, "no_cuda", False):
        return True
    return str(os.environ.get("ACCELERATE_USE_CPU", "")).strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


_MIXED_GROUPS_REFUSAL = (
    "Unsloth: native FSDP2 got an optimizer whose parameter groups mix sharded (DTensor) and "
    "replicated parameters, together with an LR scheduler built on those groups or with optimizer state "
    "already loaded, so the groups cannot be split. Build the optimizer from "
    "`unsloth.models.fsdp2_native.split_param_groups(...)` (before the scheduler and before loading "
    "state), or let the Trainer build both (optimizers = (None, None))."
)


def _is_bnb_optimizer_class(cls):
    """A bitsandbytes optimizer class, or a subclass of one (Optimizer8bit / Optimizer2State /
    Optimizer1State), read from the MRO's modules so bitsandbytes is not imported."""
    for klass in getattr(cls, "__mro__", None) or (cls,):
        module = str(getattr(klass, "__module__", "") or "")
        if module == "bitsandbytes" or module.startswith("bitsandbytes."):
            return True
    return False


def _refuse_bnb_optimizer_instance(optimizer):
    """A prebuilt optimizer passed as Trainer(optimizers = (opt, ...)) or to accelerator.prepare:
    _swap_bnb_optimizer only edits args.optim, so a bitsandbytes instance would be kept and step
    DTensor shards it cannot handle. Torch optimizers pass."""
    if optimizer is None:
        return
    from ..parallel_capabilities import refuse_shard_unaware_optimizer

    refuse_shard_unaware_optimizer(
        _inner_optimizer(optimizer), "fsdp2"
    )  # Muon would orthogonalize shards
    if _localize_bnb_optimizer(optimizer):
        return
    inner = _inner_optimizer(optimizer)
    if "galore" in type(inner).__name__.lower():
        raise ValueError(_Q_GALORE_REFUSAL)
    if _is_bnb_optimizer_class(type(inner)):
        raise ValueError(
            f"Unsloth: native FSDP2 shards parameters as DTensors, which bitsandbytes' optimizers cannot "
            f"step (got a {type(inner).__name__}; only bitsandbytes Adam / AdamW, Lion, AdEMAMix, "
            "SGD, RMSprop and Adagrad step local shards). "
            "Build a torch optimizer (torch.optim.AdamW over "
            "`unsloth.models.fsdp2_native.split_param_groups(...)`), or let the Trainer build it with "
            "optim = 'adamw_8bit'."
        )


def _bnb_probe_supports_local_shards(cls, kwargs):
    """The localization predicate on the optimizer the Trainer would build: the class alone cannot tell
    (the optimizer name and block_wise / optim_bits come from __init__ and its kwargs), so build it over
    one CPU placeholder parameter (bitsandbytes allocates state lazily) and ask the instance."""
    from .fsdp2_bnb_optim import supports_local_shards

    try:
        probe = cls([nn.Parameter(torch.zeros(1))], **dict(kwargs))
    except Exception:
        return False
    return supports_local_shards(probe)


def _planned_optim(training_args, optimizer_cls_and_kwargs = None):
    # optimizer_cls_and_kwargs overrides args.optim in Trainer.create_optimizer: plan fp32 moments then.
    optim = getattr(training_args, "optim", None)
    if optim is None or optimizer_cls_and_kwargs:
        return None
    try:
        from .fsdp2_perf import _state_size_module

        # The placeholder + optim_args marker optimizers (adamw_4bit_unsloth, muon) by the name the Trainer builds.
        return _state_size_module().resolve_optim_name(training_args)
    except Exception:
        return str(getattr(optim, "value", optim))


def _refuse_bnb_optimizer_cls(optimizer_cls_and_kwargs):
    """Trainer(optimizer_cls_and_kwargs = (cls, kwargs)) overrides args.optim, so the bitsandbytes
    switch in _swap_bnb_optimizer never sees it; bitsandbytes' optimizers step plain CUDA tensors, not
    DTensors. Torch optimizer classes pass. Refused rather than switched: the kwargs are the class's."""
    if not isinstance(optimizer_cls_and_kwargs, (tuple, list)) or not optimizer_cls_and_kwargs:
        return
    cls = optimizer_cls_and_kwargs[0]
    kwargs = optimizer_cls_and_kwargs[1] if len(optimizer_cls_and_kwargs) > 1 else None
    if _is_bnb_optimizer_class(cls) and _bnb_local_shards_available():
        if _bnb_probe_supports_local_shards(cls, kwargs or {}):
            return  # Trainer.create_optimizer builds it; the native hook makes it step local shards
    if _is_bnb_optimizer_class(cls):
        raise ValueError(
            f"Unsloth: native FSDP2 shards parameters as DTensors, which bitsandbytes' optimizers cannot "
            f"step (optimizer_cls_and_kwargs = ({getattr(cls, '__name__', cls)}, ...)). Pass a torch "
            "optimizer class (torch.optim.AdamW) or a bitsandbytes Adam / AdamW, Lion or AdEMAMix, or drop "
            "optimizer_cls_and_kwargs and set optim = 'adamw_8bit' / 'paged_adamw_8bit'."
        )


def _trainer_process_group(training_args, config):
    """Create the process group the way the Trainer would, before sharding needs it: TrainingArguments'
    own device setup (PartialState with ddp_backend, ddp_timeout and use_cpu), which the Trainer runs
    first thing in __init__ anyway. Without it (a namespace), pass ddp_backend / ddp_timeout on."""
    import datetime

    import torch.distributed as dist

    if training_args is None or (dist.is_available() and dist.is_initialized()):
        return
    if isinstance(getattr(type(training_args), "_setup_devices", None), functools.cached_property):
        training_args._setup_devices
        return
    backend = getattr(training_args, "ddp_backend", None)
    if backend:
        config.backend = backend
    timeout = getattr(training_args, "ddp_timeout", None)
    if timeout:
        config.timeout = datetime.timedelta(seconds = int(timeout))


def _refuse_parallelism_config(training_args):
    """transformers 5 TrainingArguments(parallelism_config = accelerate.ParallelismConfig(...)) is
    separate from `fsdp`: accelerate would prepare tensor / context / sequence parallelism or a
    replicate x shard mesh over the natively sharded model. Only a plain shard over every rank (what
    native FSDP2 does) passes. Absent on 4.x."""
    pc = getattr(training_args, "parallelism_config", None)
    if pc is None:
        return
    sizes = {
        name: int(getattr(pc, name, None) or 1)
        for name in ("tp_size", "cp_size", "sp_size", "dp_replicate_size", "dp_shard_size")
    }
    try:
        world = int(os.environ.get("WORLD_SIZE", "1"))
    except ValueError:
        world = 1
    extra = {k: v for k, v in sizes.items() if k != "dp_shard_size" and v > 1}
    if extra or sizes["dp_shard_size"] not in (1, world):
        raise RuntimeError(
            f"Unsloth: native FSDP2 shards over all {world} ranks itself, but TrainingArguments("
            f"parallelism_config = ...) asks accelerate for {', '.join(f'{k}={v}' for k, v in sizes.items())}"
            ". Drop parallelism_config, or set UNSLOTH_FSDP2_BACKEND=accelerate to let accelerate "
            "build that layout."
        )


def _expert_parallel_requested(model):
    """from_pretrained(distributed_config = DistributedConfig(enable_expert_parallel = True))."""
    for m in (model, getattr(model, "get_base_model", lambda: None)()):
        dc = getattr(getattr(m, "config", None), "distributed_config", None)
        if dc is None:
            continue
        ep = (
            dc.get("enable_expert_parallel")
            if isinstance(dc, dict)
            else getattr(dc, "enable_expert_parallel", False)
        )
        if ep is True:
            return True
    return False


def _expert_parallel_params(model):
    if not _is_unsloth_expert_parallel(model):
        return set()
    return {p for p in model.parameters() if getattr(p, "_unsloth_ep", None) is not None}


def _is_unsloth_expert_parallel(model):
    """apply_expert_parallel keeps its ep mesh under `_unsloth_ep` on every wrapper level. The same walk as
    _utils._is_unsloth_expert_parallel, kept here because this module also runs without `unsloth` imported
    (the gloo tests load it by path), and importing _utils pulls unsloth_zoo's accelerator check in."""
    m, depth = model, 0
    while isinstance(getattr(m, "__dict__", None), dict) and depth < 8:
        if m.__dict__.get("_unsloth_ep") is not None:
            return True
        modules = m.__dict__.get("_modules") or {}
        m, depth = (
            modules.get("base_model") or modules.get("model") or modules.get("module"),
            depth + 1,
        )
    return False


def _refuse_tensor_parallel_model(
    model,
    mesh = None,
    compose = False,
):
    """A model loaded with tp_plan or expert parallelism already holds DTensor / per-rank expert
    parameters on its own mesh, and the Trainer would build a ParallelismConfig from its tp_size.
    Native FSDP2 cannot shard it again. An Unsloth tensor parallel model (apply_tensor_parallel) composes
    with shard_model over the data parallel dimension of the same 2-D (dp, tp) mesh (compose = True and
    mesh = that dp mesh): returns True then."""
    if not isinstance(model, nn.Module) or getattr(model, _NATIVE_FLAG, False):
        return False
    if _is_unsloth_expert_parallel(model):
        return False  # shard_model leaves this rank's experts out and shards the rest
    tp_size = getattr(model, "tp_size", None)
    try:
        tp_size = int(tp_size) if tp_size is not None else None
    except (TypeError, ValueError):
        tp_size = None
    # tp_size > 1 too: a stale distributed_config on a model loaded without one is not expert parallel.
    if (tp_size or 1) > 1 and _expert_parallel_requested(model):
        raise RuntimeError(
            "Unsloth: native FSDP2 got a model loaded with transformers expert parallelism "
            f"(DistributedConfig(enable_expert_parallel = True), tp_size = {tp_size}): its experts are "
            "already split over the ranks, and FSDP2 would shard them again. Load it without "
            "distributed_config for native FSDP2, which shards every expert over all ranks itself."
        )
    DTensor = None
    try:
        from torch.distributed.tensor import DTensor
    except ImportError:
        pass
    dtensor = DTensor is not None and any(isinstance(p, DTensor) for p in model.parameters())
    # Any level or module (the marker sits on every wrapper level apply_tensor_parallel was given or below).
    if any(
        m.__dict__.get("_unsloth_tp") or m.__dict__.get("_unsloth_tp_style")
        for m in model.modules()
    ):
        if compose and mesh is not None:
            from .tp_native import check_tp_dp_composition
            check_tp_dp_composition(model, mesh)
            return True
        raise RuntimeError(
            "Unsloth: native FSDP2 does not compose with Unsloth tensor parallelism "
            "(apply_tensor_parallel) here; for data parallel x tensor parallel call "
            "shard_model(model, FSDP2Config(mesh = mesh['dp'])) on a model sharded with "
            "apply_tensor_parallel(model, mesh['tp']) over the same 2-D (dp, tp) mesh."
        )
    if any(m.__dict__.get("_unsloth_pp") for m in model.modules()):
        if compose and mesh is not None:
            return False  # shard_model checked the pp x dp composition (pp_native.check_pp_dp_composition)
        raise RuntimeError(
            "Unsloth: native FSDP2 does not compose with Unsloth pipeline parallelism (apply_pipeline_parallel) "
            "here; for pipeline x data parallel call shard_model(model, FSDP2Config(mesh = mesh['dp'])) on the "
            "split model and train it with PipelineParallel.step (not the Trainer)."
        )
    if (tp_size or 1) > 1 or dtensor:
        raise RuntimeError(
            "Unsloth: native FSDP2 got a model that is already distributed (tensor-parallel tp_plan, "
            f"tp_size = {tp_size}, or DTensor parameters). Load it without tp_plan for native FSDP2, or "
            "use UNSLOTH_FSDP2_BACKEND=accelerate with a ParallelismConfig."
        )


def _refuse_clef(model):
    """DecisionTrainer's Clef models save (adapters + head through staging folders, written by
    `_save` on the rank that calls it) and resume (`_load_clef_checkpoint`, plain tensor copies) outside
    the native collective hooks: rank 0's `_save` would wait in the encoder's gathered save_pretrained
    the other ranks never enter."""
    if getattr(model, "is_clef", False) is True:
        raise RuntimeError(
            "Unsloth: native FSDP2 (UNSLOTH_FSDP2=1) does not support Clef / DecisionTrainer models: "
            "their checkpoint save and resume are not collective, so a multi-rank save would hang. "
            "Train them without UNSLOTH_FSDP2 (DDP or a single GPU)."
        )


_Q_GALORE_REFUSAL = (
    "Unsloth: native FSDP2 (UNSLOTH_FSDP2=1) cannot train with q_galore_config: Q-GaLore's "
    "8-bit optimizer projects whole 2-D weights, and native FSDP2 hands it DTensor shards. Set "
    "q_galore_config = None, or launch without UNSLOTH_FSDP2."
)


def _refuse_q_galore(training_args):
    """UnslothTrainer builds QGaLoreAdamW8bit in its own create_optimizer when q_galore_config is set,
    bypassing args.optim (so _swap_bnb_optimizer never sees it). Its 8-bit states and 2-D projections
    expect plain tensors, not DTensor shards."""
    if getattr(training_args, "q_galore_config", None) is not None:
        raise ValueError(_Q_GALORE_REFUSAL)


def _refuse_projection_optim(training_args):
    """GaLore and APOLLO (optim = 'galore_*' / 'apollo_*', layerwise or not) project whole 2-D weights,
    like Q-GaLore, and the layerwise variants register per-parameter post-gradient hooks that
    transformers documents as single-GPU only. Native FSDP2 hands them DTensor shards."""
    optim = getattr(training_args, "optim", None) if training_args is not None else None
    if optim is None:
        return
    name = str(getattr(optim, "value", optim)).strip().lower()
    if name.startswith(("galore_", "apollo_")):
        raise ValueError(
            f"Unsloth: native FSDP2 (UNSLOTH_FSDP2=1) cannot train with optim = '{name}': GaLore and "
            "APOLLO project whole 2-D weights (the layerwise variants are single-GPU only), and native "
            "FSDP2 hands the optimizer DTensor shards. Use optim = 'adamw_torch', or launch without "
            "UNSLOTH_FSDP2."
        )


def _refuse_accelerate_fp8(training_args):
    """accelerate FP8 training converts Linear layers in prepare, after sharding captured the DTensors,
    so the optimizer would target parameters FSDP2 does not manage."""
    mode = getattr(training_args, "mixed_precision", None) if training_args is not None else None
    if mode is None:
        mode = os.environ.get("ACCELERATE_MIXED_PRECISION", "no")
        if training_args is not None and (
            getattr(training_args, "fp16", False) or getattr(training_args, "bf16", False)
        ):
            mode = "fp16"
    if str(mode).strip().lower() == "fp8":
        raise RuntimeError(
            "Unsloth: native FSDP2 cannot train with accelerate's FP8 mixed precision (mixed_precision = "
            "'fp8', from ACCELERATE_MIXED_PRECISION or the accelerate config): accelerate converts the "
            "layers after Unsloth sharded them. Use bf16 / fp16 (TrainingArguments(bf16 = True)), or "
            "UNSLOTH_FSDP2_BACKEND=accelerate."
        )


def _refuse_accelerate_backends(training_args):
    """Refuse accelerate backends native FSDP2 cannot run under (fsdp2_launch.NATIVE_BACKEND_TABLE),
    from the env and the TrainingArguments. Before any model change."""
    from ..fsdp2_launch import refuse_native_backend_conflicts
    refuse_native_backend_conflicts(training_args, _trainer_uses_cpu(training_args))


def _refuse_save_on_each_node(training_args):
    """save_on_each_node makes every node's local rank 0 a writer, but the collective gathers
    (native_full_state_dict, native_save_optimizer, fsdp2_gathered) leave the full state on global
    rank 0 only: the other nodes would write empty model and optimizer files. One node is fine."""
    if not getattr(training_args, "save_on_each_node", False):
        return
    try:
        multi_node = int(os.environ.get("WORLD_SIZE", "1")) > int(os.environ["LOCAL_WORLD_SIZE"])
    except (KeyError, ValueError):
        multi_node = True  # cannot tell: assume the launch spans nodes
    if multi_node:
        raise RuntimeError(
            "Unsloth: native FSDP2 gathers the full model and optimizer state on global rank 0 only, "
            "so `save_on_each_node = True` would make the other nodes write empty checkpoints. Set "
            "`save_on_each_node = False` and save to storage every node can read."
        )


def _env_tensor_parallel_dp_mesh(model):
    if not os.environ.get("UNSLOTH_TP_SIZE") and not os.environ.get("UNSLOTH_PP_SIZE"):
        return None
    from .tp_env import fsdp2_dp_mesh
    return fsdp2_dp_mesh(model)


def _native_mesh(model):
    for p in model.parameters():
        mesh = getattr(p, "device_mesh", None)
        if mesh is not None:
            return mesh
    return None


def _shard_frozen_model(trainer, model, policy, what):
    model.requires_grad_(False)
    config = FSDP2Config.from_env()
    config.shard_frozen = True
    config.fit_layout = False  # per-block units: a single root unit would gather the whole model
    # no backward follows, so every unit reshards after forward, the last block included
    config.reshard_after_forward = True
    config.reshard_last_block = True
    config.replicate_io_tables = False
    config.wrap_generate = False
    config.mesh = _native_mesh(policy)
    if _trainer_uses_cpu(getattr(trainer, "args", None)):
        config.device = "cpu"
    sharded = shard_model(model, config)
    if hasattr(sharded, "reshard"):
        # Fused / chunked logprobs read lm_head after the forward: _hold_reference_root keeps the root gathered.
        sharded._unsloth_ref_hold_root = 0
        sharded.register_forward_hook(
            lambda module, args, output: None if module._unsloth_ref_hold_root else module.reshard()
        )
    _print_rank0(
        f"Unsloth: native FSDP2 sharded the frozen {what} model (UNSLOTH_FSDP2_SHARD_REF=1)."
    )
    return sharded


def _frozen_model_refusal(model, trainer):
    if getattr(model, "peft_config", None):
        return "it is a PEFT model"
    if any(getattr(m, "_unsloth_ref_offload_state", None) is not None for m in model.modules()):
        return "UNSLOTH_OFFLOAD_REF_MODEL keeps it in host memory"
    if os.environ.get("UNSLOTH_TP_SIZE") or os.environ.get("UNSLOTH_PP_SIZE"):
        return "tensor / pipeline parallel"
    if any(p.is_meta or not p.is_floating_point() for p in model.parameters()):
        return "it has quantized or meta parameters"
    return None


def native_fsdp2_shard_reference(trainer, attribute = "ref_model"):
    if not native_fsdp2_requested() or not _env_on("UNSLOTH_FSDP2_SHARD_REF", False):
        return None
    ref = getattr(trainer, attribute, None)
    policy = getattr(trainer, "model", None)
    if not isinstance(ref, nn.Module) or is_native_fsdp2(ref) or not is_native_fsdp2(policy):
        return None
    reason = None
    if getattr(ref, "peft_config", None):
        reason = "a PEFT reference"
    elif getattr(getattr(trainer, "args", None), "sync_ref_model", False):
        reason = "sync_ref_model updates the reference from the policy"
    else:
        reason = _frozen_model_refusal(ref, trainer)
    if reason is not None:
        _print_rank0(
            f"Unsloth: UNSLOTH_FSDP2_SHARD_REF is set, but the reference stays replicated: {reason}."
        )
        return None
    sharded = _shard_frozen_model(trainer, ref, policy, "reference")
    setattr(trainer, attribute, sharded)
    return sharded


_TEACHER_ATTRIBUTES = ("teacher_model", "teacher_models", "_unsloth_distillation_teacher")


def _teacher_refusal(teacher, trainer):
    if getattr(teacher, "_unsloth_adapter_off_teacher", False):
        return 'teacher_model = "base" scores the student\'s own (already sharded) weights'
    params = list(teacher.parameters())
    if not params:
        return "it holds no parameters of its own"
    if any(hasattr(p, "device_mesh") for p in params):
        return "it is already distributed"
    devices = set((getattr(teacher, "hf_device_map", None) or {}).values())
    if len(devices) > 1:
        return "it is split over devices by device_map"
    args = getattr(trainer, "args", None)
    # Per-rank generated lengths differ, so sharded decode steps would not pair up.
    if getattr(args, "seq_kd", False) or getattr(trainer, "seq_kd", False):
        return "seq_kd generates from the teacher"
    if getattr(trainer, "use_liger_gkd_loss", False):
        return "use_liger_gkd_loss calls the teacher's decoder outside its root"
    return _frozen_model_refusal(teacher, trainer)


def native_fsdp2_shard_teachers(trainer):
    if not native_fsdp2_requested() or not _env_on("UNSLOTH_FSDP2_SHARD_REF", False):
        return []
    policy = getattr(trainer, "model", None)
    if not is_native_fsdp2(policy):
        return []
    done = {}

    def shard(teacher):
        if not isinstance(teacher, nn.Module) or is_native_fsdp2(teacher):
            return teacher
        if id(teacher) in done:
            return done[id(teacher)]
        reason = _teacher_refusal(teacher, trainer)
        if reason is not None:
            _print_rank0(
                f"Unsloth: UNSLOTH_FSDP2_SHARD_REF is set, but the teacher stays replicated: {reason}."
            )
            done[id(teacher)] = teacher
            return teacher
        done[id(teacher)] = sharded = _shard_frozen_model(trainer, teacher, policy, "teacher")
        return sharded

    for attribute in _TEACHER_ATTRIBUTES:
        value = trainer.__dict__.get(attribute, None)
        if isinstance(value, dict):
            if sum(isinstance(m, nn.Module) for m in value.values()) > 1:
                _print_rank0(
                    "Unsloth: UNSLOTH_FSDP2_SHARD_REF is set, but the teachers stay replicated: "
                    "a teacher_model mapping scores each teacher only on ranks whose rows select it."
                )
                continue
            for key in list(value):
                value[key] = shard(value[key])
        elif isinstance(value, nn.Module):
            setattr(trainer, attribute, shard(value))
    return [m for m in done.values() if is_native_fsdp2(m)]


@torch.no_grad()
def _sync_replicated_reference(model, target_model, alpha):
    from .tp_native import _full, _param_layouts

    # accelerate keeps torch.compile wrappers (`_orig_mod.` names) on either model.
    while hasattr(model, "_orig_mod"):
        model = model._orig_mod
    while hasattr(target_model, "_orig_mod"):
        target_model = target_model._orig_mod
    policy = dict(model.named_parameters())
    reference = dict(target_model.named_parameters())
    if policy.keys() != reference.keys():
        raise ValueError(
            "Unsloth: reference sync needs matching policy and reference parameter names."
        )
    layouts = _param_layouts(model)
    # Policy order: the gathers are collectives, so every rank must walk the same order.
    for name, param in policy.items():
        target = reference[name]
        value = param.detach()
        mesh = getattr(value, "device_mesh", None)
        if mesh is not None and value.device.type != mesh.device_type:
            # CPUOffloadPolicy keeps shards on host; NCCL meshes have no CPU collectives.
            value = value.to(mesh.device_type)
        value = _full(value, param, layouts.get(id(param)))
        target.mul_(1.0 - alpha).add_(value.to(device = target.device), alpha = alpha)
        del value


def _checkpoint_synced_reference(trainer, reference):
    """Policy weights alone can't rebuild the mixed reference; one rank per mesh writes it, every rank holds a replica."""
    from .fsdp2_save import _dist, _wait_for_writer
    from .tp_native import _agree_write, _atomic_torch_save

    save = trainer._save_optimizer_and_scheduler
    load = trainer._load_optimizer_and_scheduler
    if getattr(save, "_unsloth_synced_ref", False):
        return
    while hasattr(reference, "_orig_mod"):
        reference = reference._orig_mod
    filename = "unsloth_synced_ref.pt"

    def native_root():
        model = getattr(trainer, "model", None)
        return _native_root(model) if is_native_fsdp2(model) else None

    @functools.wraps(save)
    def save_with_reference(output_dir, *args, **kwargs):
        result = save(output_dir, *args, **kwargs)
        path = os.path.join(output_dir, filename)
        root = native_root()
        if root is None:
            # TP: the same world-wide agreement as its rank files and scheduler.
            def write():
                if trainer.args.should_save:
                    _atomic_torch_save(reference.state_dict(), path)

            _agree_write(write)
            return result
        # FSDP2: a sub-mesh without rank 0 writes from its own first rank; the store wait outlasts
        # the collective timeout and keys per writer, so independent sub-meshes never block each other.
        should_save, writer_rank = _trainer_save_writer(trainer, root)
        dist = _dist()
        failure = None
        try:
            if should_save:
                _atomic_torch_save(reference.state_dict(), path)
        except BaseException as exc:
            failure = exc
            raise
        finally:
            if dist is not None:
                _wait_for_writer(dist, should_save, writer_rank, failed = failure)
        return result

    @functools.wraps(load)
    def load_with_reference(checkpoint, *args, **kwargs):
        result = load(checkpoint, *args, **kwargs)
        if checkpoint is None:
            return result
        path = os.path.join(checkpoint, filename)
        present = os.path.isfile(path)
        root = native_root()
        group, agree = (None, _dist() is not None) if root is None else _dcp_group(root)
        agree = agree and _dist() is not None
        if agree:
            present, missing = _all_ranks_agree([present, not present], group)
            if not present and not missing:
                raise RuntimeError(f"Unsloth: ranks disagree on the presence of {path}.")
        if not present:
            _print_rank0(
                f"Unsloth: {path} is absent. Keeping the initial reference for this checkpoint."
            )
            return result
        error = None
        try:
            reference.load_state_dict(_resume_torch_load(path, map_location = "cpu", mmap = True))
        except Exception as exc:
            error = exc
        if agree and not _all_ranks_agree(error is None, group):
            _raise_agreed_failure(error, group, "Unsloth: loading the synced reference")
        if error is not None:
            raise error
        return result

    save_with_reference._unsloth_synced_ref = True
    trainer._save_optimizer_and_scheduler = save_with_reference
    trainer._load_optimizer_and_scheduler = load_with_reference


def _install_reference_sync(trainer):
    if not getattr(getattr(trainer, "args", None), "sync_ref_model", False):
        return
    from .tp_native import is_tensor_parallel

    if not (is_tensor_parallel(trainer.model) or is_native_fsdp2(trainer.model)):
        return
    from trl.trainer.callbacks import SyncRefModelCallback

    references = []
    for callback in trainer.callback_handler.callbacks:
        if type(callback) is SyncRefModelCallback and callback.ref_model is not None:
            if not any(hasattr(p, "device_mesh") for p in callback.ref_model.parameters()):
                callback.sync_target_model = _sync_replicated_reference
                references.append(callback.ref_model)
    if not references:
        return

    def unwrap(module):
        while hasattr(module, "_orig_mod"):
            module = module._orig_mod
        return module

    # Persist the reference the trainer scores with, not a caller-supplied callback's model.
    scored = unwrap(getattr(trainer, "ref_model", None))
    reference = next((r for r in references if unwrap(r) is scored), references[0])
    _checkpoint_synced_reference(trainer, reference)


def wrap_native_fsdp2_shard_reference(trainer_cls):
    original_init = trainer_cls.__init__
    if getattr(original_init, "_unsloth_fsdp2_shard_ref", False):
        return trainer_cls

    @functools.wraps(original_init)
    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        native_fsdp2_shard_reference(self)
        native_fsdp2_shard_teachers(self)
        _install_reference_sync(self)

    init._unsloth_fsdp2_shard_ref = True
    trainer_cls.__init__ = init
    from ._method_to_wrap import method_to_wrap

    for name in _REF_SCORING_METHODS:
        function = method_to_wrap(trainer_cls, name)
        if callable(function) and not getattr(function, "_unsloth_fsdp2_shard_ref", False):
            setattr(trainer_cls, name, _hold_reference_root(function))
    return trainer_cls


_REF_SCORING_METHODS = (
    "_get_per_token_logps_and_entropies",
    "_get_per_token_logps",
    "compute_loss",
    "_compute_loss",
    "concatenated_forward",
    "get_batch_loss_metrics",
    "prediction_step",
    "compute_ref_log_probs",
    "compute_reference_log_probs",
)


def _held_frozen_models(trainer):
    held = []
    for attribute in ("ref_model",) + _TEACHER_ATTRIBUTES:
        value = trainer.__dict__.get(attribute, None) if hasattr(trainer, "__dict__") else None
        if value is None and attribute == "ref_model":
            value = getattr(trainer, attribute, None)
        for model in value.values() if isinstance(value, dict) else (value,):
            if getattr(model, "_unsloth_ref_hold_root", None) is not None and not any(
                model is m for m in held
            ):
                held.append(model)
    return held


def native_fsdp2_gather_frozen_root(model):
    if getattr(model, "_unsloth_ref_hold_root", 0) and hasattr(model, "unshard"):
        model.unshard()
        return True
    return False


def _hold_reference_root(function):
    @functools.wraps(function)
    def wrapped(self, *args, **kwargs):
        held = _held_frozen_models(self)
        if not held:
            return function(self, *args, **kwargs)
        depths = [model._unsloth_ref_hold_root for model in held]
        for model, depth in zip(held, depths):
            model._unsloth_ref_hold_root = depth + 1
        try:
            return function(self, *args, **kwargs)
        finally:
            for model, depth in zip(held, depths):
                model._unsloth_ref_hold_root = depth
                if depth == 0:
                    model.reshard()

    wrapped._unsloth_fsdp2_shard_ref = True
    return wrapped


def _restore_shards_after_eval(trainer, method):
    @functools.wraps(method)
    def wrapped(*args, **kwargs):
        model = trainer.model
        if getattr(trainer, "is_in_train", False) or not is_native_fsdp2(model):
            return method(*args, **kwargs)
        from .fsdp2_save import _reshard_units, fsdp2_units

        # Eval leaves units gathered; adapter switches can clear shard requires_grad.
        units = fsdp2_units(model)
        _reshard_units(units)
        saved = [(p, p.requires_grad) for p in model.parameters()] if _is_peft(model) else ()
        try:
            return method(*args, **kwargs)
        finally:
            _reshard_units(units)
            for p, enabled in saved:
                if p.requires_grad != enabled:
                    p.requires_grad_(enabled)

    return wrapped


def _native_causal_label_smoothing(trainer):
    smoother = getattr(trainer, "label_smoother", None)
    if smoother is None:
        return
    from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES
    from transformers.trainer_pt_utils import LabelSmoother

    # Trainer shifts labels only if _get_name() is a causal LM, and fully_shard renames the class to
    # FSDP<Original>. Rename the instance; wrapping the smoother would hide its type from fused CE.
    root = _native_root(trainer.model)
    if (
        type(smoother) is not LabelSmoother
        or getattr(root._get_name, "__func__", None) is not nn.Module._get_name
    ):
        return
    for base in type(root).__bases__:
        if base.__name__ in MODEL_FOR_CAUSAL_LM_MAPPING_NAMES.values():
            root._get_name = functools.partial(getattr, base, "__name__")
            break


def native_fsdp2_trainer_setup(
    trainer = None,
    model = None,
    phase = "pre",
    optimizers = None,
    training_args = None,
    model_init = None,
    optimizer_cls_and_kwargs = None,
):
    """Called around Trainer.__init__. pre: shard `model` (LoRA or full finetuning) before the
    optimizer and accelerate exist. post: float16 scaler. Returns the (sharded) model."""
    if not native_fsdp2_requested():
        return model
    install_native_fsdp2_hooks()
    if phase == "pre":
        if native_fsdp2_defers_to_trainer_fsdp(training_args):
            return model
        _refuse_accelerate_backends(training_args)
        _refuse_accelerate_fp8(training_args)
        _refuse_save_on_each_node(training_args)
        _refuse_bnb_optimizer_cls(optimizer_cls_and_kwargs)
        _refuse_q_galore(training_args)
        _refuse_projection_optim(training_args)
        _refuse_clef(model)
        _refuse_parallelism_config(training_args)
        # UNSLOTH_TP_SIZE + UNSLOTH_FSDP2=1: the tensor parallel model is sharded over mesh['dp'] below.
        tp_dp_mesh = _env_tensor_parallel_dp_mesh(model)
        if tp_dp_mesh is None:
            _refuse_tensor_parallel_model(model)
        if model_init is not None:
            raise RuntimeError(
                "Unsloth: native FSDP2 does not support `Trainer(model_init = ...)` or "
                "`hyperparameter_search`: the model model_init returns would not be sharded. Build "
                "the model first and pass it as `Trainer(model = model)`."
            )
        optimizer = optimizers[0] if isinstance(optimizers, (tuple, list)) and optimizers else None
        scheduler = (
            optimizers[1] if isinstance(optimizers, (tuple, list)) and len(optimizers) > 1 else None
        )
        _refuse_bnb_optimizer_instance(optimizer)
        if is_native_fsdp2(model) and optimizer is not None and _mixed_param_groups(optimizer):
            # Split only a fresh optimizer: later splits break base LRs or loaded state.
            if scheduler is not None or getattr(_inner_optimizer(optimizer), "state", None):
                raise RuntimeError(_MIXED_GROUPS_REFUSAL)
        if is_native_fsdp2(model):
            _swap_bnb_optimizer(
                training_args, _native_shards_on_cpu(model, training_args)
            )  # the Trainer still builds the optimizer from args.optim
        if model is None or not isinstance(model, nn.Module) or is_native_fsdp2(model):
            return model
        if optimizer is not None:
            raise RuntimeError(
                "Unsloth: native FSDP2 shards the model inside Trainer.__init__, which replaces its "
                "parameters, so an optimizer built before the Trainer would update stale tensors. Call "
                "`unsloth.models.fsdp2_native.shard_model(model)` before building the optimizer, or "
                "let the Trainer build it (optimizers = (None, None))."
            )
        _swap_bnb_optimizer(training_args, _native_shards_on_cpu(model, training_args))
        config = FSDP2Config.from_env()
        config.optim = _planned_optim(training_args, optimizer_cls_and_kwargs)
        config.optim_args = getattr(training_args, "optim_args", None) if config.optim else None
        if _trainer_uses_cpu(training_args):
            config.device = "cpu"  # the Trainer will run on the CPU: no GPU mesh
        _trainer_process_group(training_args, config)
        if tp_dp_mesh is not None:
            config.mesh = tp_dp_mesh
        return shard_model(model, config)
    if trainer is not None and is_native_fsdp2(getattr(trainer, "model", None)):
        _scaler_for_native(trainer)
        _native_causal_label_smoothing(trainer)
        # Generated TRL trainers may already have captured the base Trainer methods.
        for name in ("evaluate", "predict"):
            method = getattr(trainer, name, None)
            if callable(method):
                setattr(trainer, name, _restore_shards_after_eval(trainer, method))
    return model
