# SPDX-License-Identifier: Apache-2.0
# Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved.

from ..device_type import DEVICE_TYPE_TORCH, clean_gpu_cache
from .. import _fp8_copies
from .._no_network import asked_for_offline, default_cache_is, is_another_cache, lacks_a_file
from .._no_network import force_hf_offline as _force_hf_offline
from .._no_network import reset_hf_sessions as _reset_hf_sessions  # noqa: F401  (re-exported)
from .._rope_buffers import keep_rope_out_of_ddp
from .._fp8_adapter import ADAPTER_BASE_RECORD, FP8_SOURCE_FILE, resolve_adapter_fp8_base
from ..fsdp2_launch import fsdp_version_from_env
from ._cache_kwarg import get_cache_kwarg
from ._load_env import remember_load_env
import hashlib
import json
import importlib
import os
import sys
import torch
import re
import tempfile
import types
import shutil
import uuid
import weakref
import contextlib
import contextvars
import copy
import threading as _threading
from time import monotonic as _time_monotonic
import functools
import inspect
from typing import Union
from .mapper import (
    INT_TO_FLOAT_MAPPER,
    FLOAT_TO_INT_MAPPER,
    MAP_TO_UNSLOTH_16bit,
    FLOAT_TO_FP8_BLOCK_MAPPER,
    FLOAT_TO_FP8_ROW_MAPPER,
    build_mappers,
    _add_with_lower,
    _add_lower_only,
)

# Calls in a fetched mapper.py are read as data and run these installed helpers, never fetched code.
_MAPPER_HELPERS = {
    "_add_with_lower": _add_with_lower,
    "_add_lower_only": _add_lower_only,
}

from transformers import __version__ as transformers_version
from unsloth.models._utils import TorchAOConfig
from ..import_fixes import torchao_install_hint, unsloth_logging_enabled
from unsloth_zoo.utils import Version, get_quant_type
from .packed_expert_loader import quantize_moe_experts_if_requested  # noqa: F401  (re-exported)
from ..out_of_memory import is_out_of_memory, out_of_memory_errors
import gc
import traceback as _traceback

transformers_version = Version(transformers_version)
SUPPORTS_FOURBIT = transformers_version >= Version("4.37")

LOCAL_RANK_KEYS = ("LOCAL_RANK", "RANK")
WORLD_SIZE_KEYS = ("WORLD_SIZE",)
# Node-local only: RANK and torch.distributed.get_rank() are global, so neither may index a device.
LOCAL_RANK_ONLY_KEYS = ("LOCAL_RANK",)

BAD_MAPPINGS = {
    "unsloth/Qwen3-32B-unsloth-bnb-4bit".lower(): "unsloth/Qwen3-32B-bnb-4bit",  # 32B dynamic quant is way too big
    "unsloth/Qwen3-30B-A3B-unsloth-bnb-4bit".lower(): "unsloth/Qwen3-30B-A3B",  # HF loads MoEs too slowly
    "unsloth/Qwen3-30B-A3B-bnb-4bit".lower(): "unsloth/Qwen3-30B-A3B",
    "unsloth/Qwen3-30B-A3B-Base-unsloth-bnb-4bit".lower(): "unsloth/Qwen3-30B-A3B-Base",
    "unsloth/Qwen3-30B-A3B-Base-bnb-4bit".lower(): "unsloth/Qwen3-30B-A3B-Base",
    "unsloth/solar-10.7b-bnb-4bit".lower(): "upstage/SOLAR-10.7B-v1.0",
    "unsloth/Hermes-3-Llama-3.1-405B-bnb-4bit".lower(): "NousResearch/Hermes-3-Llama-3.1-405B",
    "unsloth/Pixtral-12B-2409-Base-bnb-4bit".lower(): "unsloth/Pixtral-12B-Base-2409-bnb-4bit",
    "unsloth/Llama-3.1-Tulu-3-8B-bnb-4bit".lower(): "unsloth/Llama-3.1-Tulu-3-8B",
    "unsloth/Llama-3.1-Tulu-3-70B-bnb-4bit".lower(): "allenai/Llama-3.1-Tulu-3-70B",
    "unsloth/OpenThinker-7B-unsloth-bnb-4bit".lower(): "open-thoughts/OpenThinker-7B",
}


_NOTED_16BIT_REDIRECTS = set()


def _note_16bit_redirect(model_name, new_model_name, load_in_4bit):
    requested = str(model_name)
    if not (
        load_in_4bit and type(new_model_name) is str and requested.lower().endswith("bnb-4bit")
    ):
        return
    if new_model_name.lower().endswith("bnb-4bit") or requested.lower() in _NOTED_16BIT_REDIRECTS:
        return
    _NOTED_16BIT_REDIRECTS.add(requested.lower())
    print(
        f"Unsloth: `{requested}` loads from the 16-bit `{new_model_name}` and is quantized to 4-bit while loading, "
        "so the download and the disk space it needs are the 16-bit checkpoint's."
    )


def _get_torchao_fp8_config(fp8_mode):
    from unsloth_zoo.vllm_utils import _get_torchao_fp8_config as _impl
    return _impl(fp8_mode)


def _get_env_int(keys):
    for key in keys:
        value = os.environ.get(key)
        if value is None:
            continue
        try:
            return int(value)
        except ValueError:
            continue
    return None


def _infer_distributed_ranks():
    if (
        torch.distributed.is_available()
        and getattr(torch.distributed, "is_initialized", lambda: False)()
    ):
        try:
            return torch.distributed.get_rank(), torch.distributed.get_world_size()
        except Exception:
            pass
    return _get_env_int(LOCAL_RANK_KEYS), _get_env_int(WORLD_SIZE_KEYS)


def is_distributed():
    rank, world_size = _infer_distributed_ranks()
    return (world_size or 1) > 1 or (rank is not None and rank > 0)


def _visible_device_count():
    try:
        module = getattr(torch, DEVICE_TYPE_TORCH, None)
        counter = getattr(module, "device_count", None)
        return int(counter()) if callable(counter) else 0
    except Exception:
        return 0


def _infer_local_rank(rank):
    """The device index this rank owns on this host; `rank` is global, so LOCAL_RANK is read first."""
    local_rank = _get_env_int(LOCAL_RANK_ONLY_KEYS)
    if local_rank is None:
        local_rank = 0 if rank is None else rank
    if local_rank < 0:
        return 0
    count = _visible_device_count()
    if count > 0 and local_rank >= count:
        local_rank = local_rank % count
    return local_rank


_TRUTHY = ("1", "true", "yes", "on")


def fsdp_version_requested():
    """FSDP version, 0 for none; TrainingArguments(fsdp = ...) alone is invisible until the Accelerator exists."""
    try:
        from accelerate.state import AcceleratorState

        shared = AcceleratorState._shared_state
        plugin = shared.get("fsdp_plugin", None)
        if plugin is not None:
            return int(getattr(plugin, "fsdp_version", 1) or 1)
        distributed_type = shared.get("distributed_type", None)
        if distributed_type is not None and "FSDP" in str(distributed_type).upper():
            return fsdp_version_from_env() or 1
    except Exception:
        pass
    return fsdp_version_from_env()


def fsdp_will_wrap():
    """True when FSDP will wrap the model (unsloth#409), unless UNSLOTH_FORCE_FUSED_LORA=1."""
    if os.environ.get("UNSLOTH_FORCE_FUSED_LORA", "0") == "1":
        return False
    return fsdp_version_requested() > 0


def fsdp2_requested():
    return fsdp_version_requested() == 2


def fsdp2_keeps_fused_lora():
    """Fused LoRA needs whole weights: FSDP1 gives flat shards (unsloth#409), FSDP2 unshards if wrapped per block."""
    if str(os.environ.get("UNSLOTH_FSDP2_FUSED_LORA", "1")).strip().lower() in (
        "0",
        "false",
        "no",
        "off",
    ):
        return False
    return fsdp2_requested()


# Bare Params4bit experts: without unsloth_zoo's compute dtype patch, float16 GPUs dequantize in bfloat16.
_BARE_4BIT_EXPERT_REPOS = frozenset(("unsloth/inkling-2-mini-unsloth-bnb-4bit",))


def _zoo_sets_bare_4bit_compute_dtype():
    """unsloth_zoo gives fused 4-bit expert stacks (bare Params4bit) the compute dtype (older ones keep the saved one)."""
    try:
        from unsloth_zoo import patching_utils
    except Exception:
        return False
    return getattr(patching_utils, "BARE_PARAMS4BIT_COMPUTE_DTYPE", False) is True


def _plain_repo_filename(name):
    """A repo-relative file name: no drive, root, share prefix or `..` under POSIX or Windows rules."""
    if not isinstance(name, str) or not name or ":" in name:
        return False
    parts = name.replace("\\", "/").split("/")
    return parts[0] != "" and ".." not in parts


def _complete_in_cache(
    repo_id,
    cache_dir = None,
    revision = None,
):
    import json
    try:
        from huggingface_hub import try_to_load_from_cache

        if cache_dir is None:
            from transformers.utils import hub as _tf_hub
            cache_dir = getattr(_tf_hub, "TRANSFORMERS_CACHE", None)

        def cached(filename):
            path = try_to_load_from_cache(repo_id, filename, cache_dir = cache_dir, revision = revision)
            return path if isinstance(path, str) else None

        if cached("config.json") is None:
            return False
        index = cached("model.safetensors.index.json")
        if index is None:
            return cached("model.safetensors") is not None
        with open(index, encoding = "utf-8") as f:
            shards = set(json.load(f)["weight_map"].values())
        # Shard names come from the repo; probing a share path on Windows signs in to that host.
        if not all(_plain_repo_filename(s) for s in shards):
            return False
        return bool(shards) and all(cached(s) is not None for s in shards)
    except Exception:
        return False


def _zoo_gathers_fsdp2_lora():
    """unsloth_zoo hands vLLM whole adapters from FSDP2 DTensor shards (older ones pass the shards)."""
    try:
        from unsloth_zoo import vllm_utils
    except Exception:
        return False
    return hasattr(vllm_utils, "_lora_state_dict")


def raise_if_fast_inference_under_fsdp2(fast_inference):
    """Refuse vLLM under accelerate's FSDP2 (unsloth#3551); native FSDP2 keeps it (one engine per rank)."""
    if not fast_inference or not fsdp2_requested():
        return
    from ..fsdp2_launch import unsloth_fsdp2_native_requested

    if unsloth_fsdp2_native_requested() and _zoo_gathers_fsdp2_lora():
        return
    raise NotImplementedError(
        "Unsloth: `fast_inference = True` (vLLM) is not supported with accelerate's FSDP2, or with an "
        "unsloth_zoo that cannot gather FSDP2 adapters for vLLM (update unsloth_zoo).\n"
        "Load the model with `fast_inference = False` to train with FSDP2, launch with "
        "`UNSLOTH_FSDP2=1 torchrun ...` (Unsloth's native FSDP2 keeps vLLM), "
        "or launch without FSDP2 to use vLLM."
    )


def prepare_device_map():
    rank, world_size = _infer_distributed_ranks()
    distributed = (world_size or 1) > 1 or (rank is not None and rank > 0)
    if not distributed:
        return None, False

    local_rank = _infer_local_rank(rank)
    device_map = {"": f"{DEVICE_TYPE_TORCH}:{local_rank}"}
    try:
        if DEVICE_TYPE_TORCH == "cuda":
            torch.cuda.set_device(local_rank)
        elif DEVICE_TYPE_TORCH == "xpu" and hasattr(torch, "xpu"):
            torch.xpu.set_device(local_rank)
        elif DEVICE_TYPE_TORCH == "npu" and hasattr(torch, "npu"):
            torch.npu.set_device(local_rank)
    except Exception:
        pass
    return device_map, True


def deepspeed_zero3_device_map(device_map):
    """transformers refuses any device_map under ZeRO-3 init (#225); a map the caller chose still raises."""
    try:
        from transformers.integrations import is_deepspeed_zero3_enabled
        zero3 = is_deepspeed_zero3_enabled()
    except Exception:
        zero3 = False
    if not zero3:
        return device_map
    return None if is_automatic_device_map(device_map) else device_map


def deepspeed_zero_stage():
    """DeepSpeed ZeRO stage, else None; models load before TrainingArguments, so the launch env counts."""
    try:
        from transformers.integrations.deepspeed import deepspeed_config
        config = deepspeed_config()
    except Exception:
        config = None
    if config is None:
        try:
            from accelerate.state import AcceleratorState

            plugins = AcceleratorState._shared_state.get("deepspeed_plugins", None) or {}
            if not isinstance(plugins, dict):
                plugins = {"": plugins}
            for plugin in plugins.values():
                if (
                    getattr(plugin, "selected", True)
                    and getattr(plugin, "zero_stage", None) is not None
                ):
                    return int(plugin.zero_stage)
        except Exception:
            pass
        if str(os.environ.get("ACCELERATE_USE_DEEPSPEED", "")).strip().lower() not in _TRUTHY:
            return None
        stage = str(os.environ.get("ACCELERATE_DEEPSPEED_ZERO_STAGE", "")).strip()
        if stage.isdigit():
            return int(stage)
        path = os.environ.get("ACCELERATE_DEEPSPEED_CONFIG_FILE", "")
        if not path:
            return None
        try:
            import json
            with open(path, "r", encoding = "utf-8") as f:
                config = json.load(f)
        except Exception:
            return None
    try:
        return int(config.get("zero_optimization", {}).get("stage"))
    except Exception:
        return None


def deepspeed_zero3_requested():
    return deepspeed_zero_stage() == 3


def sync_deepspeed_mixed_precision(args):
    """Resync a filled DeepSpeed config's fp16 / bf16 after Unsloth changes them, else transformers raises."""
    want = {
        "fp16": bool(getattr(args, "fp16", False) or getattr(args, "fp16_full_eval", False)),
        "bf16": bool(getattr(args, "bf16", False) or getattr(args, "bf16_full_eval", False)),
    }
    configs = []
    for holder, attr in (
        (getattr(args, "hf_deepspeed_config", None), "config"),
        (getattr(args, "deepspeed_plugin", None), "deepspeed_config"),
    ):
        config = getattr(holder, attr, None) if holder is not None else None
        if isinstance(config, dict) and all(config is not c for c in configs):
            configs.append(config)
    changed = []
    for config in configs:
        for key, enabled in want.items():
            section = config.get(key)
            if not isinstance(section, dict) or section.get("enabled", False) == "auto":
                continue
            if bool(section.get("enabled", False)) != enabled:
                section["enabled"] = enabled
                changed.append(key)
    hf_config = getattr(args, "hf_deepspeed_config", None)
    if hf_config is not None and isinstance(getattr(hf_config, "config", None), dict):
        # trainer_config_process already queued mismatches for the old flags; the config now agrees.
        mismatches = getattr(hf_config, "mismatches", None)
        if isinstance(mismatches, list):
            mismatches[:] = [
                m
                for m in mismatches
                if not m.startswith(("- ds fp16.enabled=", "- ds bf16.enabled="))
            ]
        if hasattr(hf_config, "_dtype"):
            # From the flags: accelerate adds absent fp16 / bf16 sections later without refreshing _dtype.
            hf_config._dtype = (
                torch.bfloat16 if want["bf16"] else torch.float16 if want["fp16"] else torch.float32
            )
    return changed


def vlm_gradient_checkpointing_reentrant():
    """Only DDP needs non-reentrant (#3713); under ZeRO-3 non-reentrant fails torch's saved-tensor check."""
    return not is_distributed() or fsdp2_requested() or deepspeed_zero_stage() is not None


def _is_moe_block(module):
    children = dict(module.named_children())
    return "experts" in children and ("gate" in children or "router" in children)


def set_deepspeed_moe_leaf_modules(model):
    """Call before `deepspeed.initialize`: per-expert ZeRO-3 hooks give mismatched all-gathers across ranks."""
    if model is None or not deepspeed_zero3_requested():
        return ()
    try:
        from deepspeed.utils import set_z3_leaf_modules
    except Exception:
        return ()
    classes = []
    for module in model.modules():
        if type(module) not in classes and _is_moe_block(module):
            classes.append(type(module))
    if not classes:
        return ()
    try:
        set_z3_leaf_modules(model, classes)
    except Exception as exc:
        print(f"Unsloth: could not mark MoE blocks as DeepSpeed ZeRO-3 leaf modules ({exc}).")
        return ()
    return tuple(cls.__name__ for cls in classes)


def set_deepspeed_fused_lora_leaf_modules(layers):
    """Fused LoRA kernels bypass module calls, so ZeRO-3's prefetch trace breaks unless layers are leaves."""
    layers = list(layers)
    for layer in layers:
        layer._unsloth_fused_lora_layer = True
    if not deepspeed_zero3_requested():
        return 0
    for layer in layers:
        layer._z3_leaf = True
    return len(layers)


def apply_deepspeed_zero3_model_setup(model):
    """Redo load-time ZeRO-3 setup at trainer time, for models loaded before DeepSpeed was visible."""
    if not hasattr(model, "modules") or not deepspeed_zero3_requested():
        return
    try:
        set_deepspeed_moe_leaf_modules(model)
        set_deepspeed_fused_lora_leaf_modules(
            m for m in model.modules() if getattr(m, "_unsloth_fused_lora_layer", False)
        )
    except Exception as exc:
        print(f"Unsloth: could not apply the DeepSpeed ZeRO-3 model setup ({exc}).")
    if getattr(model, "_unsloth_vlm_gc_non_reentrant", False) and not getattr(
        model, "_unsloth_warned_zero3_gc", False
    ):
        model._unsloth_warned_zero3_gc = True
        print(
            "Unsloth: this model was loaded without DeepSpeed detected, so it uses non-reentrant gradient "
            "checkpointing, which can fail under ZeRO-3. Load the model under the DeepSpeed launch instead."
        )


UNSLOTH_DEVICE_MAP = "unsloth"

# Falls back to "balanced" when the planner declines: "sequential" would fill the first device.
UNSLOTH_BALANCED_DEVICE_MAP = "unsloth_balanced"
_PLANNED_DEVICE_MAPS = {UNSLOTH_DEVICE_MAP: "sequential", UNSLOTH_BALANCED_DEVICE_MAP: "balanced"}

# A string, not None, so an explicit False stays distinguishable from "unset".
OFFLOAD_EMBEDDING_AUTO = "auto"


class _DefaultDeviceMap(str):
    """Marks the default, so the env opt-in can tell it from an explicit "sequential"."""

    __slots__ = ()


DEFAULT_DEVICE_MAP = _DefaultDeviceMap("sequential")


def planner_hub_kwargs(loader_kwargs):
    """Hub options for the planner's own AutoConfig lookup, which may else go online or miss a cache-only model."""
    loader_kwargs = loader_kwargs or {}
    hub = {}
    if loader_kwargs.get("cache_dir") is not None:
        hub["cache_dir"] = loader_kwargs["cache_dir"]
    if _get_effective_local_files_only(loader_kwargs):
        hub["local_files_only"] = True
    # Left out, the planner would build from the default revision's code, which may name a different tree.
    if loader_kwargs.get("code_revision") is not None:
        hub["code_revision"] = loader_kwargs["code_revision"]
    return hub


def planner_config_overrides(loader_kwargs):
    """The planner rebuilds the config from a name and would miss this override, which changes weight sizes."""
    value = (loader_kwargs or {}).get("max_position_embeddings")
    return {} if value is None else {"max_position_embeddings": value}


def planner_kwargs_with_max_memory(planner_kwargs, loader_kwargs):
    """The caller's transformers `max_memory` has to reach the planner as well. Once a plan is returned the load gets an explicit dict, and transformers consults `max_memory` only for a string `device_map` (`_get_device_map` gates the whole `infer_auto_device_map` branch on `isinstance(device_map, str)`), so a budget that used to bound placement would be dropped in silence and the plan could exceed their caps or use a card they withheld. An explicit `device_map_planner_kwargs["max_memory"]` wins."""
    budget = (loader_kwargs or {}).get("max_memory")
    if budget is None:
        return planner_kwargs
    merged = dict(planner_kwargs or {})
    merged.setdefault("max_memory", budget)
    return merged


# transformers' bitsandbytes quantizers raise this when the automatic map spills past the GPU.
_BNB_CPU_SPILL_PREFIX = "Some modules are dispatched on the CPU or the disk"


def _free_and_what_helps(offload_layers, load_in_8bit, quantization_config, max_memory):
    free = ""
    try:
        # Probe the current card only: others would open a CUDA context on cards the caller may have withheld.
        if DEVICE_TYPE_TORCH == "cuda" and torch.cuda.is_available() and not max_memory:
            device = torch.cuda.current_device()
            free = (
                f" (cuda:{device} has {torch.cuda.mem_get_info(device)[0] / 1024**3:.2f} GB free)"
            )
    except Exception:
        free = ""
    if load_in_8bit or getattr(quantization_config, "load_in_8bit", False):
        # offload_layers supports 16-bit and 4-bit loads only.
        hint = "Load in 4-bit (load_in_4bit = True) to halve the weights, or load a smaller model."
    elif quantization_config is not None:
        # offload_layers refuses a quantization_config.
        hint = (
            'Pass load_in_4bit = True with `offload_layers = "auto"` instead of a '
            "quantization_config to stream the layers the GPU cannot hold from host RAM, "
            "or load a smaller model."
        )
    elif offload_layers == "auto":
        hint = "Lower max_seq_length or the batch size, load a smaller model, or add a GPU."
    elif offload_layers:
        hint = 'Raise offload_layers or pass `offload_layers = "auto"`, load a smaller model, or add a GPU.'
    else:
        hint = (
            'Pass `offload_layers = "auto"` to from_pretrained to keep the decoder layers the GPU '
            "cannot hold in host RAM and stream them in during training (slower, and it needs that "
            "much free system RAM), "
            "load a smaller model, or free GPU memory held by other programs."
        )
    return free, hint


def raise_if_bnb_cpu_spill(
    error,
    model_name,
    offload_layers = None,
    device_map = None,
    load_in_8bit = False,
    quantization_config = None,
    max_memory = None,
):
    """Replace the CPU-spill error (#1629): transformers' fp32 CPU offload advice is no route to training."""
    if not isinstance(error, ValueError) or not str(error).startswith(_BNB_CPU_SPILL_PREFIX):
        return
    # On transformers 4.x an all-CPU map raises this too unless bitsandbytes' multi-backend is on.
    if isinstance(device_map, dict) or str(device_map).split(":")[0] in ("cpu", "disk"):
        return
    from .bnb_auto_offload import BnbDoesNotFit

    free, hint = _free_and_what_helps(offload_layers, load_in_8bit, quantization_config, max_memory)
    raise BnbDoesNotFit(
        f"Unsloth: {model_name} does not fit in GPU memory{free}, so transformers placed "
        f"part of it on the CPU, which bitsandbytes cannot quantize. {hint}"
    ) from error


def _is_on_cpu(model):
    return all(parameter.device.type == "cpu" for parameter in model.parameters())


def note_all_cpu_bnb_load(
    model,
    model_name,
    offload_layers = None,
    device_map = None,
    load_in_8bit = False,
    quantization_config = None,
    max_memory = None,
):
    """transformers 5 does not refuse a bitsandbytes load that lands entirely on the CPU; it can still generate."""
    withheld = max_memory and not any(
        str(device) not in ("cpu", "disk") and size not in (0, "0", None)
        for device, size in max_memory.items()
    )
    if (
        DEVICE_TYPE_TORCH != "cuda"
        or withheld
        or not isinstance(device_map, str)
        or device_map not in AUTOMATIC_DEVICE_MAPS
        or not (
            getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False)
        )
        or not _is_on_cpu(model)
    ):
        return
    free, hint = _free_and_what_helps(offload_layers, load_in_8bit, quantization_config, max_memory)
    model._unsloth_all_cpu_load = (
        f"Unsloth: {model_name} does not fit in GPU memory{free}, so all of it is on the CPU. "
        f"It can generate there, slowly, but it cannot be trained. {hint}"
    )
    print(model._unsloth_all_cpu_load)
    _check_models_of_new_trainers()


def refuse_training_all_cpu_load(model, args = None):
    if not isinstance(model, torch.nn.Module):
        return
    for module in model.modules():
        message = module.__dict__.get("_unsloth_all_cpu_load")
        if message and _is_on_cpu(module):
            # Read only here: it sets up the accelerator.
            if getattr(getattr(args, "device", None), "type", None) == "cpu":
                return
            raise ValueError(message)


def _check_models_of_new_trainers():
    """A loaded adapter reaches its trainer without get_peft_model, so Trainer.__init__ is patched."""
    from transformers import Trainer

    original = Trainer.__init__
    if getattr(original, "_unsloth_checks_all_cpu_load", False):
        return

    @functools.wraps(original)
    def __init__(
        self,
        model = None,
        args = None,
        *rest,
        **kwargs,
    ):
        refuse_training_all_cpu_load(model, args)
        return original(self, model, args, *rest, **kwargs)

    __init__._unsloth_checks_all_cpu_load = True
    Trainer.__init__ = __init__


def unmarked_device_map(device_map):
    """A bare str() would flatten a caller's `{"": 0}` into text transformers reads as a device name."""
    return str(device_map) if isinstance(device_map, _DefaultDeviceMap) else device_map


def requested_device_map(device_map):
    """Upgrades the untouched default only; UNSLOTH_AUTO_DEVICE_MAP=0 turns it off."""
    if device_map is DEFAULT_DEVICE_MAP and os.environ.get("UNSLOTH_AUTO_DEVICE_MAP", "1") == "1":
        return UNSLOTH_DEVICE_MAP
    return device_map


# transformers routes exactly these four through infer_auto_device_map; other strings name a device.
TRANSFORMERS_PLACEMENT_STRATEGIES = frozenset({"auto", "balanced", "balanced_low_0", "sequential"})

AUTOMATIC_DEVICE_MAPS = TRANSFORMERS_PLACEMENT_STRATEGIES | {
    UNSLOTH_DEVICE_MAP,
    UNSLOTH_BALANCED_DEVICE_MAP,
}


def is_automatic_device_map(device_map):
    """True when the placement is still ours to pick, so a distributed launch may pin it to the rank's own card.

    A strategy name spreads one model over whatever devices it finds, which is exactly what every rank must not do (#3459). A device the caller named -- "cpu", "cuda:2", "mps" -- is a choice, and rewriting it loads the model on hardware they deliberately avoided. A bare accelerator type is the in-between: they named the type, never the index, so filling in the rank's index honours it.
    """
    if isinstance(device_map, _DefaultDeviceMap):
        return True
    if not isinstance(device_map, str):
        return False
    if device_map in AUTOMATIC_DEVICE_MAPS:
        return True
    return DEVICE_TYPE_TORCH != "cpu" and device_map == DEVICE_TYPE_TORCH


def planner_quantization_kwargs(
    load_in_4bit = False,
    load_in_8bit = False,
    quantization_config = None,
    extra_skip_modules = None,
    rewritten_quantization_config = None,
):
    """Config or flags, never both: transformers refuses both, and loader.py clears the flags with a config."""
    rewritten = (
        {}
        if rewritten_quantization_config is None
        else {"rewritten_quantization_config": rewritten_quantization_config}
    )
    if quantization_config is not None:
        return {"quantization_config": quantization_config, **rewritten}
    kwargs = {"load_in_4bit": load_in_4bit, "load_in_8bit": load_in_8bit, **rewritten}
    if load_in_4bit or load_in_8bit:
        try:
            from unsloth_zoo.peft_utils import SKIP_QUANTIZATION_MODULES
        except Exception:
            # Runs on every quantized load, so an older unsloth_zoo must not raise ImportError here.
            return kwargs
        kwargs["llm_int8_skip_modules"] = SKIP_QUANTIZATION_MODULES + list(extra_skip_modules or [])
    return kwargs


def _single_device_index(device_map):
    """The one CUDA device a string/int device map resolves to on this host, else None."""
    if isinstance(device_map, bool):
        return None
    if isinstance(device_map, int):
        return device_map
    if isinstance(device_map, torch.device):
        if device_map.type != "cuda":
            return None
        # An unindexed torch.device means the current device (set_device(local_rank)), not 0.
        return device_map.index if device_map.index is not None else torch.cuda.current_device()
    if not isinstance(device_map, str):
        return None
    if device_map.startswith("cuda:"):
        try:
            return int(device_map.split(":", 1)[1])
        except ValueError:
            return None
    if device_map == "cuda":
        # transformers maps a bare "cuda" to cuda:{LOCAL_RANK}, one device on any host.
        try:
            return int(os.environ.get("LOCAL_RANK", 0))
        except ValueError:
            return None
    if (
        device_map in ("auto", "sequential", "balanced", "balanced_low_0")
        or isinstance(device_map, _DefaultDeviceMap)
        or device_map in AUTOMATIC_DEVICE_MAPS
    ):
        try:
            if DEVICE_TYPE_TORCH == "cuda" and torch.cuda.device_count() == 1:
                return 0
        except Exception:
            return None
    return None


def no_placement_matcher(model, names = None):
    """A bare name matches only direct tensors of `_no_split_modules`: a suffix match would take every weight."""
    names = list(getattr(model, "_no_placement_params", None) or [] if names is None else names)
    dotted = [n for n in names if "." in n]
    bare = {n for n in names if "." not in n}
    roots = set()
    if bare:
        no_split = set(getattr(model, "_no_split_modules", None) or [])
        roots = {
            path for path, module in model.named_modules() if type(module).__name__ in no_split
        }

    def match(name):
        if any(name == n or name.endswith("." + n) for n in dotted):
            return True
        owner, _, leaf = name.rpartition(".")
        return leaf in bare and owner in roots

    return match


def no_placement_tensor_names(model):
    names = getattr(model, "_no_placement_params", None)
    if not names:
        return set()
    tensors = list(model.named_parameters(remove_duplicate = False)) + list(
        model.named_buffers(remove_duplicate = False)
    )
    match = no_placement_matcher(model, names)
    owners = {name.rsplit(".", 1)[0] for name, _ in tensors if match(name)}
    return {name for name, _ in tensors if any(name.startswith(o + ".") for o in owners)}


def exclude_no_placement_params(device_map, model_class, config):
    """Keeps `_no_placement_params` on CPU: transformers' own handling sent all of Qwen4Exp to CPU on one GPU."""
    names = getattr(model_class, "_no_placement_params", None) if model_class is not None else None
    if not names or os.environ.get("UNSLOTH_PLACE_NO_PLACEMENT_PARAMS", "0") == "1":
        return device_map
    if isinstance(device_map, dict):
        base = dict(device_map)
    else:
        index = _single_device_index(device_map)
        if index is None:
            print(
                f"Unsloth: {model_class.__name__} keeps {', '.join(names)} off the device map, but "
                f"device_map = {device_map!r} spans several devices; leaving the placement to transformers."
            )
            return device_map
        base = {"": index}
    try:
        from ._meta_init import init_empty_weights_no_alloc
        with init_empty_weights_no_alloc():
            meta = model_class._from_config(config)
    except Exception as error:
        print(
            f"Unsloth: could not build {model_class.__name__} on meta to place {names} ({error})."
        )
        return device_map
    match = no_placement_matcher(meta, names)
    matched = {
        name
        for name, _ in list(meta.named_parameters()) + list(meta.named_buffers())
        if match(name)
    }
    if not matched:
        return device_map
    # Whole owning module: FP8Embedding multiplies by a sibling weight_scale on the same device.
    excluded_modules = sorted({name.rsplit(".", 1)[0] for name in matched})
    excluded = {
        name
        for name, _ in list(meta.named_parameters()) + list(meta.named_buffers())
        if any(name.startswith(module + ".") for module in excluded_modules)
    }

    def owner(path):
        best = None
        for key in out:
            if key == "" or path == key or path.startswith(key + "."):
                if best is None or len(key) > len(best):
                    best = key
        return best

    out = dict(base)
    for path in excluded_modules:
        while (key := owner(path)) is not None:
            device = out[key]
            # Already off the GPU: keep the module key so accelerate's offload hooks still cover it.
            if str(device).split(":")[0] in ("cpu", "disk", "meta"):
                break
            out.pop(key)
            if key == path:
                continue
            module = meta.get_submodule(key) if key else meta
            prefix = key
            parts = path[len(key) + 1 :].split(".") if key else path.split(".")
            for part in parts:
                for child_name, _ in module.named_children():
                    if child_name != part:
                        out.setdefault(f"{prefix}.{child_name}" if prefix else child_name, device)
                for tensor_name, _ in list(module.named_parameters(recurse = False)) + list(
                    module.named_buffers(recurse = False)
                ):
                    if tensor_name != part:
                        out.setdefault(f"{prefix}.{tensor_name}" if prefix else tensor_name, device)
                module = getattr(module, part)
                prefix = f"{prefix}.{part}" if prefix else part
    billions = (
        sum(
            t.numel()
            for n, t in list(meta.named_parameters()) + list(meta.named_buffers())
            if n in excluded
        )
        / 1e9
    )
    print(
        f"Unsloth: keeping {', '.join(excluded_modules)} ({billions:.1f}B parameters, frozen) on CPU; "
        f"set UNSLOTH_PLACE_NO_PLACEMENT_PARAMS=1 to place it on the GPU instead."
    )
    del meta
    return out


def compressed_tensors_planner_bits(model_config, load_in_4bit, load_in_8bit):
    """The packed compressed-tensors route keeps INT8 at 8 bits, so size the load at 8 bits."""
    if not load_in_4bit or compressed_tensors_prepared_config(model_config) is None:
        return load_in_4bit, load_in_8bit
    try:
        from .compressed_tensors_bnb import UNSLOTH_COMPRESSED_TENSORS_ATTR
        from .compressed_tensors_int4 import int4_packed_route_enabled, int4_packed_supported_plan

        plan = getattr(model_config, UNSLOTH_COMPRESSED_TENSORS_ATTR)
        if int4_packed_route_enabled() and int4_packed_supported_plan(plan):
            if max(int(g["weights"]["num_bits"]) for g in plan["config_groups"].values()) > 4:
                return False, True
    except Exception:
        pass
    return load_in_4bit, load_in_8bit


def compressed_tensors_planner_quantization(
    model_config, load_in_4bit, load_in_8bit, quantization_config
):
    """A packed INT8 load is sized at 8 bits even under an explicit bnb 4-bit config."""
    wants_4bit = bool(load_in_4bit) or (
        quantization_config is not None
        and quantization_config_selects_bnb_4bit(quantization_config)
    )
    if (
        compressed_tensors_planner_bits(model_config, wants_4bit, load_in_8bit) == (False, True)
        and wants_4bit
    ):
        return dict(load_in_4bit = False, load_in_8bit = True, quantization_config = None)
    return dict(
        load_in_4bit = load_in_4bit,
        load_in_8bit = load_in_8bit,
        quantization_config = quantization_config,
    )


def compressed_tensors_prepared_config(model_config):
    """`model_config` if armed for packed compressed-tensors re-quantization (plans must size from it), else None."""
    if model_config is None:
        return None
    try:
        from .compressed_tensors_bnb import UNSLOTH_COMPRESSED_TENSORS_ATTR
    except Exception:
        return None
    return (
        model_config
        if getattr(model_config, UNSLOTH_COMPRESSED_TENSORS_ATTR, None) is not None
        else None
    )


def planner_model_class(config, trust_remote_code = False):
    """The model class the planner's own rules pick for `config`, or None if unknown."""
    try:
        from unsloth_zoo.device_map_planner import _auto_class_for
        from ._utils import resolve_model_class

        auto_class = _auto_class_for(config, trust_remote_code = trust_remote_code)
        return resolve_model_class(auto_class, config, trust_remote_code = trust_remote_code)
    except Exception:
        return None


def explain_weight_conversion_error(error):
    """The first conversion failure, which transformers 5.x only logs before its generic RuntimeError, else None."""
    if not isinstance(error, RuntimeError) or "automatic conversion of the weights" not in str(
        error
    ):
        return None
    conversion_errors = None
    tb = error.__traceback__
    while tb is not None:
        # log_state_dict_report raises with the report's LoadStateDictInfo still in its frame.
        info = tb.tb_frame.f_locals.get("loading_info")
        found = getattr(info, "conversion_errors", None)
        if isinstance(found, dict) and found:
            conversion_errors = found
        tb = tb.tb_next
    if not conversion_errors:
        return None
    key, message = next(iter(conversion_errors.items()))
    lines = [line.strip() for line in str(message).splitlines() if line.strip()]
    oom = next((line for line in lines if "out of memory" in line.lower()), None)
    if oom is not None:
        import torch
        oom = oom.split("OutOfMemoryError:", 1)[-1].strip()
        return torch.OutOfMemoryError(
            f"Unsloth: the GPU ran out of memory while loading `{key}`: {oom} Load the model in 4-bit, "
            "use a smaller model, or use more or larger GPUs."
        )
    detail = next(
        (line for line in reversed(lines) if not line.startswith("Error:")),
        lines[-1] if lines else "",
    )
    return RuntimeError(f"Unsloth: converting the checkpoint's weights failed at `{key}`: {detail}")


def planner_class_mismatch_reason(loaded_class, planned_class):
    """A `num_labels` load has a `score` head where `lm_head` was planned, and dispatch refuses such a map."""
    if loaded_class is None or planned_class is None or loaded_class is planned_class:
        return None
    return f"the load builds {loaded_class.__name__}, not the planned {planned_class.__name__}"


# accelerate's max_memory units, in its order; True marks units where a trailing lowercase `b` means bits.
_SIZE_UNITS = (
    ("GIB", 2**30, False),
    ("MIB", 2**20, False),
    ("KIB", 2**10, False),
    ("GB", 10**9, True),
    ("MB", 10**6, True),
    ("KB", 10**3, True),
)


def _as_bytes(size):
    """Copy of accelerate's rules (test_the_local_size_parser_agrees_with_accelerate): a failed import would drop the cap."""
    if isinstance(size, bool):
        return None
    if isinstance(size, int):
        return size if size >= 0 else None
    if not isinstance(size, str):
        return None
    upper = size.upper()
    for unit, scale, has_bit_form in _SIZE_UNITS:
        if not upper.endswith(unit):
            continue
        try:
            amount = int(float(size[: -len(unit)]) * scale)
        except ValueError:
            return None
        if has_bit_form and size.endswith("b"):
            amount //= 8
        return amount if amount >= 0 else None
    return None


def _placement_report(plan):
    summary = getattr(plan, "summary", None)
    if unsloth_logging_enabled() or not callable(summary):
        return plan.describe()
    return summary()


def _colocate_per_layer_inputs(device_map):
    """Gemma 4 adds the norm's output to `embed_tokens_per_layer`'s with no device move, so keep both on one card."""
    if not isinstance(device_map, dict):
        return device_map
    norm_suffix = "per_layer_projection_norm"

    def owner(path):
        keys = [k for k in device_map if k == "" or k == path or path.startswith(k + ".")]
        return max(keys, key = len, default = None)

    for key in [k for k in device_map if k == norm_suffix or k.endswith("." + norm_suffix)]:
        table = owner(key[: -len(norm_suffix)] + "embed_tokens_per_layer")
        if table is not None and device_map[table] != device_map[key]:
            device_map[key] = device_map[table]
    return device_map


def _plan_device_map_from_inputs(planner_inputs, max_memory, planner_kwargs):
    from unsloth_zoo.device_map_planner import plan_device_map

    model, hf_quantizer, dropped = planner_inputs()
    accepted = inspect.signature(plan_device_map).parameters
    kwargs = {k: v for k, v in planner_kwargs.items() if k in accepted and k != "hf_quantizer"}
    if kwargs.get("no_split_module_classes") is not None:
        # The fast forwards need each decoder layer on one device: never split one.
        from unsloth_zoo.block_swap import find_decoder_layers
        kwargs["no_split_module_classes"] = sorted(
            set(kwargs["no_split_module_classes"])
            | {type(layer).__name__ for layer in find_decoder_layers(model)}
        )
    plan = plan_device_map(
        model,
        max_memory = max_memory,
        hf_quantizer = hf_quantizer,
        **kwargs,
    )
    peak = getattr(model, "__dict__", {}).get("_unsloth_load_peak_bytes", 0)
    if plan is not None and any(
        plan.free_bytes[d] < peak for d, used in plan.weight_bytes.items() if used
    ):
        asked = kwargs.get("activation_reserve_bytes")
        kwargs["activation_reserve_bytes"] = {
            d: max(peak, _as_bytes(asked.get(d) if isinstance(asked, dict) else asked) or 0)
            for d in plan.raw_budgets
        }
        try:
            plan = plan_device_map(
                model, max_memory = max_memory, hf_quantizer = hf_quantizer, **kwargs
            )
        except RuntimeError:
            pass  # DeviceMapInfeasible: peak is a generous bound, keep the plan that fits
    if plan is not None and dropped:
        from unsloth_zoo.device_map_planner import unmap_dropped_modules
        plan.device_map = unmap_dropped_modules(plan.device_map, model, dropped)
    if plan is not None:
        plan.device_map = _colocate_per_layer_inputs(plan.device_map)
    return plan


def resolve_unsloth_device_map(
    device_map,
    model_name,
    *,
    fast_inference = False,
    full_finetuning = False,
    planner_kwargs = None,
    skip_reason = None,
    planner_config = None,
    planner_config_reason = None,
    planner_inputs = None,
    **config_kwargs,
):
    """Plans a multi-GPU map for "unsloth" / "unsloth_balanced"; raises DeviceMapInfeasible if nothing fits."""
    # isinstance first: a caller's explicit dict is unhashable, so `in` alone raises.
    if not isinstance(device_map, str) or device_map not in _PLANNED_DEVICE_MAPS:
        return device_map
    _declined = _PLANNED_DEVICE_MAPS[device_map]

    def _fallback(reason):
        print(f"Unsloth: Not planning a device map; {reason}. Using `{_declined}`.")
        return _declined

    def _plan_fits_first_device(
        plan,
        explicit_reserve,
        activation_share = 0.2,
    ):
        """First allowed card if the model fits with `activation_share` of it free, else None."""
        try:
            budgets = plan.raw_budgets
            first = min(budgets)
            budget = int(budgets[first])
            transient = max((plan.load_transient_by_device or {}).values(), default = 0)
            need = int(plan.total_weight_bytes) + int(plan.headroom_bytes) + int(transient)
            free = budget * activation_share
            if explicit_reserve:
                # A passed reserve is a hard constraint to the planner.
                free = max(free, int(plan.activation_reserve_by_device.get(first, 0)))
        except Exception:
            return None
        if budget > 0 and need + free <= budget:
            return first
        return None

    if skip_reason is not None:
        return _fallback(skip_reason)
    if fast_inference:
        return _fallback("vLLM places its own weights")
    if full_finetuning:
        return _fallback("full finetuning does not use the quantized planner")
    if is_distributed():
        # Every rank already owns the whole model on its own card.
        return _fallback("each rank of a distributed launch owns its own device")
    if DEVICE_TYPE_TORCH != "cuda":
        return _fallback(f"the planner has no memory budgets for {DEVICE_TYPE_TORCH}")
    try:
        device_count = torch.cuda.device_count()
    except Exception as error:
        return _fallback(f"the devices could not be counted ({error})")

    # Popped: max_memory left in planner_kwargs would raise TypeError and silently fall back to "sequential".
    planner_kwargs = dict(planner_kwargs or {})
    requested_memory = planner_kwargs.pop("max_memory", None)
    requested_memory = dict(requested_memory) if requested_memory else None

    # Probe only the caller's devices: mem_get_info initialises a CUDA context and may fail on a withheld card.
    if requested_memory is None:
        probe = list(range(device_count))
    else:
        probe = [
            device
            for device in requested_memory
            if isinstance(device, int)
            and not isinstance(device, bool)
            and 0 <= device < device_count
        ]
    if len(probe) < 2:
        return _declined

    try:
        from unsloth_zoo.device_map_planner import plan_device_map_for_pretrained
    except Exception as error:
        return _fallback(f"the planner is unavailable ({error})")

    # Older planners without `config` would forward it to AutoConfig and plan the full repo model.
    if planner_config is not None and planner_inputs is None:
        try:
            _planner_params = inspect.signature(plan_device_map_for_pretrained).parameters
        except (TypeError, ValueError):
            _planner_params = {}
        if "config" not in _planner_params:
            return _fallback(
                planner_config_reason or "this unsloth_zoo cannot plan from a resolved config"
            )
        config_kwargs["config"] = planner_config
    # Two `config` kwargs raise TypeError, silently falling back to "sequential".
    if "config" in config_kwargs:
        planner_kwargs.pop("config", None)

    # Free, not total: memory already resident on the card would make total an overcommit.
    try:
        from ._utils import capped_cuda_free_bytes as _free_bytes
    except Exception:  # this function executed on its own (source-exec test harnesses)

        def _free_bytes(index):
            return torch.cuda.mem_get_info(index)[0]

    try:
        max_memory = {index: _free_bytes(index) for index in probe}
    except Exception as error:
        return _fallback(f"free memory could not be read ({error})")

    if requested_memory is not None:
        budgets = {}
        for device, written in requested_memory.items():
            measured = max_memory.get(device)
            budget = _as_bytes(written)
            if budget is None:
                # Unreadable budget: use the measured one, or pass an unmeasured device's value (cpu, disk) to the planner.
                budgets[device] = measured if measured is not None else written
            else:
                # Never above what is free: such a plan would OOM on dispatch.
                budgets[device] = budget if measured is None else min(measured, budget)
        max_memory = budgets

    if planner_inputs is None:
        try:
            from .onthefly_quant import onthefly_fp4_planner_inputs
            planner_inputs = onthefly_fp4_planner_inputs(
                model_name,
                **{k: v for k, v in planner_kwargs.items() if k == "config"},
                **config_kwargs,
            )
        except Exception:  # this function executed on its own (source-exec test harnesses)
            pass

    try:
        if planner_inputs is not None:
            plan = _plan_device_map_from_inputs(planner_inputs, max_memory, planner_kwargs)
        else:
            plan = plan_device_map_for_pretrained(
                model_name, max_memory = max_memory, **planner_kwargs, **config_kwargs
            )
    except Exception as error:
        if type(error).__name__ == "DeviceMapInfeasible":
            raise
        return _fallback(f"planning failed ({error})")

    if plan is None:
        return _declined
    single_device = (
        _plan_fits_first_device(plan, planner_kwargs.get("activation_reserve_bytes") is not None)
        if device_map == UNSLOTH_DEVICE_MAP
        else None
    )
    if single_device is not None:
        # Splitting a model one card holds only adds cross-device bugs.
        print(
            f"Unsloth: Not splitting across GPUs; the model fits on cuda:{single_device} with room "
            f'to train. Pass device_map = "{UNSLOTH_BALANCED_DEVICE_MAP}" to split it anyway.'
        )
        return {"": single_device}
    print(_placement_report(plan))
    return plan.device_map


def _sharded_data_parallel_launch():
    try:
        from accelerate.state import AcceleratorState
        distributed_type = str(AcceleratorState._shared_state.get("distributed_type", "")).upper()
    except Exception:
        distributed_type = ""
    if "FSDP" in distributed_type:
        return "FSDP"
    if "DEEPSPEED" in distributed_type:
        return "DeepSpeed"
    if str(os.environ.get("ACCELERATE_USE_FSDP", "")).strip().lower() in _TRUTHY or str(
        os.environ.get("FSDP_VERSION", "")
    ).strip() not in ("", "0"):
        return "FSDP"
    if str(os.environ.get("ACCELERATE_USE_DEEPSPEED", "")).strip().lower() in _TRUTHY:
        return "DeepSpeed"
    return None


def _single_card_device_map(device_map):
    if isinstance(device_map, dict):
        if set(device_map) != {""}:
            return False
        device_map = device_map[""]
    if isinstance(device_map, int) and not isinstance(device_map, bool):
        return True
    if isinstance(device_map, torch.device):
        return device_map.type == "cuda"
    return isinstance(device_map, str) and (device_map == "cuda" or device_map.startswith("cuda:"))


def ddp_auto_block_swap_launch(device_map):
    return (
        is_distributed()
        and _sharded_data_parallel_launch() is None
        and _single_card_device_map(device_map)
    )


def auto_offload_for_launch(offload_layers):
    if (
        offload_layers == "auto"
        and is_distributed()
        and _sharded_data_parallel_launch() is not None
    ):
        return 0
    return offload_layers


_BLOCK_SWAP_PLANNER_KEYS = (
    "batch_size",
    "lora_rank",
    "reserve_bytes",
    "prefetch_depth",
    "rows_per_chunk",
    "retained_rows",
    "headroom_bytes",
    "safety_bytes",
    "free_space_policy",
    "no_split_module_classes",
)


# What the last resolve_auto_block_swap planned that the loaded model must carry to get_peft_model.
_LAST_AUTO_PLAN = {
    "expert_lora_note": None,
    "expert_lora_rank": None,
    "plan": None,
    "prefetch_depth": None,
}


def expert_lora_shortfall_note(plan):
    """The planner's note when it planned for adapters on the attention / dense linears only, else None."""
    if "on the dense linears" not in str(getattr(plan, "reserve_basis", "") or ""):
        return None
    for note in getattr(plan, "notes", None) or ():
        if "expert stack" in note and "would need" in note:
            return note
    return None


def auto_plan_expert_lora_note():
    return _LAST_AUTO_PLAN["expert_lora_note"]


def expert_lora_rank_cap(plan):
    rank = getattr(plan, "expert_lora_rank", None)
    return rank if isinstance(rank, int) and not isinstance(rank, bool) and rank > 0 else None


def auto_plan_expert_lora_rank():
    return _LAST_AUTO_PLAN["expert_lora_rank"]


def planner_takes_config():
    try:
        from unsloth_zoo.device_map_planner import build_meta_model
        return "config" in inspect.signature(build_meta_model).parameters
    except Exception:
        return False


def planner_text_config(config, model_name):
    """A copy, since the planner may write to it; it needs a repo name to find a decoder class in the repo's code."""
    config = copy.deepcopy(config)
    if not getattr(config, "_name_or_path", None):
        config._name_or_path = model_name
    return config


def auto_block_swap_last_plan():
    return _LAST_AUTO_PLAN.get("plan")


def auto_block_swap_last_depth():
    return _LAST_AUTO_PLAN["prefetch_depth"]


def _plan_with_fewest_slots(plan_block_swap, *args, **kwargs):
    """Fetching one layer ahead needs one slot less but slows steps, so only retry with it when refused."""
    try:
        return plan_block_swap(*args, **kwargs), None
    except Exception as error:
        if type(error).__name__ != "DeviceMapInfeasible":
            raise
        if "prefetch_depth" not in kwargs:
            try:
                return plan_block_swap(*args, **{**kwargs, "prefetch_depth": 1}), 1
            except Exception:
                pass
        if kwargs.get("margin_bytes"):
            # A plan without the margin of Windows is better than none.
            return _plan_with_fewest_slots(plan_block_swap, *args, **{**kwargs, "margin_bytes": 0})
        raise error from None


def resolve_auto_block_swap(
    device_map,
    model_name,
    *,
    max_seq_length,
    offload_embedding = False,
    planner_kwargs = None,
    skip_reason = None,
    placement = "tail",
    tables_only = False,
    **config_kwargs,
):
    """Returns (layers to build in host RAM, device_map for the rest, whether to move the embedding to host RAM)."""

    def _none(reason):
        if tables_only:
            return 0, device_map, None
        print(f"Unsloth: offload_layers = 'auto' loads every layer onto the GPU: {reason}.")
        return 0, device_map, None

    _LAST_AUTO_PLAN["expert_lora_note"] = None
    _LAST_AUTO_PLAN["expert_lora_rank"] = None
    _LAST_AUTO_PLAN["plan"] = None
    _LAST_AUTO_PLAN["prefetch_depth"] = None

    if skip_reason is not None:
        return _none(skip_reason)
    if DEVICE_TYPE_TORCH != "cuda" or not torch.cuda.is_available():
        return _none("block swap needs a CUDA or ROCm GPU")
    distributed = is_distributed()
    if distributed:
        sharded = _sharded_data_parallel_launch()
        if sharded is not None:
            return _none(f"{sharded} shards the weights across the ranks itself")
        if not _single_card_device_map(device_map):
            return _none("each rank of a distributed launch owns its own device")
        # DDP refuses a CPU parameter.
        offload_embedding = False
    try:
        from unsloth_zoo.device_map_planner import plan_block_swap
    except ImportError:
        return _none("this unsloth_zoo cannot plan block swap")
    try:
        from .onthefly_quant import onthefly_fp4_block_swap_planner
        plan_block_swap = onthefly_fp4_block_swap_planner(plan_block_swap)
    except Exception:
        pass

    planner_kwargs = dict(planner_kwargs or {})
    requested_memory = planner_kwargs.pop("max_memory", None)
    devices = []
    if isinstance(device_map, str) and device_map in _PLANNED_DEVICE_MAPS:
        devices = (
            [d for d in requested_memory if isinstance(d, int) and not isinstance(d, bool)]
            if requested_memory
            else list(range(torch.cuda.device_count()))
        )
    multi = len(devices) > 1
    if multi:
        target = None
    elif devices:
        target = devices[0]
    else:
        if isinstance(device_map, dict) and set(device_map) == {""}:
            target = torch.device(device_map[""])
            if target.type != "cuda":
                return _none(f"the load places the model on {target}")
            target = target.index if target.index is not None else torch.cuda.current_device()
        elif (
            isinstance(device_map, (int, torch.device))
            and _single_device_index(device_map) is not None
        ):
            target = _single_device_index(device_map)
        elif device_map is None or (
            isinstance(device_map, str)
            and (device_map in TRANSFORMERS_PLACEMENT_STRATEGIES or device_map.startswith("cuda"))
        ):
            target = (
                torch.device(device_map).index
                if isinstance(device_map, str) and device_map.startswith("cuda:")
                else torch.cuda.current_device()
            )
        else:
            return _none(
                "it sizes one GPU or the `device_map = 'unsloth'` planner, not an explicit map"
            )
        devices = [target]
    from ._utils import usable_cuda_bytes

    max_memory = {}
    for d in devices:
        free = usable_cuda_bytes(d)
        cap = _as_bytes((requested_memory or {}).get(d)) if requested_memory else None
        max_memory[d] = free if cap is None else min(free, cap)

    options = {k: planner_kwargs[k] for k in _BLOCK_SWAP_PLANNER_KEYS if k in planner_kwargs}
    if "prefetch_depth" in options:
        from ._utils import auto_plan_depth
        options["prefetch_depth"] = auto_plan_depth(options["prefetch_depth"])
    try:
        planner_parameters = inspect.signature(plan_block_swap).parameters
    except (TypeError, ValueError):
        planner_parameters = {}
    if offload_embedding and not multi and "offload_embedding" in planner_parameters:
        options["offload_embedding"] = True
    if "margin_bytes" in planner_parameters:
        from unsloth._windows_card_limit import plan_margin
        options["margin_bytes"] = max(map(plan_margin, devices))
    if placement != "tail":
        if "placement" not in planner_parameters:
            return _none("this unsloth_zoo plans only trailing layers")
        options["placement"] = placement
    if tables_only:
        needed = _plan_host_tables(
            plan_block_swap, model_name, max_memory, max_seq_length, {**options, **config_kwargs}
        )
        return 0, device_map, needed or None
    plan, _LAST_AUTO_PLAN["prefetch_depth"] = _plan_with_fewest_slots(
        plan_block_swap,
        model_name,
        max_memory = max_memory,
        seq_len = max_seq_length,
        **options,
        **config_kwargs,
    )
    _LAST_AUTO_PLAN["plan"] = plan
    print(
        "Unsloth: "
        + plan.describe().splitlines()[0].replace("block swap:", "offload_layers = 'auto':")
    )
    if _LAST_AUTO_PLAN["prefetch_depth"] is not None:
        print(
            "Unsloth: offload_layers = 'auto': memory is tight, so one layer is fetched ahead instead of two."
        )
    note = expert_lora_shortfall_note(plan)
    if note is not None:
        _LAST_AUTO_PLAN["expert_lora_note"] = note
        shown = note
        from ._utils import expert_lora_room_enabled

        if not distributed and not multi and expert_lora_room_enabled():
            shown = re.sub(
                r"Adapters on the expert stacks as well will not fit at this sequence length\.( To train the expert "
                r"stacks too at rank .*? before loading\.)?",
                "With the expert stacks in target_modules, get_peft_model plans again for your rank: it moves more "
                "layers to host RAM, or names the rank that fits.",
                note,
            )
        print(f"Unsloth: offload_layers = 'auto': {shown}")
    rank = expert_lora_rank_cap(plan)
    if rank is not None:
        _LAST_AUTO_PLAN["expert_lora_rank"] = rank
        reason = next(
            (n for n in getattr(plan, "notes", None) or () if "every expert stack would need" in n),
            None,
        )
        print(
            f"Unsloth: offload_layers = 'auto': {reason or 'LoRA on the expert stacks fits this card only at a lower rank.'}"
            f" get_peft_model trains the expert stacks at rank {rank} at most (the other adapters keep their rank)."
        )
    embedding = bool(getattr(plan, "offload_embedding", False))
    if distributed:
        # No collective: a loader only some ranks run would hang. Plans may differ per rank.
        layers = int(plan.layers or 0)
        print(f"Unsloth: offload_layers = 'auto' plans {layers} layers on this rank.")
        return layers, ({"": target} if layers else device_map), False
    if not plan.layers:
        return 0, device_map, embedding
    if multi and plan.device_plan is not None:
        print(_placement_report(plan.device_plan))
        device_map = plan.device_plan.device_map
        if placement != "tail":
            device_map = _map_swapped_layers(
                device_map, plan.total_layers, plan.layers, placement, plan.device_plan.head_device
            )
        return plan.layers, device_map, embedding
    return plan.layers, {"": target}, embedding


def per_layer_table_bytes(config, dtype = None):
    """Bytes of the per-layer embedding table of Gemma 3n / 4 E models, else 0."""
    text = getattr(config, "text_config", None) or config
    sizes = [
        getattr(text, name, None)
        for name in (
            "vocab_size_per_layer_input",
            "hidden_size_per_layer_input",
            "num_hidden_layers",
        )
    ]
    if not all(isinstance(size, int) and size > 0 for size in sizes):
        return 0
    width = dtype.itemsize if isinstance(dtype, torch.dtype) else 2
    return sizes[0] * sizes[1] * sizes[2] * width


# A card with this many times the table's bytes free needs no plan.
_HOST_TABLE_PLAN_BELOW = 4


def load_may_need_host_tables(config, dtype, device_map, offload_embedding):
    """Cheap check whether a default load could fit only with its per-layer table in host RAM."""
    if (
        offload_embedding != OFFLOAD_EMBEDDING_AUTO
        # The FastModel loaders hand the untouched default on as "unsloth".
        or not (isinstance(device_map, _DefaultDeviceMap) or device_map == UNSLOTH_DEVICE_MAP)
        or os.environ.get("UNSLOTH_HOST_TABLES", "1").strip().lower() in ("0", "false", "no", "off")
        or DEVICE_TYPE_TORCH != "cuda"
        or is_distributed()
    ):
        return False
    table = per_layer_table_bytes(config, dtype)
    if not table:
        return False
    try:
        from unsloth_zoo.block_swap import tables_load_straight_to_host

        from ._utils import usable_cuda_bytes
        return (
            tables_load_straight_to_host()
            and torch.cuda.device_count() == 1
            and usable_cuda_bytes(torch.cuda.current_device()) < _HOST_TABLE_PLAN_BELOW * table
        )
    except Exception:
        return False


def load_needs_host_tables(device_map, model_name, **plan_kwargs):
    """True when the default load fits its GPU only with the model's token tables in host RAM, else None."""
    needed = resolve_auto_block_swap(device_map, model_name, tables_only = True, **plan_kwargs)[2]
    if needed:
        print(
            "Unsloth: this GPU has no room for the model's per-layer embedding table, so the table stays in host RAM "
            "and only the rows of each batch are copied to the GPU. UNSLOTH_HOST_TABLES=0 turns this off."
        )
    return needed


def _plan_host_tables(plan_block_swap, model_name, max_memory, seq_len, options):
    """True if the weights fit only with host token tables; False also for a config the planner cannot rebuild."""

    from unsloth_zoo.device_map_planner import DeviceMapInfeasible

    def plan(**extra):
        try:
            return _plan_with_fewest_slots(
                plan_block_swap,
                model_name,
                max_memory = max_memory,
                seq_len = seq_len,
                **{**options, **extra},
            )[0]
        except DeviceMapInfeasible:
            return None

    try:
        # No reserve: the planner itself leaves 10% of the free memory to a bitsandbytes load.
        weights = plan(reserve_bytes = 0)
        if weights is not None and not weights.layers and not weights.offload_embedding:
            return False
        full = plan()
        if full is not None and not full.layers:
            return True
    except Exception:
        return False
    fits = weights is not None and not weights.layers
    if full is None:
        hint = (
            "Lower max_seq_length, load a smaller model, or free GPU memory held by other programs."
        )
    else:
        hint = (
            'Pass `offload_layers = "auto"` to from_pretrained: it also keeps '
            f"{full.layers} decoder layers in host RAM and streams them in during training."
        )
    print(
        "Unsloth: this GPU holds the model's weights but may be short of memory for training. "
        f"DPO needs about twice the memory of SFT. If training runs out of memory: {hint[0].lower()}{hint[1:]}"
        if fits
        else f"Unsloth: this model does not fit this GPU, even with its token tables in host RAM. {hint}"
    )
    return fits


def auto_block_swap_spans_gpus(device_map, planner_kwargs = None):
    if not isinstance(device_map, str) or device_map not in _PLANNED_DEVICE_MAPS:
        return False
    if DEVICE_TYPE_TORCH != "cuda" or not torch.cuda.is_available() or is_distributed():
        return False
    requested = (planner_kwargs or {}).get("max_memory")
    if requested:
        devices = [d for d in requested if isinstance(d, int) and not isinstance(d, bool)]
    else:
        devices = range(torch.cuda.device_count())
    return len(devices) > 1


def _map_swapped_layers(device_map, total, count, placement, device):
    """Map the host RAM layers onto `device` so load_layers_to_host can build them."""
    from unsloth_zoo.block_swap import swap_indices

    want = set(swap_indices(total, count, placement))
    seen = {}
    for key in device_map:
        match = re.match(r"^(.+?)\.(\d+)(?:\.|$)", key)
        if match is not None:
            seen.setdefault(match.group(1), set()).add(int(match.group(2)))
    for prefix, present in seen.items():
        if not (present & want) and (present | want) == set(range(total)):
            out = dict(device_map)
            out.update({f"{prefix}.{i}": device for i in sorted(want)})
            if total - 1 in want:
                # Post-stack modules also go on `device`: called directly, no hook moves their input.
                parent = prefix.rsplit(".", 1)[0] + "." if "." in prefix else ""
                for key in device_map:
                    top = key[len(parent) :].split(".", 1)[0]
                    if (
                        key.startswith(parent)
                        and key != prefix
                        and not key.startswith(prefix + ".")
                        and "embed" not in top
                        and top not in ("wte", "wpe")
                    ):
                        out[key] = device
            return out
    raise ValueError(
        "Unsloth: offload_layers = 'auto' could not find the decoder layers of its multi-GPU plan in the device map."
    )


_FP8_REPO_SUFFIXES = ("-fp8", "-fp8-block", "-fp8-dynamic")


def _is_fp8_checkpoint_name(model_name):
    lower = str(model_name).lower().rstrip("/")
    if lower.endswith(_FP8_REPO_SUFFIXES):
        return True
    for mapper in (FLOAT_TO_FP8_BLOCK_MAPPER, FLOAT_TO_FP8_ROW_MAPPER):
        if any(lower == str(value).lower() for value in mapper.values() if value):
            return True
    return False


def warn_fp8_checkpoint_remapped(old_model_name, new_model_name, load_in_fp8):
    """Warns when the mapper swapped a named FP8 checkpoint for its 16-bit or 4-bit copy; True if it warned."""
    if load_in_fp8 != False or new_model_name is None or str(new_model_name) == str(old_model_name):
        return False
    if not _is_fp8_checkpoint_name(old_model_name) or _is_fp8_checkpoint_name(new_model_name):
        return False
    kind = "4-bit" if str(new_model_name).lower().endswith("bnb-4bit") else "16-bit"
    print(
        f"Unsloth: `{old_model_name}` is an FP8 checkpoint, but load_in_fp8 is off, so its {kind} copy "
        f"`{new_model_name}` is loaded instead. Pass load_in_fp8 = True to keep the FP8 weights (fast_inference "
        f"then rolls out in FP8 too), or use_exact_model_name = True to load the repo as it is."
    )
    return True


def __get_model_name(
    model_name,
    load_in_4bit = True,
    INT_TO_FLOAT_MAPPER = None,
    FLOAT_TO_INT_MAPPER = None,
    MAP_TO_UNSLOTH_16bit = None,
    load_in_fp8 = False,
    FLOAT_TO_FP8_BLOCK_MAPPER = None,
    FLOAT_TO_FP8_ROW_MAPPER = None,
):
    model_name = str(model_name)
    lower_model_name = model_name.lower()

    assert load_in_fp8 in (True, False, "block")
    if load_in_fp8 != False:
        # Run the lazy FBGEMM probe on this rank's card so UNSLOTH_HAS_FBGEMM is set; never import the kernels here.
        import sys

        _resolve_fp8 = getattr(
            sys.modules.get("unsloth.kernels.fp8"), "resolve_fp8_block_quant_linear", None
        )
        if _resolve_fp8 is not None:
            try:
                _resolve_fp8()
            except Exception:
                pass
        if load_in_fp8 == True and (os.environ.get("UNSLOTH_HAS_FBGEMM", "0") == "1"):
            if lower_model_name in FLOAT_TO_FP8_ROW_MAPPER:
                # Row scaling is faster but needs FBGEMM.
                return FLOAT_TO_FP8_ROW_MAPPER[lower_model_name]
            elif lower_model_name in FLOAT_TO_FP8_BLOCK_MAPPER:
                return FLOAT_TO_FP8_BLOCK_MAPPER[lower_model_name]
        else:
            if lower_model_name in FLOAT_TO_FP8_BLOCK_MAPPER:
                return FLOAT_TO_FP8_BLOCK_MAPPER[lower_model_name]
        # vllm >= 0.12.0 quantizes to FP8 on the fly, so it gets the original name.
        if importlib.util.find_spec("vllm") is not None:
            import vllm
            if Version(vllm.__version__) >= Version("0.12.0"):
                return model_name
        return None

    elif not SUPPORTS_FOURBIT and lower_model_name in INT_TO_FLOAT_MAPPER:
        model_name = INT_TO_FLOAT_MAPPER[lower_model_name]
        print(
            f"Unsloth: Your transformers version of {transformers_version} does not support native "
            f"4bit loading.\nThe minimum required version is 4.37.\n"
            f'Try `pip install --upgrade "transformers>=4.37"`\n'
            f"to obtain the latest transformers build, then restart this session.\n"
            f"For now, we shall load `{model_name}` instead (still 4bit, just slower downloading)."
        )
        return model_name

    elif not load_in_4bit and lower_model_name in INT_TO_FLOAT_MAPPER:
        new_model_name = INT_TO_FLOAT_MAPPER[lower_model_name]
        return new_model_name

    elif not load_in_4bit and lower_model_name in MAP_TO_UNSLOTH_16bit:
        new_model_name = MAP_TO_UNSLOTH_16bit[lower_model_name]
        return new_model_name

    elif load_in_4bit and SUPPORTS_FOURBIT and lower_model_name in FLOAT_TO_INT_MAPPER:
        if lower_model_name.endswith("-bnb-4bit"):
            return model_name

        new_model_name = FLOAT_TO_INT_MAPPER[lower_model_name]
        return new_model_name

    return None


def _get_new_mapper():
    try:
        import requests
        import time

        new_mapper = (
            "https://raw.githubusercontent.com/unslothai/unsloth/main/unsloth/models/mapper.py"
        )
        # Capped while reading: requests.get buffers the whole body, and its timeout is per read, not total.
        byte_cap = 1_000_000
        deadline = time.monotonic() + 10
        chunks, total = [], 0
        # Redirects by hand: requests drains each intermediate body inside get.
        url = new_mapper
        for _ in range(5):
            response = requests.get(url, timeout = 3, stream = True, allow_redirects = False)
            with response:
                location = (
                    response.headers.get("location")
                    if (300 <= response.status_code < 400)
                    else None
                )
                if location is not None:
                    if time.monotonic() > deadline:
                        return {}, {}, {}, {}, {}
                else:
                    # read1 returns after one socket read, so a trickling peer cannot keep us from checking the deadline.
                    raw = response.raw
                    try:
                        raw.decode_content = True
                    except AttributeError:
                        pass
                    read_once = getattr(raw, "read1", None)
                    while True:
                        if time.monotonic() > deadline:
                            return {}, {}, {}, {}, {}
                        if read_once is not None:
                            chunk = read_once(65_536)
                        else:
                            # Older urllib3 has no read1; one byte returns as promptly.
                            chunk = raw.read(1)
                        if not chunk:
                            break
                        chunks.append(chunk)
                        total += len(chunk)
                        if total > byte_cap:
                            return {}, {}, {}, {}, {}
                    encoding = response.encoding or "utf-8"
            if location is None:
                break
            url = requests.compat.urljoin(url, location)
        else:
            return {}, {}, {}, {}, {}
        new_mapper = b"".join(chunks).decode(encoding, errors = "replace")
        # Never exec the response: that would be arbitrary code execution inside from_pretrained.
        import ast

        # ast.parse is no defence against memory exhaustion (python/cpython#95588); the byte cap is.
        tree = ast.parse(new_mapper)
        literal_bindings = []
        for index, node in enumerate(tree.body):
            # AnnAssign too, or an annotation upstream turns the probe off silently.
            if isinstance(node, ast.AnnAssign):
                targets = [node.target.id] if isinstance(node.target, ast.Name) else []
                value = node.value
            elif isinstance(node, ast.Assign):
                targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
                value = node.value
            else:
                continue
            if value is None or not targets:
                continue
            try:
                literal = ast.literal_eval(value)
            except Exception:
                continue
            if not isinstance(literal, dict):
                continue
            for name in targets:
                literal_bindings.append((index, name, literal))

        def _binding_at(name, before):
            """The last literal bound to `name` up to statement `before`, so a rebind after the builder ran is ignored."""
            found = None
            for index, bound, literal in literal_bindings:
                if bound == name and (before is None or index <= before):
                    found = literal
            return found

        # Helpers to visit only statements that run at import: ast.walk also enters function bodies and dead branches.
        def _constant_truth(test):
            """True or False for a statically decidable condition, else None."""
            if isinstance(test, ast.Constant):
                return bool(test.value)
            if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
                inner = _constant_truth(test.operand)
                return None if inner is None else not inner
            return None

        def _iterates_nothing(iterable):
            if isinstance(iterable, (ast.Tuple, ast.List, ast.Set)):
                return not iterable.elts
            if isinstance(iterable, ast.Dict):
                return not iterable.keys
            if isinstance(iterable, ast.Constant):
                return isinstance(iterable.value, (str, bytes)) and not iterable.value
            return False

        def _class_bound(statement):
            # A class binding makes every LATER mutation a class attribute.
            targets = []
            if isinstance(statement, ast.Assign):
                targets = statement.targets
            elif isinstance(statement, ast.AnnAssign):
                targets = [statement.target]
            return {target.id for target in targets if isinstance(target, ast.Name)}

        def _executed_nodes(
            body,
            shadowed = frozenset(),
            class_body = False,
        ):
            # Returns what ended the suite: "return" leaves the function, True only the suite.
            for statement in body:
                if class_body:
                    shadowed = shadowed | _class_bound(statement)
                if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                if isinstance(statement, (ast.Break, ast.Continue, ast.Return)):
                    return "return" if isinstance(statement, ast.Return) else True
                if isinstance(statement, ast.ClassDef):
                    # A class body, unlike a function body, RUNS at import.
                    yield from _executed_nodes(statement.body, shadowed, class_body = True)
                    continue
                if isinstance(statement, ast.If) and _constant_truth(statement.test) is not None:
                    branch = statement.body if _constant_truth(statement.test) else statement.orelse
                    ended = yield from _executed_nodes(branch, shadowed)
                    if ended:
                        return ended
                    continue
                if isinstance(statement, ast.While) and _constant_truth(statement.test) is not None:
                    if _constant_truth(statement.test):
                        ended = yield from _executed_nodes(statement.body, shadowed)
                        if ended == "return":
                            return ended
                    else:
                        ended = yield from _executed_nodes(statement.orelse, shadowed)
                        if ended:
                            return ended
                    continue
                if isinstance(statement, ast.For) and _iterates_nothing(statement.iter):
                    ended = yield from _executed_nodes(statement.orelse, shadowed)
                    if ended:
                        return ended
                    continue
                for field in ("body", "orelse", "finalbody"):
                    children = getattr(statement, field, None)
                    if isinstance(children, list):
                        yield from _executed_nodes(children, shadowed)
                for handler in getattr(statement, "handlers", []) or []:
                    yield from _executed_nodes(handler.body, shadowed)
                # Only the non-suite parts; a Lambda is excluded at the seed too.
                pending = [
                    child
                    for child in ast.iter_child_nodes(statement)
                    if not isinstance(
                        child,
                        (
                            ast.stmt,
                            ast.excepthandler,
                            ast.FunctionDef,
                            ast.AsyncFunctionDef,
                            ast.ClassDef,
                            ast.Lambda,
                        ),
                    )
                ]
                yield statement, shadowed
                while pending:
                    current = pending.pop()
                    yield current, shadowed
                    for child in ast.iter_child_nodes(current):
                        if isinstance(
                            child,
                            (
                                ast.FunctionDef,
                                ast.AsyncFunctionDef,
                                ast.ClassDef,
                                ast.Lambda,
                            ),
                        ):
                            continue
                        if isinstance(child, (ast.stmt, ast.excepthandler)):
                            continue
                        pending.append(child)

        def _calls_the_builder(node):
            """Tests the node itself: ast.walk would count a call deferred inside a lambda."""
            return (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "build_mappers"
            )

        builder_body = []
        exported_names = (
            "INT_TO_FLOAT_MAPPER",
            "FLOAT_TO_INT_MAPPER",
            "MAP_TO_UNSLOTH_16bit",
            "FLOAT_TO_FP8_BLOCK_MAPPER",
            "FLOAT_TO_FP8_ROW_MAPPER",
        )

        def _binds_the_exports(statement):
            if isinstance(statement, ast.AnnAssign):
                targets = [statement.target]
            elif isinstance(statement, ast.Assign):
                targets = statement.targets
            else:
                return False
            bound = set()
            for target in targets:
                if isinstance(target, (ast.Tuple, ast.List)):
                    bound |= {
                        element.id for element in target.elts if isinstance(element, ast.Name)
                    }
                elif isinstance(target, ast.Name):
                    bound.add(target.id)
            return bool(bound.intersection(exported_names))

        builder_call = None
        builder_index = None
        first_call = None
        # A call that ASSIGNS the exports replaces all five; the fallback binds nothing.
        builder_rebinds = False
        for index, statement in enumerate(tree.body):
            calls = [
                node for node, _shadowed in _executed_nodes([statement]) if _calls_the_builder(node)
            ]
            if not calls:
                continue
            if first_call is None:
                first_call = (calls[0], index)
            # The LAST call that BINDS the exports; a validation call may run first.
            if _binds_the_exports(statement):
                builder_call, builder_index = calls[0], index
                builder_rebinds = True
        if builder_call is None and first_call is not None:
            builder_call, builder_index = first_call
        builder_called = builder_call is not None
        if builder_called:
            for statement in tree.body:
                if isinstance(statement, ast.FunctionDef) and statement.name == "build_mappers":
                    builder_body = statement.body
                    break

        source_name = "__INT_TO_FLOAT_MAPPER"
        source_table = None
        if builder_call is not None:
            argument = None
            if builder_call.args:
                argument = builder_call.args[0]
            else:
                for keyword in builder_call.keywords:
                    if keyword.arg is not None:
                        argument = keyword.value
                        break
            if isinstance(argument, ast.Name):
                source_name = argument.id
            elif argument is not None:
                try:
                    literal = ast.literal_eval(argument)
                except Exception:
                    literal = None
                if isinstance(literal, dict):
                    source_table = literal

        def _source_before_the_builder(name):
            """The source table as the builder receives it: mutations in execution order, only up to the call."""
            current = None
            for node, _shadowed in _executed_nodes(tree.body):
                # Matched by identity, so two alike calls are told apart.
                if node is builder_call or (builder_call is None and _calls_the_builder(node)):
                    break
                if isinstance(node, (ast.Assign, ast.AnnAssign)):
                    if node.value is None:
                        continue
                    targets = [node.target] if isinstance(node, ast.AnnAssign) else node.targets
                    for target in targets:
                        if isinstance(target, ast.Name) and target.id == name:
                            try:
                                literal = ast.literal_eval(node.value)
                            except Exception:
                                continue
                            if isinstance(literal, dict):
                                current = dict(literal)
                        elif (
                            isinstance(target, ast.Subscript)
                            and isinstance(target.value, ast.Name)
                            and target.value.id == name
                            and current is not None
                        ):
                            try:
                                current[ast.literal_eval(target.slice)] = ast.literal_eval(
                                    node.value
                                )
                            except Exception:
                                continue
                elif isinstance(node, ast.Delete):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id == name:
                            # Empty, not None: unbound must not fall back.
                            current = {}
                        elif (
                            isinstance(target, ast.Subscript)
                            and isinstance(target.value, ast.Name)
                            and target.value.id == name
                            and current is not None
                        ):
                            try:
                                current.pop(ast.literal_eval(target.slice), None)
                            except Exception:
                                continue
                elif (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Attribute)
                    and node.func.attr == "update"
                    and isinstance(node.func.value, ast.Name)
                    and node.func.value.id == name
                    and current is not None
                    and len(node.args) == 1
                    and not node.keywords
                ):
                    try:
                        additions = ast.literal_eval(node.args[0])
                    except Exception:
                        continue
                    if isinstance(additions, dict):
                        current.update(additions)
            return current

        if source_table is None and builder_call is not None:
            source_table = _source_before_the_builder(source_name)
        if source_table is None:
            source_table = _binding_at(source_name, builder_index)

        # An empty base does not end the probe: row-only FP8 repos cannot be expressed in the source table.
        empty_base = not source_table
        tables = build_mappers(source_table or {})
        built = [dict(table) for table in tables]

        by_name = {
            "INT_TO_FLOAT_MAPPER": tables[0],
            "FLOAT_TO_INT_MAPPER": tables[1],
            "MAP_TO_UNSLOTH_16bit": tables[2],
            "FLOAT_TO_FP8_BLOCK_MAPPER": tables[3],
            "FLOAT_TO_FP8_ROW_MAPPER": tables[4],
        }

        # Only helper calls: the builder's own INT_TO_FLOAT_MAPPER = {} would be read as a clear below.
        builder_additions = [
            (node, shadowed)
            for node, shadowed in _executed_nodes(builder_body)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _MAPPER_HELPERS
        ]
        # In execution order, so a rebind after the call still applies; `rebuilt` marks where the build assigns exports.
        rebuilt = object()
        ordered = []
        for node, shadowed in _executed_nodes(tree.body):
            ordered.append((node, shadowed))
            if node is builder_call or (builder_call is None and _calls_the_builder(node)):
                if builder_rebinds:
                    ordered.append((rebuilt, frozenset()))
                ordered.extend(builder_additions)
                builder_additions = []
        ordered.extend(builder_additions)
        for node, shadowed in ordered:
            if node is rebuilt:
                for table, original in zip(tables, built):
                    table.clear()
                    table.update(original)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                if isinstance(node, ast.AnnAssign):
                    if node.value is None:
                        continue
                    targets = [node.target]
                else:
                    targets = node.targets
                for target in targets:
                    if isinstance(target, ast.Name):
                        # A whole-name assignment REPLACES the exported table.
                        table = by_name.get(target.id)
                        if table is None or target.id in shadowed:
                            continue
                        try:
                            replacement = ast.literal_eval(node.value)
                        except ValueError:
                            continue
                        if isinstance(replacement, dict):
                            if not replacement and not builder_called:
                                # Without build_mappers, X = {} is an initialiser that a module-scope loop fills, not a clear.
                                continue
                            table.clear()
                            table.update(replacement)
                        continue
                    if not isinstance(target, ast.Subscript):
                        continue
                    if not isinstance(target.value, ast.Name):
                        continue
                    if target.value.id in shadowed:
                        continue
                    table = by_name.get(target.value.id)
                    if table is None:
                        continue
                    try:
                        table[ast.literal_eval(target.slice)] = ast.literal_eval(node.value)
                    except ValueError:
                        continue
            elif isinstance(node, ast.Delete):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        table = by_name.get(target.id)
                        if table is not None and target.id not in shadowed:
                            table.clear()
                        continue
                    if not isinstance(target, ast.Subscript):
                        continue
                    if not isinstance(target.value, ast.Name):
                        continue
                    if target.value.id in shadowed:
                        continue
                    table = by_name.get(target.value.id)
                    if table is None:
                        continue
                    try:
                        table.pop(ast.literal_eval(target.slice), None)
                    except ValueError:
                        continue
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "update"
            ):
                if not isinstance(node.func.value, ast.Name):
                    continue
                if node.func.value.id in shadowed:
                    continue
                table = by_name.get(node.func.value.id)
                if table is None or len(node.args) != 1 or node.keywords:
                    continue
                try:
                    additions = ast.literal_eval(node.args[0])
                except ValueError:
                    continue
                if isinstance(additions, dict):
                    table.update(additions)
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                # Applies the installed helper, from literal arguments only.
                helper = _MAPPER_HELPERS.get(node.func.id)
                if helper is None:
                    continue
                supplied = dict(zip(("mapper", "key", "value"), node.args))
                for keyword in node.keywords:
                    if keyword.arg not in ("mapper", "key", "value"):
                        supplied = None
                        break
                    if keyword.arg in supplied:
                        supplied = None
                        break
                    supplied[keyword.arg] = keyword.value
                if supplied is None or set(supplied) != {"mapper", "key", "value"}:
                    continue
                destination = supplied["mapper"]
                key, value = supplied["key"], supplied["value"]
                if not isinstance(destination, ast.Name):
                    continue
                if destination.id in shadowed:
                    continue
                table = by_name.get(destination.id)
                if table is None:
                    continue
                try:
                    helper(table, ast.literal_eval(key), ast.literal_eval(value))
                except ValueError:
                    continue
            pass
        pass
        if empty_base and tables == build_mappers({}):
            return {}, {}, {}, {}, {}
        return tables
    except:
        return {}, {}, {}, {}, {}


def _resolve_with_mappers(
    model_name,
    load_in_4bit,
    load_in_fp8,
    int_to_float,
    float_to_int,
    map_to_unsloth_16bit,
    fp8_block = None,
    fp8_row = None,
):
    return __get_model_name(
        model_name = model_name,
        load_in_4bit = load_in_4bit,
        INT_TO_FLOAT_MAPPER = int_to_float,
        FLOAT_TO_INT_MAPPER = float_to_int,
        MAP_TO_UNSLOTH_16bit = map_to_unsloth_16bit,
        load_in_fp8 = load_in_fp8,
        FLOAT_TO_FP8_BLOCK_MAPPER = FLOAT_TO_FP8_BLOCK_MAPPER if fp8_block is None else fp8_block,
        FLOAT_TO_FP8_ROW_MAPPER = FLOAT_TO_FP8_ROW_MAPPER if fp8_row is None else fp8_row,
    )


def repos_loaded_instead(name):
    """Tables only: get_model_name probes the graphics card for FP8 and may import vLLM."""
    tables = (
        FLOAT_TO_INT_MAPPER,
        INT_TO_FLOAT_MAPPER,
        MAP_TO_UNSLOTH_16bit,
        FLOAT_TO_FP8_BLOCK_MAPPER,
        FLOAT_TO_FP8_ROW_MAPPER,
    )
    return [table[str(name).lower()] for table in tables if str(name).lower() in table]


def _prefer_legacy_lowercase_cache(
    repo_id,
    local_files_only = False,
    cache_dir = None,
    revision = None,
):
    # The mapper returned lowercased ids before #2506, so an offline cache may only hold that spelling.
    if not (local_files_only or _env_says_offline()) or not isinstance(repo_id, str):
        return repo_id
    legacy = repo_id.lower()
    if legacy == repo_id:
        return repo_id
    try:
        from huggingface_hub import try_to_load_from_cache

        if cache_dir is None:
            # transformers 4.x still honours TRANSFORMERS_CACHE, which can differ from HF_HUB_CACHE.
            from transformers.utils import hub as _tf_hub
            cache_dir = getattr(_tf_hub, "TRANSFORMERS_CACHE", None)

        def cached(repo, files):
            return any(
                isinstance(
                    try_to_load_from_cache(repo, f, cache_dir = cache_dir, revision = revision), str
                )
                for f in files
            )

        # A config-only canonical snapshot must not hide a legacy one that also has weights.
        weights = (
            "model.safetensors",
            "model.safetensors.index.json",
            "pytorch_model.bin",
            "pytorch_model.bin.index.json",
        )
        for files in (weights, ("config.json",)):
            if cached(repo_id, files) and cached(repo_id, ("config.json",)):
                return repo_id
            if cached(legacy, files) and cached(legacy, ("config.json",)):
                return legacy
    except Exception:
        pass
    return repo_id


_LOAD_PROBE_MEMO = contextvars.ContextVar("_unsloth_load_probe_memo", default = None)


class _LoadMemo(dict):
    owner = None
    runs_repo_code = False


def _load_memo():
    """None in a task or thread that copied the load's context, since it can outlive the load."""
    memo = _LOAD_PROBE_MEMO.get()
    if isinstance(memo, _LoadMemo) and memo.owner != _threading.get_ident():
        return None
    return memo


def _load_probe_memo_scope(fn):
    names = tuple(inspect.signature(fn).parameters)

    @functools.wraps(fn)
    def _wrapper(*args, **kwargs):
        if _load_memo() is not None:
            return fn(*args, **kwargs)
        memo = _LoadMemo()
        memo.owner = _threading.get_ident()
        memo.runs_repo_code = bool({**dict(zip(names, args)), **kwargs}.get("trust_remote_code"))
        scope = _LOAD_PROBE_MEMO.set(memo)
        try:
            return fn(*args, **kwargs)
        finally:
            _LOAD_PROBE_MEMO.reset(scope)
            memo.owner = None
            memo.clear()

    return _wrapper


# Failed fetches retry after a pause, not per load: a firewall would cost each load the timeout.
_NEW_MAPPER_TTL_S = 3600.0
_NEW_MAPPER_RETRY_S = 300.0
_NEW_MAPPER_CACHE = {"entry": None}  # (tables, fetched_at): one slot, never a torn pair


def _new_mapper_tables():
    memo = _LOAD_PROBE_MEMO.get()
    if memo is not None and "new_mapper" in memo:
        return tuple(dict(table) for table in memo["new_mapper"])
    entry = _NEW_MAPPER_CACHE["entry"]
    tables = None
    if entry is not None:
        cached, at = entry
        age = _time_monotonic() - at
        if 0 <= age < (_NEW_MAPPER_TTL_S if any(cached) else _NEW_MAPPER_RETRY_S):
            tables = tuple(dict(table) for table in cached)
    if tables is None:
        # No lock around the fetch: a fork during another thread's fetch must not leave the child waiting.
        tables = _get_new_mapper()
        _NEW_MAPPER_CACHE["entry"] = (tuple(dict(table) for table in tables), _time_monotonic())
    if memo is not None and any(tables):
        memo["new_mapper"] = tuple(dict(table) for table in tables)
    return tables


def _copy_error(error):
    try:
        clone = copy.copy(error)
    except Exception:
        return None
    if type(clone) is not type(error) or str(clone) != str(error):
        return None
    # copy.copy shares exception notes.
    notes = getattr(error, "__notes__", None)
    if isinstance(notes, list):
        clone.__notes__ = list(notes)
    clone.__cause__ = error.__cause__
    clone.__context__ = error.__context__
    clone.__suppress_context__ = error.__suppress_context__
    clone.__traceback__ = None
    return clone


try:
    # transformers >= 5.18: each from_pretrained sends a repo_info request to resolve its revision.
    from transformers.utils.hub import resolve_revision as _hub_resolve_revision
    from huggingface_hub import ResolvedRevision as _ResolvedRevision
except ImportError:
    _hub_resolve_revision = None
    _ResolvedRevision = None


def _cached_ref(model_name, revision, cache_dir):
    from huggingface_hub import constants
    from huggingface_hub.file_download import repo_folder_name
    from transformers.utils import hub

    folders = {cache_dir}
    if cache_dir is None:
        # transformers 4 may read another folder (TRANSFORMERS_CACHE) than the download step.
        folders = {
            constants.HF_HUB_CACHE,
            getattr(hub, "TRANSFORMERS_CACHE", constants.HF_HUB_CACHE),
        }
    commits = set()
    for folder in folders:
        repo = repo_folder_name(repo_id = model_name, repo_type = "model")
        ref = os.path.join(os.path.expanduser(folder), repo, "refs", revision or "main")
        with open(ref, encoding = "utf-8") as file:
            commits.add(file.read().strip())
    return commits.pop() if len(commits) == 1 else None


def _older_resolved_revision(memo, model_name, revision, token, local_files_only, cache_dir):
    """transformers < 5.18: the Hub's commit once cached; until then a branch read writes refs/ for offline loads."""
    if (
        local_files_only
        or _env_says_offline()
        or not isinstance(model_name, str)
        or not model_name
        or _pinned_commit(revision) is not None
        or os.path.exists(model_name)
    ):
        return revision
    try:
        commit = _pinned_commit(_cached_ref(model_name, revision, cache_dir))
        unanswered = ("no_model_info", model_name, revision, token)
        if commit is None or unanswered in memo:
            return revision
        from huggingface_hub import HfApi, constants

        api = HfApi()
    except Exception:
        return revision
    try:
        ask = functools.partial(api.model_info, timeout = constants.HF_HUB_ETAG_TIMEOUT)
        info = _load_model_info(model_name, revision, token, api = api, ask = ask)
        if info.sha != commit:
            return revision
        files = [sibling.rfilename for sibling in info.siblings or ()]
    except Exception as error:
        memo[unanswered] = True
        if getattr(getattr(error, "response", None), "status_code", None) in (401, 403, 404):
            memo[("refused", *_model_info_key(api, model_name, revision, token))] = _copy_error(
                error
            )
        return revision
    whole = 0 < len(files) < _LISTING_TRUST_LIMIT
    # transformers warns about new repo code only without a revision, and converts .bin weights only on "main".
    if revision is None:
        has_code = not whole or any(name.endswith(".py") for name in files)
        return revision if memo.runs_repo_code and has_code else commit
    has_safetensors = whole and any(name.endswith(".safetensors") for name in files)
    return revision if revision == "main" and not has_safetensors else commit


def _resolved_revision(
    model_name,
    revision,
    token = None,
    local_files_only = False,
    cache_dir = None,
):
    """Only for transformers `revision =` args: a ResolvedRevision equals "main", not None."""
    memo = _load_memo()
    if memo is not None and _hub_resolve_revision is None:
        return _older_resolved_revision(
            memo, model_name, revision, token, local_files_only, cache_dir
        )
    if (
        memo is None
        or not isinstance(model_name, str)
        or not model_name
        or isinstance(revision, _ResolvedRevision)
        or os.path.exists(model_name)
    ):
        return revision
    try:
        key = (
            "resolved_revision",
            model_name,
            revision,
            token,
            bool(local_files_only),
            _env_says_offline(),
            None if cache_dir is None else os.fspath(cache_dir),
        )
        hash(key)
    except TypeError:
        return revision
    if key not in memo:
        try:
            resolved = _hub_resolve_revision(
                model_name,
                revision,
                token = token,
                local_files_only = bool(local_files_only),
                cache_dir = cache_dir,
            )
        except Exception:
            resolved = revision
        memo[key] = resolved if isinstance(resolved, _ResolvedRevision) else revision
    return memo[key]


def _confirmed_revision(
    model_name,
    revision,
    token = None,
    local_files_only = False,
    cache_dir = None,
):
    """Falls back to `revision` if this load's model_info does not confirm the commit; offline loads do not check."""
    resolved = _resolved_revision(model_name, revision, token, local_files_only, cache_dir)
    commit = _pinned_commit(resolved)
    if commit is None or commit == revision or local_files_only or _env_says_offline():
        return resolved
    try:
        from huggingface_hub import HfApi
        info = _load_memo().get(_model_info_key(HfApi(), model_name, revision, token))
    except Exception:
        return revision
    return resolved if getattr(info, "sha", None) == commit else revision


_COMMIT_HASH_RE = re.compile(r"[0-9a-f]{40}")


def _cached_missing_adapter_error(
    model_name,
    model_config,
    revision,
    token = None,
    local_files_only = False,
):
    """PeftConfig's error without a Hub HEAD if the cache records no adapter_config.json at this commit, else None."""
    if (
        model_config is None
        or local_files_only
        or not isinstance(model_name, str)
        or not model_name
        or _env_says_offline()
        or os.path.exists(model_name)
    ):
        return None
    try:
        # transformers < 5.18 stamps _commit_hash on the config.
        resolved = _resolved_revision(model_name, revision, token, local_files_only)
        commit = _pinned_commit(resolved) or getattr(model_config, "_commit_hash", None)
        from peft.utils import CONFIG_NAME

        if not _cached_as_missing(model_name, CONFIG_NAME, commit):
            return None
    except Exception:
        return None
    return ValueError(f"Can't find '{CONFIG_NAME}' at '{model_name}'")


def _pinned_commit(revision):
    if _ResolvedRevision is not None and isinstance(revision, _ResolvedRevision):
        return revision.resolved
    if isinstance(revision, str) and _COMMIT_HASH_RE.fullmatch(revision):
        return revision
    return None


def _probed_adapter_commit(
    adapter_name,
    revision,
    token = None,
    local_files_only = False,
    cache_dir = None,
):
    """The commit this load looked up for the adapter; `revision` if the Hub did not answer."""
    if (
        local_files_only
        or not isinstance(adapter_name, str)
        or _env_says_offline()
        or os.path.exists(adapter_name)
    ):
        return revision
    if _hub_resolve_revision is not None:
        # Also records the ref in the caller's cache_dir, which a later offline load follows.
        return (
            _pinned_commit(_confirmed_revision(adapter_name, revision, token, cache_dir = cache_dir))
            or revision
        )
    if cache_dir is not None:
        return revision
    try:
        # transformers < 5.18: the PeftConfig probe has just cached what the ref points to, if the Hub answered.
        from huggingface_hub import try_to_load_from_cache

        path = try_to_load_from_cache(adapter_name, "adapter_config.json", revision = revision)
        commit = _pinned_commit(os.path.basename(os.path.dirname(path)))
        return commit if commit == _load_model_info(adapter_name, revision, token).sha else revision
    except Exception:
        return revision


def _cached_as_missing(
    repo_id,
    filename,
    revision,
    cache_dir = None,
):
    """True if the cache records a 404 for the file at this full commit hash; any other ref may gain the file."""
    commit = _pinned_commit(revision)
    if commit is None:
        return False
    try:
        from huggingface_hub import try_to_load_from_cache, _CACHED_NO_EXIST
        found = try_to_load_from_cache(repo_id, filename, revision = commit, cache_dir = cache_dir)
    except Exception:
        return False
    return found is _CACHED_NO_EXIST


# model_info may cut a longer file list.
_LISTING_TRUST_LIMIT = 1000


def _model_info_key(api, repo_id, revision, token):
    from huggingface_hub import constants, get_token

    token = getattr(api, "token", None) if token is None else token
    if token is True or (token is None and not constants.HF_HUB_DISABLE_IMPLICIT_TOKEN):
        token = get_token()
    return (
        "model_info",
        api.endpoint,
        repo_id,
        token,
        _pinned_commit(revision) or revision or "main",
    )


def _load_model_info(
    repo_id,
    revision = None,
    token = None,
    api = None,
    ask = None,
):
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    ask = ask or api.model_info
    memo = _load_memo()
    if memo is None or _env_says_offline():
        return ask(repo_id, revision = revision, token = token)
    key = _model_info_key(api, repo_id, revision, token)
    if key in memo:
        return memo[key]
    refused = memo.get(("refused", *key))
    if refused is not None:
        raise _copy_error(refused)
    info = ask(repo_id, revision = revision, token = token)
    sha, commit = getattr(info, "sha", None), _pinned_commit(revision)
    # huggingface_hub asks for a ResolvedRevision by its branch, which may have moved on.
    if commit is None or commit == sha:
        memo[key] = info
    if isinstance(sha, str):
        memo.setdefault((*key[:-1], sha), info)
    return info


def _load_repo_files(
    repo_id,
    revision = None,
    token = None,
    api = None,
):
    memo = _load_memo()
    if memo is None or _env_says_offline():
        return None
    if api is None:
        from huggingface_hub import HfApi
        api = HfApi()
    info = memo.get(_model_info_key(api, repo_id, revision, token))
    siblings = getattr(info, "siblings", None)
    if not siblings or len(siblings) >= _LISTING_TRUST_LIMIT:
        return None
    return [sibling.rfilename for sibling in siblings]


def _lacks_more_chat_templates(
    repo_id,
    path_in_repo,
    options,
    api = None,
):
    if path_in_repo != "additional_chat_templates" or options.get("repo_type") not in (
        None,
        "model",
    ):
        return False
    files = _load_repo_files(repo_id, options.get("revision"), options.get("token"), api = api)
    return files is not None and not any(f.startswith(path_in_repo) for f in files)


def _share_older_transformers_answers():
    """transformers < 5.18 sends some or all requests of a load through these functions, not its shared object."""
    try:
        import huggingface_hub
        from huggingface_hub.utils import EntryNotFoundError
        from transformers import tokenization_utils_base
        from transformers.utils import hub
    except Exception:
        return

    def known_info(repo_id, **options):
        if set(options) <= {"revision", "token"}:
            api = huggingface_hub.HfApi()
            return _load_memo().get(
                _model_info_key(api, repo_id, options.get("revision"), options.get("token"))
            )

    def known_files(repo_id, **options):
        if set(options) <= {"revision", "token"}:
            return _load_repo_files(repo_id, **options)

    def known_tree(
        repo_id,
        path_in_repo = None,
        **options,
    ):
        return iter(()) if _lacks_more_chat_templates(repo_id, path_in_repo, options) else None

    def known_missing(
        repo_id,
        filename,
        *,
        subfolder = None,
        cache_dir = None,
        **options,
    ):
        if options.get("force_download") or options.get("repo_type") not in (None, "model"):
            return None
        path = f"{subfolder}/{filename}" if subfolder else filename
        if _cached_as_missing(repo_id, path, options.get("revision"), cache_dir):
            raise EntryNotFoundError(f"{path} is not in {repo_id} at {options['revision']}")

    def share(module, name, known):
        ask = getattr(module, name, None)
        if ask is None or getattr(ask, "_unsloth_one_listing", False):
            return

        @functools.wraps(ask)
        def shared(*args, **options):
            if _load_memo() is not None and not _env_says_offline():
                try:
                    answer = known(*args, **options)
                except EntryNotFoundError:
                    raise
                except Exception:
                    answer = None
                if answer is not None:
                    return answer
            return ask(*args, **options)

        shared._unsloth_one_listing = True
        setattr(module, name, shared)

    # The tokenizer's tag lookup imports model_info from huggingface_hub at each call.
    share(huggingface_hub, "model_info", known_info)
    share(tokenization_utils_base, "list_repo_files", known_files)
    share(hub, "list_repo_tree", known_tree)
    share(hub, "hf_hub_download", known_missing)


def _share_transformers_model_info():
    if _hub_resolve_revision is None:
        _share_older_transformers_answers()
    try:
        from transformers.utils import hub
        api = hub.hf_api()
    except Exception:
        return
    stock = type(api)
    if getattr(stock, "_unsloth_one_listing", False):
        return

    def shareable(options, *known):
        return _load_memo() is not None and not any(
            value not in (None, False) for name, value in options.items() if name not in known
        )

    class LoadHfApi(stock):
        _unsloth_one_listing = True

        def model_info(self, repo_id, *args, **options):
            ask = super().model_info
            if args or not shareable(options, "revision", "token"):
                return ask(repo_id, *args, **options)
            where = options.get("revision"), options.get("token")
            return _load_model_info(repo_id, *where, api = self, ask = ask)

        def list_repo_files(self, repo_id, *args, **options):
            if not args and shareable(options, "revision", "token", "repo_type"):
                if options.get("repo_type") in (None, "model"):
                    where = options.get("revision"), options.get("token")
                    files = _load_repo_files(repo_id, *where, api = self)
                    if files is not None:
                        return files
            return super().list_repo_files(repo_id, *args, **options)

        def list_repo_tree(
            self,
            repo_id,
            path_in_repo = None,
            *args,
            **options,
        ):
            if not args and _lacks_more_chat_templates(repo_id, path_in_repo, options, api = self):
                return iter(())
            return super().list_repo_tree(repo_id, path_in_repo, *args, **options)

        def __reduce_ex__(self, protocol):
            # A pickle or a copy is a plain one. Protocol 1: from 2 on pickle checks that the class is this one.
            plain = object.__new__(stock)
            plain.__dict__.update(self.__dict__)
            return plain.__reduce_ex__(1)

    for name in ("__module__", "__name__", "__qualname__"):
        setattr(LoadHfApi, name, getattr(stock, name))
    try:
        api.__class__ = LoadHfApi
    except TypeError:
        pass  # a caller's own object that cannot take it


_share_transformers_model_info()


_TOKEN_FROM_KWARGS = object()


def _kwargs_with_resolved_revision(
    model_name,
    kwargs,
    token = _TOKEN_FROM_KWARGS,
    resolve = _resolved_revision,
):
    revision = kwargs.get("revision")
    resolved = resolve(
        model_name,
        revision,
        token = kwargs.get("token") if token is _TOKEN_FROM_KWARGS else token,
        local_files_only = kwargs.get("local_files_only", False),
        cache_dir = kwargs.get("cache_dir"),
    )
    if resolved is revision:
        return kwargs
    return {**kwargs, "revision": resolved}


def _memo_config_probe(loader, model_name, **kwargs):
    memo = _load_memo()
    # Module from the owning class, not the loader: import_fixes wraps AutoConfig.from_pretrained.
    owner = getattr(loader, "__self__", loader)
    module = getattr(owner, "__module__", None) or ""
    pin = module.startswith(("transformers.", "peft."))
    # transformers falls back to the disk cache by itself; PEFT would only say that the file is missing.
    resolve = _confirmed_revision if module.startswith("peft.") else _resolved_revision
    if memo is None or kwargs.get("trust_remote_code") or not isinstance(model_name, str):
        return loader(
            model_name,
            **(
                _kwargs_with_resolved_revision(model_name, kwargs, resolve = resolve)
                if pin
                else kwargs
            ),
        )
    if kwargs.get("cache_dir", 0) is None:
        kwargs.pop("cache_dir")
    try:
        key = (loader, model_name, tuple(sorted(kwargs.items())), _env_says_offline())
        hash(key)
    except TypeError:
        return loader(model_name, **kwargs)
    hit = memo.get(key)
    if hit is not None:
        result, error = hit
        if error is not None:
            raise _copy_error(error)
        return copy.deepcopy(result)
    try:
        result = loader(
            model_name,
            **(
                _kwargs_with_resolved_revision(model_name, kwargs, resolve = resolve)
                if pin
                else kwargs
            ),
        )
    except ImportError:
        raise
    except Exception as error:
        if not _is_offline_related_error(error):
            stored = _copy_error(error)
            if stored is not None and _copy_error(stored) is not None:
                memo[key] = (None, stored)
        raise
    try:
        memo[key] = (copy.deepcopy(result), None)
    except Exception:
        pass
    return result


def get_model_name(
    model_name,
    load_in_4bit = True,
    load_in_fp8 = False,
    token = None,
    trust_remote_code = False,
    local_files_only = False,
    cache_dir = None,
    revision = None,
    quantization_config = None,
):
    assert load_in_fp8 in (True, False, "block")
    new_model_name = _resolve_with_mappers(
        model_name = model_name,
        load_in_4bit = load_in_4bit,
        load_in_fp8 = load_in_fp8,
        int_to_float = INT_TO_FLOAT_MAPPER,
        float_to_int = FLOAT_TO_INT_MAPPER,
        map_to_unsloth_16bit = MAP_TO_UNSLOTH_16bit,
    )
    if (
        new_model_name is not None
        and type(new_model_name) is str
        and new_model_name.lower() in BAD_MAPPINGS
    ):
        new_model_name = BAD_MAPPINGS[new_model_name.lower()]
    elif new_model_name is None and model_name.lower() in BAD_MAPPINGS:
        # Some bad names are mapper keys, not values, so the resolver returns None and the remap above is skipped.
        new_model_name = BAD_MAPPINGS[model_name.lower()]
    _note_16bit_redirect(model_name, new_model_name, load_in_4bit)

    if (
        load_in_fp8 != False
        and type(new_model_name) is str
        and new_model_name.lower() != str(model_name).lower()
        and (
            os.path.isdir(model_name)
            or (
                (local_files_only or _env_says_offline())
                and _complete_in_cache(model_name, cache_dir, revision)
                and not _complete_in_cache(new_model_name, cache_dir)
            )
        )
    ):
        # A local folder of that name, or an offline machine that holds only the 16bit repo: convert those weights.
        new_model_name = str(model_name)

    if (
        load_in_4bit
        and type(new_model_name) is str
        and new_model_name.lower() in _BARE_4BIT_EXPERT_REPOS
        and new_model_name.lower() != str(model_name).lower()
        and (
            not _zoo_sets_bare_4bit_compute_dtype()
            or (
                (local_files_only or _env_says_offline())
                and not _complete_in_cache(new_model_name, cache_dir)
            )
        )
    ):
        # Quantize the requested checkpoint on load; not None, so the fetched mapper is not probed.
        new_model_name = str(model_name)

    if (
        new_model_name is None
        and model_name.count("/") == 1
        and model_name[0].isalnum()
        and not _env_says_offline()
    ):
        (
            NEW_INT_TO_FLOAT_MAPPER,
            NEW_FLOAT_TO_INT_MAPPER,
            NEW_MAP_TO_UNSLOTH_16bit,
            NEW_FP8_BLOCK_MAPPER,
            NEW_FP8_ROW_MAPPER,
        ) = _new_mapper_tables()
        upgraded_model_name = _resolve_with_mappers(
            model_name = model_name,
            load_in_4bit = load_in_4bit,
            load_in_fp8 = load_in_fp8,
            int_to_float = NEW_INT_TO_FLOAT_MAPPER,
            float_to_int = NEW_FLOAT_TO_INT_MAPPER,
            map_to_unsloth_16bit = NEW_MAP_TO_UNSLOTH_16bit,
            # The fetched fp8 tables too, or a new fp8 repo would skip the upgrade message.
            fp8_block = NEW_FP8_BLOCK_MAPPER,
            fp8_row = NEW_FP8_ROW_MAPPER,
        )
        if upgraded_model_name is not None:
            raise NotImplementedError(
                f"Unsloth: {model_name} is not supported in your current Unsloth version! Please update Unsloth via:\n\n"
                "pip uninstall unsloth unsloth_zoo -y\n"
                'pip install --upgrade --no-cache-dir "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"\n'
                'pip install --upgrade --no-cache-dir "git+https://github.com/unslothai/unsloth-zoo.git"\n'
            )

    if (
        quantization_config is not None
        and load_in_4bit
        and load_in_fp8 == False
        and type(new_model_name) is str
        and new_model_name.lower() != str(model_name).lower()
        and new_model_name.lower().endswith("bnb-4bit")
    ):
        # Transformers keeps a pre-quantized repo's saved config over the caller's, so take the 16bit lookup.
        unquantized = _resolve_with_mappers(
            model_name = model_name,
            load_in_4bit = False,
            load_in_fp8 = False,
            int_to_float = INT_TO_FLOAT_MAPPER,
            float_to_int = FLOAT_TO_INT_MAPPER,
            map_to_unsloth_16bit = MAP_TO_UNSLOTH_16bit,
        )
        if type(unquantized) is str and unquantized.lower() in BAD_MAPPINGS:
            unquantized = BAD_MAPPINGS[unquantized.lower()]
        unquantized = str(model_name) if type(unquantized) is not str else unquantized
        # FP8 / bnb checkpoints ignore the config too, and offline the 16bit repo may be missing: keep the 4bit remap.
        if not (
            unquantized.lower().endswith("bnb-4bit")
            or "fp8" in unquantized.lower()
            or (
                (local_files_only or _env_says_offline())
                and not _complete_in_cache(unquantized, cache_dir)
            )
        ):
            print(
                f"Unsloth: Loading `{unquantized}` and quantizing it with your `quantization_config`, "
                f"since the pre-quantized `{new_model_name}` would override it with its own."
            )
            new_model_name = unquantized

    if new_model_name is None:
        new_model_name = model_name
    else:
        # Check the legacy lowercase cache even if the name equals the input; a real remap drops the revision.
        same_repo = new_model_name.lower() == str(model_name).lower()
        new_model_name = _prefer_legacy_lowercase_cache(
            new_model_name, local_files_only, cache_dir, revision if same_repo else None
        )

    return new_model_name


def hub_cache_snapshot_repo(path):
    """(repo id, revision) when `path` is a Hugging Face hub cache snapshot folder, else None."""
    if not isinstance(path, (str, os.PathLike)):
        return None
    parts = re.split(r"[\\/]+", os.path.abspath(os.fspath(path)).rstrip("\\/"))
    if (
        len(parts) < 3
        or parts[-2] != "snapshots"
        or not parts[-3].startswith("models--")
        or not parts[-1]
    ):
        return None
    # The Hub forbids "--" inside a namespace or name, so it only ever stands for the "/".
    names = parts[-3][len("models--") :].split("--")
    if not 1 <= len(names) <= 2 or not all(names):
        return None
    return "/".join(names), parts[-1]


def checkpoint_folder_quant_method(folder):
    import json

    path = os.path.join(folder, "config.json")
    try:
        with open(path, encoding = "utf-8") as f:
            config = json.load(f)
    except (OSError, ValueError):
        return ""
    if not isinstance(config, dict):
        return ""
    for cfg in (config, config.get("text_config") or {}):
        quant = cfg.get("quantization_config") if isinstance(cfg, dict) else None
        if isinstance(quant, dict) and quant.get("quant_method"):
            return str(quant["quant_method"]).lower()
    return ""


_PREQUANTIZED_SUFFIX = re.compile(r"-(?:unsloth-(?:dynamic-)?)?bnb-4bit$", re.IGNORECASE)
_TEXT_NORM = re.compile(r"(?:^|\.)(?:\w*norm\w*|ln_f)\.weight$")
_NOT_TEXT_NORM = re.compile(r"(?:^|\.)(?:layers|blocks|h|mtp)\.|vision|visual|audio|projector")


_LAYER_WEIGHT = re.compile(r"(?:^|\.)((?:layers|blocks|h)\.(\d+)\..*?(\w+)\.weight)$")
# Qwen4's 4-bit repo holds its n-gram embedding tables in FP8.
_NOT_COMPARED = re.compile(r"embedding|vision|visual|audio|projector|(?:^|\.)mtp\.")
# fmt: off
_NF4_VALUES = (
    -1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
    -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
    0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941, 0.7229568362236023, 1.0,
)
# fmt: on


def _nf4_codes(weight):
    """The packed codes bitsandbytes stores for a flat `weight` of whole 64-value blocks."""
    levels = torch.tensor(_NF4_VALUES)
    blocks = weight.view(-1, 64)
    scale = blocks.abs().amax(1, keepdim = True)
    blocks = blocks / scale.where(scale > 0, torch.ones_like(scale))
    codes = torch.bucketize(blocks, (levels[1:] + levels[:-1]) / 2).view(-1, 2)
    return (codes[:, 0] * 16 + codes[:, 1]).to(torch.uint8)


class _CheckpointSlices:
    """Slices of the tensors of a local folder or a Hub repo, by byte range: no shard is downloaded."""

    def __init__(self, source):
        from huggingface_hub.utils import EntryNotFoundError

        self.source, self.local, self.files = source, os.path.isdir(source), {}
        self.config = self._json("config.json")
        try:
            self.files_of = self._json("model.safetensors.index.json")["weight_map"]
        except (EntryNotFoundError, FileNotFoundError):
            header = self._file("model.safetensors")[2]
            self.files_of = {k: "model.safetensors" for k in header if k != "__metadata__"}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        for f, _, _ in self.files.values():
            f.close()

    def _json(self, filename):
        from huggingface_hub import hf_hub_download
        path = (
            os.path.join(self.source, filename)
            if self.local
            else hf_hub_download(self.source, filename)
        )
        with open(path, "r", encoding = "utf-8") as f:
            return json.load(f)

    def _file(self, filename):
        from huggingface_hub import HfFileSystem, try_to_load_from_cache
        if filename not in self.files:
            path = (
                os.path.join(self.source, filename)
                if self.local
                else try_to_load_from_cache(self.source, filename)
            )
            if isinstance(path, str):
                f = open(path, "rb")
            else:
                f = HfFileSystem().open(f"{self.source}/{filename}", "rb", block_size = 2**20)
            size = int.from_bytes(f.read(8), "little")
            self.files[filename] = f, 8 + size, json.loads(f.read(size))
        return self.files[filename]

    def read(
        self,
        key,
        values = None,
    ):
        f, base, header = self._file(self.files_of[key])
        info = header[key]
        from .bnb_sharded_load import _SAFETENSORS_DTYPES

        dtype = _SAFETENSORS_DTYPES[info["dtype"]]
        start, end = info["data_offsets"]
        if values is not None:
            end = min(end, start + values * dtype.itemsize)
        f.seek(base + start)
        tensor = torch.frombuffer(bytearray(f.read(end - start)), dtype = dtype)
        return tensor.float() if dtype.is_floating_point else tensor

    def text_norm(self):
        return self.read(
            min(k for k in self.files_of if _TEXT_NORM.search(k) and not _NOT_TEXT_NORM.search(k))
        )

    def layer_weights(self):
        """{name from the layer on, which every transformers version shares: (layer, module, key)}"""
        found = ((_LAYER_WEIGHT.search(k), k) for k in self.files_of if not _NOT_COMPARED.search(k))
        return {m[1]: (int(m[2]), m[3], k) for m, k in found if m}


def _same_layer_weights(quantized, original):
    """A merged LoRA leaves every norm alone, so also compare the start of one weight per kind of layer module."""
    ours, theirs = quantized.layer_weights(), original.layer_weights()
    compared = set()
    for name in sorted(ours.keys() & theirs.keys(), key = lambda name: (ours[name][0], name)):
        _, module, key = ours[name]
        if module in compared:
            continue
        compared.add(module)
        weight = original.read(theirs[name][2], 2**16)
        if f"{key}.quant_state.bitsandbytes__nf4" in quantized.files_of:
            weight = _nf4_codes(weight[: len(weight) // 64 * 64])
        if not torch.equal(quantized.read(key, len(weight)), weight):
            return False
    return bool(compared)


@functools.lru_cache(maxsize = 32)
def _quantized_from(source, original):
    """Compares weights, since a same-named original repo can hold newer weights than `source` was made from."""
    with _CheckpointSlices(source) as ours, _CheckpointSlices(original) as theirs:
        methods = [
            (c.config.get("quantization_config") or {}).get("quant_method") for c in (ours, theirs)
        ]
        if methods[0] != "bitsandbytes" or methods[1] not in (None, "mxfp4"):
            return False
        if ours.config.get("model_type") != theirs.config.get("model_type"):
            return False
        return torch.equal(ours.text_norm(), theirs.text_norm()) and _same_layer_weights(
            ours, theirs
        )


_16BIT_ORIGINALS = {
    "danielhanchen/qwen4-35b-a3b-unsloth-bnb-4bit-fp8ngram": "unsloth/Qwen4-35B-A3B",
    "danielhanchen/qwen4-35b-a3b-unsloth-bnb-4bit": "unsloth/Qwen4-35B-A3B",
}


def get_16bit_model_name(model_name, snapshot = None):
    """Hub id of the 16-bit weights, else the name; `snapshot` is the folder in use, verified in place of the repo."""
    name = get_model_name(model_name, load_in_4bit = False)
    if not isinstance(name, str) or os.path.isdir(name):
        return name
    original = _16BIT_ORIGINALS.get(name.lower())
    if original is None:
        if not name.lower().startswith("unsloth/"):
            return name
        original = _PREQUANTIZED_SUFFIX.sub("", name)
    if original == name:
        return name
    try:
        return original if _quantized_from(snapshot or name, original) else name
    except Exception:
        return name


def prequantized_snapshot_original(path):
    """Hub id of the 16-bit original of a cached bnb hub snapshot, else None; other folders are not provably the repo's."""
    if not os.path.isdir(str(path)):
        return None
    snapshot = hub_cache_snapshot_repo(path)
    if snapshot is None or checkpoint_folder_quant_method(path) != "bitsandbytes":
        return None
    original = get_16bit_model_name(snapshot[0], snapshot = str(path))
    if not isinstance(original, str) or original.lower() == snapshot[0].lower():
        return None
    return original


def _refuse_unless_private(path, what):
    import stat

    if not hasattr(os, "getuid"):
        return
    info = os.lstat(path)
    if stat.S_ISLNK(info.st_mode) or info.st_uid != os.getuid():
        raise RuntimeError(
            f"Unsloth: refusing {what} that is a symlink or owned by another user: {path}"
        )
    if stat.S_IMODE(info.st_mode) & 0o022:
        raise RuntimeError(
            f"Unsloth: refusing a group- or world-writable {what} "
            f"(mode {stat.S_IMODE(info.st_mode):04o}): {path}"
        )


def _private_fp8_cache_dir():
    """Per-user 0700 root: in a shared /tmp another account could pre-create an artifact that we would load."""
    directory = _fp8_copies.cache_path()
    os.makedirs(directory, mode = 0o700, exist_ok = True)
    if hasattr(os, "getuid"):
        info = os.lstat(directory)
        # exist_ok does not apply mode, so tighten one of ours; anyone else's is refused below.
        if not os.path.islink(directory) and info.st_uid == os.getuid() and info.st_mode & 0o077:
            try:
                os.chmod(directory, 0o700)
            except OSError:
                pass
    _refuse_unless_private(directory, "an fp8 cache directory")
    return directory


def _fp8_meta_model(auto_model, config, model_name, trust_remote_code, **hub_kwargs):
    """The model without weights, or None for remote code that cannot be resolved (from_pretrained reports why)."""
    from ._meta_init import init_empty_weights_no_alloc
    from ._utils import resolve_remote_code_model_class

    # from_config cannot take a token or revision for remote code.
    is_remote, remote_class = resolve_remote_code_model_class(
        auto_model, config, model_name, trust_remote_code, **hub_kwargs
    )
    if is_remote and remote_class is None:
        return None
    with init_empty_weights_no_alloc():
        return (
            remote_class._from_config(config)
            if is_remote
            else auto_model.from_config(config, trust_remote_code = trust_remote_code)
        )


def _kept_in_fp32(model):
    """A test for the names of weights that Transformers keeps in float32 in a bf16 model."""
    names = list(getattr(model, "_keep_in_fp32_modules_strict", None) or ())
    if not names:
        return lambda name: False
    try:
        from transformers.core_model_loading import build_glob_alternation
    except ImportError:  # Transformers 4 matches whole parts of a name only
        return re.compile("|".join(rf"(?:^|\.){name}(?:$|\.)" for name in names)).search
    return build_glob_alternation(names)[0].search


def _fp8_auto_model(config, trust_remote_code):
    """The picture class, unless only the text class knows the model although its config has a vision part."""
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText

    auto_map = (trust_remote_code and getattr(config, "auto_map", None)) or {}
    pictures, text = (
        type(config) in auto._model_mapping or auto.__name__ in auto_map
        for auto in (AutoModelForImageTextToText, AutoModelForCausalLM)
    )
    return AutoModelForCausalLM if text and not pictures else AutoModelForImageTextToText


def _fp8_block_skips(
    auto_model,
    config,
    model_name,
    trust_remote_code,
    *,
    block = True,
    classifier = False,
    **hub_kwargs,
):
    """Modules not quantized: a classifier's whole head, layers the model keeps in float32 (torchao's row mode refuses
    them); in block FP8 also widths torchao cannot take. Or None."""
    try:
        from transformers.quantizers.base import get_keys_to_not_convert
    except ImportError:
        from transformers.integrations import get_keys_to_not_convert

    model = _fp8_meta_model(auto_model, config, model_name, trust_remote_code, **hub_kwargs)
    if model is None:
        return None
    outside = _outside_backbone(model) if classifier else lambda name: False
    in_fp32 = _kept_in_fp32(model)
    odd = [
        name
        for name, module in model.named_modules()
        if isinstance(module, torch.nn.Linear)
        and (
            outside(name)
            or in_fp32(f"{name}.weight")
            or (block and any(size % 128 for size in module.weight.shape))
        )
    ]
    return sorted({*odd, *get_keys_to_not_convert(model)}) if odd else None


def _one_real_cuda_card():
    try:
        return (
            DEVICE_TYPE_TORCH == "cuda"
            and torch.cuda.device_count() == 1
            and torch.cuda.mem_get_info()[1] > 0
            and torch.zeros(1, device = "cuda").is_cuda
        )
    except Exception:
        return False


def _fp8_convert_in_host_ram(device_map, *model_args, **hub_kwargs):
    """Card to convert on when the cards cannot hold the 16-bit model, else None (saving copies weights once more)."""
    from ._utils import block_swap_takes_torchao

    if DEVICE_TYPE_TORCH != "cuda" or not torch.cuda.is_available():
        return None
    if not block_swap_takes_torchao():
        return None
    if isinstance(device_map, dict):
        cards = [device_map[""]]
    else:
        cards = range(torch.cuda.device_count())
    try:
        model = _fp8_meta_model(*model_args, **hub_kwargs)
        if model is None:
            return None
        need = sum(2 * p.numel() for p in model.parameters())
    except Exception:
        return None  # from_pretrained reports what is wrong with the model
    from ._uma_safetensors import cuda_mem_get_info

    free = {card: cuda_mem_get_info(card)[0] for card in cards}
    if sum(free.values()) >= 1.15 * need:
        return None
    return max(free, key = free.get)


def _fp8_copy_incomplete(folder):
    """An incomplete copy would fail on every later load."""
    try:
        files = set(os.listdir(folder))
    except OSError:
        return False  # no copy yet
    if "config.json" not in files:
        return True
    for name in ("model.safetensors", "pytorch_model.bin"):
        if name in files:
            return False
        if name + ".index.json" in files:
            try:
                with open(os.path.join(folder, name + ".index.json"), encoding = "utf-8") as f:
                    return not files.issuperset(json.load(f)["weight_map"].values())
            except (OSError, ValueError):
                return True  # another rank is removing the same incomplete copy, or the index is cut off
    return True


def _experts_split_in_host_ram(model, free = None):
    """Moves the stacks to host RAM if the card lacks room for split copies. Call before save: a state dict is ignored."""
    # Renames alone (Granite MoE), or none of this (Transformers 4), split nothing.
    conversions = getattr(model, "_weight_conversions", None) or ()
    if not any(getattr(x, "operations", None) for x in conversions):
        return False
    stacks = [
        p
        for p in model.parameters()
        if type(p) is torch.nn.Parameter and p.dim() == 3 and p.device.type != "meta"
    ]
    if not stacks:
        return False
    if free is None:
        cards = {p.device for p in stacks if p.device.type == "cuda"}
        if not cards:
            return False
        from ._uma_safetensors import cuda_mem_get_info

        free = min(
            cuda_mem_get_info(card)[0]
            + torch.cuda.memory_reserved(card)
            - torch.cuda.memory_allocated(card)
            for card in cards
        )
    if free >= 1.1 * sum(p.nbytes for p in stacks):
        return False
    for p in stacks:
        p.data = p.detach().to("cpu", copy = True)
    return True


_TOKENIZER_FILES = (
    "tokenizer*",
    "*.model",
    "*.tiktoken",
    "vocab*",
    "merges.txt",
    "special_tokens_map.json",
    "added_tokens.json",
    "*processor_config.json",
    "*.jinja",
    "chat_template.json",
    "*.py",
)


def _copy_tokenizer_files(
    source,
    folder,
    revision = None,
    token = None,
):
    """Copies tokenizer files as they are. Returns the vocabulary-file count; zero means the copy would never load."""
    import fnmatch

    if not os.path.isdir(source):
        from huggingface_hub import snapshot_download
        source = snapshot_download(
            source, revision = revision, token = token, allow_patterns = list(_TOKENIZER_FILES)
        )
    count = 0
    # Qwen4 keeps a tokenizer that needs no code in tokenizer-compat/.
    for sub in ("", "tokenizer-compat", "additional_chat_templates"):
        here = os.path.join(source, sub)
        for name in sorted(os.listdir(here)) if os.path.isdir(here) else ():
            path = os.path.join(here, name)
            if os.path.isfile(path) and any(fnmatch.fnmatch(name, x) for x in _TOKENIZER_FILES):
                os.makedirs(os.path.join(folder, sub), exist_ok = True)
                shutil.copyfile(path, os.path.join(folder, sub, name))
                count += name.startswith(("tokenizer.", "vocab")) or name.endswith(
                    (".model", ".tiktoken")
                )
    return count


def _outside_backbone(model):
    """Tells whether a name belongs to a classifier's head."""
    from transformers import PreTrainedModel

    backbones = tuple(
        name + "." for name, child in model.named_children() if isinstance(child, PreTrainedModel)
    )
    return lambda name: bool(backbones) and not name.startswith(backbones)


def _classifier_class(config, load_config):
    """The auto class that loads `load_config` if `config` is of a classifier or reward model, else None."""
    import transformers
    from ._utils import resolve_model_class

    for name in getattr(config, "architectures", None) or ():
        for task in ("SequenceClassification", "TokenClassification"):
            auto_model = getattr(transformers, f"AutoModelFor{task}")
            if (
                name.endswith(f"For{task}")
                and resolve_model_class(auto_model, load_config) is not None
            ):
                return auto_model
    return None


def _offline_quantize_to_fp8(
    model_name: str,
    fp8_mode: str,
    *,
    text_only: bool = False,
    revision: str = None,
    token = None,
    trust_remote_code: bool = False,
    num_labels: int = None,
) -> str:
    """Quantize to fp8 via torchao and return the saved path; the cache name must name the revision too."""
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        AutoProcessor,
        TorchAoConfig,
        AutoConfig,
    )

    config = AutoConfig.from_pretrained(
        model_name, revision = revision, token = token, trust_remote_code = trust_remote_code
    )
    is_vlm = any(
        x.endswith(("ForConditionalGeneration", "ForVisionText2Text"))
        for x in (getattr(config, "architectures", None) or [])
    )
    is_vlm = is_vlm or hasattr(config, "vision_config")
    # Decide text-only before the cache name so the fp8 artifact and its path stay in sync (#5816).
    text_config = None
    if text_only and hasattr(config, "vision_config"):
        from ._utils import (
            _get_text_only_config,
            _get_text_only_key_mapping,
            resolve_model_class,
            _is_family_text_decoder,
        )

        candidate = _get_text_only_config(config, model_name)
        text_class = resolve_model_class(AutoModelForCausalLM, candidate)
        if text_class is not None and _is_family_text_decoder(
            getattr(config, "model_type", ""),
            getattr(candidate, "model_type", ""),
        ):
            text_config = candidate
            is_vlm = False

    temp_dir = _private_fp8_cache_dir()
    if text_config is not None:
        # Own folder: earlier copies kept the whole model's weight names and do not load.
        temp_dir = os.path.join(temp_dir, "text")
        os.makedirs(temp_dir, mode = 0o700, exist_ok = True)
    name_prefix = cache_name = model_name.split("/")[-1] + "-fp8-" + fp8_mode + "-"
    # The basename alone would let org-a/model and org-b/model share one artifact.
    source = os.path.abspath(model_name) if os.path.isdir(model_name) else model_name
    cache_name += _fp8_source_digest(source, revision, token)
    if revision is not None:
        # Sanitizing is lossy, so a digest of the raw ref keeps two refs from sharing an artifact.
        digest = hashlib.sha256(revision.encode("utf-8")).hexdigest()[:12]
        readable = re.sub(r"[^0-9A-Za-z_-]", "_", revision)[:40]
        cache_name += "-rev-" + readable + "-" + digest
    if text_config is not None:
        cache_name += "-text-only"
    # A trained classifier is converted as one: the text or vision class would leave its head out.
    classifier = _classifier_class(config, text_config or config)
    if text_config is not None and not _get_text_only_key_mapping(config, text_config):
        classifier = None  # Transformers 4 cannot load the text part as a classifier
    if num_labels not in (None, getattr(config, "num_labels", None)):
        classifier = None  # the head is made anew
    if classifier is not None:
        # Copies made without this lack the head.
        cache_name += _fp8_copies.CLASSIFIER
        for key in ("id2label", "label2id", "problem_type") if text_config is not None else ():
            setattr(text_config, key, getattr(config, key, None))
    from ._missing_weights import is_output_head, lost_weights
    from ._utils import (
        RaiseUninitialized,
        _has_split_qwen3_5_experts,
        _nested_qwen3_5_key_mapping,
        _qwen3_5_split_experts,
    )

    split_experts = _qwen3_5_split_experts(config, model_name, token = token, revision = revision)
    nested_names = _nested_qwen3_5_key_mapping(config, model_name, token = token, revision = revision)
    if nested_names:
        # Copies made without the renames hold random weights.
        cache_name += "-renamed"
    if _has_split_qwen3_5_experts(config, model_name, token = token, revision = revision) != False:
        # Copies made without the check below, on Transformers 5.5.2 to 5.6.0, may hold random experts.
        cache_name += "-checked"
    new_model_name = os.path.join(temp_dir, cache_name)
    print(f"Unsloth: Quantizing '{model_name}' to fp8, using model_name='{new_model_name}' instead")
    if os.path.lexists(new_model_name):
        _refuse_unless_private(new_model_name, "a cached fp8 artifact")

    if _fp8_copy_incomplete(new_model_name):
        shutil.rmtree(new_model_name, ignore_errors = True)
    converted = not (os.path.isdir(new_model_name) and _fp8_copies.hold(new_model_name))
    if converted:
        from ._utils import (
            _apply_text_only_key_mapping,
            _drop_text_only_key_mapping,
            _merge_key_mapping,
        )

        # Under torchrun every rank converts: keep each on its own GPU, not all of them on "auto".
        local_rank = os.environ.get("LOCAL_RANK")
        device_map = (
            {"": int(local_rank)}
            if local_rank is not None and int(os.environ.get("WORLD_SIZE", "1")) > 1
            else "auto"
        )
        load_kwargs = dict(
            # torchao converts while loading and its row mode takes bfloat16 only; "auto" may keep another dtype.
            torch_dtype = torch.bfloat16,
            device_map = device_map,
            trust_remote_code = trust_remote_code,
        )
        if text_config is not None:
            _apply_text_only_key_mapping(load_kwargs, config, text_config)
            config = text_config
        if nested_names:
            _merge_key_mapping(load_kwargs, nested_names)
        auto_model = classifier or (
            _fp8_auto_model(config, trust_remote_code) if is_vlm else AutoModelForCausalLM
        )
        auto_processor = AutoProcessor if is_vlm else AutoTokenizer
        skips = None
        try:
            skips = _fp8_block_skips(
                auto_model,
                config,
                model_name,
                trust_remote_code,
                block = fp8_mode == "block",
                classifier = classifier is not None,
                revision = revision,
                token = token,
            )
        except Exception:
            if fp8_mode == "block" or classifier is not None:
                raise
            # from_pretrained reports what is wrong with the model
        qconfig = TorchAoConfig(
            _get_torchao_fp8_config(fp8_mode),
            **({"modules_to_not_convert": skips} if skips else {}),
        )
        load_kwargs["quantization_config"] = qconfig
        card = _fp8_convert_in_host_ram(
            device_map,
            auto_model,
            config,
            model_name,
            trust_remote_code,
            revision = revision,
            token = token,
        )
        to_host = contextlib.nullcontext()
        if card is not None:
            from ._utils import load_layers_to_host

            print(
                "Unsloth: this GPU has no room for the whole conversion, so converted layers wait in host RAM"
            )
            load_kwargs["device_map"] = {"": card}
            text = config.get_text_config()
            to_host = load_layers_to_host(range(getattr(text, "num_hidden_layers", None) or 1024))
        elif device_map == "auto" and _one_real_cuda_card():
            # "auto" may offload the last layers to the CPU; a split FP8 model cannot be saved.
            load_kwargs["device_map"] = {"": torch.cuda.current_device()}
        from .onthefly_quant import no_expert_packing

        # The copy keeps the experts in 16 bit: a merged save and other settings read them from it.
        with (
            sync_load_when_quantizing(qconfig, config),
            to_host as held,
            no_expert_packing(),
            split_experts,
        ):
            check = RaiseUninitialized(unused = False, headless = True)
            try:
                model, loading_info = auto_model.from_pretrained(
                    model_name,
                    config = config,
                    revision = revision,
                    token = token,
                    output_loading_info = True,
                    **load_kwargs,
                )
            finally:
                check.remove()
        _drop_text_only_key_mapping(model, nested_names)
        if held is not None and held.disk:
            raise RuntimeError(
                "Unsloth: load_in_fp8 converts this model through host RAM, and there is not enough of it free. "
                "Close other programs, or load a repository that is already in FP8."
            )
        tokenizer = no_tokenizer = None
        try:
            tokenizer = auto_processor.from_pretrained(
                model_name,
                revision = revision,
                token = token,
                trust_remote_code = trust_remote_code,
            )
        except Exception as error:
            no_tokenizer = (
                error  # Qwen4: the tokenizer needs repo code that the model load does not.
            )
        # Atomic publish: the isdir check above must never see another rank's half-written artifact.
        partial = tempfile.mkdtemp(prefix = cache_name + ".partial-", dir = temp_dir)
        try:
            names = {}
            if text_config is not None and (
                "save_original_format" in inspect.signature(model.save_pretrained).parameters
            ):
                # Else Transformers restores the whole model's weight names, which the text-only class does not know.
                names["save_original_format"] = False
            if hasattr(model, "should_save_on_this_rank"):
                # Else Transformers 5 writes on rank 0 alone under expert / tensor parallel.
                model.should_save_on_this_rank = lambda is_main_process: is_main_process
            _experts_split_in_host_ram(model)
            missing = loading_info["missing_keys"]
            heads = [name for name in lost_weights(model, missing) if is_output_head(name)]
            if classifier is not None:
                heads += filter(_outside_backbone(model), missing)
            # Keep the random head out of the copy: a classifier needs none; a load that needs one must report it.
            ignored = getattr(model, "_keys_to_ignore_on_save", None) or ()
            model._keys_to_ignore_on_save = [*ignored, *heads]
            model.save_pretrained(partial, safe_serialization = False, **names)
            del model
            for _ in range(2):
                clean_gpu_cache()
                gc.collect()
            if tokenizer is not None:
                tokenizer.save_pretrained(partial)
            elif not _copy_tokenizer_files(model_name, partial, revision, token):
                raise no_tokenizer
            if _fp8_copy_incomplete(partial):
                raise RuntimeError(
                    f"Unsloth: the fp8 copy of {model_name} in {temp_dir} was not written completely. "
                    "Check the free disk space there and load the model again."
                )
            _fp8_copies.publish(partial, new_model_name)
        finally:
            shutil.rmtree(partial, ignore_errors = True)
    _record_fp8_source(new_model_name, source, revision)
    if converted:
        _fp8_copies.hold(new_model_name)
        for old in _fp8_copies.remove_replaced(new_model_name, name_prefix):
            print(f"Unsloth: Removed {old}, an fp8 copy of older weights of this model")
    return new_model_name


def _fp8_source_version(
    source,
    revision = None,
    token = None,
):
    """Changes with the weights behind `source`, so an FP8 copy of old weights is not loaded."""
    if not os.path.isdir(source):
        from transformers.utils import cached_file

        # Not config._commit_hash: Transformers 4.57 leaves it None for Qwen2.5-VL.
        try:
            path = cached_file(source, "config.json", revision = revision, token = token)
        except OSError:
            return ""
        commit = re.search(r"[\\/]snapshots[\\/]([^\\/]+)[\\/]", path or "")
        return f"\n{commit.group(1)}" if commit else ""
    files = []
    for entry in os.scandir(source):
        if entry.name.endswith((".safetensors", ".bin", ".json", ".py")) and entry.is_file():
            info = entry.stat()
            files.append((entry.name, info.st_size, info.st_mtime_ns))
    return "".join(f"\n{name} {size} {changed}" for name, size, changed in sorted(files))


def _fp8_source_digest(
    source,
    revision = None,
    token = None,
):
    version = _fp8_source_version(source, revision, token)
    return hashlib.sha256((source + version).encode("utf-8")).hexdigest()[:12]


def _record_fp8_source(artifact, source, revision):
    """Records the 16-bit source so save_pretrained_merged merges LoRA into it, not into torchao FP8 tensors."""
    path = os.path.join(artifact, FP8_SOURCE_FILE)
    if os.path.isfile(path):
        return
    try:
        partial = path + f".{os.getpid()}.tmp"
        with open(partial, "w", encoding = "utf-8") as f:
            json.dump({"model_name": source, "revision": revision}, f)
        os.replace(partial, path)
    except OSError as error:
        print(f"Unsloth: could not record the fp8 source of {artifact} ({error}).")


def fp8_source_checkpoint(artifact, token = None):
    """The 16-bit source of an fp8 artifact; None if unrecorded, revision-pinned or changed since."""
    try:
        with open(os.path.join(artifact, FP8_SOURCE_FILE), encoding = "utf-8") as f:
            record = json.load(f)
        source = record.get("model_name")
        if not source or record.get("revision") is not None:
            return None
        return (
            source
            if _fp8_source_digest(source, token = token) in os.path.basename(artifact)
            else None
        )
    except (OSError, ValueError):
        return None


def _fp8_needs_offline_quantize(resolved_name, requested_name, fast_inference):
    if resolved_name is not None and str(resolved_name).lower() != str(requested_name).lower():
        return False
    if not fast_inference or importlib.util.find_spec("vllm") is None:
        return True
    import vllm

    return Version(vllm.__version__) < Version("0.12.0")


def _adapter_fp8_source(
    adapter_name,
    peft_config,
    load_in_fp8,
    token = None,
    revision = None,
    cache_dir = None,
    local_files_only = False,
):
    named = peft_config.base_model_name_or_path
    source = resolve_adapter_fp8_base(adapter_name, named)
    if source is not None:
        peft_config.base_model_name_or_path = source["model_name"]
        return source
    if (
        load_in_fp8 == False
        and not os.path.isdir(adapter_name)
        and getattr(peft_config, "revision", None) is None
    ):
        return None
    from .._gguf_load import _adapter_config

    record, _ = _adapter_config(
        adapter_name, token, revision, cache_dir, local_files_only, filename = ADAPTER_BASE_RECORD
    )
    # An older record can lie in a folder that another adapter was saved to since.
    if (
        not record
        or record.get("model_name") != named
        or record.get("load_in_fp8") not in (True, False, "block")
    ):
        return None
    return {"revision": None, **record}


def _drop_fp8_dequantize_conversions(model):
    """Drop reverse FP8 conversions that would save unmarked FP8 weights as a 16-bit checkpoint."""
    try:
        from transformers.integrations.finegrained_fp8 import Fp8Dequantize
        import transformers.core_model_loading  # noqa: F401  (5.x conversion loader)
    except Exception:
        return 0
    state = getattr(model, "__dict__", {})
    if "_weight_conversions" not in state and state.get("is_quantized") is False:
        # Transformers 5.27 deletes the conversions when dequantizing: mark the weights 16bit so fp8 is not restored.
        model._unsloth_fp8_dequantized = True
        return 0
    conversions = getattr(model, "_weight_conversions", None)
    if not conversions:
        return 0

    def _targets(conversion):
        patterns = getattr(conversion, "_original_target_patterns", None) or []
        return tuple(p[:-1] if p.endswith("$") else p for p in patterns)

    def _sources(patterns):
        patterns = [p[:-1] if p.endswith("$") else p for p in patterns or []]
        return tuple(
            sorted(
                p for p in patterns if not p.endswith((".weight_scale_inv", ".activation_scale"))
            )
        )

    def _source_forms(conversion):
        return {
            _sources(getattr(conversion, "_original_source_patterns", None)),
            _sources(getattr(conversion, "source_patterns", None)),
        }

    def _ops(conversion):
        operations = getattr(conversion, "operations", None) or []
        return tuple(type(op).__name__ for op in operations if not isinstance(op, Fp8Dequantize))

    def _signature(conversion):
        return (
            type(conversion),
            getattr(conversion, "scope_prefix", None),
            min(_source_forms(conversion)),
            _targets(conversion),
            _ops(conversion),
        )

    def _has_dequant(conversion):
        return any(
            isinstance(op, Fp8Dequantize) for op in getattr(conversion, "operations", None) or []
        )

    plain = None
    kept, changed = [], 0
    retained = {_signature(c) for c in conversions if not _has_dequant(c)}
    for conversion in conversions:
        operations = getattr(conversion, "operations", None) or []
        if not _has_dequant(conversion):
            kept.append(conversion)
            continue
        if getattr(getattr(model, "config", None), "quantization_config", None) is None:
            # transformers dropped the fp8 config: 16bit weights, so no bitsandbytes stamp either.
            model._unsloth_fp8_dequantized = True
        if all(isinstance(op, Fp8Dequantize) for op in operations):
            changed += 1
            continue
        if plain is None:
            try:
                from transformers.conversion_mapping import get_model_conversion_mapping
                plain = get_model_conversion_mapping(model, None, None)
            except Exception:
                plain = []
        # Dequantization can lose scope_prefix; restore every matching scoped counterpart.
        scope = getattr(conversion, "scope_prefix", None)
        sources = _source_forms(conversion)
        matches = [
            c
            for c in plain
            if type(c) is type(conversion)
            and _targets(c) == _targets(conversion)
            and _source_forms(c) & sources
            and _ops(c) == _ops(conversion)
            and (scope is None or getattr(c, "scope_prefix", None) == scope)
        ]
        if not matches:
            print(
                "Unsloth: an fp8 load conversion has no 16bit counterpart; save_pretrained may write fp8 "
                f"weights for {list(_targets(conversion))}."
            )
            kept.append(conversion)
            continue
        for match in matches:
            signature = _signature(match)
            if signature not in retained:
                retained.add(signature)
                kept.append(match)
        changed += 1
    if changed:
        model._weight_conversions = kept
    return changed


def _loaded_quant_method(config):
    qc = getattr(config, "quantization_config", None)
    if qc is None:
        return None
    method = qc.get("quant_method") if isinstance(qc, dict) else getattr(qc, "quant_method", None)
    if method is None:
        return None
    return str(getattr(method, "value", method)).lower()


def _fp8_dequantize_quantization_config(model_config):
    """On FP8-capable GPUs transformers keeps FP8Linear layers unless `dequantize = True` is set."""
    quantization_config = getattr(model_config, "quantization_config", None)
    if quantization_config is None:
        return None
    as_dict = (
        quantization_config
        if isinstance(quantization_config, dict)
        else getattr(quantization_config, "to_dict", lambda: {})()
    )
    quant_method = as_dict.get("quant_method", "")
    # A config object's to_dict() can keep the QuantizationMethod enum, whose str() is not its value.
    if str(getattr(quant_method, "value", quant_method)).lower() != "fp8":
        return None
    try:
        from transformers import FineGrainedFP8Config
    except Exception:
        return None
    if "dequantize" not in inspect.signature(FineGrainedFP8Config).parameters:
        return None
    try:
        return FineGrainedFP8Config.from_dict(dict(as_dict), dequantize = True)
    except Exception:
        return None


def _int8_target_cuda_index(device_map):
    """The CUDA device a single-GPU load lands on, else None (CPU, disk or a split device_map)."""
    # The default "unsloth" plan fills one card first, like "sequential".
    if device_map is None or device_map in ("sequential", "auto", "cuda", UNSLOTH_DEVICE_MAP):
        return torch.cuda.current_device()
    if isinstance(device_map, dict):
        devices = {str(v) for v in device_map.values()}
        if len(devices) != 1:
            return None
        device_map = next(iter(device_map.values()))
    if isinstance(device_map, int) and not isinstance(device_map, bool):
        return device_map
    if isinstance(device_map, torch.device):
        device_map = str(device_map)
    if isinstance(device_map, str) and device_map.startswith("cuda"):
        device = torch.device(device_map)
        return torch.cuda.current_device() if device.index is None else device.index
    return None


def _keep_fp8_checkpoint_for_int8(
    old_model_name,
    new_model_name,
    revision = None,
    token = None,
    trust_remote_code = False,
    qat_scheme = None,
    fast_inference = False,
    full_finetuning = False,
    fp8_lora = None,
    dtype = None,
    device_map = None,
    cache_dir = None,
    local_files_only = False,
):
    if not isinstance(old_model_name, str) or not isinstance(new_model_name, str):
        return False
    # The probe below reads the Hugging Face Hub; a ModelScope run resolves its repos elsewhere.
    if os.environ.get("UNSLOTH_USE_MODELSCOPE", "0") == "1":
        return False
    lower = old_model_name.lower()
    if lower == new_model_name.lower() or os.path.isdir(old_model_name):
        return False
    block = FLOAT_TO_FP8_BLOCK_MAPPER.get(lower)
    if block is None or block.lower() != lower:
        return False
    try:
        from .float8_training import (
            INT8_LORA_RECIPE,
            _is_geforce,
            int8_lora_auto_expected,
            int8_lora_requested,
        )

        # Another float8_training recipe takes no FP8Linear base.
        if fp8_lora is not None and fp8_lora != INT8_LORA_RECIPE:
            return False
        # The dequantized base is bf16 only: float16 / float32 runs keep the 16-bit copy.
        if isinstance(dtype, str):
            dtype = getattr(torch, dtype, None)
        if dtype is not None and dtype != torch.bfloat16:
            return False
        index = _int8_target_cuda_index(device_map)
        if index is None:
            return False
        # Off GeForce, only UNSLOTH_LORA_BASE_INT8=1 keeps the FP8 checkpoint, which can run slower there.
        if not int8_lora_requested() and not _is_geforce(index):
            return False
        if not int8_lora_auto_expected(
            full_finetuning = full_finetuning,
            qat_scheme = qat_scheme,
            fast_inference = fast_inference,
            device = index,
            explicit = fp8_lora == INT8_LORA_RECIPE,
        ):
            return False
        # Below sm_89 transformers 4.x refuses an FP8 checkpoint and 5.x dequantizes it at load.
        if tuple(torch.cuda.get_device_capability(index)) < (8, 9):
            return False
        # transformers 4.x validates the FP8 checkpoint against the current GPU, not the mapped one.
        if tuple(torch.cuda.get_device_capability()) < (8, 9):
            return False
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(
            old_model_name,
            revision = revision,
            token = token,
            trust_remote_code = trust_remote_code,
            cache_dir = cache_dir,
            local_files_only = local_files_only,
        )
        from ..kernels.int8_lora import min_hidden

        floor = min_hidden(torch.device("cuda", index))
        # The FP8 base converts only with a host master; else it would be rebuilt from FP8.
        from .float8_training import _load_fp8_lora_kernels

        fp8_kernels = _load_fp8_lora_kernels()
        if fp8_kernels is None or not fp8_kernels.offload_supported():
            return False
    except Exception:
        return False
    text = getattr(config, "text_config", None) or config
    hidden = getattr(text, "hidden_size", None)
    # Below the device's floor the int8 base stays off, so the FP8 checkpoint would only lose precision.
    if not isinstance(hidden, int) or hidden < floor:
        return False
    stored = getattr(text, "dtype", None) or getattr(text, "torch_dtype", None)
    if isinstance(stored, str):
        stored = getattr(torch, stored, None)
    if dtype is None and stored is not None and stored != torch.bfloat16:
        return False
    quant = getattr(config, "quantization_config", None)
    if quant is None:
        quant = getattr(getattr(config, "text_config", None), "quantization_config", None)
    if not isinstance(quant, dict):
        quant = getattr(quant, "to_dict", lambda: None)()
    if not isinstance(quant, dict):
        return False
    method = quant.get("quant_method", "")
    if str(getattr(method, "value", method)).lower() != "fp8":
        return False
    block_size = quant.get("weight_block_size")
    return isinstance(block_size, (list, tuple)) and len(block_size) == 2


def _checkpoint_quant_config(config, model_name, revision, token):
    quant = getattr(config, "quantization_config", None) or getattr(
        getattr(config, "text_config", None), "quantization_config", None
    )
    if quant:
        return quant
    from .modelopt_fp8 import attach_hf_quant_config

    if attach_hf_quant_config(config, token = token, model_name = model_name, revision = revision):
        return config.quantization_config
    return None


def _fp8_load_as_is(
    model_name,
    revision = None,
    token = None,
    trust_remote_code = False,
):
    """True for an already quantized checkpoint, an adapter or an unreadable config: these skip offline fp8."""
    from transformers import AutoConfig

    try:
        from peft import PeftConfig

        # The loader treats a repo holding both config.json and adapter_config.json as an adapter too.
        PeftConfig.from_pretrained(model_name, revision = revision, token = token)
        return True
    except Exception:
        pass
    try:
        config = AutoConfig.from_pretrained(
            model_name, revision = revision, token = token, trust_remote_code = trust_remote_code
        )
    except Exception:
        # Unreadable here (a Mistral-format checkpoint, say): leave it to the loader's own fallbacks.
        return True
    quant = _checkpoint_quant_config(config, model_name, revision, token)
    if (
        quant
        and not _is_fp8_weight_quant_config(quant)
        and _first_fp8_notice_of_this_load(model_name)
    ):
        print(
            f"Unsloth: WARNING: load_in_fp8 was NOT applied to `{model_name}`: it is already quantized as "
            f"{_describe_quant_config(quant)}, and only 16-bit checkpoints are converted to FP8. It loads in its "
            "own format instead (NVFP4 / MXFP4 weights may be dequantized to 16 bit), with no FP8 at all.\n"
            "Unsloth: For FP8, load its 16-bit (bf16) checkpoint with load_in_fp8 = True."
        )
    return bool(quant)


def _fp8_checkpoint_is_prequantized(
    model_name,
    revision = None,
    token = None,
    trust_remote_code = False,
):
    from transformers import AutoConfig

    try:
        config = AutoConfig.from_pretrained(
            model_name, revision = revision, token = token, trust_remote_code = trust_remote_code
        )
    except Exception:
        return False
    quant = _checkpoint_quant_config(config, model_name, revision, token)
    return bool(quant) and _is_fp8_weight_quant_config(quant)


def _first_fp8_notice_of_this_load(model_name):
    """FastLanguageModel can hand a load to FastModel, which runs the same gate again."""
    memo = _load_memo()
    if memo is None:
        return True
    key = ("fp8_not_applied_notice", str(model_name))
    if key in memo:
        return False
    memo[key] = None
    return True


def _quant_config_dict(quant):
    if isinstance(quant, dict):
        from .modelopt_fp8 import _as_dict
        return _as_dict(quant)
    to_dict = getattr(quant, "to_dict", None)
    if callable(to_dict):
        try:
            return to_dict()
        except Exception:
            pass
    return {"quant_method": getattr(quant, "quant_method", None)}


def _quant_method_name(quant):
    method = quant.get("quant_method")
    return str(getattr(method, "value", method) or "").lower()


def _describe_quant_config(quant):
    quant = _quant_config_dict(quant)
    method = _quant_method_name(quant) or "unknown"
    algo = quant.get("quant_algo") or (quant.get("quantization") or {}).get("quant_algo")
    return f"{method} ({algo})" if algo else method


def _is_fp8_weight_quant_config(quant):
    quant = _quant_config_dict(quant)
    method = _quant_method_name(quant)
    if method in ("fp8", "fbgemm_fp8"):
        return True
    if method == "modelopt":
        algo = quant.get("quant_algo") or (quant.get("quantization") or {}).get("quant_algo")
        return str(algo or "").upper().startswith("FP8")
    if method == "compressed-tensors":
        groups = quant.get("config_groups") or {}
        weights = [g.get("weights") for g in groups.values() if isinstance(g, dict)]
        return bool(weights) and all(
            isinstance(w, dict)
            and str(w.get("type", "")).lower() == "float"
            and int(w.get("num_bits") or 0) == 8
            for w in weights
        )
    if method == "torchao":
        return "float8" in json.dumps(quant, default = str).lower()
    return False


def _remember_torchao_kernel_package():
    import torchao.utils
    for name in ("_is_mslk_available", "_is_fbgemm_gpu_genai_available"):
        search = getattr(torchao.utils, name, None)
        if search is None or hasattr(search, "_unsloth_answer"):
            continue
        answer = search()

        def remembered(answer = answer):
            return answer

        remembered._unsloth_answer = answer
        for module_name, module in list(sys.modules.items()):
            if module_name.startswith("torchao.") and getattr(module, name, None) is search:
                setattr(module, name, remembered)


def _float8_tensor_linear(X, weight, bias):
    from ..kernels.utils import Float8Tensor, float8_block_linear
    out = float8_block_linear(X, weight, bias) if isinstance(weight, Float8Tensor) else None
    return torch.nn.functional.linear(X, weight, bias) if out is None else out


class _Float8TensorLinear(torch.autograd.Function):
    """torchao's Float8Tensor linear has no backward; LoRA layers outside Unsloth's kernels need one."""

    @staticmethod
    def forward(ctx, X, weight, bias):
        ctx.weight = weight
        ctx.bias_needs_grad = bias is not None and bias.requires_grad
        return _float8_tensor_linear(X, weight, bias)

    @staticmethod
    def backward(ctx, dY):
        dX = dY @ ctx.weight.dequantize().to(dY.dtype)
        dB = dY.reshape(-1, dY.shape[-1]).sum(0) if ctx.bias_needs_grad else None
        return dX, None, dB


def _float8_tensor_linear_forward(self, input):
    # A trainable fp8 weight keeps torchao's backward-less path: an error beats a silently missing gradient.
    if torch.is_grad_enabled() and input.requires_grad and not self.weight.requires_grad:
        out = _Float8TensorLinear.apply(input, self.weight, self.bias)
        # Falcon adds to the result in place, which autograd refuses on a view.
        return out if type(self) is torch.nn.Linear else out.clone()
    if self.weight.requires_grad:
        from ..kernels.utils import Float8Tensor, float8_block_linear

        out = None
        # torchao's block kernel times 48 variants for every size of prompt, up to a minute each.
        if not torch.is_grad_enabled() and isinstance(self.weight, Float8Tensor):
            out = float8_block_linear(input, self.weight, self.bias)
        return torch.nn.functional.linear(input, self.weight, self.bias) if out is None else out
    return _float8_tensor_linear(input, self.weight, self.bias)


def _torchao_storage(tensor):
    if not hasattr(tensor, "__tensor_flatten__"):
        return [(tensor.device, tensor.dtype, tensor.data_ptr())]
    names = tensor.__tensor_flatten__()[0]
    return [place for name in names for place in _torchao_storage(getattr(tensor, name))]


def _torchao_apply(
    self,
    fn,
    recurse = True,
):
    """Keep the torchao weight when nothing moves: torch refuses to swap it once a compiled graph holds a weak ref."""
    from torchao.utils import TorchAOBaseTensor

    weight = self._parameters.get("weight")
    if not isinstance(weight, TorchAOBaseTensor):
        return type(self)._apply(self, fn, recurse)
    with torch.no_grad():
        moved = fn(weight)
    if (
        type(moved) is not type(weight)
        or moved.dtype != weight.dtype
        or _torchao_storage(moved) != _torchao_storage(weight)
    ):
        return type(self)._apply(self, lambda t: moved if t is weight else fn(t), recurse)
    self._parameters["weight"] = None
    try:
        return type(self)._apply(self, fn, recurse)
    finally:
        self._parameters["weight"] = weight


# Pickle looks a method up by name: a loaded layer then has its own _apply.
_torchao_apply.__name__ = "_apply"


class _Float8TensorLinearAdd(torch.autograd.Function):
    @staticmethod
    def forward(ctx, delta, X, weight):
        from ..kernels.fp8 import fp8_linear_onto
        from ..kernels.utils import _fp8_add_operands

        ctx.weight = weight
        codes, scale = _fp8_add_operands(weight, None)
        return fp8_linear_onto(delta, X, codes, scale, product = torch.bfloat16)

    @staticmethod
    def backward(ctx, dY):
        dX = dY @ ctx.weight.dequantize().to(dY.dtype) if ctx.needs_input_grad[1] else None
        return dY, dX, None


def _float8_tensor_lora_add(self, x):
    from ..kernels.fp8 import fp8_linear_onto
    from ..kernels.utils import _fp8_add_operands, forward_replaced

    weight = self.weight
    if (
        forward_replaced(self, _float8_tensor_linear_forward)
        or weight.requires_grad
        or x.dtype is not torch.bfloat16
        or weight.device != x.device
        or _fp8_add_operands(weight, None) is None
    ):
        return None

    def add(delta):
        if torch.is_grad_enabled() and (x.requires_grad or delta.requires_grad):
            return _Float8TensorLinearAdd.apply(delta, x, weight)
        codes, scale = _fp8_add_operands(weight, None)
        return fp8_linear_onto(delta, x, codes, scale, product = torch.bfloat16)

    return add


class _TorchaoLinearAdd(torch.autograd.Function):
    """delta + X @ W.T for a torchao integer weight, rounded once: a LoRA term nothing else reads."""

    @staticmethod
    def forward(ctx, delta, X, weight):
        W = _torchao_decode(weight, X.dtype)
        if ctx.needs_input_grad[1]:
            ctx.save_for_backward(W)  # as torchao's own linear does
        ctx.mark_dirty(delta)
        return delta.addmm_(X, W.t())

    @staticmethod
    def backward(ctx, dY):
        dX = dY @ ctx.saved_tensors[0] if ctx.needs_input_grad[1] else None
        return dY, dX, None


def _torchao_decode(weight, dtype):
    codes, scale = getattr(weight, "qdata", None), getattr(weight, "scale", None)
    if type(weight).__name__ == "Int8Tensor" and scale.numel() == codes.shape[0]:
        # torchao's linear ignores the zero point here too.
        return codes.to(dtype).mul_(scale.reshape(-1, 1).to(dtype))
    return weight.dequantize().to(dtype)


def _torchao_decodes(weight):
    """True for weight-only integer weights, which torchao's linear decodes in the input dtype."""
    return (
        type(weight).__name__ in ("Int8Tensor", "IntxUnpackedToInt8Tensor")
        and getattr(weight, "act_quant_kwargs", None) is None
        and getattr(weight, "act_pre_scale", None) is None
        and getattr(weight, "activation_quantization", None) is None
    )


def _torchao_lora_add(self, x):
    weight, slots = self.weight, self.__dict__
    if (
        ("forward" in slots and "_hf_hook" not in slots)  # replaced after the load: it must run
        or weight.requires_grad
        or x.dtype is not torch.bfloat16
        or weight.device != x.device
        or not _torchao_decodes(weight)
    ):
        return None
    if torch.compiler.is_compiling():
        return lambda delta: torch.addmm(delta, x, _torchao_decode(weight, x.dtype).t())
    return lambda delta: _TorchaoLinearAdd.apply(delta, x, weight.data)


# Pickle looks these up by name: a loaded layer gets the class's forward and nn.Module's None as LoRA add.
_float8_tensor_linear_forward.__name__ = "forward"
_float8_tensor_lora_add.__name__ = _torchao_lora_add.__name__ = "_compiled_call_impl"


def _float8_tensor_as(weight, dtype):
    from ..kernels.utils import Float8Tensor

    data = getattr(weight, "data", weight)
    if not isinstance(data, Float8Tensor) or data.dtype == dtype:
        return weight
    names, kept = data.__tensor_flatten__()
    parts = {name: getattr(data, name) for name in names}
    return type(data).__tensor_unflatten__(parts, {**kept, "dtype": dtype}, None, None)


def _save_float8_in_bf16(module, state_dict, prefix, _metadata):
    weight = state_dict.get(prefix + "weight")
    # state_dict(keep_vars = True) asks for the parameter itself.
    if weight is not None and not isinstance(weight, torch.nn.Parameter):
        state_dict[prefix + "weight"] = _float8_tensor_as(weight, torch.bfloat16)


def _load_float8_in_its_dtype(module, state_dict, prefix, *_args):
    saved, weight = state_dict.get(prefix + "weight"), module._parameters.get("weight")
    if saved is not None and weight is not None:
        state_dict[prefix + "weight"] = _float8_tensor_as(saved, weight.dtype)


def _float8_tensors_in_float16(model):
    """Unpack torchao's bf16 FP8 weights to float16 when the rest of the model is float16 and has no bf16."""
    from ..kernels.utils import Float8Tensor
    from ._mamba_lora import _is_torchao

    plain = {p.dtype for p in model.parameters() if not _is_torchao(p)}
    if torch.float16 not in plain or torch.bfloat16 in plain:
        return
    done = {}  # keeps the old weights too, or a new one could get the id of one that is gone
    for module in model.modules():
        weight = module._parameters.get("weight")
        if (
            not isinstance(getattr(weight, "data", None), Float8Tensor)
            or weight.dtype != torch.bfloat16
        ):
            continue
        if id(weight) not in done:
            half = _float8_tensor_as(weight, torch.float16)
            half = torch.nn.Parameter(half, requires_grad = weight.requires_grad)
            done[id(weight)] = (half, weight)
        module._parameters["weight"] = done[id(weight)][0]
        # Files keep bf16, which a GPU with bf16 needs.
        module._register_state_dict_hook(_save_float8_in_bf16)
        module._register_load_state_dict_pre_hook(_load_float8_in_its_dtype, with_module = True)
        hook = _accelerate_offload_hook(module)
        if hook is not None:
            store, prefix = _offload_store(hook)
            kept = hook.weights_map["weight"]
            if (half := _float8_tensor_as(kept, torch.float16)) is not kept:
                _offload_store_set(store, prefix + "weight", half)


def _enable_float8_tensor_backward(model: torch.nn.Module):
    from ..kernels.utils import Float8Tensor
    from ._mamba_lora import (
        _is_torchao,
        decode_raw_read_leaves,
        forward_slot,
        runs_as_plain_linear,
    )

    try:
        _remember_torchao_kernel_package()
    except Exception:
        pass
    decode_raw_read_leaves(model)
    _float8_tensors_in_float16(model)
    for module in model.modules():
        if _is_torchao(module._parameters.get("weight")):
            module._apply = types.MethodType(_torchao_apply, module)
            shown = getattr(module.__dict__.get("extra_repr"), "__func__", None)
            if isinstance(shown, functools.partial):
                shown.__name__ = (
                    "extra_repr"  # quantize_ leaves it unnamed, and pickle refuses that
                )
        if not runs_as_plain_linear(module):
            continue
        weight = getattr(module, "weight", None)
        own_forward = type(module).forward is not torch.nn.Linear.forward
        if isinstance(getattr(weight, "data", weight), Float8Tensor) or (
            own_forward and _is_torchao(weight)
        ):
            forward = types.MethodType(_float8_tensor_linear_forward, module)
            setattr(module, forward_slot(module), forward)
            if isinstance(getattr(weight, "data", weight), Float8Tensor):
                module._unsloth_lora_add = types.MethodType(_float8_tensor_lora_add, module)
        elif _is_torchao(weight) and _torchao_decodes(weight.data):
            module._unsloth_lora_add = types.MethodType(_torchao_lora_add, module)


def _tag_model_with_fp8_torchao_config(model: torch.nn.Module, fp8_mode: str):
    try:
        _enable_float8_tensor_backward(model)
    except Exception:
        pass
    try:
        base_config = _get_torchao_fp8_config(fp8_mode)
        model.torchao_config = TorchAOConfig(
            qat_scheme = None,
            base_config_and_filter_fns = [(base_config, None)],
        )
    except:
        pass


_FP8_DTYPES = tuple(
    dtype
    for dtype in (getattr(torch, "float8_e4m3fn", None), getattr(torch, "float8_e5m2", None))
    if dtype is not None
)


def _fp8_block_size_from_config(model):
    """[block_out, block_in] of an fp8 checkpoint, or None if not block-fp8."""
    config = getattr(model, "config", None)
    quant = getattr(config, "quantization_config", None)
    if quant is None:
        return None
    if hasattr(quant, "to_dict"):
        quant = quant.to_dict()
    if not isinstance(quant, dict):
        return None
    if quant.get("quant_method") != "fp8":
        return None
    block = quant.get("weight_block_size")
    if not block:
        return None
    if isinstance(block, (int, float)):
        block = [block, block]
    elif isinstance(block, (list, tuple)):
        if len(block) == 1:
            block = [block[0], block[0]]
        elif len(block) < 2:
            return None
    else:
        return None
    return [int(block[0]), int(block[1])]


def backfill_fp8_modules_to_convert(
    config,
    model_name,
    token = None,
    revision = None,
    local_files_only = False,
    subfolder = None,
    cache_dir = None,
    variant = None,
):
    """Adds per-tensor fp8 tables (`.weight_scale`) that a config omits from `modules_to_convert`."""
    quant = getattr(config, "quantization_config", None)
    if (
        not isinstance(quant, dict)
        or quant.get("quant_method") != "fp8"
        or quant.get("modules_to_convert")
    ):
        return None
    try:
        weight_map = _load_fp8_weight_map(
            model_name,
            local_files_only,
            token,
            revision,
            subfolder,
            cache_dir,
            variant = variant,
            index_only = True,  # runs before the guarded weight download: never fetch the weights here
            config = config,
        )
    except Exception:
        return None
    skip = set(quant.get("modules_to_not_convert") or [])
    modules = {k[: -len(".weight_scale")] for k in weight_map or {} if k.endswith(".weight_scale")}
    # Keep the layer index: the quantizer matches by suffix, so a bare name would convert other layers' tables.
    found = sorted({re.sub(r"^.*\.(?=layers\.\d+\.)", "", m) for m in modules - skip})
    if found:
        quant["modules_to_convert"] = found
        print(
            f"Unsloth: {model_name} ships fp8 scales for {found} without listing them in modules_to_convert; added."
        )
    return found or None


def _load_fp8_weight_map(
    model_name,
    local_files_only,
    token,
    revision = None,
    subfolder = None,
    cache_dir = None,
    variant = None,
    index_only = False,
    config = None,
):
    """`index_only` never downloads a remote single file just to list its keys."""

    def _local_path(filename):
        return (
            os.path.join(model_name, subfolder, filename)
            if subfolder
            else os.path.join(model_name, filename)
        )

    def _remote_path(filename):
        from huggingface_hub import hf_hub_download
        return hf_hub_download(
            model_name,
            filename,
            revision = revision,
            subfolder = subfolder,
            cache_dir = cache_dir,
            local_files_only = local_files_only,
            token = token,
        )

    index_file = (
        f"model.safetensors.index.{variant}.json" if variant else "model.safetensors.index.json"
    )
    single_file = f"model.{variant}.safetensors" if variant else "model.safetensors"
    is_local = os.path.isdir(model_name)

    memo = _load_memo()
    memo_key = (
        "fp8_weight_map",
        model_name,
        revision,
        subfolder,
        cache_dir,
        variant,
        bool(local_files_only),
        is_local,
        token,
    )
    if memo is not None and memo_key in memo:
        return dict(memo[memo_key])

    if is_local and os.path.exists(_local_path(index_file)):
        index_path = _local_path(index_file)
    elif not is_local:
        try:
            index_path = _remote_path(index_file)
        except Exception:
            index_path = None
    else:
        index_path = None
    if index_path is not None:
        from ._weight_file import checkpoint_file_taken

        folder = os.path.dirname(index_path)
        file = checkpoint_file_taken(folder, config, variant)
        if file not in (None, index_file):
            index_path = os.path.join(folder, file)
        if index_path.endswith(".safetensors"):
            from safetensors import safe_open
            try:
                with safe_open(index_path, framework = "pt") as f:
                    return dict.fromkeys(f.keys(), file)
            except Exception:
                return None
    if index_path is not None:
        import json

        with open(index_path, "r", encoding = "utf-8") as f:
            weight_map = json.load(f).get("weight_map", None)
        # Only the index: a single file's keys would answer an `index_only` caller.
        if memo is not None and isinstance(weight_map, dict):
            memo[memo_key] = weight_map
            return dict(weight_map)
        return weight_map

    try:
        if is_local and os.path.exists(_local_path(single_file)):
            single_path = _local_path(single_file)
        elif not is_local and not index_only:
            single_path = _remote_path(single_file)
        else:
            return None
        from safetensors import safe_open
        with safe_open(single_path, framework = "pt") as f:
            return {key: single_file for key in f.keys()}
    except Exception:
        return None


def _resolve_fp8_shard(
    model_name,
    shard,
    local_files_only,
    token,
    revision = None,
    subfolder = None,
    cache_dir = None,
):
    if os.path.isdir(model_name):
        return (
            os.path.join(model_name, subfolder, shard)
            if subfolder
            else os.path.join(model_name, shard)
        )
    from huggingface_hub import hf_hub_download
    return hf_hub_download(
        model_name,
        shard,
        revision = revision,
        subfolder = subfolder,
        cache_dir = cache_dir,
        local_files_only = local_files_only,
        token = token,
    )


def _match_fp8_module(module_by_name, base):
    """VLM loads can name the text tower differently from the checkpoint keys, so try safe remappings."""
    if base in module_by_name:
        return module_by_name[base]
    candidates = []
    if "language_model." in base:
        candidates.append(base.replace("language_model.", "", 1))  # text-only: drop wrapper
    if "language_model.model." in base:
        candidates.append(base.replace("language_model.model.", "model.language_model.", 1))
    if base.startswith("language_model."):
        candidates.append("model." + base)
    for candidate in candidates:
        if candidate in module_by_name:
            return module_by_name[candidate]
    return None


_CT_FP8_STRATEGIES = ("tensor", "channel", "block")


def _compressed_tensors_fp8_block_size(module, weights):
    """(out, in) block of a routable compressed-tensors FP8 weight, else None."""
    if getattr(weights, "type", None) != "float" or getattr(weights, "num_bits", None) != 8:
        return None
    strategy = getattr(weights, "strategy", None)
    strategy = str(getattr(strategy, "value", strategy))
    # Block FP8 is opt-in: fp8_block_quant_linear is far slower than the decompressed bf16 model.
    if (
        strategy == "block"
        and os.environ.get("UNSLOTH_COMPRESSED_TENSORS_FP8_BLOCK_KERNELS", "0") != "1"
    ):
        return None
    if (
        strategy not in _CT_FP8_STRATEGIES
        or getattr(weights, "dynamic", False)
        or getattr(weights, "actorder", None)
    ):
        return None
    weight = getattr(module, "weight", None)
    scale = getattr(module, "weight_scale", None)
    if weight is None or scale is None or weight.dtype != torch.float8_e4m3fn or weight.dim() != 2:
        return None
    zero_point = getattr(module, "weight_zero_point", None)
    if zero_point is not None and bool(torch.any(zero_point != 0)):
        return None
    out_features, in_features = weight.shape
    if strategy == "tensor":
        # Routed as per-channel (scale broadcast per row): the rowwise paths beat the block kernel.
        return [1, in_features] if scale.numel() == 1 else None
    if strategy == "channel":
        return (
            [1, in_features] if tuple(scale.shape) in ((out_features, 1), (out_features,)) else None
        )
    block = list(getattr(weights, "block_structure", None) or ())
    if len(block) != 2 or scale.dim() != 2:
        return None
    if tuple(scale.shape) != (-(-out_features // block[0]), -(-in_features // block[1])):
        return None
    return block


def _save_compressed_tensors_scale_shape(module, state_dict, prefix, local_metadata):
    # Saved checkpoints keep the config's scale shape; a per-tensor scale was broadcast per row.
    key = prefix + "weight_scale"
    shape = getattr(module, "_unsloth_ct_scale_shape", None)
    scale = state_dict.get(key)
    if shape is None or scale is None or tuple(scale.shape) == shape:
        return state_dict
    numel = 1
    for n in shape:
        numel *= n
    state_dict[key] = scale.reshape(-1)[:1].reshape(shape) if numel == 1 else scale.reshape(shape)
    return state_dict


def _load_compressed_tensors_scale_shape(module, state_dict, prefix, *args):
    key = prefix + "weight_scale"
    scale = state_dict.get(key)
    current = getattr(module, "weight_scale", None)
    if scale is None or current is None or scale.shape == current.shape:
        return
    if scale.numel() == 1:
        state_dict[key] = scale.reshape(1, 1).expand(current.shape).contiguous()
    elif scale.numel() == current.numel():
        state_dict[key] = scale.reshape(current.shape)


def _unsloth_compressed_tensors_fp8_forward(self, input):
    from unsloth.kernels.fp8 import can_use_fp8_rowwise_gemv, fp8_linear, fp8_rowwise_gemv
    from unsloth.kernels.input_rounding import round_input

    input = round_input(self, input)
    if can_use_fp8_rowwise_gemv(input, self.weight, self.weight_scale):
        out = fp8_rowwise_gemv(input, self.weight, self.weight_scale)
    else:
        out = fp8_linear(input, self.weight, self.weight_scale)
    if self.bias is not None:
        out = out + self.bias.to(out.dtype)
    return out


@functools.lru_cache(maxsize = 1)
def _zoo_peft_forward_keeps_fp8_inputs():
    """Older zoo compiled LoRA forwards cast `x` to the FP8 weight dtype; route only when it does not."""
    try:
        import inspect
        from unsloth_zoo import compiler
        source = inspect.getsource(compiler.patch_lora_forwards)
    except Exception:
        return False
    return "x = x.to(self.base_layer.weight.dtype)" not in source or (
        "self.base_layer.weight.dtype in (torch.float16, torch.bfloat16, torch.float32)" in source
    )


def _route_compressed_tensors_fp8_to_unsloth(
    model,
    skip = (),
    default = "0",
):
    # Opt-in for FP8 checkpoints, as on-the-fly dequant trains slower than bf16; default beside NVFP4.
    if os.environ.get("UNSLOTH_COMPRESSED_TENSORS_FP8_KERNELS", default) != "1":
        return 0
    if getattr(getattr(model, "config", None), "quantization_config", None) is None:
        return 0
    if not _zoo_peft_forward_keeps_fp8_inputs():
        return 0
    # The fused CE loss multiplies lm_head.weight directly, so a quantized lm_head is decompressed.
    get_output_embeddings = getattr(model, "get_output_embeddings", None)
    lm_head = get_output_embeddings() if callable(get_output_embeddings) else None
    routable, decompress = [], []
    for module in model.modules():
        # Modules another route already owns (NVFP4) do not count against the all-or-nothing check.
        if module in skip:
            continue
        scheme = getattr(module, "quantization_scheme", None)
        if scheme is None or getattr(scheme, "weights", None) is None:
            continue
        # A packed embedding table (Gemma 4 E2B / E4B) must not cost the attention layers their FP8 kernels.
        if module is lm_head or isinstance(module, torch.nn.Embedding):
            decompress.append(module)
            continue
        block = None
        weight = getattr(module, "weight", None)
        on_gpu = isinstance(weight, torch.Tensor) and weight.device.type in ("cuda", "xpu")
        if (
            on_gpu
            and isinstance(module, torch.nn.Linear)
            and getattr(scheme, "output_activations", None) is None
        ):
            block = _compressed_tensors_fp8_block_size(module, scheme.weights)
        if block is None:
            return 0
        routable.append((module, block))
    if not routable:
        return 0
    if decompress:
        try:
            with torch.inference_mode(False), torch.no_grad():
                for module in decompress:
                    _decompress_like_a_full_load(module)
                    _remove_same_device_compressed_tensors_offload(module)
        except Exception as e:
            _raise_out_of_memory(e)
            return 0
    converted = 0
    compute_dtype = _fp8_dequant_target_dtype(model)
    for module, block in routable:
        scale = module.weight_scale
        scale_shape = tuple(scale.shape)
        if scale.numel() == 1:
            scale.data = scale.data.reshape(1, 1).expand(module.weight.shape[0], 1).contiguous()
        elif scale.dim() == 1:
            scale.data = scale.data.view(-1, 1)
        if tuple(scale.shape) != scale_shape:
            module._unsloth_ct_scale_shape = scale_shape
            module._register_state_dict_hook(_save_compressed_tensors_scale_shape)
            module._register_load_state_dict_pre_hook(
                _load_compressed_tensors_scale_shape, with_module = True
            )
        module.weight.requires_grad_(False)
        scale.requires_grad_(False)
        if block != [1, module.weight.shape[1]]:
            module.weight.block_size = block
            scale.block_size = block
            module.block_size = block
        module.forward = _unsloth_compressed_tensors_fp8_forward.__get__(module)
        module._apply = _unsloth_compressed_tensors_fp8_apply.__get__(module)
        module._unsloth_compressed_tensors_fp8 = True
        module._unsloth_ct_compute_dtype = compute_dtype
        converted += 1
    if converted:
        _remove_compressed_tensors_decompress_hook(model)
        _patch_peft_for_routed_compressed_tensors()
        model._unsloth_compressed_tensors_fp8 = converted
    return converted


def _moved_keeping_storage_dtype(param, fn):
    """Device moves apply but dtype casts do not; returns None when nothing changes and mutates nothing."""
    data = param.data  # each .data access is a new alias: compare against this one
    probe = fn(data.new_empty(0))
    if probe.dtype == param.dtype:
        new = fn(data)
    elif probe.device != param.device:
        new = data.to(probe.device)
    else:
        return None
    return None if new is data else new


def _commit_keeping_storage_dtype(param, new):
    if new is None:
        return param
    if torch._has_compatible_shallow_copy_type(param.data, new):
        param.data = new  # in place like Module._apply: tied weights / scales stay shared
        return param
    moved = torch.nn.Parameter(new, requires_grad = False)
    moved.__dict__.update(param.__dict__)  # block_size and similar tags
    return moved


def _apply_keeping_storage_dtype(param, fn):
    return _commit_keeping_storage_dtype(param, _moved_keeping_storage_dtype(param, fn))


def _apply_quant_keeping_storage_dtype(quant, fn):
    """Every quantization tensor moved first, then committed: a failed move leaves all of them untouched."""
    moved = {name: _moved_keeping_storage_dtype(param, fn) for name, param in quant.items()}
    return {name: _commit_keeping_storage_dtype(quant[name], new) for name, new in moved.items()}


def _unsloth_compressed_tensors_fp8_apply(
    self,
    fn,
    recurse = True,
):
    """A dtype cast keeps FP8 codes and scales: 16-bit doubles the codes and can overflow the scale."""
    # Every tensor but the bias is quantization data (codes, weight scale, a W8A8 input scale).
    quant = {
        name: self._parameters.pop(name)
        for name in list(self._parameters)
        if name != "bias" and self._parameters.get(name) is not None
    }
    try:
        type(self)._apply(self, fn, recurse)
        quant.update(_apply_quant_keeping_storage_dtype(quant, fn))
    finally:
        self._parameters.update(quant)
    dtype = getattr(self, "_unsloth_ct_compute_dtype", None)
    if dtype is not None:
        # Explicit CPU probe: a `torch.device("meta")` default cannot be moved.
        self._unsloth_ct_compute_dtype = fn(torch.empty(0, dtype = dtype, device = "cpu")).dtype
    return self


def _remove_compressed_tensors_decompress_hook(model):
    for owner in (model, getattr(model, "model", None), getattr(model, "base_model", None)):
        hook = getattr(owner, "ct_decompress_hook", None)
        if hook is not None:
            hook.remove()
            try:
                delattr(owner, "ct_decompress_hook")
            except AttributeError:
                pass


def _nvfp4_scheme_supported(scheme):
    weights = getattr(scheme, "weights", None)
    if weights is None or getattr(scheme, "output_activations", None) is not None:
        return False
    enum = lambda v: str(getattr(v, "value", v)) if v is not None else None
    fmt = enum(getattr(scheme, "format", None))
    return (
        str(enum(getattr(weights, "type", None))) == "float"
        and getattr(weights, "num_bits", None) == 4
        and getattr(weights, "group_size", None) == 16
        and enum(getattr(weights, "strategy", None)) == "tensor_group"
        and not getattr(weights, "dynamic", False)
        # "static" is an alias of "weight": calibration order only, columns stored in place (no g_idx).
        and enum(getattr(weights, "actorder", None)) in (None, "weight", "static")
        and fmt in (None, "nvfp4-pack-quantized")
    )


def _nvfp4_module_routable(module):
    packed = getattr(module, "weight_packed", None)
    scale = getattr(module, "weight_scale", None)
    global_scale = getattr(module, "weight_global_scale", None)
    return (
        isinstance(module, torch.nn.Linear)
        and isinstance(packed, torch.Tensor)
        and packed.dtype == torch.uint8
        and packed.dim() == 2
        and packed.device.type in ("cuda", "xpu")
        and isinstance(scale, torch.Tensor)
        and scale.dtype == torch.float8_e4m3fn
        and tuple(scale.shape) == (packed.shape[0], packed.shape[1] * 2 // 16)
        and isinstance(global_scale, torch.Tensor)
        and global_scale.numel() == 1
        and getattr(module, "weight_zero_point", None) is None
        and "weight" not in module._parameters
        and type(module) is torch.nn.Linear
    )


def _unsloth_compressed_tensors_nvfp4_forward(self, input):
    from unsloth.kernels.nvfp4 import nvfp4_linear

    # W4A16: the checkpoint's NVFP4 activation quantization is not applied.
    out = nvfp4_linear(input, self.weight_packed, self.weight_scale, self.weight_global_scale)
    if self.bias is not None:
        out = out + self.bias.to(out.dtype)
    return out


class _UnslothNVFP4Linear(torch.nn.Linear):
    """`weight` is the packed tensor; its uint8 dtype keeps compiled LoRA forwards from casting activations to it."""

    forward = _unsloth_compressed_tensors_nvfp4_forward

    def _unsloth_lora_add(self, x):
        """Returns fn(delta [M, N]) = delta + bias-free output, rounded once; None if it cannot or for few rows."""
        from unsloth.kernels.nvfp4 import LORA_ADD_FEW_ROWS, nvfp4_linear_add

        dtype = getattr(self, "_unsloth_nvfp4_dtype", torch.bfloat16)
        packed = self.weight_packed
        if (
            dtype is not torch.bfloat16
            or x.dtype is not torch.bfloat16
            or packed.dim() != 2
            or packed.device != x.device
            or x.shape[-1] != packed.shape[1] * 2
            or x.shape[0] <= LORA_ADD_FEW_ROWS
        ):
            return None
        scale, global_scale = self.weight_scale, self.weight_global_scale
        return lambda delta: nvfp4_linear_add(delta, x, packed, scale, global_scale)

    @property
    def weight(self):
        from unsloth.kernels.nvfp4 import NVFP4QuantState

        packed = self.weight_packed
        # An offloaded layer's packed tensor is an empty stand-in without the two dimensions.
        shape = (
            (packed.shape[0], packed.shape[1] * 2)
            if packed.dim() == 2
            else (self.out_features, self.in_features)
        )
        packed.quant_state = NVFP4QuantState(
            self.weight_scale,
            self.weight_global_scale,
            shape,
            getattr(self, "_unsloth_nvfp4_dtype", torch.bfloat16),
        )
        return packed

    def _apply(
        self,
        fn,
        recurse = True,
    ):
        # model.to(dtype) must never cast the packed weight or scales: an fp16 global scale overflows.
        quant = {}
        for name in ("weight_packed", "weight_scale", "weight_global_scale", "input_global_scale"):
            param = self._parameters.get(name)
            if param is not None:
                quant[name] = self._parameters.pop(name)
        try:
            super()._apply(fn, recurse)
            # Probed with an empty tensor: a scalar (0-d) global scale has no [:0] slice.
            quant.update(_apply_quant_keeping_storage_dtype(quant, fn))
        finally:
            self._parameters.update(quant)
        dtype = getattr(self, "_unsloth_nvfp4_dtype", torch.bfloat16)
        self._unsloth_nvfp4_dtype = fn(torch.empty(0, dtype = dtype, device = "cpu")).dtype
        return self

    def dequantize_(self):
        """PEFT merges add into `.weight`, so it must be dense."""
        if "_unsloth_fp8_lora" in self.__dict__:
            # The int8 base decodes packed codes, so restore its master before going dense.
            from unsloth.kernels.fp8_lora import detach_fp8_lora_base
            detach_fp8_lora_base(self)
        dtype = getattr(self, "_unsloth_nvfp4_dtype", torch.bfloat16)
        dense = None
        if dtype != torch.bfloat16:
            # compressed-tensors always decodes to bf16; ours rounds once from fp32 to the compute dtype.
            from unsloth.kernels.nvfp4 import nvfp4_dequantize
            with torch.inference_mode(False), torch.no_grad():
                dense = nvfp4_dequantize(
                    self.weight_packed, self.weight_scale, self.weight_global_scale, dtype
                )
        self.__dict__.pop("forward", None)
        self.__dict__.pop("_unsloth_lora_add", None)
        self.__class__ = torch.nn.Linear
        self._unsloth_compressed_tensors_nvfp4 = False
        _decompress_like_a_full_load(self, dense)
        return self


_CT_QUANT_PARAMS = (
    "weight_scale",
    "weight_global_scale",
    "weight_zero_point",
    "input_global_scale",
    "input_scale",
)


def _decompress_like_a_full_load(module, dense = None):
    """The layer joins the config's ignore list, so save_pretrained writes a checkpoint that reloads."""
    try:
        from compressed_tensors.compressors import decompress_module
    except ImportError:
        decompress_module = None  # compressed-tensors < 0.13
    with torch.inference_mode(False), torch.no_grad():
        if dense is None and _is_packed_int8_embedding(module):
            # Its cache would keep the packed table alive on the card.
            _remove_same_device_compressed_tensors_offload(module)
            dense = _decode_packed_int8_embedding(module)
        if dense is not None:
            module._parameters.pop("weight_packed", None)
            module.weight = torch.nn.Parameter(dense, requires_grad = False)
        elif (
            decompress_module is not None
            and getattr(module, "quantization_scheme", None) is not None
        ):
            decompress_module(module)
        else:
            # decompress_module skips modules with no quantization_scheme (and may be absent), so decode them here.
            _dequantize_in_place_without_compressed_tensors(module)
    _leave_compressed_tensors_out(module)


def _leave_compressed_tensors_out(module):
    hook = _accelerate_offload_hook(module)
    for name in _CT_QUANT_PARAMS:
        module._parameters.pop(name, None)
        if hook is not None:
            hook.original_devices.pop(name, None)  # Else taking the hook off fails.
    for attr in ("quantization_scheme", "quantization_status"):
        module.__dict__.pop(attr, None)
    for p in module.parameters(recurse = False):
        p.requires_grad_(False)
    _ignore_compressed_tensors_module(
        getattr(module, "_unsloth_ct_config", None), getattr(module, "_unsloth_ct_name", None)
    )


def _ignore_compressed_tensors_module(config, name):
    ct_config = getattr(config, "quantization_config", None)
    if ct_config is None or name is None:
        return
    if getattr(ct_config, "ignore", None) is None:
        ct_config.ignore = []
    if name not in ct_config.ignore:
        ct_config.ignore.append(name)


def _is_packed_int8_embedding(module):
    """Matches the packed Gemma 4 E2B / E4B NVFP4 table: int8 codes in int32 words, one scale per row."""
    weights = getattr(getattr(module, "quantization_scheme", None), "weights", None)
    if weights is None or not isinstance(module, torch.nn.Embedding):
        return False
    packed, scale, shape = (
        getattr(module, name, None) for name in ("weight_packed", "weight_scale", "weight_shape")
    )
    return (
        all(isinstance(t, torch.Tensor) for t in (packed, scale, shape))
        and str(getattr(weights.type, "value", weights.type)) == "int"
        and weights.num_bits == 8
        and weights.symmetric
        and packed.device.type != "meta"
        and packed.dtype == torch.int32
        and packed.dim() == 2
        and scale.is_floating_point()
        and tuple(scale.shape) == (packed.shape[0], 1)
        and int(shape[0]) == packed.shape[0]
    )


_EMBEDDING_DECODE_VALUES = 64 << 20


def _decode_packed_int8_embedding(module):
    """Decodes in row blocks: compressed-tensors decodes in one float32 piece, which can run out of GPU memory."""
    packed, scale = module.weight_packed.data, module.weight_scale.data
    rows, columns = (int(n) for n in module.weight_shape)
    device, dtype = packed.device, scale.dtype
    if device.type == "cuda":
        from ._utils import usable_cuda_bytes
        room = rows * columns * dtype.itemsize + 8 * _EMBEDDING_DECODE_VALUES
        if usable_cuda_bytes(device) < room:
            packed = packed.cpu()
            module._parameters.pop("weight_packed", None)
            clean_gpu_cache()
    try:
        weight = torch.empty((rows, columns), dtype = dtype, device = device)
    except out_of_memory_errors() as error:
        name = getattr(module, "_unsloth_ct_name", None) or "an embedding table"
        size = rows * columns * dtype.itemsize / 2**30
        raise torch.cuda.OutOfMemoryError(
            f"`{name}` needs {size:.2f} GiB in 16-bit. {error}"
        ) from error
    step = max(_EMBEDDING_DECODE_VALUES // max(columns, 1), 1)
    for start in range(0, rows, step):
        block = slice(start, min(start + step, rows))
        codes = packed[block].to(device).contiguous().view(torch.uint8)[:, :columns]
        # Stored with 128 added. A float32 product of 8-bit factors is exact, so this rounds once.
        weight[block] = codes.to(torch.float32).sub_(128).mul_(scale[block].to(torch.float32))
    return weight


def _raise_out_of_memory(error):
    """A layer decoded halfway leaves a model that fails later and elsewhere: stop at the cause."""
    if is_out_of_memory(error):
        raise torch.cuda.OutOfMemoryError(
            "Unsloth: not enough GPU memory to decode the quantized layers of this checkpoint after loading it. "
            f"Free GPU memory or use a card with more. {error}"
        ) from error


def _dequantize_in_place_without_compressed_tensors(module):
    dtype = getattr(module, "_unsloth_nvfp4_dtype", None) or getattr(
        module, "_unsloth_ct_compute_dtype", torch.bfloat16
    )
    if isinstance(getattr(module, "weight_packed", None), torch.Tensor):
        from unsloth.kernels.nvfp4 import nvfp4_dequantize
        W = nvfp4_dequantize(
            module.weight_packed, module.weight_scale, module.weight_global_scale, dtype
        )
        module._parameters.pop("weight_packed", None)
    else:
        from unsloth.kernels.fp8 import weight_dequant
        W = weight_dequant(module.weight, module.weight_scale, dtype)
    module.weight = torch.nn.Parameter(W, requires_grad = False)


def _tag_compressed_tensors_modules(model):
    config = getattr(getattr(model, "config", None), "quantization_config", None)
    for name, module in model.named_modules():
        if module.__dict__.pop("_unsloth_ct_ignore_on_save", False):
            _ignore_compressed_tensors_module(config, name)
        if getattr(module, "quantization_scheme", None) is not None:
            module._unsloth_ct_name = name
            module._unsloth_ct_config = config


def _routed_dense_weight(module):
    if isinstance(module, _UnslothNVFP4Linear):
        from unsloth.kernels.nvfp4 import nvfp4_dequantize
        return nvfp4_dequantize(
            module.weight_packed,
            module.weight_scale,
            module.weight_global_scale,
            getattr(module, "_unsloth_nvfp4_dtype", torch.bfloat16),
        )
    if getattr(module, "_unsloth_compressed_tensors_fp8", False):
        from unsloth.kernels.fp8 import weight_dequant
        return weight_dequant(
            module.weight,
            module.weight_scale,
            getattr(module, "_unsloth_ct_compute_dtype", torch.bfloat16),
        )
    return _native_fp8_dense_weight(module)


def _native_fp8_dense_weight(module):
    """Dense weight of a native fp8 linear, else None: PEFT's DoRA would read the raw float8."""
    weight = getattr(module, "weight", None)
    if not isinstance(weight, torch.Tensor) or weight.dtype not in _FP8_DTYPES or weight.ndim != 2:
        return None
    scale = None
    for name in ("weight_scale_inv", "weight_scale"):
        candidate = getattr(module, name, None)
        if isinstance(candidate, torch.Tensor):
            scale = candidate
            break
    if scale is None:
        return None
    bias = getattr(module, "bias", None)
    dtype = getattr(module, "_unsloth_ct_compute_dtype", None) or (
        bias.dtype
        if isinstance(bias, torch.Tensor) and bias.dtype in (torch.float16, torch.bfloat16)
        else torch.bfloat16
    )
    from unsloth.kernels.fp8 import (
        _blockwise_weight_dequant_any_shape,
        _torch_blockwise_dequant,
        weight_dequant,
    )

    block_size = getattr(module, "block_size", None)
    # Block scales use the module's block_size, even with a single block column.
    if block_size is not None and scale.ndim == 2 and scale.numel() > 1:
        block_size = [int(block_size[0]), int(block_size[1])]
        # The Triton kernel is CUDA / ROCm only; a CPU-resident weight takes the torch expansion.
        dequant = (
            _blockwise_weight_dequant_any_shape if weight.is_cuda else _torch_blockwise_dequant
        )
        return dequant(weight, scale, block_size, dtype)
    return weight_dequant(weight, scale, dtype)


def _patch_peft_for_native_fp8(model):
    try:
        modules = model.modules()
    except Exception:
        return False
    for module in modules:
        if getattr(type(module), "_unsloth_mxfp4_packed_linear", False):
            continue  # Packed GGUF / MXFP4, never fp8; `weight` decodes the whole matrix
        weight = getattr(module, "weight", None)
        if (
            isinstance(weight, torch.Tensor)
            and weight.dtype in _FP8_DTYPES
            and any(
                isinstance(getattr(module, name, None), torch.Tensor)
                for name in ("weight_scale_inv", "weight_scale")
            )
        ):
            _patch_peft_for_routed_compressed_tensors()
            _patch_peft_adapter_dtype_for_fp8()
            return True
    return False


def _patch_peft_adapter_dtype_for_fp8():
    """PEFT casts new adapters to the base weight's dtype: an fp8 base would round the fp32 init to fp8."""
    try:
        from peft.tuners.tuners_utils import BaseTunerLayer
    except Exception:
        return
    move = BaseTunerLayer._move_adapter_to_device_of_base_layer
    if getattr(move, "_unsloth_fp8", False):
        return

    @functools.wraps(move)
    def patched_move(
        self,
        adapter_name,
        device = None,
    ):
        base = self.get_base_layer()
        if getattr(type(base), "_unsloth_mxfp4_packed_linear", False):
            return move(self, adapter_name, device)
        weight = getattr(base, "weight", None)
        if not isinstance(weight, torch.Tensor) or weight.dtype not in _FP8_DTYPES:
            return move(self, adapter_name, device)
        target = device if device is not None else weight.device
        for name in self.adapter_layer_names + self.other_param_names:
            layer = getattr(self, name, None)
            if not isinstance(layer, torch.nn.Module) or adapter_name not in layer:
                continue
            if any(p.device.type == "meta" for p in layer.parameters()):
                continue
            # Device only: the adapter keeps its init dtype.
            layer[adapter_name] = layer[adapter_name].to(target)

    patched_move._unsloth_fp8 = True
    BaseTunerLayer._move_adapter_to_device_of_base_layer = patched_move


def _dequantize_routed_linear_(module):
    if isinstance(module, _UnslothNVFP4Linear):
        return module.dequantize_()
    if getattr(module, "_unsloth_compressed_tensors_fp8", False):
        if "_unsloth_fp8_lora" in module.__dict__:
            # The int8 base's master weight must come back before the layer goes dense.
            from unsloth.kernels.fp8_lora import detach_fp8_lora_base
            detach_fp8_lora_base(module)
        module.__dict__.pop("forward", None)
        module.__dict__.pop("_apply", None)
        module._unsloth_compressed_tensors_fp8 = False
        dtype = getattr(module, "_unsloth_ct_compute_dtype", None)
        scale = module._parameters.get("weight_scale")
        if (
            dtype is not None
            and scale is not None
            and scale.is_floating_point()
            and scale.dtype not in (dtype, torch.float32, torch.float64)
        ):
            # compressed-tensors decodes in the scale's dtype: fp32 is exact, so the cast below rounds once.
            module._parameters["weight_scale"] = torch.nn.Parameter(
                scale.data.float(), requires_grad = False
            )
        _decompress_like_a_full_load(module)
        # The decompressed weight takes the scale's dtype, which can differ from the compute dtype after a cast.
        weight = module._parameters.get("weight")
        if (
            dtype is not None
            and weight is not None
            and weight.is_floating_point()
            and weight.dtype != dtype
        ):
            module._parameters["weight"] = torch.nn.Parameter(
                weight.data.to(dtype), requires_grad = False
            )
    return module


_NATIVE_FP8_SCALE_NAMES = (
    "weight_scale_inv",
    "weight_scale",
    "input_scale",
    "input_scale_ub",
    "activation_scale",
)


def _become_dense_linear(module, weight):
    if not hasattr(module, "_hf_hook"):
        module.__dict__.pop("forward", None)
    old = module.__dict__.get("_old_forward")
    hooked = old is not None and getattr(old, "__func__", None) is type(module).forward
    module.__class__ = torch.nn.Linear
    if hooked:
        module._old_forward = types.MethodType(torch.nn.Linear.forward, module)
    module.weight = torch.nn.Parameter(weight, requires_grad = False)


def _dequantize_bnb_linear_(module):
    from peft.utils.integrations import dequantize_module_weight
    from .llama import _keep_input_dtype

    weight, bias = module.weight, module.bias
    dtype = bias.dtype if bias is not None else getattr(module, "compute_dtype", None)
    # bnb_4bit_quant_storage can hold the packed codes in a float dtype.
    unpacked = weight.is_floating_point() and getattr(weight, "quant_state", None) is None
    dense = weight.data if unpacked else dequantize_module_weight(module).data
    # The int8 `state` holds the packed weight, and PEFT would copy it along.
    for name in ("state", "quant_state"):
        module.__dict__.pop(name, None)
    _become_dense_linear(module, dense.to(dtype or torch.float32))
    _keep_input_dtype(module)


def _decode_expert_stacks_(module):
    """Decode the FP8 and bnb 4-bit expert stacks a module holds itself, not in a linear layer."""
    from .lora_merge import _FP8_STACKS, _densify_fp8_stack

    dtype = getattr(getattr(module, "config", None), "dtype", None)
    if dtype not in (torch.float16, torch.float32):
        dtype = torch.bfloat16
    count = 0
    for name, param in list(module._parameters.items()):
        if param is None or name == "weight":
            continue
        fp8 = param.element_size() == 1 and f"{name}_scale_inv" in module._parameters
        state = getattr(param, "quant_state", None)
        shape = getattr(param, "_original_shape", None) or getattr(state, "shape", None) or ()
        if not fp8 and not (type(param).__name__ == "Params4bit" and len(shape) == 3):
            continue
        # An evicted layer holds a placeholder, a sharded load only this rank's part.
        if (
            param.numel() == 0
            or param.untyped_storage().nbytes() < param.numel() * param.element_size()
            or any("preload" in key for key in param.__dict__)
        ):
            raise ValueError(
                f"Unsloth: modules_to_save needs the whole `{name}` of {type(module).__name__}, but offload_layers "
                "or a sharded load keeps it elsewhere. Load the model without them."
            )
        if fp8:
            if not _densify_fp8_stack(module, name, dtype):
                raise ValueError(f"Unsloth: modules_to_save cannot decode the FP8 weight `{name}`.")
            module.__dict__.pop(_FP8_STACKS)
        else:
            from unsloth_zoo.temporary_patches.moe_utils_bnb4bit import (
                _dequantize_bnb4bit_expert_weights,
            )
            dense = _dequantize_bnb4bit_expert_weights(param, state.dtype)
            module._parameters[name] = torch.nn.Parameter(dense, requires_grad = False)
        count += 1
    return count


def _densify_packed_for_modules_to_save(module):
    """Decode packed weights under `module` in place: PEFT's modules_to_save copies and unfreezes the module."""
    if not isinstance(module, torch.nn.Module):
        return 0
    int4 = sys.modules.get("unsloth.models.compressed_tensors_int4")
    mxfp4 = sys.modules.get("unsloth.models.mxfp4_compressed_linear")
    count = 0
    for sub in list(module.modules()):
        if isinstance(sub, _UnslothNVFP4Linear) or getattr(
            sub, "_unsloth_compressed_tensors_fp8", False
        ):
            _dequantize_routed_linear_(sub)
            count += 1
            continue
        if int4 is not None and isinstance(sub, int4.Int4PackedLinear):
            int4._densify(sub, stash_packed = False)
            count += 1
            continue
        if mxfp4 is not None and isinstance(sub, mxfp4.Mxfp4PackedLinear):
            mxfp4._densify(sub, stash_packed = False)
            count += 1
            continue
        weight = sub._parameters.get("weight")
        if (
            isinstance(sub, torch.nn.Linear)
            and isinstance(weight, torch.Tensor)
            and weight.dtype in _FP8_DTYPES
        ):
            dense = _native_fp8_dense_weight(sub)
            if dense is not None:
                for name in _NATIVE_FP8_SCALE_NAMES:
                    sub._parameters.pop(name, None)
                    sub._buffers.pop(name, None)
                _become_dense_linear(sub, dense)
                count += 1
                continue
        if type(weight).__name__ in ("Params4bit", "Int8Params") and isinstance(
            sub, torch.nn.Linear
        ):
            _dequantize_bnb_linear_(sub)
            count += 1
            continue
        count += _decode_expert_stacks_(sub)
        for name, param in list(sub._parameters.items()):
            if getattr(param, "packed_format", None) in ("nvfp4", "mxfp8", "fp8_block"):
                dtype = param.packed_dtype
            elif hasattr(param, "mxfp4_scales"):
                dtype = param.mxfp4_dtype
            else:
                continue
            sub._parameters[name] = torch.nn.Parameter(
                param.dequantize(dtype = dtype), requires_grad = False
            )
            count += 1
    return count


def _patch_peft_modules_to_save_for_packed():
    try:
        from peft.utils.other import ModulesToSaveWrapper
    except Exception:
        return False
    if getattr(ModulesToSaveWrapper, "_unsloth_packed_densify", False):
        return True
    original_init = ModulesToSaveWrapper.__init__

    @functools.wraps(original_init)
    def __init__(self, module_to_save, *args, **kwargs):
        _densify_packed_for_modules_to_save(module_to_save)
        return original_init(self, module_to_save, *args, **kwargs)

    ModulesToSaveWrapper.__init__ = __init__
    ModulesToSaveWrapper._unsloth_packed_densify = True
    return True


_patch_peft_modules_to_save_for_packed()


def _patch_peft_for_routed_compressed_tensors():
    """PEFT merges add a dense delta into base_layer.weight and DoRA reads it: give both the dense weight."""
    try:
        from peft.tuners.lora import layer as lora_layer
    except Exception:
        return
    merge = lora_layer.Linear.merge
    if not getattr(merge, "_unsloth_routed", False):

        @functools.wraps(merge)
        def patched_merge(self, *args, **kwargs):
            _dequantize_routed_linear_(self.get_base_layer())
            return merge(self, *args, **kwargs)

        patched_merge._unsloth_routed = True
        lora_layer.Linear.merge = patched_merge
    # These PEFT inits read or rewrite the dense base weight or its dtype.
    for init in (
        "pissa_init",
        "olora_init",
        "corda_init",
        "loftq_init",
        "orthogonal_init",
        "lora_ga_init",
    ):
        original = getattr(lora_layer.LoraLayer, init, None)
        if original is None or getattr(original, "_unsloth_routed", False):
            continue

        def patched_init(
            self,
            *args,
            _original = original,
            **kwargs,
        ):
            _dequantize_routed_linear_(self.get_base_layer())
            return _original(self, *args, **kwargs)

        patched_init = functools.wraps(original)(patched_init)
        patched_init._unsloth_routed = True
        setattr(lora_layer.LoraLayer, init, patched_init)
    # LoRA-GA / CorDA preprocessing reads each target's weight before get_peft_model.
    for module_name, attr in (("loraga", "get_target_modules"), ("corda", "target_modules")):
        try:
            owner = importlib.import_module("peft.tuners.lora." + module_name)
        except Exception:
            continue
        targets = getattr(owner, attr, None)
        if targets is None or getattr(targets, "_unsloth_routed", False):
            continue

        def patched_targets(
            *args,
            _targets = targets,
            **kwargs,
        ):
            for name, module in _targets(*args, **kwargs):
                yield name, _dequantize_routed_linear_(module)

        patched_targets = functools.wraps(targets)(patched_targets)
        patched_targets._unsloth_routed = True
        setattr(owner, attr, patched_targets)
    try:
        from peft.tuners.lora import dora
    except Exception:
        return
    dequantize = getattr(dora, "dequantize_module_weight", None)
    if dequantize is not None and not getattr(dequantize, "_unsloth_routed", False):

        @functools.wraps(dequantize)
        def patched_dequantize(module):
            W = _routed_dense_weight(module)
            return dequantize(module) if W is None else W

        patched_dequantize._unsloth_routed = True
        dora.dequantize_module_weight = patched_dequantize
    update_layer = dora.DoraLinearLayer.update_layer
    if not getattr(update_layer, "_unsloth_routed", False):

        @functools.wraps(update_layer)
        def patched_update_layer(self, *, base_layer, lora_A, lora_B, **kwargs):
            # PEFT has cast new adapters to an FP8 base's float8 dtype; DoRA multiplies them right away.
            for p in (lora_A, lora_B):
                if isinstance(p, torch.Tensor) and p.dtype in _FP8_DTYPES:
                    p.data = p.data.to(torch.float32)
            return update_layer(self, base_layer = base_layer, lora_A = lora_A, lora_B = lora_B, **kwargs)

        patched_update_layer._unsloth_routed = True
        dora.DoraLinearLayer.update_layer = patched_update_layer


def _route_compressed_tensors_nvfp4_to_unsloth(model):
    """Keep NVFP4 weights packed and run them W4A16; decompress or FP8-route the rest."""
    if os.environ.get("UNSLOTH_COMPRESSED_TENSORS_NVFP4_KERNELS", "1") == "0":
        return 0
    if getattr(getattr(model, "config", None), "quantization_config", None) is None:
        return 0
    try:
        from compressed_tensors.compressors import decompress_module
    except Exception:
        decompress_module = None
    # The fused CE loss and decode read lm_head.weight directly, so an NVFP4 lm_head is decompressed too.
    get_output_embeddings = getattr(model, "get_output_embeddings", None)
    lm_head = get_output_embeddings() if callable(get_output_embeddings) else None
    nvfp4, others = [], []
    for module in model.modules():
        scheme = getattr(module, "quantization_scheme", None)
        if scheme is None or getattr(scheme, "weights", None) is None:
            continue
        if str(getattr(getattr(module, "quantization_status", None), "value", "")) != "compressed":
            continue
        if (
            module is not lm_head
            and _nvfp4_scheme_supported(scheme)
            and _nvfp4_module_routable(module)
        ):
            nvfp4.append(module)
        else:
            others.append(module)
    if not nvfp4:
        return 0
    if others and decompress_module is None:
        print(
            "Unsloth: this compressed-tensors has no per-module decompress; decompressing the NVFP4 layers too."
        )
        return 0
    compute_dtype = _fp8_dequant_target_dtype(model)
    # The FP8 kernels dequantize to bf16, so an fp16 model keeps its FP8 layers decompressed by default.
    fp8_routed = (
        _route_compressed_tensors_fp8_to_unsloth(
            model, skip = set(nvfp4), default = "1" if compute_dtype == torch.bfloat16 else "0"
        )
        if others
        else 0
    )
    if others and not fp8_routed:
        try:
            with torch.inference_mode(False), torch.no_grad():
                for module in others:
                    _decompress_like_a_full_load(module)
                    _remove_same_device_compressed_tensors_offload(module)
        except Exception as e:
            _raise_out_of_memory(e)
            print(f"Unsloth: could not decompress the non-NVFP4 compressed-tensors layers ({e}).")
            return 0
    for module in nvfp4:
        for name in ("weight_packed", "weight_scale", "weight_global_scale", "input_global_scale"):
            param = getattr(module, name, None)
            if isinstance(param, torch.Tensor):
                param.requires_grad_(False)
        module.__class__ = _UnslothNVFP4Linear
        module._unsloth_nvfp4_dtype = compute_dtype
        module.__dict__.pop("forward", None)
        module._unsloth_compressed_tensors_nvfp4 = True
    _remove_compressed_tensors_decompress_hook(model)
    _patch_peft_for_routed_compressed_tensors()
    model._unsloth_compressed_tensors_nvfp4 = len(nvfp4)
    return len(nvfp4)


_FP8_DEQUANT_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _has_fp8_scale_attr(module):
    return any(
        isinstance(getattr(module, name, None), torch.Tensor)
        for name in ("weight_scale_inv", "weight_scale")
    )


def _fp8_dequant_target_dtype(model, dtype = None):
    candidates = [dtype]
    config = getattr(model, "config", None)
    candidates += [getattr(config, "dtype", None), getattr(config, "torch_dtype", None)]
    try:
        candidates.append(model.get_input_embeddings().weight.dtype)
    except Exception:
        pass
    for candidate in candidates:
        if isinstance(candidate, str):
            candidate = getattr(torch, candidate.replace("torch.", ""), None)
        if candidate in _FP8_DEQUANT_DTYPES:
            return candidate
    return torch.bfloat16


def _holds_raw_fp8_values(tensor, chunk_elements = 1 << 24):
    """True if every value lies on the e4m3/e5m2 grid; a folded-in scale falls off it, so never scale twice."""
    if tensor.dtype in _FP8_DTYPES:
        return True
    if tensor.dtype not in _FP8_DEQUANT_DTYPES:
        return False
    flat = tensor.detach().reshape(-1)
    for fp8 in _FP8_DTYPES:
        for start in range(0, flat.numel(), chunk_elements):
            chunk = flat[start : start + chunk_elements]
            if not torch.equal(chunk.to(fp8).to(chunk.dtype), chunk):
                break
        else:
            return True
    return False


def _apply_fp8_block_scale(weight, scale, bs0, bs1):
    out_features, in_features = weight.shape
    out_blocks = (out_features + bs0 - 1) // bs0
    in_blocks = (in_features + bs1 - 1) // bs1
    if out_features % bs0 == 0 and in_features % bs1 == 0:
        # In place on block views: a full expanded fp32 scale + copy can OOM.
        weight.view(out_blocks, bs0, in_blocks, bs1).mul_(scale[:, None, :, None])
        return weight
    scale_expanded = scale.repeat_interleave(bs0, dim = 0).repeat_interleave(bs1, dim = 1)[
        :out_features, :in_features
    ]
    return (weight.to(torch.float32) * scale_expanded).to(weight.dtype)


def _accelerate_offload_store(model):
    for module in model.modules():
        hook = getattr(module, "_hf_hook", None)
        if hook is None:
            continue
        for h in getattr(hook, "hooks", None) or (hook,):
            weights_map = getattr(h, "weights_map", None)
            if weights_map is None:
                continue
            return getattr(weights_map, "dataset", weights_map)
    return None


def _offload_store_has(store, key):
    # `key in OffloadedWeightsLoader` would read the disk tensor.
    keys = getattr(store, "all_keys", None)
    if keys is not None:
        return key in keys
    try:
        return key in store
    except Exception:
        return False


def _offload_store_set(store, key, value):
    state_dict = getattr(store, "state_dict", None)
    index = getattr(store, "index", None)
    save_folder = getattr(store, "save_folder", None)
    if (
        save_folder
        and isinstance(index, dict)
        and key in index
        and not (isinstance(state_dict, dict) and key in state_dict)
    ):
        # Write a new .dat: the index entry may point at the read-only checkpoint.
        from accelerate.utils import offload_weight
        offload_weight(value.detach().cpu(), key, save_folder, index = index)
        return
    # OffloadedWeightsLoader checks state_dict before the disk index, so this overrides cpu tensors.
    if isinstance(state_dict, dict):
        state_dict[key] = value
    elif isinstance(store, dict):
        store[key] = value
    else:
        raise TypeError(f"Unsloth: cannot write offloaded tensor into {type(store).__name__}")


def _dequantize_multihead_attention_out_proj(model):
    """nn.MultiheadAttention passes out_proj.weight straight to F.linear, which fails on bitsandbytes 4-bit (#2672)."""
    try:
        import bitsandbytes as bnb
    except Exception:
        return 0
    n = 0
    for module in model.modules():
        if not isinstance(module, torch.nn.MultiheadAttention):
            continue
        out_proj = module.out_proj
        quant_state = getattr(getattr(out_proj, "weight", None), "quant_state", None)
        if not isinstance(out_proj, bnb.nn.Linear4bit) or quant_state is None:
            continue
        dtype = (
            module.in_proj_weight.dtype if module.in_proj_weight is not None else quant_state.dtype
        )
        weight = bnb.functional.dequantize_4bit(out_proj.weight.data, quant_state).to(dtype)
        new = torch.nn.modules.linear.NonDynamicallyQuantizableLinear(
            out_proj.in_features,
            out_proj.out_features,
            bias = out_proj.bias is not None,
            device = "meta",
        )
        new.weight = torch.nn.Parameter(weight, requires_grad = False)
        if out_proj.bias is not None:
            new.bias = out_proj.bias
        if hasattr(out_proj, "_hf_hook"):
            from accelerate.hooks import add_hook_to_module
            add_hook_to_module(new, out_proj._hf_hook)
        module.out_proj = new
        n += 1
    return n


def _restore_dropped_fp8_scales(
    model,
    model_name,
    *,
    local_files_only = False,
    token = None,
    revision = None,
    subfolder = None,
    cache_dir = None,
    variant = None,
    dtype = None,
):
    """Re-apply block-fp8 `weight_scale_inv` tensors that transformers dropped on load (issue #6200)."""
    try:
        block = _fp8_block_size_from_config(model)
        if block is None or not _FP8_DTYPES:
            return (0, 0)
        # A variant load reads variant-named files; skip to avoid applying default scales to them.
        if variant:
            return (0, 0)
        # No fp8 params means the checkpoint was dequantized on purpose; rescaling would corrupt it.
        if not any(p.dtype in _FP8_DTYPES for p in model.parameters()):
            return (0, 0)
        weight_map = _load_fp8_weight_map(
            model_name,
            local_files_only,
            token,
            revision,
            subfolder,
            cache_dir,
            config = getattr(model, "config", None),
        )
        if not weight_map:
            return (0, 0)

        scale_keys = {k: v for k, v in weight_map.items() if k.endswith(".weight_scale_inv")}
        if not scale_keys:
            return (0, 0)

        module_by_name = dict(model.named_modules())
        name_by_module = {id(m): n for n, m in module_by_name.items()}
        _unset = object()
        offload_store = _unset
        bs0, bs1 = block
        restored = 0
        skipped = 0
        failed = 0
        offloaded = 0
        shard_cache = {}
        for scale_key, shard in scale_keys.items():
            base = scale_key[: -len(".weight_scale_inv")]
            module = _match_fp8_module(module_by_name, base)
            if module is None:
                continue
            weight = getattr(module, "weight", None)
            if not isinstance(weight, torch.Tensor) or weight.ndim != 2:
                continue
            if weight.dtype in _FP8_DTYPES and _has_fp8_scale_attr(module):
                skipped += 1
                continue
            store_key = None
            if weight.device.type == "meta":
                if offload_store is _unset:
                    offload_store = _accelerate_offload_store(model)
                    _keep_restored_layers_on_disk(model, offload_store)
                store_key = f"{name_by_module.get(id(module), '')}.weight"
                if offload_store is None or not _offload_store_has(offload_store, store_key):
                    offloaded += 1
                    continue
            orphan_fp8 = weight.dtype in _FP8_DTYPES

            try:
                if shard not in shard_cache:
                    from safetensors import safe_open
                    shard_path = _resolve_fp8_shard(
                        model_name,
                        shard,
                        local_files_only,
                        token,
                        revision,
                        subfolder,
                        cache_dir,
                    )
                    shard_cache[shard] = safe_open(shard_path, framework = "pt")
                scale = shard_cache[shard].get_tensor(scale_key).to(torch.float32)

                out_features, in_features = weight.shape
                out_blocks = (out_features + bs0 - 1) // bs0
                in_blocks = (in_features + bs1 - 1) // bs1
                if tuple(scale.shape) == (out_blocks, in_blocks):
                    pass
                elif tuple(scale.shape) == (in_blocks, out_blocks) and out_blocks != in_blocks:
                    # Transposed block layout.
                    scale = scale.t().contiguous()
                else:
                    continue
                stored = None
                if store_key is not None:
                    stored = offload_store[store_key]
                    if tuple(stored.shape) != tuple(weight.shape):
                        continue
                    orphan_fp8 = stored.dtype in _FP8_DTYPES
                source = stored if stored is not None else weight
                if source.is_floating_point() and not _holds_raw_fp8_values(source):
                    # Scale already folded in: never double-scale.
                    skipped += 1
                    continue
                target = _fp8_dequant_target_dtype(model, dtype) if orphan_fp8 else weight.dtype
                with torch.no_grad():
                    if store_key is not None:
                        # Copy: the stored tensor can be a read-only disk memmap.
                        value = stored.to(dtype = target, copy = True)
                        value = _apply_fp8_block_scale(value, scale.to(value.device), bs0, bs1)
                        _offload_store_set(offload_store, store_key, value)
                        if weight.dtype != target:
                            # accelerate casts the stored value to the placeholder dtype.
                            module.weight.data = torch.empty_like(weight, dtype = target)
                    else:
                        # Swap in once so an OOM leaves the weight untouched, not widened but unscaled.
                        value = weight.data.to(target) if orphan_fp8 else weight.data
                        module.weight.data = _apply_fp8_block_scale(
                            value, scale.to(weight.device), bs0, bs1
                        )
                restored += 1
            except Exception:
                failed += 1
                continue

        if restored > 0:
            print(f"Unsloth: Restored {restored} dropped FP8 weight_scale_inv tensor(s) on load")
        if failed > 0:
            print(f"Unsloth: {failed} dropped FP8 weight_scale_inv tensor(s) could not be restored")
        if offloaded > 0:
            print(
                f"Unsloth: {offloaded} dropped FP8 weight_scale_inv tensor(s) skipped because the "
                "layer is offloaded outside accelerate's weights map; load without offload so the scales can be restored"
            )
        return (restored, skipped)
    except Exception:
        return (0, 0)


def _forward_calls_checkpointing(cls):
    import inspect
    try:
        source = inspect.getsource(cls.forward)
    except Exception:
        return True  # cannot read it: assume it does and change nothing
    return "_gradient_checkpointing_func" in source or "checkpoint(" in source


def _checkpointed_layer_forward(original):
    @functools.wraps(original)
    def forward(self, *args, **kwargs):
        holder = self.__dict__.get("_unsloth_gradient_checkpointing_holder")
        holder = holder() if holder is not None else None
        if (
            not self.training
            or holder is None
            or not getattr(holder, "gradient_checkpointing", False)
            # gradient_checkpointing_enable(every_n_layers = N) marks the layers it leaves out.
            or self.__dict__.get("_unsloth_every_n_skip", False)
            or not torch.is_grad_enabled()
            # A cache would be written a second time by the recompute.
            or kwargs.get("past_key_value") is not None
            or get_cache_kwarg(kwargs) is not None
        ):
            return original(self, *args, **kwargs)
        if not args and "hidden_states" in kwargs:
            # A reentrant checkpoint only tracks gradients through positional tensors.
            args = (kwargs.pop("hidden_states"),)
        # Grad-requiring kwargs go positional: a closure ties recompute to earlier layers.
        grad_keys = [k for k, v in kwargs.items() if torch.is_tensor(v) and v.requires_grad]
        n_args = len(args)
        grad_values = tuple(kwargs.pop(k) for k in grad_keys)

        def run(*inputs):
            return original(
                self, *inputs[:n_args], **kwargs, **dict(zip(grad_keys, inputs[n_args:]))
            )

        # gradient_checkpointing_enable()'s function: keeps offloading and the caller's use_reentrant.
        checkpoint = getattr(holder, "_gradient_checkpointing_func", None)
        if checkpoint is None:
            return torch.utils.checkpoint.checkpoint(run, *args, *grad_values, use_reentrant = False)
        return checkpoint(run, *args, *grad_values)

    forward._unsloth_manual_checkpoint = True
    return forward


def install_remote_gradient_checkpointing(model, verbose = True):
    """Wrap decoder layers of remote-code backbones whose loop ignores `self.gradient_checkpointing`."""
    import types
    import weakref

    try:
        from transformers.modeling_layers import GradientCheckpointingLayer
    except Exception:
        GradientCheckpointingLayer = ()
    wrapped = []
    for _, holder in model.named_modules():
        holder_cls = type(holder)
        if "transformers_modules" not in (getattr(holder_cls, "__module__", "") or ""):
            continue
        if not hasattr(holder, "gradient_checkpointing"):
            continue
        layers = getattr(holder, "layers", None)
        if not isinstance(layers, torch.nn.ModuleList) or len(layers) == 0:
            continue
        if _forward_calls_checkpointing(holder_cls):
            continue
        for layer in layers:
            cls = type(layer)
            if GradientCheckpointingLayer and isinstance(layer, GradientCheckpointingLayer):
                continue
            layer.__dict__["_unsloth_gradient_checkpointing_holder"] = weakref.ref(holder)
            if not getattr(cls.__dict__.get("forward"), "_unsloth_manual_checkpoint", False):
                cls.forward = _checkpointed_layer_forward(cls.forward)
                wrapped.append(cls.__name__)
            # device_map hooks keep the bound original in `_old_forward`.
            if "_old_forward" in vars(layer):
                layer._old_forward = types.MethodType(cls.forward, layer)
    wrapped = sorted(set(wrapped))
    if wrapped and verbose:
        print(
            "Unsloth: the remote modeling code never calls a checkpoint function; wrapping "
            + ", ".join(wrapped)
            + " so gradient checkpointing actually saves activations."
        )
    return wrapped


def enable_composite_gradient_checkpointing(model, verbose = True):
    """Mark a remote-code outer class checkpointable when an inner PreTrainedModel is."""
    try:
        from transformers import PreTrainedModel
    except Exception:
        return False
    if not isinstance(model, PreTrainedModel):
        return False
    # Always install: the flag is what transformers checks, the wrapper makes it act.
    install_remote_gradient_checkpointing(model, verbose = verbose)
    if getattr(type(model), "supports_gradient_checkpointing", False):
        return False
    inner = [
        type(m).__name__
        for name, m in model.named_modules()
        if name
        and isinstance(m, PreTrainedModel)
        and getattr(type(m), "supports_gradient_checkpointing", False)
    ]
    if not inner:
        return False
    type(model).supports_gradient_checkpointing = True
    if verbose:
        print(
            f"Unsloth: {type(model).__name__} did not declare gradient checkpointing support but its "
            f"{inner[0]} does; enabling it on the outer model."
        )
    return True


def _move_compressed_tensors_inputs(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device = device)
    if isinstance(value, list):
        return [_move_compressed_tensors_inputs(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(_move_compressed_tensors_inputs(item, device) for item in value)
    from dataclasses import fields, is_dataclass

    if is_dataclass(value):
        return type(value)(
            **{
                field.name: _move_compressed_tensors_inputs(getattr(value, field.name), device)
                for field in fields(value)
            }
        )
    if isinstance(value, dict):
        return {key: _move_compressed_tensors_inputs(item, device) for key, item in value.items()}
    return value


def _align_compressed_tensors_inputs(module, args, kwargs):
    reference = next((p for p in module._parameters.values() if p is not None), None)
    if reference is None:
        reference = next((b for b in module._buffers.values() if b is not None), None)
    if reference is None:
        reference = next(module.parameters(), None)
    if reference is None:
        reference = next(module.buffers(), None)
    if reference is None:
        return args, kwargs
    if len(args) == 1 and not kwargs and isinstance(args[0], torch.Tensor):
        if args[0].device == reference.device:
            return None
        return (args[0].to(device = reference.device),), kwargs
    return _move_compressed_tensors_inputs((args, kwargs), reference.device)


def _compressed_tensors_input_forward(original_forward, module):
    from functools import wraps

    mapping_name, tensor_name = next(
        (
            (mapping, name)
            for mapping in ("_parameters", "_buffers")
            for name, value in getattr(module, mapping).items()
            if value is not None
        ),
        (None, None),
    )

    from_class = type(module).forward is original_forward

    @wraps(original_forward)
    def forward(module, *args, **kwargs):
        # Resolve the class forward per call: block compile swaps it in after load.
        run = type(module).forward if from_class else original_forward
        if (
            mapping_name is not None
            and len(args) == 1
            and not kwargs
            and isinstance(args[0], torch.Tensor)
        ):
            reference = getattr(module, mapping_name).get(tensor_name)
            if reference is not None:
                value = args[0]
                if value.device != reference.device:
                    value = value.to(device = reference.device)
                return run(module, value)
        aligned = _align_compressed_tensors_inputs(module, args, kwargs)
        if aligned is not None:
            args, kwargs = aligned
        return run(module, *args, **kwargs)

    return forward


def _remove_same_device_compressed_tensors_offload(model):
    try:
        from compressed_tensors.offload.cache import OffloadCache
        from compressed_tensors.offload.module import remove_module_offload
    except Exception:
        return 0
    same_device = []
    onload_devices = set()
    for module in model.modules():
        cache = module._parameters
        if not isinstance(cache, OffloadCache):
            continue
        onload = getattr(cache, "onload_device", None)
        offload = getattr(cache, "offload_device", None)
        if onload is not None:
            onload_devices.add(torch.device(onload))
        if onload is None or offload is None or str(offload) == "disk":
            continue
        if torch.device(onload) != torch.device(offload):
            continue
        same_device.append(module)
    split = len(onload_devices) > 1
    for module in same_device:
        remove_module_offload(module)
        # Unsloth's rotary classes answer on their input's device, so they need no wrapper.
        if split and not hasattr(module, "multi_gpu_cos_cached"):
            # The original mover disables autograd and compares data pointers.
            module.forward = _compressed_tensors_input_forward(
                module.forward.__func__, module
            ).__get__(module)
    return len(same_device)


def _is_compressed(module):
    status = module.__dict__.get("quantization_status")
    return str(getattr(status, "value", "")) == "compressed"


def _compressed_tensors_unpacker(model):
    if not any(_is_compressed(module) for module in model.modules()) or any(
        getattr(module, "_unsloth_mxfp4_packed_linear", False) for module in model.modules()
    ):
        return None
    try:
        from compressed_tensors.compressors import decompress_module
    except ImportError:
        return None
    if os.environ.get("UNSLOTH_COMPRESSED_TENSORS_NVFP4_KERNELS", "1") != "0" and any(
        _nvfp4_scheme_supported(module.__dict__.get("quantization_scheme"))
        for module in model.modules()
    ):
        # Routable NVFP4 layers stay packed on disk; the saved config must list the unpacked ones as ignored.
        def unpack(module):
            if not (
                _nvfp4_scheme_supported(module.quantization_scheme)
                and _nvfp4_module_routable(module)
            ):
                _decompress_like_a_full_load(module)
                module._unsloth_ct_ignore_on_save = True

        return unpack
    return decompress_module


def _count_unpacked_weights(state, i):
    owned = getattr(state, "owned_names", {}).get(i)
    declared = getattr(state, "decl", {}).get(i)
    for name, _ in state.layers[i].named_parameters():
        # ModelOpt weights load as `weight` and may stay packed.
        old = name.removesuffix("_packed") if name.endswith("_packed") else f"{name}_packed"
        if owned is not None and old in owned:
            owned.add(name)
        if declared is not None and old in declared:
            declared[name] = declared.pop(old)


def unpack_compressed_tensors_while_loading(state):
    """Unpack each layer before it leaves the card: on disk it has no values left to unpack."""
    evict = state.evict
    unpacker = []

    def unpack_and_evict(i, force = False):
        layer = state.layers[i]
        # A layer that misses only its expert stacks leaves for RAM now: unpacked later, the CPU would do it.
        waiting = getattr(
            state, "waiting", None
        )  # an older unsloth_zoo keeps such a layer on the card
        if i not in {*state.done, *(waiting or ())} and all(
            p.device.type != "meta" or (waiting is not None and "unsloth_packed_" in name)
            for name, p in layer.named_parameters()
        ):
            if not unpacker:
                unpacker.append(_compressed_tensors_unpacker(state.model_ref()))
            if unpacker[0] is None:
                state.evict = evict
            else:
                with torch.inference_mode(False), torch.no_grad():
                    # ModelOpt layers get compressed-tensors' names and scales first.
                    hooks = getattr(state.model_ref(), "_unsloth_before_spill", None) or {}
                    for finish in tuple(hooks.values()):
                        finish(layer)
                    for module in [m for m in layer.modules() if _is_compressed(m)]:
                        unpacker[0](module)
                        if _is_compressed(module):
                            continue
                        _remove_same_device_compressed_tensors_offload(module)
                        module._unsloth_ct_unpacked = True
                        # Else Transformers fills the new weight with random values.
                        for p in module.parameters(recurse = False):
                            p._is_hf_initialized = True
                _count_unpacked_weights(state, i)
        return evict(i, force = force)

    if hasattr(state, "model_ref"):
        state.evict = unpack_and_evict


def _has_decompress_module():
    try:
        from compressed_tensors.compressors import decompress_module  # noqa: F401
    except ImportError:
        return False
    return True


def _decompress_compressed_tensors_model(model):
    """Decompress at load: PEFT skips the first-forward hook, and in `generate` it yields inference tensors."""
    if getattr(model, "_unsloth_compressed_tensors_fp8", 0) or getattr(
        model, "_unsloth_compressed_tensors_nvfp4", 0
    ):
        return False
    quant_config = getattr(getattr(model, "config", None), "quantization_config", None)
    if isinstance(quant_config, dict):
        method = quant_config.get("quant_method", None)
    else:
        method = getattr(quant_config, "quant_method", None)
    if getattr(method, "value", method) != "compressed-tensors":
        return False
    # MXFP4 kept packed on purpose (all-or-nothing plan): decompress_model would drop weight_packed.
    if any(getattr(module, "_unsloth_mxfp4_packed_linear", False) for module in model.modules()):
        return False
    unpacked = [m for m in model.modules() if m.__dict__.pop("_unsloth_ct_unpacked", False)]
    offloaded = any(_accelerate_offload_hook(module) is not None for module in model.modules())
    if not unpacked and not any(
        str(getattr(getattr(module, "quantization_status", None), "value", "")) == "compressed"
        for module in model.modules()
    ):
        if offloaded:
            # Newer compressed-tensors would take away accelerate's hooks in the middle of the first forward.
            _remove_compressed_tensors_decompress_hook(model)
        return False
    compressor = getattr(getattr(model, "hf_quantizer", None), "compressor", None)
    if compressor is None or not hasattr(compressor, "decompress_model"):
        return False
    # fsdp2_load._PRELOAD: a rank's rows from native FSDP2 sharded loading (attribute read, no import).
    preloaded = any(
        getattr(p, "_unsloth_fsdp2_preload", None) is not None for p in model.parameters()
    )
    if preloaded or (
        offloaded
        and _has_decompress_module()
        and not _compressed_tensors_converts_offloading(model)
    ):
        # Not decompress_model: under torch.distributed it broadcasts rank 0's tensors, not each rank's rows, and it
        # replaces accelerate's offloading.
        try:
            from compressed_tensors.compressors import decompress_module
            from compressed_tensors.quantization import QuantizationStatus
            from compressed_tensors.quantization.utils.helpers import is_module_quantized
        except Exception as e:
            print(
                f"Unsloth: could not decompress the compressed-tensors checkpoint after load: {e}"
            )
            return False
        with torch.inference_mode(False), torch.no_grad():
            for module in [m for m in model.modules() if is_module_quantized(m)]:
                if not _is_compressed(module):
                    continue
                if _is_packed_int8_embedding(module):
                    _decompress_like_a_full_load(module)
                    continue
                decompress_module(module, getattr(compressor, "force_compression_format", None))
        if getattr(compressor, "quantization_config", None) is not None:
            compressor.quantization_config.quantization_status = QuantizationStatus.DECOMPRESSED
        _remove_compressed_tensors_decompress_hook(model)
        return True

    def _decompress(module, *args):
        for embedding in [m for m in module.modules() if _is_packed_int8_embedding(m)]:
            _decompress_like_a_full_load(embedding)
        # compressed-tensors < 0.21 also decodes already-unpacked layers.
        schemes = [(m, m.__dict__.pop("quantization_scheme", None)) for m in unpacked]
        try:
            with torch.inference_mode(False), torch.no_grad():
                compressor.decompress_model(module)
        finally:
            for m, scheme in schemes:
                if scheme is not None:
                    m.quantization_scheme = scheme
        _remove_same_device_compressed_tensors_offload(module)
        # Some compressed-tensors releases (0.19.0) leave the hook in place: drop it, also after a retry.
        hook = getattr(model, "ct_decompress_hook", None)
        if hook is not None:
            hook.remove()
            try:
                delattr(model, "ct_decompress_hook")
            except AttributeError:
                pass

    # Swap the hook first: decompress_model removes it by name.
    hook = getattr(model, "ct_decompress_hook", None)
    if hook is not None:
        hook.remove()
        model.ct_decompress_hook = model.register_forward_pre_hook(_decompress)
    try:
        _decompress(model)
    except Exception as e:
        _raise_out_of_memory(e)
        print(f"Unsloth: could not decompress the compressed-tensors checkpoint after load: {e}")
        return False
    return True


def _dequantize_bitsandbytes_for_full_finetuning(
    model,
    dtype = None,
    model_name = "",
):
    """Full finetuning cannot train the uint8 / int8 weights of a pre-quantized bitsandbytes checkpoint (#2613)."""
    quantizer = getattr(model, "hf_quantizer", None)
    method = getattr(getattr(quantizer, "quantization_config", None), "quant_method", None)
    # pre_quantized False = an explicit on-the-fly config; rounding then restoring would train a lossy copy.
    if str(getattr(method, "value", method)).lower() != "bitsandbytes" or not getattr(
        quantizer, "pre_quantized", True
    ):
        return False
    print(
        f"Unsloth: `{model_name}` is a pre-quantized bitsandbytes checkpoint, so full finetuning "
        "dequantizes it to 16bit. For the best accuracy, full finetune the original 16bit model instead."
    )
    # transformers < 5 deletes these unguarded, and a composite's extracted text core lacks some of them.
    for owner, attribute in (
        (model, "quantization_method"),
        (model.config, "quantization_config"),
        (model.config, "_pre_quantization_dtype"),
    ):
        if not hasattr(owner, attribute):
            setattr(owner, attribute, None)
    # transformers < 5 has no dtype argument; prepare_model_for_training casts the weights anyway.
    if "dtype" in inspect.signature(model.dequantize).parameters:
        model.dequantize(dtype = dtype)
    else:
        model.dequantize()
    # Left True by dequantize; the trainer's DataParallel gate and PEFT still read them.
    for attribute in ("is_loaded_in_4bit", "is_loaded_in_8bit"):
        if getattr(model, attribute, False):
            setattr(model, attribute, False)
    # transformers 5 keeps the load's bnb converter, which makes save_pretrained raise NotImplementedError.
    conversions = getattr(model, "_weight_conversions", None)
    if isinstance(conversions, list):
        model._weight_conversions = [
            conversion
            for conversion in conversions
            if not any(
                getattr(op, "hf_quantizer", None) is quantizer
                for op in getattr(conversion, "operations", None) or ()
            )
        ]
    return True


def _compressed_tensors_format(quant_config):
    if isinstance(quant_config, dict):
        fmt = quant_config.get("format", None)
    else:
        fmt = getattr(quant_config, "format", None)
        inner = getattr(quant_config, "quantization_config", None)
        if inner is not None:
            fmt = getattr(inner, "format", None) or fmt
    return str(getattr(fmt, "value", fmt) or "unknown format")


def _prepare_compressed_tensors_full_finetuning(model):
    quant_config = getattr(getattr(model, "config", None), "quantization_config", None)
    if isinstance(quant_config, dict):
        method = quant_config.get("quant_method", None)
    else:
        method = getattr(quant_config, "quant_method", None)
    if str(getattr(method, "value", method)).lower() != "compressed-tensors":
        return 0
    name = getattr(getattr(model, "config", None), "_name_or_path", "") or "this model"
    fmt = _compressed_tensors_format(quant_config)
    moved = 0
    for module_name, module in model.named_modules():
        for param_name, param in list(module._parameters.items()):
            if param is None or param.is_floating_point() or param.is_complex():
                continue
            full_name = f"{module_name}.{param_name}" if module_name else param_name
            if param_name in ("weight", "weight_packed"):
                raise RuntimeError(
                    f"Unsloth: `{name}` is a compressed-tensors checkpoint ({fmt}) and `{full_name}` "
                    f"is still stored as {param.dtype}, so full finetuning cannot train it. "
                    "Use `full_finetuning = False` to train LoRA on top of it, or full finetune "
                    "the original 16bit model instead."
                )
            # A persistent buffer keeps the state_dict key for recompression on save but is not trainable.
            delattr(module, param_name)
            module.register_buffer(param_name, param.data, persistent = True)
            vars(module).setdefault("_unsloth_fixed_buffers", set()).add(param_name)
            moved += 1
    print(
        f"Unsloth: `{name}` is a compressed-tensors checkpoint ({fmt}), so full finetuning trains "
        "its decompressed 16bit weights. For the best accuracy, full finetune the original 16bit model instead."
    )
    return moved


def _accelerate_offload_hook(module):
    hook = getattr(module, "_hf_hook", None)
    for part in getattr(hook, "hooks", None) or (hook,):
        if getattr(part, "offload", False) and getattr(part, "weights_map", None) is not None:
            return part
    return None


def _offload_store(hook):
    store, prefix = hook.weights_map, ""
    while hasattr(store, "prefix") and hasattr(store, "dataset"):
        store, prefix = store.dataset, store.prefix + prefix
    return store, prefix


def _offload_disk():
    """Where a temporary offload folder can go, and how many bytes fit there."""
    from ..disk_utils import free_bytes
    from ..save import _DISK_HEADROOM_BYTES, _in_ram, _temporary_merge_parent

    parent = _temporary_merge_parent()
    free = 0 if _in_ram(parent) else free_bytes(parent)
    return parent, float("inf") if free is None else free - _DISK_HEADROOM_BYTES


def _temporary_offload_folder(parent, users):
    """An offload folder that is deleted with the last of `users`: the layers, and the stores that read from it."""
    prefix = "unsloth-offload-"
    # A killed process could not delete its own.
    with contextlib.suppress(OSError), os.scandir(parent) as entries:
        for old in [e for e in entries if e.name.startswith(prefix)]:
            with contextlib.suppress(OSError):
                mine = (
                    not hasattr(os, "getuid")
                    or old.stat(follow_symlinks = False).st_uid == os.getuid()
                )
                # A folder the user gave such a name has no mark.
                marked = os.path.isfile(os.path.join(old.path, _fp8_copies.IN_USE_FILE))
                if (
                    mine
                    and old.is_dir(follow_symlinks = False)
                    and (marked or re.fullmatch(prefix + r"\w{8}\.partial-\w{8}", old.name))
                    and old.path not in _fp8_copies._HELD
                ):
                    _fp8_copies.remove(old.path)
    folder = tempfile.mkdtemp(prefix = prefix, dir = parent)
    # False: another load took the still empty folder for an old one.
    while not _fp8_copies.hold(folder):
        folder = tempfile.mkdtemp(prefix = prefix, dir = parent)
    left, owner = list(range(len(users))), os.getpid()

    def gone():
        left.pop()
        if not left and os.getpid() == owner:  # not a forked data loader worker
            lock = _fp8_copies._HELD.pop(folder, None)
            if lock is not None:
                lock.close()
            if not _fp8_copies.remove(folder):
                shutil.rmtree(folder, ignore_errors = True)
                if os.path.isdir(folder):  # Windows keeps open files: marked for the next load
                    with contextlib.suppress(OSError):
                        open(os.path.join(folder, _fp8_copies.IN_USE_FILE), "ab").close()

    for user in users:
        weakref.finalize(user, gone)
    return folder


def _keep_restored_layers_on_disk(model, store):
    """An FP8 layer on disk doubles when its scale is folded in: write it to a temporary folder, not to RAM."""
    if getattr(store, "save_folder", None) is not None or not getattr(store, "index", None):
        return
    parent, room = _offload_disk()
    if 2 * sum(p.numel() for p in model.parameters() if p.device.type == "meta") <= room:
        offloaded = [m for m in model.modules() if _accelerate_offload_hook(m) is not None]
        with contextlib.suppress(OSError):
            store.save_folder = _temporary_offload_folder(parent, [*offloaded, store])


def _layers_to_unpack_on_disk(model, hooks, converts):
    """The offloaded layers whose 16-bit weights go to disk: the ones already there, and what the RAM cannot hold."""
    from accelerate.utils import named_module_tensors

    from ..disk_utils import free_bytes
    from .gguf_packed import _DENSE_HOST_SHARE, _host_available_bytes

    itemsize = _fp8_dequant_target_dtype(model).itemsize
    layers, stores = [], {}
    for module, hook in hooks.items():
        store, prefix = _offload_store(hook)
        in_memory = getattr(store, "state_dict", store)
        names = [prefix + name for name, _ in named_module_tensors(module)]
        packed = [in_memory[name].nbytes for name in names if name in in_memory]
        weight = module._parameters.get("weight")
        if weight is not None:
            size = weight.numel() * itemsize
        elif isinstance(module, torch.nn.Embedding):
            size = module.num_embeddings * module.embedding_dim * itemsize
        else:
            size = getattr(module, "in_features", 0) * getattr(module, "out_features", 0) * itemsize
        layers.append((bool(packed), module, store, names, size, size - sum(packed)))
        if hasattr(store, "index"):
            stores[id(store)] = store
    folder = next((s.save_folder for s in stores.values() if s.save_folder is not None), None)
    if folder is None:
        parent, disk = _offload_disk()
    else:
        parent, disk = folder, free_bytes(folder)
        disk = float("inf") if disk is None else disk
    available = _host_available_bytes() or float("inf")
    # Every process of this host sees the same free RAM.
    ranks = os.environ.get("LOCAL_WORLD_SIZE", "")
    ram = available * _DENSE_HOST_SHARE / max(int(ranks) if ranks.isdigit() else 1, 1)
    reserve = available - ram if available < float("inf") else 0
    free = f"{max(ram, 0) / 1e9:.1f} GB of RAM and {max(disk, 0) / 1e9:.1f} GB of disk in {parent}"
    to_disk = {}
    for was_in_memory, module, store, names, size, growth in sorted(layers, key = lambda x: x[0]):
        fits = growth <= ram and (was_in_memory or not converts)
        # The packed copy goes to disk first where compressed-tensors unpacks it.
        takes = size + (size - growth if converts else 0)
        if id(store) in stores and takes <= disk and not (was_in_memory and fits):
            to_disk[module] = store, names
            disk -= takes
        elif fits or (was_in_memory and growth <= ram + reserve):
            ram -= growth
        else:
            raise RuntimeError(
                f"Unsloth: the layers of this quantized checkpoint that do not fit on the GPU need "
                f"{sum(layer[4] for layer in layers) / 1e9:.1f} GB in 16 bit, but only {free} can be used. Free some "
                "of either, pass `offload_folder` with a folder on a larger disk, or load the 16-bit model with "
                "`load_in_4bit = True`."
            )
    if folder is None and (to_disk or converts and any(s.index for s in stores.values())):
        offloaded = [m for m in model.modules() if _accelerate_offload_hook(m) is not None]
        folder = _temporary_offload_folder(parent, [*offloaded, *stores.values()])
        size = sum(layer[4] for layer in layers if layer[1] in to_disk)
        print(
            f"Unsloth: {size / 1e9:.1f} GB of layers that do not fit on the GPU or in RAM are kept in {folder} "
            "until the model is deleted."
        )
    for number, store in enumerate(stores.values()):
        if folder is not None and store.save_folder is None:
            # Two stores can use the same names; compressed-tensors takes one folder only.
            store.save_folder = folder if converts else os.path.join(folder, str(number))
            os.makedirs(store.save_folder, exist_ok = True)
    if converts:
        # compressed-tensors unpacks a layer to where it finds it.
        from safetensors.torch import save_file
        for store, names in to_disk.values():
            for name in names:
                if name in store.state_dict:
                    value = store.state_dict.pop(name).detach().contiguous()
                    file = os.path.join(store.save_folder, f"{uuid.uuid4().hex}.safetensors")
                    save_file({"packed": value}, file)
                    store.index[name] = {
                        "safetensors_file": file,
                        "weight_name": "packed",
                        "dtype": str(value.dtype).removeprefix("torch."),
                    }
    return to_disk


def _copy_layers_where_links_are_refused():
    """compressed-tensors links each layer on disk to its file; Windows allows links to administrators only."""
    from compressed_tensors.offload.cache import DiskCache
    from safetensors import safe_open
    from safetensors.torch import save_file

    link = getattr(DiskCache, "create_checkpoint_symlink", None)
    if link is None or hasattr(link, "_unsloth_copies"):
        return

    @functools.wraps(link.__func__)
    def link_or_copy(cls, offloaded, weight_info, offload_dir):
        try:
            return link.__func__(cls, offloaded, weight_info, offload_dir)
        except OSError as error:
            if getattr(error, "winerror", None) != 1314:
                raise
        name = weight_info["weight_name"]
        path = cls._get_ct_file_path(offload_dir, offloaded)
        with safe_open(weight_info["safetensors_file"], framework = "pt") as file:
            save_file({name: file.get_tensor(name)}, path)
        cls.index[offloaded] = {**weight_info, "safetensors_file": path}

    link_or_copy._unsloth_copies = True
    DiskCache.create_checkpoint_symlink = classmethod(link_or_copy)


def _read_packed_layers_in_their_own_dtype(model):
    """Transformers 5.0 to 5.12 has accelerate cast every on-disk tensor to the model dtype: packed INT4 turns to
    garbage, an NVFP4 scale to infinity in fp16."""
    for name, module in model.named_modules():
        hook = _accelerate_offload_hook(module) if _is_compressed(module) else None
        if hook is None:
            continue
        store, prefix = _offload_store(hook)
        on_disk = getattr(store, "index", None) or {}
        for key, tensor in (*module._parameters.items(), *module._buffers.items()):
            entry = on_disk.get(prefix + key)
            dtype = None if tensor is None else str(tensor.dtype).removeprefix("torch.")
            if not entry or dtype is None or entry.get("dtype", dtype) == dtype:
                continue
            if "safetensors_file" not in entry:
                raise RuntimeError(
                    f"Unsloth: `{name}.{key}` of this quantized checkpoint is on disk as {entry['dtype']} instead of "
                    f"{dtype}, so its values are lost. Load the model with more GPU or CPU memory, so that no layer "
                    "goes to disk, or load the 16-bit model with `load_in_4bit = True`."
                )
            on_disk[prefix + key] = {**entry, "dtype": dtype}


def _store_offloaded_tensors(module, hook, old_names, to_disk):
    """Swap an offloaded layer's tensors for its current ones, in the CPU or disk store that accelerate reads."""
    from accelerate.utils import named_module_tensors, offload_weight, set_module_tensor_to_device

    store, prefix = _offload_store(hook)
    in_memory = getattr(store, "state_dict", store)
    on_disk = getattr(store, "index", {})
    for name in old_names:
        in_memory.pop(prefix + name, None)
        on_disk.pop(prefix + name, None)
    tensors = dict(
        named_module_tensors(
            module, include_buffers = hook.offload_buffers, remove_non_persistent = True
        )
    )
    for name, value in tensors.items():
        value = value.detach().cpu()
        if to_disk:
            offload_weight(value, prefix + name, store.save_folder, index = on_disk)
        else:
            in_memory[prefix + name] = value
        set_module_tensor_to_device(module, name, "meta")
    home = next(iter(getattr(hook, "original_devices", {}).values()), torch.device("meta"))
    hook.original_devices = dict.fromkeys(tensors, home)
    return store


def _compressed_tensors_converts_offloading(model):
    """compressed-tensors >= 0.19 takes over accelerate's offloading, and LoRA trains only on that. Its NVFP4 layers
    cannot use it: the ones on the card stay packed, so the whole model is never decompressed."""
    compressor = getattr(getattr(model, "hf_quantizer", None), "compressor", None)
    decompress = inspect.unwrap(getattr(type(compressor), "decompress_model", len))
    if "from_accelerate" not in getattr(getattr(decompress, "__code__", None), "co_names", ()):
        return False
    return os.environ.get("UNSLOTH_COMPRESSED_TENSORS_NVFP4_KERNELS", "1") == "0" or not any(
        _nvfp4_scheme_supported(module.__dict__.get("quantization_scheme"))
        for module in model.modules()
    )


def _unpack_offloaded_compressed_tensors(model):
    """compressed-tensors 0.15 to 0.18 reads an offloaded layer as garbage. Unpacked here, it stays an ordinary
    offloaded 16-bit layer."""
    # Packed MXFP4 layers run from their bytes and have no weight to unpack into.
    hooks = {
        module: _accelerate_offload_hook(module)
        for module in model.modules()
        if _is_compressed(module) and not getattr(module, "_unsloth_mxfp4_packed_linear", False)
    }
    hooks = {module: hook for module, hook in hooks.items() if hook is not None}
    if not hooks:
        return ()
    try:
        from accelerate.utils import named_module_tensors
        from compressed_tensors.compressors import decompress_module
    except ImportError:
        return ()  # compressed-tensors < 0.15 reads offloaded layers itself.
    converts = _compressed_tensors_converts_offloading(model)
    to_disk = _layers_to_unpack_on_disk(model, hooks, converts)
    if converts:
        if os.name == "nt":
            _copy_layers_where_links_are_refused()
        return ()
    compressor = getattr(getattr(model, "hf_quantizer", None), "compressor", None)
    force = getattr(compressor, "force_compression_format", None)
    dtype = _fp8_dequant_target_dtype(model)
    stores = {}
    with torch.inference_mode(False), torch.no_grad():
        for module, hook in hooks.items():
            old_names = [name for name, _ in named_module_tensors(module)]
            hook.pre_forward(module)
            # Else accelerate hands the packed copy of a tied weight to whatever reuses its address.
            for pointer, device in getattr(hook, "tied_pointers_to_remove", ()):
                hook.tied_params_map[pointer].pop(device, None)
            if _is_packed_int8_embedding(module):
                _decompress_like_a_full_load(module)
            else:
                decompress_module(module, force)
            weight = module._parameters.get("weight")
            if weight is not None and weight.is_floating_point() and weight.dtype != dtype:
                module.weight = torch.nn.Parameter(weight.to(dtype), requires_grad = False)
            store = _store_offloaded_tensors(module, hook, old_names, module in to_disk)
            stores[id(store)] = store
    for store in stores.values():
        if hasattr(store, "all_keys"):
            store.all_keys = list({**store.state_dict, **store.index})
    return tuple(hooks)


def _freeze_layers_on_disk(model):
    """compressed-tensors 0.19 casts a trainable layer from disk after marking it (0.20: before), so PEFT gets a
    computed tensor that it cannot freeze."""
    # Never import it here: every model load passes through.
    disk = getattr(sys.modules.get("compressed_tensors.offload.cache"), "DiskCache", None)
    onload = inspect.unwrap(getattr(disk, "onload", len))
    if "to_tensor" not in getattr(getattr(onload, "__code__", None), "co_names", ()):
        return
    for module in model.modules():
        if isinstance(module._parameters, disk):
            for tensor in module._parameters.offloaded_values.values():
                if tensor is not None and tensor.requires_grad:
                    tensor.requires_grad_(False)


def _prepare_compressed_tensors_model(model, full_finetuning = False):
    _read_packed_layers_in_their_own_dtype(model)
    # Must run before unpacking, which reads the layer names recorded here for the saved ignore list.
    _tag_compressed_tensors_modules(model)
    offloaded = _unpack_offloaded_compressed_tensors(model)
    # Routed FP8 / NVFP4 weights are frozen, so full finetuning always takes the decompressed bf16 weights.
    if full_finetuning:
        _decompress_compressed_tensors_model(model)
        _prepare_compressed_tensors_full_finetuning(model)
        return
    if _route_compressed_tensors_nvfp4_to_unsloth(model):
        # The layers on the card stay packed; the offloaded ones run and save as plain 16-bit layers.
        for module in offloaded:
            _leave_compressed_tensors_out(module)
        return
    if not _route_compressed_tensors_fp8_to_unsloth(model):
        decompressed = _decompress_compressed_tensors_model(model)
        _freeze_layers_on_disk(model)
        if decompressed:
            _note_fp8_decompressed_for_lora(model)


def _note_fp8_decompressed_for_lora(model):
    quant_config = getattr(getattr(model, "config", None), "quantization_config", None)
    if _compressed_tensors_format(quant_config) != "float-quantized":
        return False
    name = getattr(getattr(model, "config", None), "_name_or_path", "") or "this model"
    if os.environ.get("UNSLOTH_COMPRESSED_TENSORS_FP8_KERNELS") == "1":
        hint = (
            "UNSLOTH_COMPRESSED_TENSORS_FP8_KERNELS=1 is set, but not every quantized layer could use "
            "the FP8 kernels (they need the weights on GPU), so none do."
        )
    else:
        hint = (
            "This trains faster than the FP8 kernels. Set UNSLOTH_COMPRESSED_TENSORS_FP8_KERNELS=1 "
            "before loading to keep the base weights in FP8."
        )
    print(
        f"Unsloth: `{name}` is an FP8 compressed-tensors checkpoint. LoRA trains on its weights "
        f"decompressed to 16bit (about 2x the FP8 weight memory). {hint}"
    )
    return True


_FP8_SCALE_SUFFIXES = (".weight_scale_inv", "_scale_inv", ".weight_scale", "_scale")
_FP8_LEFTOVER_MAX_CHUNK = 1 << 26


def _empty_device_cache(device):
    try:
        backend = getattr(torch, getattr(device, "type", "cuda"), None)
        empty = getattr(backend, "empty_cache", None)
        if callable(empty):
            empty()
    except Exception:
        pass


def _orient_block_scale(scale, rows, cols, block_size):
    """Fix a grid stored `(in_blocks, out_blocks)`; block size decides when both orientations tile."""
    if block_size is None or scale.ndim < 2:
        return scale
    try:
        bm, bn = int(block_size[0]), int(block_size[1])
    except Exception:
        return scale
    if bm <= 0 or bn <= 0 or rows % bm or cols % bn:
        return scale
    canonical = (rows // bm, cols // bn)
    grid = tuple(scale.shape[-2:])
    if grid == canonical:
        return scale
    if grid == canonical[::-1] and canonical[0] != canonical[1]:
        return scale.transpose(-1, -2).contiguous()
    return scale


def _fp8_scale_grid_dequant(
    quantized,
    scale,
    out_dtype,
    block_size = None,
):
    """Returns None when the scale grid does not tile the weight."""
    # MXFP8 stores E8M0 exponents as uint8: the scale is 2 ** (byte - 127).
    if scale.dtype == torch.uint8:
        scale = (scale.to(torch.float32) - 127.0).exp2()
    else:
        scale = scale.to(torch.float32)
    q_shape = tuple(quantized.shape)
    if scale.numel() == 1:
        if quantized.ndim == 3:
            scale = scale.reshape(()).expand(q_shape[0], 1, 1)
        else:
            return (quantized.to(torch.float32) * scale.reshape(())).to(out_dtype)
    if quantized.ndim == 2:
        if scale.ndim != 2:
            if scale.ndim == 1 and scale.numel() == q_shape[0]:
                scale = scale.view(-1, 1)
            else:
                return None
        rows, cols = q_shape
        scale = _orient_block_scale(scale, rows, cols, block_size)
        p, q = scale.shape
        if rows % p or cols % q:
            return None
        bm, bn = rows // p, cols // q
        out = quantized.to(torch.float32).view(p, bm, q, bn) * scale[:, None, :, None]
        return out.reshape(rows, cols).to(out_dtype)
    if quantized.ndim == 3:
        E, rows, cols = q_shape
        if scale.ndim == 1 and scale.numel() == E:
            scale = scale.view(E, 1, 1)
        elif scale.ndim == 2 and scale.shape[0] == E and scale.shape[1] == 1:
            scale = scale.view(E, 1, 1)
        if scale.ndim != 3 or scale.shape[0] != E:
            return None
        scale = _orient_block_scale(scale, rows, cols, block_size)
        p, q = scale.shape[1], scale.shape[2]
        if rows % p or cols % q:
            return None
        bm, bn = rows // p, cols // q
        out = torch.empty((E, rows, cols), dtype = out_dtype, device = quantized.device)
        step = max(1, _FP8_LEFTOVER_MAX_CHUNK // max(1, rows * cols))
        for start in range(0, E, step):
            stop = min(E, start + step)
            chunk = quantized[start:stop].to(torch.float32).view(stop - start, p, bm, q, bn)
            out[start:stop] = (
                (chunk * scale[start:stop, :, None, :, None])
                .reshape(stop - start, rows, cols)
                .to(out_dtype)
            )
        return out
    return None


class FP8LeftoverOffloadedError(RuntimeError):
    """A leftover fp8 tensor is disk-offloaded, so the 16bit load cannot be finished in place."""


def _restore_parked_fp8(module, attr, device):
    try:
        stranded = module._parameters.get(attr)
        if (
            isinstance(stranded, torch.Tensor)
            and stranded.device != device
            and stranded.device.type == "cpu"
        ):
            module._parameters[attr] = torch.nn.Parameter(
                stranded.data.to(device), requires_grad = bool(stranded.requires_grad)
            )
    except Exception:
        pass


def _dequantize_leftover_fp8_params(
    model,
    model_name,
    dtype,
    *,
    local_files_only = False,
    token = None,
    revision = None,
    subfolder = None,
    cache_dir = None,
    variant = None,
):
    """Dequantize fp8 params transformers left on a 16bit load. Returns (dequantized, skipped)."""
    try:
        if not _FP8_DTYPES:
            return (0, 0)
        leftover = [
            name
            for name, param in model.named_parameters()
            if param.dtype in _FP8_DTYPES and param.ndim in (2, 3)
        ]
        block_size = None
        try:
            _qc = getattr(getattr(model, "config", None), "quantization_config", None)
            _bs = (
                _qc.get("weight_block_size")
                if isinstance(_qc, dict)
                else getattr(_qc, "weight_block_size", None)
            )
            if _bs is not None and len(_bs) == 2:
                block_size = (int(_bs[0]), int(_bs[1]))
        except Exception:
            block_size = None
        _grid_kwargs = {"block_size": block_size} if block_size is not None else {}
        if not leftover:
            return (0, 0)
        weight_map = _load_fp8_weight_map(
            model_name,
            local_files_only,
            token,
            revision,
            subfolder,
            cache_dir,
            variant = variant,
            config = getattr(model, "config", None),
        )
        if not weight_map:
            return (0, 0)
        scale_by_weight_key = {}
        for key, shard in weight_map.items():
            for suffix in _FP8_SCALE_SUFFIXES:
                if key.endswith(suffix):
                    weight_key = key[: -len(suffix)]
                    # `layer.weight_scale_inv` belongs to `layer.weight`, not to `layer`.
                    if suffix.startswith(".weight"):
                        weight_key += ".weight"
                    scale_by_weight_key[weight_key] = (key, shard)
                    break
        if not scale_by_weight_key:
            return (0, 0)
        module_by_name = dict(model.named_modules())
        name_by_module = {id(mod): name for name, mod in module_by_name.items()}
        # Names only: holding the fp8 Parameter would defeat the OOM fallback.
        params_by_module = {}
        for name in leftover:
            module_name, _, attr = name.rpartition(".")
            params_by_module.setdefault(module_name, []).append(attr)

        target_of_ckpt = {}
        for weight_key in scale_by_weight_key:
            module_part, _, attr = weight_key.rpartition(".")
            if attr == "weight":
                ckpt_module, ckpt_attr = module_part, "weight"
            else:
                ckpt_module, ckpt_attr = module_part, attr
            module = _match_fp8_module(module_by_name, ckpt_module)
            if module is None:
                continue
            live_name = name_by_module.get(id(module))
            if live_name is None or live_name not in params_by_module:
                continue
            target_of_ckpt[weight_key] = (module, live_name, ckpt_attr)

        dequantized = 0
        skipped = 0
        failed = 0
        last_error = None
        shard_cache = {}

        def _scale_for(weight_key, device):
            scale_key, shard = scale_by_weight_key[weight_key]
            if shard not in shard_cache:
                from safetensors import safe_open
                shard_path = _resolve_fp8_shard(
                    model_name, shard, local_files_only, token, revision, subfolder, cache_dir
                )
                shard_cache[shard] = safe_open(shard_path, framework = "pt")
            return shard_cache[shard].get_tensor(scale_key).to(device)

        deferred = []
        converted = set()
        for weight_key, (module, live_name, attr) in target_of_ckpt.items():
            param = getattr(module, attr, None)
            if not isinstance(param, torch.Tensor) or param.dtype not in _FP8_DTYPES:
                continue
            trainable = bool(getattr(param, "requires_grad", False))
            # A module with its own scale runs the fp8 forward.
            if any(
                isinstance(getattr(module, s, None), torch.Tensor)
                for s in (attr + "_scale_inv", attr + "_scale", "weight_scale_inv", "weight_scale")
            ):
                skipped += 1
                continue
            if param.device.type == "meta":
                # Disk-offloaded: the hook would restore raw fp8 bytes at forward time.
                raise FP8LeftoverOffloadedError(
                    f"Unsloth: `{weight_key}` is an fp8 tensor transformers left quantized on a 16bit "
                    "load, and it is offloaded to disk, so it cannot be dequantized in place. Load with "
                    "enough GPU or CPU memory to keep the model resident (no disk offload), or use "
                    "`load_in_4bit = True`."
                )
            try:
                scale = _scale_for(weight_key, param.device)
                with torch.no_grad():
                    out = _fp8_scale_grid_dequant(param.data, scale, dtype, **_grid_kwargs)
                if out is None:
                    failed += 1
                    last_error = f"{weight_key}: scale {tuple(scale.shape)} does not tile {tuple(param.shape)}"
                    continue
                module._parameters[attr] = torch.nn.Parameter(out, requires_grad = trainable)
                converted.add((module, attr))
                dequantized += 1
            except Exception as e:
                if is_out_of_memory(e):
                    device = param.device
                    quantized = param.data.to("cpu")
                    module._parameters[attr] = torch.nn.Parameter(
                        quantized, requires_grad = trainable
                    )
                    del param
                    deferred.append((weight_key, module, attr, device))
                    _empty_device_cache(device)
                    continue
                failed += 1
                last_error = f"{weight_key}: {type(e).__name__}: {e}"
                continue

        for weight_key, module, attr, device in deferred:
            try:
                param = getattr(module, attr)
                trainable = bool(getattr(param, "requires_grad", False))
                scale = _scale_for(weight_key, "cpu")
                with torch.no_grad():
                    out = _fp8_scale_grid_dequant(param.data, scale, dtype, **_grid_kwargs)
                if out is None:
                    failed += 1
                    last_error = f"{weight_key}: scale {tuple(scale.shape)} does not tile {tuple(param.shape)}"
                    _restore_parked_fp8(module, attr, device)
                    continue
                _empty_device_cache(device)
                module._parameters[attr] = torch.nn.Parameter(
                    out.to(device), requires_grad = trainable
                )
                del param, out
                converted.add((module, attr))
                dequantized += 1
            except Exception as e:
                failed += 1
                last_error = f"{weight_key}: {type(e).__name__}: {e}"
                _restore_parked_fp8(module, attr, device)
                continue
        for shard_file in shard_cache.values():
            close = getattr(shard_file, "__exit__", None)
            if close is not None:
                try:
                    close(None, None, None)
                except Exception:
                    pass

        if dequantized > 0:
            by_module = {}
            for module, attr in converted:
                by_module.setdefault(module, set()).add(attr)
            for module, attrs in by_module.items():
                still_fp8 = [
                    n
                    for n, p in module._parameters.items()
                    if isinstance(p, torch.Tensor) and p.dtype in _FP8_DTYPES
                ]
                for stale in [
                    n
                    for n in list(module._parameters) + list(module._buffers)
                    if n.endswith("activation_scale")
                ]:
                    owner = next(
                        (a for a in list(attrs) + still_fp8 if stale.startswith(a + "_")), None
                    )
                    if owner is None and still_fp8:
                        continue
                    if owner is not None and owner not in attrs:
                        continue
                    if stale in module._parameters:
                        del module._parameters[stale]
                    else:
                        del module._buffers[stale]
            print(
                f"Unsloth: Dequantized {dequantized} FP8 tensor(s) transformers left quantized on a 16bit load."
            )
        if failed > 0:
            print(
                f"Unsloth: {failed} FP8 tensor(s) could not be dequantized on the 16bit load and stay fp8 "
                f"(last: {last_error})."
            )
        return (dequantized, skipped)
    except FP8LeftoverOffloadedError:
        raise
    except Exception:
        return (0, 0)


_BNB_QUANTIZED_TYPES = ("Params4bit", "Int8Params", "Linear4bit", "Linear8bitLt")


def _bnb_bits_requested(quantization_config):
    if quantization_config is None:
        return None
    if isinstance(quantization_config, dict):
        get = quantization_config.get
    else:
        get = lambda key, default = None: getattr(quantization_config, key, default)
    method = get("quant_method", "") or ""
    method = str(getattr(method, "value", method)).lower()
    # The dict shorthand {"load_in_4bit": True} has no quant_method but is still bitsandbytes.
    if not method and isinstance(quantization_config, dict):
        method = "bitsandbytes"
    if "bitsandbytes" not in method:
        return None
    if get("load_in_4bit", False):
        return 4
    if get("load_in_8bit", False):
        return 8
    return None


_ASYNC_LOAD_ENV = "HF_DEACTIVATE_ASYNC_LOAD"


@contextlib.contextmanager
def sync_load_when_quantizing(quantization_config, model_config):
    """transformers 5.0-5.3 async loading puts full-precision tensors on the card faster than they are quantized."""
    if getattr(quantization_config, "_unsloth_gguf_packed", False):
        # `gguf_packed = True`: transformers' GGUF quantizer keeps blocks packed with Unsloth's kernels.
        from .gguf_packed import gguf_packed_load
        with gguf_packed_load():
            yield
        return
    with keep_compile_settings():
        if (
            quantization_config is None
            or getattr(model_config, "quantization_config", None) is not None
            or _ASYNC_LOAD_ENV in os.environ
        ):
            yield
            return
        os.environ[_ASYNC_LOAD_ENV] = "1"
        try:
            yield
        finally:
            os.environ.pop(_ASYNC_LOAD_ENV, None)


@contextlib.contextmanager
def keep_compile_settings():
    """Restore torch.compile settings torchao changes process-wide; left on, the first training step takes minutes."""
    try:
        from torch._inductor import config
    except ImportError:
        yield
        return
    names = (
        "coordinate_descent_tuning",
        "coordinate_descent_check_all_directions",
        "force_fuse_int_mm_with_mul",
        "fx_graph_cache",
    )
    before = {name: getattr(config, name) for name in names if hasattr(config, name)}
    precision = (
        torch.get_float32_matmul_precision()
    )  # older torchao (0.16) lowers it to "high" as well
    try:
        yield
    finally:
        if torch.get_float32_matmul_precision() != precision:
            torch.set_float32_matmul_precision(precision)
        for name, value in before.items():
            if getattr(config, name) != value:
                setattr(config, name, value)


def gptq_trainable_quantization_config(model_config, user_quantization_config):
    """gptqmodel's default kernels (Marlin / ExLlama) raise NotImplementedError on model.train()."""
    if user_quantization_config is not None:
        return None
    qc = getattr(model_config, "quantization_config", None)
    if qc is not None and not isinstance(qc, dict):
        qc = qc.to_dict()
    quant_method = str((qc or {}).get("quant_method", "")).lower()
    if quant_method not in ("gptq", "awq"):
        return None
    # transformers 4.x wrote "autoawq" / "llm-awq" into AWQ configs; AwqConfig reads both as auto.
    default_backends = (
        (None, "auto", "autoawq", "llm-awq") if quant_method == "awq" else (None, "auto")
    )
    if qc.get("backend") not in default_backends:
        return None
    try:
        from transformers import AwqConfig, GPTQConfig
        from transformers.utils import is_gptqmodel_available
    except ImportError:
        return None
    if not is_gptqmodel_available() or "backend" not in inspect.signature(GPTQConfig).parameters:
        return None
    if quant_method == "awq":
        # transformers < 5 AwqConfig has no auto_trainable backend (autoawq era).
        try:
            from transformers.utils.quantization_config import AwqBackend
        except ImportError:
            return None
        if not hasattr(AwqBackend, "AUTO_TRAINABLE"):
            return None
        return AwqConfig(bits = qc.get("bits", 4), backend = "auto_trainable")
    return GPTQConfig(bits = qc["bits"], backend = "auto_trainable")


def refuse_fast_inference_load_in_8bit(
    load_in_8bit,
    model_config = None,
    quantization_config = None,
):
    """Refuse bnb 8-bit (flag, caller config or checkpoint config) under fast_inference: no 8-bit vLLM path."""
    checkpoint_config = getattr(model_config, "quantization_config", None)
    if not (
        load_in_8bit
        or _bnb_bits_requested(quantization_config) == 8
        or _bnb_bits_requested(checkpoint_config) == 8
    ):
        return
    raise NotImplementedError(
        "Unsloth: fast_inference = True does not support bitsandbytes 8-bit "
        "(load_in_8bit = True or an 8-bit bitsandbytes checkpoint): vLLM would "
        "not run in 8-bit. Use load_in_4bit = True or 16-bit "
        "(load_in_4bit = False, load_in_8bit = False) with fast_inference, or set "
        "fast_inference = False to keep load_in_8bit."
    )


def refuse_fast_inference_use_async(use_async):
    if not use_async:
        return
    raise NotImplementedError(
        "Unsloth: use_async = True is not supported with fast_inference = True. Unsloth's "
        "fast_inference vLLM engine shares its weights with the training model in this process, "
        "but vLLM's async engine runs its engine core in a separate process, so the weights "
        "cannot be shared. Remove use_async (the synchronous engine is used). For asynchronous "
        "RL, keep fast_inference = True and use TRL's AsyncGRPOTrainer, which Unsloth serves from "
        "this engine, or load with fast_inference = False and point AsyncGRPOTrainer at a "
        "separate vLLM server."
    )


def refuse_fast_inference_subfolder(kwargs):
    subfolder = _checkpoint_subfolder(kwargs)
    if subfolder:
        raise NotImplementedError(
            f"Unsloth: vLLM reads the weights at the top of a repository, not those in `{subfolder}`. "
            "Load that folder itself as the model_name, or set fast_inference = False."
        )


def warn_if_bitsandbytes_quantized_nothing(
    model,
    quantization_config,
    model_name = "",
):
    """Returns True when a bitsandbytes load quantized no weight (e.g. every Linear skipped)."""
    bits = _bnb_bits_requested(quantization_config)
    if bits is None or model is None:
        return False
    try:
        for module in model.modules():
            if type(module).__name__ in _BNB_QUANTIZED_TYPES:
                return False
            # compressed-tensors INT4 kept packed (compressed_tensors_int4.py) is 4-bit too.
            if getattr(module, "_unsloth_int4_packed_linear", False):
                return False
            for param in module.parameters(recurse = False):
                if type(param).__name__ in _BNB_QUANTIZED_TYPES:
                    return False
    except Exception:
        return False
    print(
        f"Unsloth: WARNING: {bits}bit loading was on, but no weight of `{model_name}` was quantized, "
        f"so the model is in 16bit and needs far more VRAM than a {bits}bit load."
    )
    return True


def check_and_disable_bitsandbytes_loading(
    model_config,
    load_in_4bit = True,
    load_in_8bit = False,
    verbose = True,
    requantize_packed = True,
    rewrite_modelopt = True,
    token = None,
    model_name = None,
    revision = None,
    hub_kwargs = None,
    allow_fp8_to_nf4 = True,
):
    """Set requantize_packed = False under fast_inference / full_finetuning: nothing would consume the plan."""
    # Inkling 2's "modelopt" config is decoded by transformers' conversion mapping, not the ModelOpt rewrite.
    from .inkling2 import (
        inkling2_owns_modelopt_quantization,
        drop_inkling2_quantization_config,
        register_inkling2_expert_dequantization,
        raise_if_inkling2_unsupported,
    )

    if inkling2_owns_modelopt_quantization(model_config):
        # Without the dequantizing expert mapping the load would fail later on a shape mismatch.
        raise_if_inkling2_unsupported()
        drop_inkling2_quantization_config(model_config, verbose = verbose, load_in_4bit = load_in_4bit)
        register_inkling2_expert_dequantization()
        from .inkling2_packed import (
            inkling2_packed_experts_enabled,
            install_inkling2_packed_expert_loading,
        )

        if (
            inkling2_packed_experts_enabled()
        ):  # opt-in: the released NVFP4 / MXFP8 experts stay packed
            install_inkling2_packed_expert_loading()
        return load_in_4bit, load_in_8bit, None
    from .inkling2_packed import warn_if_inkling2_packed_experts_inert

    # The packed-experts flag only engages on the released checkpoint above.
    warn_if_inkling2_packed_experts_inert(
        model_config, model_name = model_name, load_in_4bit = load_in_4bit
    )
    quant_method = get_quant_type(model_config)
    if quant_method is None:
        # Also under vLLM: it reads the file itself, but the bitsandbytes flags must still drop.
        from .modelopt_fp8 import attach_hf_quant_config
        from .modelopt_nvfp4 import name_modelopt_config
        if name_modelopt_config(model_config) or attach_hf_quant_config(
            model_config,
            token = token,
            model_name = model_name,
            revision = revision,
            hub_kwargs = hub_kwargs,
        ):
            quant_method = get_quant_type(model_config)

    if quant_method is None:
        from ._missing_weights import stop_for_mlx_checkpoint
        stop_for_mlx_checkpoint(
            getattr(model_config, "quantization_config", None), model_name, token
        )
    if quant_method is None or quant_method == "bitsandbytes":
        return load_in_4bit, load_in_8bit, quant_method

    if str(quant_method).lower() == "modelopt_mixed":
        from .modelopt_nvfp4 import use_one_modelopt_name
        quant_method = use_one_modelopt_name(model_config)

    if str(quant_method).lower() in ("compressed-tensors", "compressed_tensors", "sparseml"):
        from .mxfp4_compressed_linear import install_compressed_tensors_keep_packed

        install_compressed_tensors_keep_packed()
        from .packed_expert_loader import install_packed_expert_loading

        install_packed_expert_loading()
        from .modelopt_nvfp4 import arm_saved_fp8_tables

        arm_saved_fp8_tables(model_config)

    # Arming drops the packed quant config, so load_in_4bit stays on for bnb re-quantization.
    if (
        requantize_packed
        and load_in_4bit
        and not load_in_8bit
        and str(quant_method).lower() in ("compressed-tensors", "compressed_tensors", "sparseml")
    ):
        from .compressed_tensors_bnb import arm_compressed_tensors_bnb_loading
        if arm_compressed_tensors_bnb_loading(model_config, verbose = verbose) is not None:
            return True, False, None

    if str(quant_method).lower() == "modelopt":
        # Whoever loads the weights (vLLM included), a merged_16bit save must dequantize them, or refuse NVFP4.
        from .modelopt_fp8 import enable_modelopt_merged_save
        from .modelopt_nvfp4 import refuse_modelopt_nvfp4_merged_save

        enable_modelopt_merged_save(model_config)
        refuse_modelopt_nvfp4_merged_save()
    if rewrite_modelopt and str(quant_method).lower() == "modelopt":
        from .modelopt_nvfp4 import arm_modelopt_nvfp4_loading
        if arm_modelopt_nvfp4_loading(model_config, verbose = verbose) is not None:
            quant_method = "compressed-tensors"
    if rewrite_modelopt and str(quant_method).lower() == "modelopt":
        from .modelopt_fp8 import arm_modelopt_fp8_loading
        if arm_modelopt_fp8_loading(model_config, verbose = verbose) is not None:
            quant_method = "fp8"

    if str(quant_method).lower() == "fp8":
        from ._fp8_turned_experts import install_fp8_turned_experts

        install_fp8_turned_experts()
        from .nvfp4_experts_as_mxfp4 import install_nvfp4_experts_as_mxfp4

        install_nvfp4_experts_as_mxfp4()

    if allow_fp8_to_nf4 and str(quant_method).lower() == "fp8":
        from .fp8_to_nf4 import maybe_arm_fp8_to_nf4
        if maybe_arm_fp8_to_nf4(model_config, load_in_4bit, load_in_8bit, verbose = verbose):
            return load_in_4bit, load_in_8bit, None

    if load_in_4bit or load_in_8bit:
        if verbose:
            print(
                f"Unsloth: Model already quantized with {quant_method}. "
                f"Disabling `load_in_4bit` and `load_in_8bit` to avoid quantization config conflict."
            )
            if load_in_4bit and not load_in_8bit and str(quant_method).lower() == "fp8":
                from .fp8_to_nf4 import (
                    explicit_4bit_requested,
                    fp8_block_quantization_config,
                    fp8_to_nf4_disabled,
                )
                if (
                    not explicit_4bit_requested()
                    and not fp8_to_nf4_disabled()
                    and fp8_block_quantization_config(model_config) is not None
                ):
                    print(
                        "Unsloth: Pass `load_in_4bit = True` explicitly (or set UNSLOTH_FP8_TO_NF4=1) to "
                        "quantize this fp8 checkpoint to 4bit while it loads."
                    )
        load_in_4bit = False
        load_in_8bit = False

    return load_in_4bit, load_in_8bit, quant_method


def quantization_config_selects_bnb_4bit(quantization_config):
    if quantization_config is None:
        return True
    if isinstance(quantization_config, dict):
        get = quantization_config.get
    else:
        get = lambda key, default = None: getattr(quantization_config, key, default)
    method = get("quant_method", "") or ""
    # BitsAndBytesConfig stores a QuantizationMethod enum, whose str() is the member name on some Pythons.
    method = str(getattr(method, "value", method)).lower()
    # The dict shorthand {"load_in_4bit": True} has no quant_method.
    if not method and isinstance(quantization_config, dict):
        method = "bitsandbytes"
    if "bitsandbytes" not in method:
        return False
    return bool(get("load_in_4bit", False)) and not bool(get("load_in_8bit", False))


_FUSED_EXPERT_SUFFIX = ".experts.gate_up_proj"


def _safetensors_dtypes(path, names = None):
    from safetensors import safe_open
    with safe_open(path, framework = "pt") as f:
        keys = f.keys() if names is None else names
        return {k: f.get_slice(k).get_dtype() for k in keys}


class GptOssUnknownExpertLayoutError(RuntimeError):
    """A bitsandbytes gpt-oss checkpoint whose expert layout cannot be read without loading its weights."""


class _UnreadableCheckpointNames(Exception):
    """The checkpoint is a lone pytorch_model.bin whose tensor names cannot be read without loading it."""


def _with_variant(filename, variant):
    # Mirrors transformers' _add_variant.
    if not variant:
        return filename
    parts = filename.split(".")
    return ".".join(parts[:-1] + [variant, parts[-1]])


def _index_weight_map(path):
    import json
    with open(path, "r", encoding = "utf-8") as f:
        return json.load(f).get("weight_map", {}) or {}


def _bin_dtypes(path):
    from ..import_fixes import refuse_pickle_checkpoint_on_old_torch

    refuse_pickle_checkpoint_on_old_torch(path)
    # mmap + weights_only reads the pickle and storage metadata, not the tensor bytes.
    state_dict = torch.load(path, map_location = "cpu", mmap = True, weights_only = True)
    return {k: str(v.dtype) for k, v in state_dict.items() if isinstance(v, torch.Tensor)}


def _read_safetensors_header_dtypes(f):
    import json
    import struct

    (size,) = struct.unpack("<Q", f.read(8))
    if size > 100_000_000:  # safetensors' own header limit
        raise ValueError("invalid safetensors header size")
    header = json.loads(f.read(size))
    return {k: v.get("dtype") for k, v in header.items() if k != "__metadata__"}


def _hub_safetensors_header_dtypes(
    repo_id,
    filename,
    revision = None,
    token = None,
):
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem(token = token)
    with fs.open(f"{repo_id}/{filename}", "rb", revision = revision, block_size = 0) as f:
        return _read_safetensors_header_dtypes(f)


def _hub_live_commit(
    repo_id,
    revision = None,
    token = None,
):
    """A branch can move past the cache and hf_hub_download refreshes it, so cache lookups need the live commit."""
    if isinstance(revision, str) and re.fullmatch(r"[0-9a-f]{40}", revision):
        return revision
    try:
        from huggingface_hub import HfApi
        return HfApi(token = token).model_info(repo_id, revision = revision).sha or None
    except Exception:
        return None


def _load_commit(
    model_name,
    revision = None,
    token = None,
    cache_dir = None,
):
    memo = _load_memo()
    if memo is None or _env_says_offline():
        return None
    commit = _pinned_commit(_resolved_revision(model_name, revision, token, cache_dir = cache_dir))
    if commit is not None:
        return commit
    key = ("load_commit", model_name, revision, token)
    if key not in memo:
        commit = _hub_live_commit(model_name, revision, token)
        if commit is None:
            return None
        memo[key] = commit
    return memo[key]


def _cached_safetensors_repo_dtypes(
    model_name,
    commit,
    token = None,
    cache_dir = None,
):
    from huggingface_hub import _CACHED_NO_EXIST, file_exists, try_to_load_from_cache

    def cached(filename):
        return try_to_load_from_cache(model_name, filename, cache_dir = cache_dir, revision = commit)

    def header(path):
        with open(path, "rb") as f:
            return _read_safetensors_header_dtypes(f)

    single = cached("model.safetensors")
    if isinstance(single, str):
        return header(single)
    index = cached("model.safetensors.index.json")
    if not isinstance(index, str):
        return None
    weight_map = _index_weight_map(index)
    out = dict.fromkeys(weight_map)
    shards = sorted(set(weight_map.values()))
    # An index can name paths outside the snapshot.
    if not shards or any(_explicit_weights_filename(shard) != shard for shard in shards):
        return None
    paths = [cached(shard) for shard in shards]
    if not all(isinstance(path, str) for path in paths):
        return None
    # model.safetensors outranks its index: uncached is not absent.
    if single is not _CACHED_NO_EXIST and file_exists(
        model_name, "model.safetensors", revision = commit, token = token
    ):
        return None
    for path in paths:
        out.update(header(path))
    return out


_ESCAPING_WEIGHTS_FILENAME = object()


def _explicit_weights_filename(transformers_weights, model_dir = None):
    """File transformers loads by explicit name; None if unused, sentinel if it escapes the model dir."""
    if not isinstance(transformers_weights, str) or not transformers_weights.endswith(
        (".safetensors", ".safetensors.index.json")
    ):
        return None
    base = os.path.abspath(model_dir or "model_dir")
    try:
        contained = (
            os.path.commonpath([base, os.path.abspath(os.path.join(base, transformers_weights))])
            == base
        )
    except ValueError:
        contained = False
    return transformers_weights if contained else _ESCAPING_WEIGHTS_FILENAME


def _checkpoint_tensor_dtypes(
    model_name,
    token = None,
    revision = None,
    subfolder = None,
    cache_dir = None,
    local_files_only = False,
    variant = None,
    use_safetensors = None,
    transformers_weights = None,
):
    """Raises _UnreadableCheckpointNames for a lone .bin whose tensor names cannot be read."""
    if not isinstance(model_name, str) or not model_name:
        return None
    local_root = None
    if os.path.isdir(model_name):
        local_root = os.path.join(model_name, subfolder) if subfolder else model_name
    explicit = _explicit_weights_filename(transformers_weights, local_root)
    if explicit is _ESCAPING_WEIGHTS_FILENAME:
        return None
    st_index, st_single = (
        _with_variant(f, variant) for f in ("model.safetensors.index.json", "model.safetensors")
    )
    bin_index, bin_single = (
        _with_variant(f, variant) for f in ("pytorch_model.bin.index.json", "pytorch_model.bin")
    )
    if use_safetensors is False:
        st_index = st_single = None
    elif use_safetensors:
        bin_index = bin_single = None
    if explicit is not None:
        # Loaded verbatim (no variant / use_safetensors) with no fallback to standard names.
        bin_index = bin_single = None
        if explicit.endswith(".safetensors.index.json"):
            st_index, st_single = explicit, None
        else:
            st_index, st_single = None, explicit
    index_files = [f for f in (st_index, bin_index) if f]

    def _local_shard_dtypes(path, names):
        if path.endswith(".safetensors"):
            return _safetensors_dtypes(path, names)
        found = _bin_dtypes(path)
        return {n: found.get(n) for n in names}

    def _fill_fused_dtypes(weight_map, shard_dtypes):
        out = dict.fromkeys(weight_map)
        shards = {}
        for name, shard in weight_map.items():
            if name.endswith(_FUSED_EXPERT_SUFFIX):
                shards.setdefault(shard, []).append(name)
        for shard, names in shards.items():
            try:
                found = shard_dtypes(shard, names)
            except Exception:
                continue
            out.update({n: found.get(n) for n in names})
        return out

    try:
        if os.path.isdir(model_name):
            root = os.path.join(model_name, subfolder) if subfolder else model_name
            # transformers' order: a lone file beats an index of the same format, which may be stale.
            for filename in (st_single, st_index, bin_single, bin_index):
                path = os.path.join(root, filename) if filename else None
                if not path or not os.path.isfile(path):
                    continue
                if filename in index_files:
                    return _fill_fused_dtypes(
                        _index_weight_map(path),
                        lambda shard, names: _local_shard_dtypes(os.path.join(root, shard), names),
                    )
                if filename == st_single:
                    return _safetensors_dtypes(path)
                try:
                    return _bin_dtypes(path)
                except Exception:
                    raise _UnreadableCheckpointNames(path)
            return None

        commit = None if local_files_only else _load_commit(model_name, revision, token, cache_dir)
        if (
            not local_files_only
            and not subfolder
            and not variant
            and st_single
            and explicit is None
        ):
            memo = _load_memo()
            memo_key = ("checkpoint_tensor_dtypes", model_name, commit)
            out = None
            if commit is not None:
                if memo_key in memo:
                    return dict(memo[memo_key])
                try:
                    out = _cached_safetensors_repo_dtypes(model_name, commit, token, cache_dir)
                except Exception:
                    out = None
            if out is None:
                try:
                    from huggingface_hub import get_safetensors_metadata

                    metadata = get_safetensors_metadata(
                        model_name, revision = commit or revision, token = token
                    )
                    out = dict.fromkeys(metadata.weight_map)
                    for file_metadata in metadata.files_metadata.values():
                        for name, info in file_metadata.tensors.items():
                            out[name] = info.dtype
                except Exception:
                    out = None
            if out is not None:
                if commit is not None:
                    memo[memo_key] = dict(out)
                return out
        from huggingface_hub import hf_hub_download

        hub = dict(revision = revision, subfolder = subfolder, cache_dir = cache_dir, token = token)
        if not local_files_only and not _env_says_offline():
            # Cached files of a moved branch are stale: look them up under the commit it names now.
            live_commit = commit or _hub_live_commit(model_name, revision, token)
            if live_commit is not None:
                hub["revision"] = live_commit

        def _hub_index_dtypes(index_file):
            try:
                index_path = hf_hub_download(
                    model_name, index_file, local_files_only = local_files_only, **hub
                )
            except Exception:
                return None
            weight_map = _index_weight_map(index_path)

            def _hub_shard_dtypes(shard, names):
                try:
                    path = hf_hub_download(model_name, shard, local_files_only = True, **hub)
                except Exception:
                    path = None
                if path is not None:
                    return _local_shard_dtypes(path, names)
                if local_files_only or not shard.endswith(".safetensors"):
                    return {}
                remote = f"{subfolder}/{shard}" if subfolder else shard
                return _hub_safetensors_header_dtypes(model_name, remote, hub["revision"], token)

            return _fill_fused_dtypes(weight_map, _hub_shard_dtypes)

        # Same order as transformers: model.safetensors, its index, pytorch_model.bin, its index.
        if st_single:
            try:
                return _safetensors_dtypes(
                    hf_hub_download(model_name, st_single, local_files_only = True, **hub)
                )
            except Exception:
                pass
            if not local_files_only:
                remote = f"{subfolder}/{st_single}" if subfolder else st_single
                try:
                    return _hub_safetensors_header_dtypes(
                        model_name, remote, hub["revision"], token
                    )
                except Exception:
                    pass
        if st_index:
            found = _hub_index_dtypes(st_index)
            if found is not None:
                return found
        if not bin_single:
            return _hub_index_dtypes(bin_index) if bin_index else None
        try:
            cached_bin = hf_hub_download(model_name, bin_single, local_files_only = True, **hub)
        except Exception:
            cached_bin = None
        if cached_bin is not None:
            try:
                return _bin_dtypes(cached_bin)
            except Exception:
                raise _UnreadableCheckpointNames(cached_bin)
        if not local_files_only:
            from huggingface_hub import file_exists

            remote = f"{subfolder}/{bin_single}" if subfolder else bin_single
            try:
                exists = file_exists(model_name, remote, revision = hub["revision"], token = token)
            except Exception:
                exists = False
            if exists:
                raise _UnreadableCheckpointNames(f"{model_name}/{remote}")
        return _hub_index_dtypes(bin_index) if bin_index else None
    except _UnreadableCheckpointNames:
        raise
    except Exception:
        return None


def _gpt_oss_bnb_checkpoint_expert_layout(dtypes):
    """'split', 'fused', 'fused_no_quant_state' (packed bytes, no quant state), 'fused_unknown_dtype' or None."""
    if not dtypes:
        return None
    if any(".experts.gate_up_projs." in n or ".experts.down_projs." in n for n in dtypes):
        return "split"
    fused = [n for n in dtypes if n.endswith(_FUSED_EXPERT_SUFFIX)]
    if not fused:
        return None
    for name in fused:
        if name + ".absmax" in dtypes:
            continue
        if dtypes[name] is None:
            return "fused_unknown_dtype"
        if dtypes[name] in ("U8", "I8", "torch.uint8", "torch.int8"):
            return "fused_no_quant_state"
    return "fused"


def gpt_oss_checkpoint_has_fused_experts(
    config,
    model_name = None,
    **hub_kwargs,
):
    """True for fused gpt-oss experts, which zoo's bnb split classes cannot load; None if unknown."""
    if config is None:
        return None
    quantization_config = getattr(config, "quantization_config", None)
    if not quantization_config:
        return True
    if model_name is None:
        return False
    get = (
        quantization_config.get
        if isinstance(quantization_config, dict)
        else lambda key, default = None: getattr(quantization_config, key, default)
    )
    quant_method = get("quant_method", None)
    quant_method = getattr(quant_method, "value", quant_method)
    if str(quant_method).lower() != "bitsandbytes":
        return False
    hub_kwargs.setdefault("transformers_weights", getattr(config, "transformers_weights", None))
    try:
        dtypes = _checkpoint_tensor_dtypes(model_name, **hub_kwargs)
    except _UnreadableCheckpointNames as exc:
        # Anything not named *-unsloth-bnb-4bit may be a fused save; guessing split loads random experts.
        if "unsloth-bnb-4bit" in str(model_name).lower():
            return False
        # A lone .bin outranks its index (transformers' order): advising an index cannot help.
        unreadable = str(exc)
        fix = (
            "Re-save it with `safe_serialization = True` (safetensors), or re-save "
            f"`{os.path.basename(unreadable)}` with a recent torch (zip serialization) so it can be "
            "memory-mapped."
        )
        if not os.path.isfile(unreadable):
            fix += " Downloading it locally first also lets its tensor names be read."
        raise GptOssUnknownExpertLayoutError(
            f"Unsloth: `{model_name}` is a bitsandbytes gpt-oss checkpoint whose weights load from a "
            f"single `{os.path.basename(unreadable)}`, so its expert layout (fused or Unsloth's split "
            "pre-quantized layout) cannot be read without loading the weights, and a wrong guess loads "
            f"random experts. {fix}"
        ) from None
    layout = _gpt_oss_bnb_checkpoint_expert_layout(dtypes)
    if layout == "fused_unknown_dtype":
        raise GptOssUnknownExpertLayoutError(
            f"Unsloth: `{model_name}` is a bitsandbytes gpt-oss checkpoint with fused experts and no "
            "4-bit quantization state, and the dtype of its expert weights cannot be read without "
            "downloading them, so packed 4-bit bytes (unrestorable) cannot be told apart from 16-bit "
            "weights. Download it locally first, or re-save it with `safe_serialization = True`."
        )
    if layout == "fused_no_quant_state":
        raise RuntimeError(
            f"Unsloth: `{model_name}` is a 4-bit gpt-oss checkpoint whose fused expert weights were saved "
            "without their bitsandbytes quantization state, so the experts cannot be restored. Reload the "
            "original 16-bit checkpoint with `load_in_4bit = True` instead."
        )
    return None if layout is None else layout == "fused"


def quantization_config_is_bnb_4bit(quantization_config):
    if quantization_config is None or (
        isinstance(quantization_config, dict) and not quantization_config
    ):
        return False
    return quantization_config_selects_bnb_4bit(quantization_config)


def refuse_gpt_oss_fused_4bit_float16(dtype, supports_bfloat16 = True):
    """Without bfloat16, gpt-oss computes in float16 even for dtype = torch.float32, and fused 4-bit experts overflow."""
    if dtype != torch.float16 and (supports_bfloat16 or dtype != torch.float32):
        return
    raise NotImplementedError(
        "Unsloth: this gpt-oss checkpoint stores fused experts, and in float16 (this GPU has no bfloat16, "
        "or dtype = torch.float16) its fused 4-bit experts would overflow. dtype = torch.float32 does not "
        "help on a GPU without bfloat16, since gpt-oss then still computes in float16. Use the pre-quantized "
        "unsloth/gpt-oss-20b-unsloth-bnb-4bit (or -120b), or a GPU with bfloat16."
    )


def gpt_oss_keeps_checkpoint_quantization(model_name, config, load_in_4bit):
    """Unquantized gpt-oss takes bnb 4-bit, not 8-bit: bnb 8-bit only replaces nn.Linear, not fused experts."""
    name = str(model_name).lower()
    if "gpt-oss-20b" not in name and "gpt-oss-120b" not in name:
        return False
    return bool(getattr(config, "quantization_config", None)) or not load_in_4bit


def sync_unsloth_model_name_bnb_flags(
    load_in_4bit,
    load_in_8bit,
    config = None,
    model_name = None,
    **hub_kwargs,
):
    """UNSLOTH_MODEL_NAME is built from the pre-remap config, so its bnb tokens can be wrong; gpt-oss reads them."""
    name = os.environ.get("UNSLOTH_MODEL_NAME", "")
    if "gpt_oss" not in name.replace("-", "_"):
        return
    if load_in_4bit and gpt_oss_checkpoint_has_fused_experts(config, model_name, **hub_kwargs):
        if os.environ.get("UNSLOTH_GPT_OSS_BNB4BIT_PATCHED", "0") == "1":
            raise RuntimeError(
                "Unsloth: this gpt-oss checkpoint is not quantized (fused experts), but the 4-bit gpt-oss "
                "classes for pre-quantized checkpoints were already installed, so its experts and router "
                "would load randomly initialised. Load the base model directly, use "
                "`load_in_4bit = False`, or use a pre-quantized checkpoint such as "
                "unsloth/gpt-oss-20b-unsloth-bnb-4bit."
            )
        load_in_4bit = False
    for flag, present in (
        ("_load_in_4bit_", bool(load_in_4bit)),
        ("_load_in_8bit_", bool(load_in_8bit)),
    ):
        if present and flag not in name:
            name += flag
        elif not present and flag in name:
            name = name.replace(flag, "")
    os.environ["UNSLOTH_MODEL_NAME"] = name


def _allow_torchao_perblock_safetensors():
    """torchao's safetensors loader allow-lists PerRow but not PerBlock, so block FP8 saves fail to reload."""
    try:
        from torchao.prototype.safetensors import safetensors_utils
        from torchao.quantization import PerBlock
    except Exception:
        return
    allowed = getattr(safetensors_utils, "ALLOWED_CLASSES", None)
    if isinstance(allowed, dict):
        allowed.setdefault("PerBlock", PerBlock)


def _allow_perblock_checkpoint(config):
    if _loaded_quant_method(config) == "torchao":
        _allow_torchao_perblock_safetensors()


def _get_fp8_mode_and_check_settings(
    load_in_fp8: Union[bool, str],
    fast_inference: bool,
    full_finetuning: bool = False,
    load_in_4bit: bool = False,
    load_in_8bit: bool = False,
    load_in_16bit: bool = False,
) -> str:
    """Return "row" or "block". CUDA needs FP8 cores (compute capability 8.9, or 9.0 with fast_inference)."""
    assert load_in_fp8 is not False
    if load_in_fp8 is True:
        fp8_mode = "row"
    else:
        fp8_mode = load_in_fp8

    if fp8_mode not in ["row", "block"]:
        raise ValueError(f"Unsloth: `load_in_fp8` can only be 'row' or 'block', got '{fp8_mode}'")
    if full_finetuning:
        raise ValueError("Unsloth: `load_in_fp8` is not compatible with full finetuning")
    if load_in_4bit or load_in_8bit or load_in_16bit:
        raise ValueError(
            "Unsloth: `load_in_fp8` is not compatible with `load_in_4bit`, `load_in_8bit` or `load_in_16bit`",
        )

    min_torchao = "0.15.0"
    if DEVICE_TYPE_TORCH == "xpu":
        if fast_inference:
            raise ValueError(
                "Unsloth: On the fly `load_in_fp8` on Intel XPU needs `fast_inference = False`."
            )
        min_torchao = "0.18.0"
    else:
        capability = (0, 0)
        if torch.cuda.is_available() and torch.version.cuda:
            capability = tuple(torch.cuda.get_device_capability())
        if capability < (8, 9):
            raise ValueError(
                "Unsloth: this GPU cannot multiply in FP8, so `load_in_fp8` cannot convert a model here. "
                "Use `load_in_4bit = True`, or 16 bit with `load_in_4bit = False`."
            )
        if capability < (9, 0) and fast_inference:
            raise ValueError(
                "Unsloth: `load_in_fp8` with `fast_inference = True` cannot convert a model on this GPU. "
                "Set `fast_inference = False`, load a model that has an FP8 repository, or use "
                "`load_in_4bit = True`."
            )

    if Version(torch.__version__) < Version("2.9.0"):
        raise ValueError(
            "Unsloth: On the fly `load_in_fp8` requires torch 2.9.0+. Try `unsloth/Qwen3-8B` instead."
        )

    # CUDA needs pytorch/ao#3158 (0.15.0); XPU was validated on 0.18.0.
    if importlib.util.find_spec("torchao") is None:
        raise ValueError(
            "Unsloth: On the fly `load_in_fp8` needs torchao, which is not installed. Install it with "
            f"{torchao_install_hint()} Or load a model that has an FP8 repository, such as `unsloth/Qwen3-8B`."
        )
    import torchao

    if Version(torchao.__version__) < Version(min_torchao):
        on_xpu = " on Intel XPU" if DEVICE_TYPE_TORCH == "xpu" else ""
        raise ValueError(
            f"Unsloth: `load_in_fp8`{on_xpu} requires torchao {min_torchao}+ (or nightly).\n"
            f"You have torchao version={torchao.__version__}\n"
            "Use `pip install --upgrade --force-reinstall torchao`"
        )
    _allow_torchao_perblock_safetensors()
    from .quantized_base_export import patch_packed_experts_save

    patch_packed_experts_save()  # else save_pretrained of the loaded model stops on transformers 5

    if fp8_mode == "row" and load_in_fp8 is True and DEVICE_TYPE_TORCH != "xpu":
        # torchao's per-row GEMM is torch's row-wise _scaled_mm, which the Windows wheels do not ship.
        from ..kernels.fp8_lora import rowwise_supported
        try:
            rowwise = rowwise_supported(torch.device("cuda", torch.cuda.current_device()))
        except Exception:  # no verdict: keep per-row
            rowwise = True
        if not rowwise:
            print(
                "Unsloth: this torch build has no row-wise fp8 _scaled_mm, so `load_in_fp8 = True` "
                "quantizes per block instead (as `load_in_fp8 = 'block'`)."
            )
            fp8_mode = "block"

    if (
        importlib.util.find_spec("fbgemm_gpu") is not None
        and importlib.util.find_spec("fbgemm_gpu.experimental") is not None
    ):
        import fbgemm_gpu.experimental.gen_ai
        if Version(fbgemm_gpu.__version__) < Version("1.4.1"):
            os.environ["UNSLOTH_HAS_FBGEMM"] = "0"
            from unsloth_zoo.log import logger
            logger.info(
                f"Unsloth: fbgemm_gpu_genai=={fbgemm_gpu.__version__} is old for FP8 loading. "
                f"Using Triton kernels instead."
            )
    return fp8_mode


def _is_tensor_subclass_weight(t):
    """torchao.float8's training weights are not counted: they implement reshape and DDP trains them."""
    if type(t).__module__.startswith("torchao.float8"):
        return False
    if any(c.__module__.split(".")[0] == "torchao" for c in type(t).__mro__):
        return True
    try:
        from torch.distributed.tensor import DTensor
        if isinstance(t, DTensor):
            return False
    except Exception:
        pass
    try:
        from torch.utils._python_dispatch import is_traceable_wrapper_subclass
        return is_traceable_wrapper_subclass(t)
    except Exception:
        return False


def _holds_float8(t, depth = 0):
    if "float8" in str(t.dtype):
        return True
    if depth > 3 or not hasattr(t, "__tensor_flatten__"):
        return False
    try:
        names = t.__tensor_flatten__()[0]
    except Exception:
        return False
    for name in names:
        inner = getattr(t, name, None)
        if isinstance(inner, torch.Tensor) and _holds_float8(inner, depth + 1):
            return True
    return False


def _ddp_can_flatten(t):
    """DDP's start-up broadcast flattens every parameter, which some tensor subclasses do not implement."""
    try:
        torch._utils._flatten_dense_tensors([t.detach()])
        return True
    except Exception:
        return False


def _frozen_tensor_subclass_names_for_ddp(model, refuse_trainable = False):
    """Frozen subclass weights can skip DDP: every rank loads the same checkpoint and they have no gradient."""
    frozen, trainable = [], []
    for name, p in model.named_parameters():
        if not _is_tensor_subclass_weight(p):
            continue
        if not p.requires_grad:
            frozen.append(name)
        elif _holds_float8(p) or not _ddp_can_flatten(p):
            # Refused: FP8 storage or weights DDP cannot flatten. Subclasses that flatten (e.g. NF4Tensor) still train.
            trainable.append(name)
    if trainable and refuse_trainable:
        raise NotImplementedError(
            f"Unsloth: DDP cannot train the {type(model.get_parameter(trainable[0])).__name__} weight "
            f"{trainable[0]} ({len(trainable)} such weights are trainable); it cannot be broadcast or have "
            "its gradient all-reduced. Train LoRA on the frozen FP8 base (get_peft_model), or load in 16-bit."
        )
    return frozen


def _exclude_rope_inv_freq_from_ddp(model):
    # Rotary inv_freq buffers stay on CPU, so DDP must skip them or NCCL crashes; redo after PEFT renames them.
    keep_rope_out_of_ddp(model)
    ignored = list(getattr(model, "_ddp_params_and_buffers_to_ignore", None) or [])
    try:
        for fqn in _frozen_tensor_subclass_names_for_ddp(model):
            if fqn not in ignored:
                ignored.append(fqn)
    except Exception:
        pass
    if ignored:
        try:
            from torch.nn.parallel import DistributedDataParallel
            DistributedDataParallel._set_params_and_buffers_to_ignore_for_model(model, ignored)
        except Exception:
            # Private PyTorch API: if it moves or changes signature, set the attribute DDP reads.
            model._ddp_params_and_buffers_to_ignore = ignored
    return model


# Decide offline once at the load boundary and force it around the whole load, so nested HF calls inherit it.


_OFFLINE_ENV_VALUES = {"1", "true", "yes", "on"}
_OFFLINE_ENV_KEYS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")


def _env_says_offline():
    return any(
        os.environ.get(_k, "").strip().lower() in _OFFLINE_ENV_VALUES for _k in _OFFLINE_ENV_KEYS
    )


def _get_effective_local_files_only(kwargs):
    if kwargs.get("local_files_only", None):
        return True
    return _env_says_offline()


# Stamped for later saves: transformers never copies local_files_only into tokenizer.init_kwargs (#7481).
_LOCAL_FILES_ONLY_ATTR = "_unsloth_local_files_only"
_LOADED_CACHE_DIR_ATTR = "_unsloth_loaded_cache_dir"
_LOADED_REVISION_ATTR = "_unsloth_loaded_revision"


def _mark_loaded_revision(
    result,
    revision,
    cache_dir = None,
    load_kwargs = None,
):
    from ..save import _capture_source_tokenizer_class
    for obj in result if isinstance(result, (tuple, list)) else (result,):
        try:
            targets = (obj, getattr(obj, "tokenizer", None))
        except Exception:
            targets = (obj,)
        for target in targets:
            if target is None:
                continue
            try:
                if revision is not None:
                    setattr(target, _LOADED_REVISION_ATTR, str(revision))
                if cache_dir and not getattr(target, _LOADED_CACHE_DIR_ATTR, None):
                    setattr(target, _LOADED_CACHE_DIR_ATTR, str(cache_dir))
                source_tokenizer = getattr(target, "tokenizer", target)
                context = load_kwargs or {}
                _capture_source_tokenizer_class(
                    target,
                    source = getattr(source_tokenizer, "name_or_path", None)
                    if load_kwargs is not None
                    else None,
                    cache_dir = _tokenizer_cache_dir(source_tokenizer),
                    revision = _tokenizer_revision(source_tokenizer)
                    or context.get("tokenizer_revision")
                    or context.get("revision"),
                    subfolder = context.get("subfolder") or "",
                )
            except Exception:
                pass
    return result


def _tokenizer_revision(tokenizer):
    tokenizer = tokenizer.tokenizer if hasattr(tokenizer, "tokenizer") else tokenizer
    return getattr(tokenizer, _LOADED_REVISION_ATTR, None)


def _mark_loaded_local_files_only(result, cache_dir = None):
    for obj in result if isinstance(result, (tuple, list)) else (result,):
        try:
            # A processor keeps an inner tokenizer, so stamp both; a wrapped model can raise from its own __getattr__.
            targets = (obj, getattr(obj, "tokenizer", None))
        except Exception:
            targets = (obj,)
        for target in targets:
            if target is None:
                continue
            try:
                setattr(target, _LOCAL_FILES_ONLY_ATTR, True)
                if cache_dir:
                    setattr(target, _LOADED_CACHE_DIR_ATTR, str(cache_dir))
            except Exception:
                pass
    return result


def _tokenizer_cache_dir(tokenizer):
    tokenizer = tokenizer.tokenizer if hasattr(tokenizer, "tokenizer") else tokenizer
    return getattr(tokenizer, _LOADED_CACHE_DIR_ATTR, None)


def _tokenizer_wants_local_only(tokenizer):
    if _env_says_offline():
        return True
    if getattr(tokenizer, _LOCAL_FILES_ONLY_ATTR, False):
        return True
    init_kwargs = getattr(tokenizer, "init_kwargs", None) or {}
    return bool(init_kwargs.get("local_files_only"))


def _is_offline_related_error(exc):
    """Plain FileNotFoundError is not offline; LocalEntryNotFoundError is."""
    import socket
    import ssl
    import urllib.error

    # Match network failures by type (locale independent), not just message wording.
    _net_types = [ConnectionError, TimeoutError, socket.gaierror, urllib.error.URLError]
    _offline_fnf_types = ()  # FileNotFoundError subclasses that count as offline
    # urllib HTTPError is a URLError subclass, so judge it by status: 5xx is offline, 4xx propagates.
    _http_types = (urllib.error.HTTPError,)
    _ssl_types = [ssl.SSLError]
    try:
        import requests

        _net_types += [requests.exceptions.ConnectionError, requests.exceptions.Timeout]
        _http_types += (requests.exceptions.HTTPError,)
        _ssl_types.append(requests.exceptions.SSLError)
    except Exception:
        pass
    try:
        from huggingface_hub.errors import (
            OfflineModeIsEnabled,
            HfHubHTTPError,
            LocalEntryNotFoundError,
        )

        _net_types += [OfflineModeIsEnabled, LocalEntryNotFoundError]
        _offline_fnf_types = (LocalEntryNotFoundError,)
        _http_types += (HfHubHTTPError,)
    except Exception:
        pass
    _net_types = tuple(_net_types)
    _ssl_types = tuple(_ssl_types)

    def _http_status(e):
        resp = getattr(e, "response", None)
        code = getattr(resp, "status_code", None)
        if code is None:
            code = getattr(e, "status_code", None)
        if code is None:
            code = getattr(e, "code", None)
        try:
            return int(code)
        except (TypeError, ValueError):
            return None

    _wording = (
        "couldn't connect",
        "could not connect",
        "connection error",
        "connectionerror",
        "max retries",
        "offline",
        "timed out",
        "timeout",
        "couldn't reach",
        "could not reach",
        "failed to resolve",
        "getaddrinfo",
        "name resolution",
        "no address associated",
        "network is unreachable",
        "connection refused",
        "we couldn't connect to",
        "proxyerror",
        # Raw socket.gaierror DNS wording (Linux / macOS).
        "name or service not known",
        "temporary failure in name resolution",
        "nodename nor servname provided",
    )
    seen = set()
    cur = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        # TLS/cert failures are security-sensitive: never retry from cache for them, but check deeper causes.
        if isinstance(cur, _ssl_types) or isinstance(getattr(cur, "reason", None), _ssl_types):
            cur = cur.__cause__ or cur.__context__
            continue
        is_fnf = isinstance(cur, FileNotFoundError) and not isinstance(cur, _offline_fnf_types)
        # urllib HTTPError is a URLError (net type) but must be judged by status code below.
        if (
            isinstance(cur, _net_types)
            and not is_fnf
            and not isinstance(cur, urllib.error.HTTPError)
        ):
            return True
        if isinstance(cur, _http_types):
            code = _http_status(cur)
            if code is not None and 500 <= code < 600:
                return True
            if code is None and not is_fnf and any(w in str(cur).lower() for w in _wording):
                return True
        elif isinstance(cur, OSError) and not is_fnf:
            if any(w in str(cur).lower() for w in _wording):
                return True
        cur = cur.__cause__ or cur.__context__
    return False


# The depth counter lets nested windows share one flip: first entrant saves originals, last exit restores.


def _progress_bars_were_disabled():
    try:
        from huggingface_hub.utils import are_progress_bars_disabled
        return are_progress_bars_disabled()
    except Exception:
        return None


def _restore_progress_bars(were_disabled):
    """A loader disables progress bars around config probes and skips re-enabling them on error."""
    if were_disabled is False:
        try:
            from huggingface_hub.utils import enable_progress_bars
            enable_progress_bars()
        except Exception:
            pass


# Offline cache misses surface as these errors: the resolved path stays None and is dereferenced.
_EMPTY_CACHE_ARTIFACTS = (
    "'nonetype' object has no attribute 'endswith'",
    "'nonetype' object has no attribute 'readlines'",
    "argument should be a str or an os.pathlike object",
    "expected str, bytes or os.pathlike object",
    "stat: path should be string, bytes, os.pathlike or integer",
    "can't find a vocabulary file at path 'none'",
)


def _empty_cache_artifact(exc):
    """Matches the empty-cache artifact by name: every other retry failure must reach the user."""
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        text = str(exc).lower()
        # Gate on the None: the same TypeError wording about a real path is a caller bug, not an empty cache.
        if ("nonetype" in text or "path 'none'" in text) and any(
            artifact in text for artifact in _EMPTY_CACHE_ARTIFACTS
        ):
            return True
        exc = exc.__cause__ or exc.__context__
    return False


def _release_traceback_locals(error):
    """A retained exception keeps its frames alive, and a failed load's frames can pin a model's GPU tensors."""
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        for frame, _ in _traceback.walk_tb(error.__traceback__):
            cells, copy = _compiler_leftovers(frame)
            try:
                frame.clear()
            except RuntimeError:
                continue
            _empty_cells(cells)
            copy.clear()
            _release_what_clear_leaves(frame)
        error = error.__cause__ or error.__context__


def _compiler_leftovers(frame):
    module = str(frame.f_globals.get("__name__", ""))
    ours = module.startswith(("unsloth.", "unsloth_zoo."))
    if not ours and not module.startswith("torch._dynamo."):
        return [], {}
    held, code = frame.f_locals, frame.f_code
    values = {id(value) for value in held.values()}
    cells = [
        c for c in gc.get_referents(frame) if type(c) is types.CellType and id(c) not in values
    ]
    copy = held.get("locals") if code.co_name == "_compile" else None
    # The enclosing functions' cells come last, and torch may call those again.
    cells = cells[: len(code.co_cellvars)]
    if ours:
        cells = [c for c in cells if _holds_a_graph(c)]
    return cells, copy if type(copy) is dict else {}


def _holds_a_graph(value, depth = 3):
    if type(value) is types.CellType:
        try:
            value = value.cell_contents
        except ValueError:
            return False
    if isinstance(value, torch.Tensor):
        return value.requires_grad and not isinstance(value, torch.nn.Parameter)
    if type(value) is dict:
        value = value.values()
    elif type(value) not in (list, tuple):
        return False
    return depth > 0 and len(value) < 256 and any(_holds_a_graph(v, depth - 1) for v in value)


def _empty_cells(cells):
    for cell in cells:
        try:
            del cell.cell_contents
        except ValueError:
            pass


def _release_what_clear_leaves(frame):
    """frame.clear() keeps closures, where torch's hooked modules and checkpoint segments hold the graph; up to Python 3.12 also the locals copy."""
    frame.f_locals  # reading it again replaces that copy
    for function in gc.get_referents(frame):
        if not isinstance(function, types.FunctionType):
            continue
        # Only torch's per-call closures: a closure of the user may be called again.
        name = function.__qualname__
        if name == "Module._call_impl.<locals>.inner" or (
            "<locals>" in name and function.__module__ == "torch.utils.checkpoint"
        ):
            _empty_cells(function.__closure__ or ())


def _note_offline_retry(error, retry_error):
    """Use a note: Python prints a cause instead of a context, so chaining could hide the retry error."""
    text = f"Unsloth: retrying from the local cache also failed: {type(retry_error).__name__}: {retry_error}"
    try:
        error._unsloth_offline_retry_error = retry_error
    except Exception:
        pass
    _add_note(error, text)


def _add_note(error, text):
    try:
        error.add_note(text)
    except Exception:
        pass


# If left set past their load, they give the next model family wrong dtypes or uncompiled training.
LOAD_SCOPED_ENV_VARS = (
    "UNSLOTH_HIGH_PRECISION_LAYERNORM",
    "UNSLOTH_FORCE_CUSTOM_DTYPE",
    "UNSLOTH_COMPILE_DISABLE",
    "UNSLOTH_DISABLE_STATIC_GENERATION",
)
# The loaded model still reads these, so the next load restores them: {name: (before, after)}.
_LAST_LOAD_ENV = {}
_NEXT_LOAD_RESETS = (
    "UNSLOTH_FORCE_FLOAT32",
    "UNSLOTH_ENABLE_FULL_FINETUNING",
    "UNSLOTH_BFLOAT16_MIXED_PRECISION",
)


def _put_env(name, value):
    if value is None:
        os.environ.pop(name, None)
    else:
        os.environ[name] = value


def _restore_load_scoped_env(fn):
    @functools.wraps(fn)
    def _wrapper(*args, **kwargs):
        for name, (before, after) in _LAST_LOAD_ENV.items():
            if os.environ.get(name) == after:
                _put_env(name, before)
        _LAST_LOAD_ENV.clear()
        saved = {name: os.environ.get(name) for name in LOAD_SCOPED_ENV_VARS}
        kept = {name: os.environ.get(name) for name in _NEXT_LOAD_RESETS}
        try:
            result = fn(*args, **kwargs)
            remember_load_env(result[0] if isinstance(result, tuple) else result, saved)
            return result
        finally:
            for name, value in saved.items():
                _put_env(name, value)
            for name, value in kept.items():
                _LAST_LOAD_ENV[name] = (value, os.environ.get(name))

    return _wrapper


def _load_from_disk(fn, args, kwargs):
    """Some lookups ignore `cache_dir`, so the retry makes it the default cache."""
    cache_dir = kwargs.get("cache_dir")
    try:
        return fn(*args, **kwargs)
    except Exception as error:
        if (
            getattr(error, "_unsloth_tried_cache_dir", False)
            or not lacks_a_file(error)
            or not is_another_cache(cache_dir)
        ):
            raise
        first_error = error
        _release_traceback_locals(error)
    # Outside the except, which would keep the failed attempt's model alive.
    gc.collect()
    clean_gpu_cache()
    try:
        with default_cache_is(cache_dir):
            result = fn(*args, **kwargs)
    except Exception as error:
        if not lacks_a_file(error):
            raise
        _release_traceback_locals(error)
        _add_note(
            first_error,
            f"Unsloth: Searching only `cache_dir = {str(cache_dir)!r}` also failed: {type(error).__name__}: {error}",
        )
    else:
        print(f"Unsloth: Offline, so every file was read from `cache_dir = {str(cache_dir)!r}`.")
        return result
    first_error._unsloth_tried_cache_dir = True
    raise first_error


def _offline_aware_load(fn):
    """Decide offline once and force it around the whole load; an online network error retries once offline."""

    @functools.wraps(fn)
    def _wrapper(*args, **kwargs):
        def finish(result):
            return _mark_loaded_revision(
                result, None, cache_dir = kwargs.get("cache_dir"), load_kwargs = kwargs
            )

        if _get_effective_local_files_only(kwargs):
            asked = asked_for_offline(kwargs)
            kwargs["local_files_only"] = True
            with _force_hf_offline():
                result = _load_from_disk(fn, args, kwargs)
                # Stamp the objects: the env vars are restored on exit, so saving could not see the offline request.
                if asked:
                    _mark_loaded_local_files_only(result, kwargs.get("cache_dir"))
                return finish(result)
        _pb_were_disabled = _progress_bars_were_disabled()
        try:
            return finish(fn(*args, **kwargs))
        except Exception as e:
            # A nested decorator may have retried already; outer layers must not reload the whole model again.
            if not _is_offline_related_error(e) or getattr(e, "_unsloth_offline_retried", False):
                raise
            # Holding `e` or its cause/context chain holds frames that own the half-built model, so release them all.
            online_error = e
            _release_traceback_locals(online_error)
        # Retry outside the except so the failed attempt's partial model is freed first, else a large VLM can OOM.
        try:
            gc.collect()
            clean_gpu_cache()
        except Exception:
            pass
        _restore_progress_bars(_pb_were_disabled)
        kwargs["local_files_only"] = True
        try:
            with _force_hf_offline():
                return finish(_load_from_disk(fn, args, kwargs))
        except Exception as e:
            # A real retry failure (corrupt checkpoint, OOM) goes out as itself; only the empty-cache artifact is replaced.
            if not _empty_cache_artifact(e):
                # Tag so an enclosing _offline_aware_load skips its own redundant retry.
                try:
                    e._unsloth_offline_retried = True
                except Exception:
                    pass
                raise
            # The retry may have loaded a whole model before failing, and this error's frames would keep it resident.
            _release_traceback_locals(e)
            retry_error = e
        # Report the online error: the retry only ran because of it, and an empty cache fails with a misleading error.
        try:
            online_error._unsloth_offline_retried = True
        except Exception:
            pass
        # Raise outside the handler above, else Python overwrites `__context__`, which may classify the error.
        if online_error.__cause__ is None and online_error.__context__ is None:
            raise online_error from retry_error
        _note_offline_retry(online_error, retry_error)
        raise online_error

    return _wrapper


def _checkpoint_subfolder(kwargs):
    """The subfolder of a full checkpoint, or None for a GGUF file or a path outside of the repo."""
    value = kwargs.get("subfolder")
    if not value or kwargs.get("gguf_file"):
        return None
    parts = str(value).replace("\\", "/").split("/")
    if not parts[0] or ".." in parts or os.path.splitdrive(value)[0]:
        return None
    return "/".join(part for part in parts if part not in ("", ".")) or None


def _checkpoint_config_kwargs(model_name, kwargs, token, revision):
    """Where AutoConfig reads the config beside the chosen weights; the root when there is none."""
    subfolder = _checkpoint_subfolder(kwargs)
    if not subfolder:
        return {}
    from transformers.utils import cached_file

    offline = kwargs.get("local_files_only", False)
    cache_dir = kwargs.get("cache_dir")
    path = cached_file(
        model_name,
        "config.json",
        subfolder = subfolder,
        token = token,
        revision = _resolved_revision(model_name, revision, token, offline, cache_dir),
        local_files_only = offline,
        cache_dir = cache_dir,
        _raise_exceptions_for_missing_entries = False,
        _raise_exceptions_for_connection_errors = False,
    )
    return dict(subfolder = subfolder, cache_dir = cache_dir) if path else {}


def _checkpoint_tokenizer_dir(
    model_name,
    kwargs,
    token,
    revision,
    require_processor = False,
):
    """The folder of the chosen weights when it holds a whole tokenizer, else model_name."""
    subfolder = _checkpoint_subfolder(kwargs)
    if not subfolder:
        return model_name

    def roots():
        if os.path.isdir(model_name):
            yield model_name
            return
        from huggingface_hub import snapshot_download
        from ._utils import _ROOT_AUX_PREFETCH_PATTERNS

        cache_dir = kwargs.get("cache_dir")
        offline = _get_effective_local_files_only(kwargs)
        resolved = _resolved_revision(model_name, revision, token, offline, cache_dir)
        # The weights were usually fetched with their whole folder, so the cache is asked first.
        for local_files_only in (True,) if offline else (True, False):
            try:
                root = snapshot_download(
                    model_name,
                    token = token,
                    revision = _pinned_commit(resolved) or revision,
                    cache_dir = cache_dir,
                    local_files_only = local_files_only,
                    allow_patterns = [
                        *_PROCESSOR_FILES,
                        *(f"{subfolder}/{name}" for name in _ROOT_AUX_PREFETCH_PATTERNS),
                    ],
                )
            except Exception as error:
                if not local_files_only:
                    print(
                        f"Unsloth: could not look for a tokenizer in `{subfolder}` of {model_name}, "
                        f"so the one above it is used: {error}"
                    )
            else:
                yield root

    folder = None
    for root in roots():
        folder = os.path.join(root, *subfolder.split("/"))
        has_tokenizer = os.path.isfile(
            os.path.join(folder, "tokenizer_config.json")
        ) and _has_local_tokenizer_files(folder)
        if has_tokenizer and (not require_processor or _has_local_processor_files(folder)):
            return folder
    if folder is not None and has_tokenizer:
        if not _has_local_processor_files(root):
            return folder
        print(
            f"Unsloth: `{subfolder}` has a tokenizer but no processor, so the processor and the chat "
            f"template of {model_name} above it are used."
        )
    return model_name


def _has_tokenizer_files(has):
    """BPE vocab.json needs merges.txt; special_tokens_map.json is not required."""
    return (
        has("tokenizer.json")
        or has("tokenizer.model")
        or (has("vocab.json") and has("merges.txt"))
        or has("vocab.txt")
        or has("spiece.model")
    )


def _has_local_tokenizer_files(path):
    return _has_tokenizer_files(lambda name: os.path.exists(os.path.join(path, name)))


_PROCESSOR_FILES = ("processor_config.json", "preprocessor_config.json")


def _has_local_processor_files(path):
    """A VLM needs one of these configs to build AutoProcessor; tokenizer files alone are not enough."""
    return any(os.path.exists(os.path.join(path, name)) for name in _PROCESSOR_FILES)


def _resolve_hub_repo_local_dir(
    repo_id,
    *,
    token = None,
    cache_dir = None,
    revision = None,
    # Default closed: a "resolve local dir" helper must not download.
    local_files_only = True,
    filenames = (
        "tokenizer_config.json",
        "config.json",
        "tokenizer.json",
        "preprocessor_config.json",
        "processor_config.json",
    ),
):
    """transformers 4.57.2-5.5.4 can call model_info() despite local_files_only=True if no offline env var is set."""
    if not isinstance(repo_id, str) or not repo_id:
        return None
    if os.path.isdir(repo_id):
        return repo_id
    if cache_dir is None:
        cache_dir = os.environ.get("HF_HUB_CACHE")
    from huggingface_hub import hf_hub_download

    for filename in filenames:
        try:
            path = hf_hub_download(
                repo_id = repo_id,
                filename = filename,
                token = token,
                cache_dir = cache_dir,
                local_files_only = local_files_only,
                revision = revision,
            )
            if path and os.path.isfile(path):
                return os.path.dirname(path)
        except Exception:
            continue
    return None


def _resolve_hub_repo_cached_file(
    repo_id,
    filename,
    *,
    token = None,
    cache_dir = None,
    local_files_only = True,
    revision = None,
):
    local_dir = _resolve_hub_repo_local_dir(
        repo_id,
        token = token,
        cache_dir = cache_dir,
        local_files_only = local_files_only,
        revision = revision,
        filenames = (filename,),
    )
    if local_dir is None:
        return None
    path = os.path.join(local_dir, filename)
    return path if os.path.isfile(path) else None


def _hub_repo_or_local_path(
    repo_id,
    *,
    token = None,
    cache_dir = None,
    local_files_only = False,
    filenames = None,
    revision = None,
):
    if isinstance(repo_id, str) and os.path.isdir(repo_id):
        return repo_id
    lfo = bool(local_files_only) or _env_says_offline()
    if not lfo:
        return repo_id
    local_dir = _resolve_hub_repo_local_dir(
        repo_id,
        token = token,
        cache_dir = cache_dir,
        local_files_only = True,
        revision = revision,
        filenames = filenames
        or (
            "tokenizer_config.json",
            "config.json",
            "tokenizer.json",
            "preprocessor_config.json",
            "processor_config.json",
        ),
    )
    return local_dir if local_dir is not None else repo_id


def _load_pretrained_tokenizer_fast(
    tokenizer_name,
    *,
    padding_side = "left",
    token = None,
    trust_remote_code = False,
    cache_dir = None,
    local_files_only = False,
    revision = None,
):
    """Needed on transformers 4.57.2-5.5.4; redundant once the floor is past 5.6.0."""
    from transformers import PreTrainedTokenizerFast

    lfo = bool(local_files_only) or _env_says_offline()
    load_path = _hub_repo_or_local_path(
        tokenizer_name,
        token = token,
        cache_dir = cache_dir,
        local_files_only = lfo,
        revision = revision,
        filenames = (
            "tokenizer_config.json",
            "tokenizer.json",
            "tokenizer.model",
        ),
    )
    return PreTrainedTokenizerFast.from_pretrained(
        load_path,
        padding_side = padding_side,
        token = token,
        trust_remote_code = trust_remote_code,
        cache_dir = cache_dir,
        local_files_only = lfo,
        revision = revision,
    )


def _hub_adapter_tokenizer_name(
    repo_id,
    require_processor = False,
    trust_remote_code = False,
    **hub_kwargs,
):
    lfo = bool(hub_kwargs.pop("local_files_only", False)) or _env_says_offline()
    files = None
    if not lfo:
        try:
            revision, token = hub_kwargs.get("revision"), hub_kwargs.get("token")
            siblings = _load_model_info(repo_id, revision, token).siblings
            if siblings and len(siblings) < _LISTING_TRUST_LIMIT:
                files = {sibling.rfilename for sibling in siblings}
            else:
                from huggingface_hub.hf_api import HfApi, RepoFile
                tree = HfApi().list_repo_tree(repo_id, revision = revision, token = token)
                files = {entry.path for entry in tree if isinstance(entry, RepoFile)}
        except Exception:
            pass
    if files is None:
        name = _resolve_hub_repo_local_dir(
            repo_id, filenames = ("tokenizer_config.json",), **hub_kwargs
        )
        if not name or not _has_local_tokenizer_files(name):
            return None
        if require_processor and not _has_local_processor_files(name):
            return None
    else:
        if "tokenizer_config.json" not in files or not _has_tokenizer_files(files.__contains__):
            return None
        if require_processor and files.isdisjoint(_PROCESSOR_FILES):
            return None
        name = repo_id
    if transformers_version >= Version("5.0.0"):
        return name
    try:
        from transformers import AutoTokenizer
        AutoTokenizer.from_pretrained(
            name, local_files_only = lfo, trust_remote_code = trust_remote_code is True, **hub_kwargs
        )
    except Exception:
        print(
            f"Unsloth: Transformers {transformers_version} could not read the tokenizer for "
            f"{repo_id}. Using the base model's tokenizer."
        )
        return None
    return name


def _adapter_tokenizer_for_vllm(
    name,
    kwargs,
    config,
    hub_adapter = None,
):
    """Hands the engine the folder of a LoRA's tokenizer; None if it has to keep the base model's."""
    import inspect
    from transformers import AutoTokenizer
    from unsloth_zoo.vllm_utils import load_vllm

    folder, keep = name, "Using the base model's tokenizer."
    reason = "is not in the cache"
    if "tokenizer_path" not in inspect.signature(load_vllm).parameters:
        if hub_adapter is None:
            return name
        print(
            f"Unsloth: this unsloth_zoo cannot give vLLM the tokenizer of {name}: "
            f"`pip install --upgrade unsloth_zoo`. {keep}"
        )
        return None
    hub = {k: v for k, v in (hub_adapter or {}).items() if k in ("token", "revision", "cache_dir")}
    try:
        # As the engine reads it: False, since None asks on the terminal. A Hub repo is in the cache afterwards.
        tokenizer = AutoTokenizer.from_pretrained(
            name,
            local_files_only = bool((hub_adapter or {}).get("local_files_only")),
            trust_remote_code = False,
            **hub,
        )
        if not os.path.isdir(name):
            folder = _resolve_hub_repo_local_dir(name, filenames = ("tokenizer_config.json",), **hub)
        largest = max(tokenizer.get_vocab().values())
        rows = int(config.get_text_config().vocab_size)
    except Exception as error:
        folder, reason = None, f"could not be read ({type(error).__name__})"
    if folder is None:
        if hub_adapter is None:
            return name
        print(f"Unsloth: the tokenizer of {name} {reason} for vLLM. {keep}")
        return None
    if largest >= rows:
        print(
            f"Unsloth: the tokenizer of {name} has token ids up to {largest}, but vLLM runs the base model with "
            f"{rows} tokens. {keep}"
        )
        return None
    kwargs["tokenizer_path"] = folder
    return name


def _resolve_checkpoint_tokenizer_name(
    old_model_name,
    kwargs,
    require_processor = False,
    hub_adapter = None,
    vllm_loads = False,
    is_peft = False,
    config = None,
):
    """Always pops tokenizer_name from kwargs, since callers also pass it explicitly downstream."""
    explicit = kwargs.pop("tokenizer_name", None)
    if explicit is not None:
        return explicit
    if not is_peft and _checkpoint_subfolder(kwargs):
        return None  # from_pretrained looks beside the weights first
    if hub_adapter is not None and not os.path.isdir(old_model_name):
        name = _hub_adapter_tokenizer_name(old_model_name, require_processor, **hub_adapter)
    else:
        name, hub_adapter = old_model_name, None
        has_config = os.path.exists(os.path.join(old_model_name, "tokenizer_config.json"))
        if not (has_config and _has_local_tokenizer_files(old_model_name)):
            return None
        if require_processor and not _has_local_processor_files(old_model_name):
            return None
    if name is not None and vllm_loads and is_peft and "tokenizer_path" not in kwargs:
        return _adapter_tokenizer_for_vllm(name, kwargs, config, hub_adapter)
    return name
