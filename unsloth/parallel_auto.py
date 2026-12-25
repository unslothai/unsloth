# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team. All rights reserved.

"""UNSLOTH_PARALLEL=auto: plain DDP when the model and its training state fit on every GPU, else native FSDP2.

Decided once per process (first Unsloth `from_pretrained`, else first Trainer) by writing UNSLOTH_FSDP2=0 / 1;
the ranks agree with one collective. Fits = weights + DDP training state + _ACTIVATION_SHARE of the GPU <= capacity.
Conservative by construction: only loads modelled exactly through the loader's own helpers are sized; anything
else (quantization_config, fp8, vLLM, FORCE_FLOAT32 / CUSTOM_DTYPE, unknown dtype, subfolder, unreadable
config / header) declines to FSDP2, the launcher default, with the reason in the rank 0 line. A gguf_file load
is not sized either: FSDP2, or DDP when this torch's FSDP2 would refuse its gguf_packed blocks (no
fully_shard(ignored_params)); a built model with packed weights on such a torch takes DDP too.

A LoRA / QLoRA load that does not fit takes DDP + from_pretrained(offload_layers = "auto") instead of FSDP2
when block swap can stream it: at most half of the weights over the GPU budget, no NVLink between the GPUs
(NVML; on ROCm, KFD's XGMI topology; unknown keeps FSDP2), one node, enough host RAM per local rank, and
UNSLOTH_PARALLEL_AUTO_OFFLOAD not 0. Streaming beats sharded FSDP2 on Kaggle 2x T4 (Qwen3-8B 16-bit LoRA:
12.3 vs 18.8 s/step). An explicit offload_layers = N takes DDP, which swaps whole layers.

A MoE that does not fit DDP and that DDP cannot stream takes expert parallel instead of FSDP2, with
offload_layers = N if memory is short (_ep_offload_plan).
"""

from __future__ import annotations

import ctypes
import importlib
import importlib.util
import math
import os
import re

__all__ = [
    "AUTO",
    "auto_requested",
    "check_auto_env",
    "decide",
    "optimizer_state_bytes",
    "training_state_bytes",
    "resolve_for_load",
    "resolve_for_trainer",
    "resolved_choice",
]

AUTO = "auto"
FLAG = "UNSLOTH_PARALLEL"
RESOLVED = "UNSLOTH_PARALLEL_AUTO_RESOLVED"
BUDGET = "UNSLOTH_PARALLEL_AUTO_GB"
OFFLOAD = "UNSLOTH_PARALLEL_AUTO_OFFLOAD"
# Exported when the parent streamed its load, so a child's first load streams too: "1" for ddp, N layers for ep.
OFFLOAD_RESOLVED = "UNSLOTH_PARALLEL_AUTO_OFFLOAD_RESOLVED"
# "1": the resolved DDP / EP layout fit only through the chunked optimizer state offload credit.
OFFLOAD_CREDIT = (
    "UNSLOTH_PARALLEL_AUTO_OFFLOAD_CREDIT"  # "trainable,largest,charged,headroom" (_offload_credit)
)
EP_AUTO = "UNSLOTH_PARALLEL_AUTO_EP"
EP_SIZE = "UNSLOTH_EP_SIZE"
DDP, FSDP2, EP = "ddp", "fsdp2", "ep"
# Families with an expert parallel parity run (see parallel_capabilities).
_EP_AUTO_FAMILIES = (
    "qwen3_moe", "olmoe", "glm4_moe", "gpt_oss", "llama4", "qwen3_vl_moe", "gemma4", "qwen4_moe",
)  # fmt: skip
_EXPERT_COUNT_KEYS = ("num_experts", "num_local_experts", "n_routed_experts")
# Matches loader_utils._plan_fits_first_device. Kaggle 2x T4 sweep: DDP training peak above post-setup
# reserved was 0.97 GB median, 3.04 GB p90 (21% of a 14.56 GB T4).
_ACTIVATION_SHARE = 0.2
# Qwen4-35B in 4-bit on a 24 GB card reserved 22.2 GiB over 48 steps; _ACTIVATION_SHARE would allow only 20.7.
_EP_ACTIVATION_SHARE = 0.27
# The GGUF sizes count every expert adapter (a prequantized bitsandbytes stack's are undercounted): the same run less
# those is 5.2 GiB.
_EP_GGUF_ACTIVATION_SHARE = 0.22
# Layers' worth of slots that offload_layers = N keeps on the GPU: the running layer and prefetch_depth (2) more.
_EP_SWAP_SLOTS = 3
_LORA_RANK = 16  # get_peft_model's default r
_GiB = 1024**3
_TRUTHY = ("1", "true", "yes", "on")
_EMBEDDING_NAMES = ("embed", "wte", "wpe", "lm_head", "output_layer", "shared")

# DDP + block swap instead of sharded FSDP2: at most this share of the weights streams from host RAM
# (FSDP2 moves half of them per micro-batch at 2 ranks, so block swap moves fewer bytes up to here).
_OFFLOAD_MAX_SHARE = 0.5
# Host RAM per local rank for the streamed bytes: block swap pins only while max(4 GiB, 15%) stays free, and
# a load stages a layer beside its pinned copy.
_OFFLOAD_HOST_FACTOR = 1.5
_OFFLOAD_HOST_RESERVE = 4 * 1024**3
# Planner's default reserve assumes adamw_8bit and no DDP bucket copy: too small for streamed DDP.
OFFLOAD_RESERVE = "UNSLOTH_PARALLEL_AUTO_OFFLOAD_RESERVE"
_FALSY = ("0", "false", "no", "off")

_STATE = {
    "choice": None,
    "reason": None,
    "offload": False,
    "offload_pending": False,
    "offload_credit": None,
}


def auto_requested(environ = None):
    environ = os.environ if environ is None else environ
    return str(environ.get(FLAG, "")).strip().lower() == AUTO


def resolved_choice():
    return _STATE["choice"]


def _world(environ):
    try:
        return int(environ.get("WORLD_SIZE", "1") or "1")
    except ValueError:
        return 1


def check_auto_env(environ = None):
    """`import unsloth` under UNSLOTH_PARALLEL=auto: refuse what already fixes the layout (ValueError on every
    rank alike), and adopt a decision inherited from a parent process."""
    environ = os.environ if environ is None else environ
    fsdp2 = str(environ.get("UNSLOTH_FSDP2", "")).strip().lower()
    inherited = str(environ.get(RESOLVED, "")).strip().lower()
    # A parent sets none of these, except EP_SIZE beside its own ep pick.
    for name in ("UNSLOTH_TP_SIZE", "UNSLOTH_PP_SIZE", "UNSLOTH_CP_SIZE", EP_SIZE):
        if name == EP_SIZE and inherited == EP and fsdp2 == "0":
            continue
        if str(environ.get(name, "")).strip() not in ("", "1"):
            raise ValueError(
                f"Unsloth: {FLAG}=auto only chooses the data parallel mode (DDP or FSDP2), but "
                f"{name}={environ.get(name)} asks for another axis. Give the whole layout instead, e.g. "
                f'{FLAG}="tp=2,fsdp=1".'
            )
    # After it: a parent that picked FSDP2 exported UNSLOTH_FSDP2 and accelerate's FSDP env itself.
    if inherited in (DDP, FSDP2) and fsdp2 == ("1" if inherited == FSDP2 else "0"):
        offload = inherited == DDP and str(environ.get(OFFLOAD_RESOLVED, "")).strip() == "1"
        _STATE.update(
            choice = inherited,
            reason = f"inherited {RESOLVED}={inherited}",
            offload = offload,
            offload_pending = offload,
            offload_credit = _parse_offload_credit(environ) if inherited == DDP else None,
        )
        return
    if inherited == EP and fsdp2 == "0":
        try:
            ep = int(str(environ.get(EP_SIZE, "")).strip())
        except ValueError:
            ep = 0
        if ep > 1:
            layers = str(environ.get(OFFLOAD_RESOLVED, "")).strip()
            layers = int(layers) if layers.isdigit() else 0
            _STATE.update(
                choice = EP,
                reason = f"inherited {RESOLVED}={EP} ({EP_SIZE}={ep})",
                offload = layers,
                offload_pending = layers,
                offload_credit = _parse_offload_credit(environ),
            )
            return
    if fsdp2:
        raise ValueError(
            f"Unsloth: {FLAG}=auto picks DDP or FSDP2 itself, but UNSLOTH_FSDP2={environ.get('UNSLOTH_FSDP2')} "
            f'already does. Use one of the two: unset UNSLOTH_FSDP2, or set {FLAG}="fsdp=1" / "fsdp=0".'
        )
    if str(environ.get(BUDGET, "")).strip():
        _parse_budget(environ.get(BUDGET))
    if (
        str(environ.get("ACCELERATE_USE_FSDP", "")).strip().lower() in _TRUTHY
        or str(environ.get("FSDP_VERSION", "")).strip()
    ):
        raise ValueError(
            f"Unsloth: {FLAG}=auto under an `accelerate launch` FSDP config: accelerate already picked FSDP. "
            f"Launch with torchrun, or drop {FLAG}=auto."
        )


# Names not listed keep the AdamW charge (8 B, or 2 B for 8-bit): an undercount would OOM.
_OPTIM_STATE_BYTES = {
    "sgd": 0,
    "adagrad": 4,
    "rmsprop": 4,
    "rmsprop_bnb": 4,
    "rmsprop_bnb_32bit": 4,
    "rmsprop_bnb_8bit": 1,
    "lion_32bit": 4,
    "paged_lion_32bit": 4,
    "lion_8bit": 1,
    "paged_lion_8bit": 1,
    "ademamix": 12,
    "paged_ademamix_32bit": 12,
    "ademamix_8bit": 3,
    "paged_ademamix_8bit": 3,
    # 4-bit codes for m and v plus a float32 scale per 128 elements each (optimizers/adamw_4bit.py)
    "adamw_4bit_unsloth": 1.0625,
}


def _optim_arg_set(optim_args, key):
    for item in str(optim_args or "").replace(" ", "").split(","):
        name, _, value = item.partition("=")
        if name == key:
            if value.lower() in ("", "0", "0.0", "false", "none"):
                return False
            try:
                return float(value) != 0
            except ValueError:
                return True
    return False


def optimizer_state_bytes(optim = None, optim_args = None):
    name = str(getattr(optim, "value", optim) or "").lower()
    if name not in _OPTIM_STATE_BYTES:
        return 2 if "8bit" in name else 8
    state = _OPTIM_STATE_BYTES[name]
    if name in ("sgd", "rmsprop") and _optim_arg_set(optim_args, "momentum"):
        state += 4
    if name == "rmsprop" and _optim_arg_set(optim_args, "centered"):
        state += 4
    return state


def training_state_bytes(
    trainable_numel,
    grad_itemsize = 4,
    optim = None,
    bucket_copy = True,
    optim_args = None,
):
    moments = optimizer_state_bytes(optim, optim_args)
    return int(trainable_numel) * ((2 if bucket_copy else 1) * int(grad_itemsize) + moments)


# Names not listed step unchunked (schedulefree, GaLore, LOMO, ...): the whole state stages on the GPU.
_OFFLOAD_CHUNKED_OPTIMS = frozenset(
    (
        "",
        "adamw_torch",
        "adamw_torch_fused",
        "adafactor",
        "sgd",
        "adagrad",
        "rmsprop",
        "adamw_bnb_8bit",
    )
    + ("adamw_8bit", "ademamix", "ademamix_8bit", "lion_8bit", "lion_32bit")
    + ("rmsprop_bnb", "rmsprop_bnb_8bit", "rmsprop_bnb_32bit", "custom:chunked")
    + ("muon",)
)


def _offloaded_state_bytes(
    state_bytes,
    optim = None,
    largest = 0,
):
    """Device bytes of optimizer state under UNSLOTH_OFFLOAD_OPTIMIZER_STATE=1: a staged chunk (never below the
    `largest` parameter's state) plus the _RESIDENT GiB budget. `auto` residency only fills spare memory."""
    env = "UNSLOTH_OFFLOAD_OPTIMIZER_STATE"
    if os.environ.get(env, "0").strip().lower() not in _TRUTHY:
        return int(state_bytes)
    if str(getattr(optim, "value", optim) or "").lower() not in _OFFLOAD_CHUNKED_OPTIMS:
        return int(state_bytes)
    try:
        chunk_mb = float(os.environ.get(env + "_CHUNK_MB", "1024"))
    except ValueError:
        chunk_mb = 1024.0
    if not math.isfinite(chunk_mb) or chunk_mb <= 0:
        return int(state_bytes)
    resident = os.environ.get(env + "_RESIDENT", "0").strip().lower()
    resident_bytes = 0
    if resident not in ("", "0", "false", "no", "off", "1", "auto", "true", "yes", "on"):
        try:
            gib = float(resident)
        except ValueError:
            gib = 0.0
        resident_bytes = int(gib * _GiB) if math.isfinite(gib) and gib > 0 else 0
    staged = max(int(chunk_mb * 2**20), int(largest))
    return min(int(state_bytes), staged + resident_bytes)


def _state_with_offload(
    state,
    moments,
    optim = None,
    largest = 0,
):
    return int(state) - int(moments) + _offloaded_state_bytes(moments, optim, largest)


def _full_finetune_bucket_copy():
    """Whether DDP full finetuning keeps a bucket copy beside the gradients: not under _ddp_defaults' bucket view
    (GA 1: the gradients are the buckets) plus lazy buckets (GA >= 2: freed after backward, torch >= 2.15)."""
    if os.environ.get("UNSLOTH_DDP_GRADIENT_AS_BUCKET_VIEW", "1") == "0":
        return True
    if os.environ.get("UNSLOTH_DDP_LAZY_BUCKETS", "").strip().lower() in (
        "0",
        "false",
        "off",
        "no",
    ):
        return True
    try:
        import inspect

        import torch

        init = torch.nn.parallel.DistributedDataParallel.__init__
        return "lazy_bucket_allocation" not in inspect.signature(init).parameters  # torch >= 2.15
    except Exception:
        return True


def decide(
    weights,
    state,
    capacity,
    total = None,
    share = _ACTIVATION_SHARE,
):
    total = capacity if total is None else total
    need = int(weights) + int(state) + int(share * total)
    return (capacity > 0 and need <= capacity), need


def _parse_budget(raw):
    try:
        value = float(str(raw).strip())
    except ValueError:
        raise ValueError(f"Unsloth: {BUDGET}={raw!r} must be a number of GiB.") from None
    if not math.isfinite(value) or value <= 0:
        raise ValueError(f"Unsloth: {BUDGET}={raw!r} must be a positive number of GiB.")
    return int(value * _GiB)


def _local_cuda_device(torch):
    """cuda:LOCAL_RANK without making it current; the current device if LOCAL_RANK exceeds the visible count."""
    try:
        local = int(os.environ.get("LOCAL_RANK", ""))
    except ValueError:
        local = None
    if local is not None and 0 <= local < torch.cuda.device_count():
        return local
    return torch.cuda.current_device()


def _fp8_kept_on_load():
    """Whether this rank's device keeps FP8 checkpoint weights FP8. A CUDA GPU below compute capability 8.9
    (and CPU) has transformers dequantize them to 16-bit on load (verify_fp8_support_if_applicable)."""
    try:
        import torch
        from .rocm_build import is_rocm_torch

        if is_rocm_torch(torch) or (hasattr(torch, "xpu") and torch.xpu.is_available()):
            return True
        if torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(_local_cuda_device(torch))
            return major * 10 + minor >= 89
    except Exception:
        pass
    return False


def _fp8_to_nf4_armed(explicit_4bit, config):
    """Whether a 4bit load of this FP8 checkpoint quantizes it to NF4, by maybe_arm_fp8_to_nf4's checks: an
    explicit load_in_4bit or UNSLOTH_FP8_TO_NF4=1 (not =0), a block-FP8 config whose experts are not already
    packed, no Mistral-format view, and the transformers / bitsandbytes it needs. `config` is a thunk."""
    mode = os.environ.get("UNSLOTH_FP8_TO_NF4", "").strip().lower()
    if mode in ("0", "false", "off", "no") or not (
        explicit_4bit or mode in ("1", "true", "on", "yes", "force")
    ):
        return False
    try:
        from .models.fp8_to_nf4 import (
            _PACKED_EXPERT_DTYPES,
            _checkpoint_expert_dtype,
            fp8_block_quantization_config,
            fp8_to_nf4_unavailable_reason,
        )
        from .models.mistral_format import mistral_format_conversions_active

        resolved = config()
        quant = fp8_block_quantization_config(resolved)
        if quant is None or mistral_format_conversions_active():
            return False
        if _checkpoint_expert_dtype(resolved, quant) in _PACKED_EXPERT_DTYPES:
            return False
        return fp8_to_nf4_unavailable_reason() is None
    except Exception as exc:
        raise ValueError(
            f"a 4bit load of an FP8 checkpoint is not sized ({type(exc).__name__}: {exc})"
        )


def _budget(held = 0, held_cuda = 0):
    """Returns (capacity, total) bytes for this rank, total being the margin's device size; on CUDA,
    capacity is free + reusable cache + held_cuda, not other live tensors."""
    raw = str(os.environ.get(BUDGET, "")).strip()
    if raw:
        value = _parse_budget(raw)
        return value, value
    import torch

    if torch.cuda.is_available():
        device = _local_cuda_device(torch)
        free, total = torch.cuda.mem_get_info(device)
        cache = max(torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device), 0)
        return int(free + cache + held_cuda), int(total)
    try:
        local = max(int(os.environ.get("LOCAL_WORLD_SIZE", "1") or "1"), 1)
    except ValueError:
        local = 1
    try:
        total, available = _host_memory()
        return int(available + held) // local, int(total or 0) // local
    except Exception:
        return 0, 0


def _gather(entry):
    """[entry of every rank], creating the process group the Trainer would create if none exists yet."""
    import torch
    import torch.distributed as dist

    if not dist.is_initialized():
        # Native FSDP2's own default group: NCCL on CUDA, gloo where NCCL is missing (Windows CUDA builds).
        from .models.fsdp2_native import _ensure_process_group

        cuda = torch.cuda.is_available()
        device = torch.device("cuda", _local_cuda_device(torch)) if cuda else torch.device("cpu")
        _ensure_process_group(device)
    out = [None] * dist.get_world_size()
    dist.all_gather_object(out, entry)
    return out


class _Route(Exception):
    """Raised by an estimate whose load is not sized but has one route that works: `choice` with `why`."""

    def __init__(self, choice, why):
        super().__init__(why)
        self.choice, self.why = choice, why


def _fsdp2_keeps_packed():
    """Native FSDP2 keeps packed (integer-coded) weights replicated through fully_shard(ignored_params), torch
    2.7+; without it shard_model refuses them, so auto must not pick FSDP2 for such a model."""
    try:
        import inspect

        from torch.distributed.fsdp import fully_shard
        return "ignored_params" in inspect.signature(fully_shard).parameters
    except Exception:
        return False


def _packed_refused_why(what):
    import torch
    return (
        f"native FSDP2 on torch {torch.__version__} cannot keep {what} replicated (needs fully_shard("
        "ignored_params), torch 2.7+), so DDP is the route that runs"
    )


def _gguf_route(call):
    """A gguf_file load is not sized from safetensors (a repo may hold other files beside the GGUF): native FSDP2,
    which shards the dequantized weights and keeps gguf_packed = True blocks replicated; DDP when this torch's
    FSDP2 would refuse those blocks."""
    packed = bool(call.get("gguf_packed"))  # the loader's rule: the kwarg only
    if packed and not _fsdp2_keeps_packed():
        raise _Route(DDP, _packed_refused_why("gguf_packed = True blocks"))
    raise _Route(
        FSDP2,
        "a gguf_file load is not sized (its size is in the GGUF, not a safetensors index), so native FSDP2, "
        + (
            "which keeps the gguf_packed = True blocks replicated"
            if packed
            else "which shards it after the load"
        ),
    )


# general.architecture of the MoE GGUFs with an expert parallel parity run: the family it loads as.
_EP_AUTO_GGUF = {
    "qwen3moe": "qwen3_moe", "qwen35moe": "qwen3_5_moe", "qwen4exp": "qwen4_exp", "gemma4": "gemma4",
}  # fmt: skip
_GGUF_EXPERT_STACK = re.compile(r"blk\.\d+\.ffn_(gate|up|down|gate_up)_exps\.weight$")
_GGUF_TABLES = ("per_layer_token_embd.weight",)


def _gguf_moe_sizes(
    architecture,
    tensors,
    dtype_bytes = 2,
    lora_rank = _LORA_RANK,
    tables = True,
):
    """(experts, weights, LoRA parameters, expert weights, expert LoRA parameters) of a gguf_packed load of a MoE
    file from its header's (name, shape, bytes, unpacked): quantized block tensors keep their bytes, everything else is
    charged in the load dtype. None without expert stacks of one count. `tables`: the n-gram table stays off the GPU."""
    counts, weights, lora, expert_weights, expert_lora, gates = set(), 0, 0, 0, 0, {}
    for name, shape, nbytes, unpacked in tensors:
        if tables and architecture == "qwen4exp" and name in _GGUF_TABLES:
            continue
        block = name.startswith("blk.")
        held = (
            int(nbytes)
            if block and not unpacked
            else max(int(nbytes), math.prod(shape) * dtype_bytes)
        )
        weights += held
        stack = _GGUF_EXPERT_STACK.match(name)
        if stack is not None and len(shape) == 3:
            counts.add(int(shape[0]))
            adapter = lora_rank * math.prod(shape[:1]) * (int(shape[1]) + int(shape[2]))
            if stack[1] in ("gate", "up"):
                # The load joins gate and up into one gate_up_proj: one adapter input, not two.
                other = gates.setdefault(name.split(".ffn_")[0], [])
                if other:
                    adapter -= lora_rank * int(shape[0]) * int(shape[2])
                other.append(name)
            expert_weights += held
            expert_lora += adapter
            lora += adapter
        elif (
            block
            and len(shape) == 2
            and not unpacked
            and "norm" not in name
            and "gate_inp" not in name
        ):
            lora += lora_rank * (int(shape[0]) + int(shape[1]))
    if len(counts) != 1 or min(counts) < 2:
        return None
    return counts.pop(), weights, lora, expert_weights, expert_lora


def _gguf_moe_header(call):
    """(architecture, [(name, shape, bytes, unpacked)]) of a gguf_packed load's file, every shard."""
    from .models import gguf_packed

    name = call.get("model_name") or call.get("pretrained_model_name_or_path")
    keys = ("token", "revision", "cache_dir", "local_files_only", "subfolder")
    paths = gguf_packed._gguf_local_paths(name, call["gguf_file"], {k: call.get(k) for k in keys})
    with gguf_packed._gguf_reader_types():
        header, _ = gguf_packed._merged_header(paths[0])
    unpacked = gguf_packed._UNPACKED_TYPES
    types = {t.name: int(t.ggml_type) for t in header.tensors}

    def dense(name):
        # Joined gate / up experts of two types are padded or dequantized: 16-bit covers both.
        other = name.replace("_gate_exps.", "_up_exps.")
        if other == name:
            other = name.replace("_up_exps.", "_gate_exps.")
        return types[name] in unpacked or types.get(other, types[name]) != types[name]

    return header.architecture, [
        (t.name, tuple(t.shape), int(t.nbytes), dense(t.name)) for t in header.tensors
    ]


def _ep_bf16_lora(expert_bytes, adapter_bytes, base):
    """Whether get_peft_model will train this rank's adapters in bfloat16 (loader._auto_bf16_lora_state's rule)."""
    import torch

    if not torch.cuda.is_available():
        return False
    from .models.loader import _auto_bf16_lora_choice
    from .optimizers.bf16_stochastic_rounding import bf16_stochastic_rounding_enabled

    if not bf16_stochastic_rounding_enabled():
        return False
    enabled = os.environ.get("UNSLOTH_AUTO_BF16_LORA", "1").strip().lower() not in _FALSY
    free = _budget()[0] - base - adapter_bytes
    return _auto_bf16_lora_choice(
        expert_bytes, adapter_bytes, max(free, 1), torch.cuda.is_bf16_supported(), enabled
    )


def _gguf_moe_estimate(call, probe):
    """(weights, state, held) of a gguf_packed LoRA load of a MoE file, with probe["ep"], so auto can take DDP or
    expert parallel for it; None keeps _gguf_route (dense files, dequantized loads, an unknown architecture)."""
    if not call.get("gguf_packed") or not _ep_auto_enabled() or call.get("fast_inference"):
        return None
    if not _fsdp2_keeps_packed():
        return None  # FSDP2 is no fallback on this torch: _gguf_route takes DDP
    if any(
        os.environ.get(env, "") not in ("", "0")
        for env in ("UNSLOTH_FORCE_FLOAT32", "UNSLOTH_FORCE_CUSTOM_DTYPE")
    ):
        return None
    try:
        if _ep_load_refusal({k: v for k, v in call.items() if k != "config"}, None) is not None:
            return None
        architecture, tensors = _gguf_moe_header(call)
        if architecture not in _EP_AUTO_GGUF or not _fused_experts_transformers():
            return None
        mode = os.environ.get("UNSLOTH_FROZEN_TABLE", "auto").strip().lower()
        loaded = _loaded_dtype(call.get("dtype") or call.get("torch_dtype"), _loader_precision()[0])
        sizes = _gguf_moe_sizes(
            architecture, tensors, 4 if loaded == "float32" else 2, tables = mode != "gpu"
        )
        if sizes is None:
            return None
        from .models.ep_native import ep_size_for

        experts, weights, lora, expert_weights, expert_lora = sizes
        ep = ep_size_for(experts, _world(os.environ))
    except Exception:
        return None  # unreadable here: the loader names the reason
    probe["refusal"] = "a gguf_file load is not sized for block swap"
    full_state = training_state_bytes(lora, grad_itemsize = 4)
    if ep is not None:
        mine = lora - expert_lora + expert_lora // ep
        base = weights - expert_weights + expert_weights // ep
        adapters = 4 * mine
        state = training_state_bytes(mine, grad_itemsize = 4) - 4 * (expert_lora // ep)
        # A float16 model keeps float32 adapters (loader._auto_bf16_lora_state).
        if loaded != "float16" and _ep_bf16_lora(4 * (expert_lora // ep), adapters, base):
            adapters, state = adapters // 2, state // 2
        probe["ep"] = dict(
            size = ep,
            experts = experts,
            weights = base + adapters,
            state = state,
            share = _EP_GGUF_ACTIVATION_SHARE,
            refusal = "it is not measured with packed GGUF experts",
        )
    return weights + 4 * lora, full_state, 0


class _NvmlPciInfo(ctypes.Structure):
    # Mirrors nvmlPciInfo_t from nvml.h; field order must match the driver's ABI.
    _fields_ = [
        ("busIdLegacy", ctypes.c_char * 16),
        ("domain", ctypes.c_uint),
        ("bus", ctypes.c_uint),
        ("device", ctypes.c_uint),
        ("pciDeviceId", ctypes.c_uint),
        ("pciSubSystemId", ctypes.c_uint),
        ("busId", ctypes.c_char * 32),
    ]


_NVLINK_REMOTE_SWITCH = 2


def _visible_cuda_uuids():
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        count = torch.cuda.device_count()
        # torchrun --nproc_per_node 2 on an unmasked 8 GPU host uses cuda:0 and cuda:1 only.
        if 1 < _local_world() <= count:
            count = _local_world()
        out = []
        for index in range(count):
            uuid = str(getattr(torch.cuda.get_device_properties(index), "uuid", "") or "")
            if not uuid:
                return None
            out.append(uuid if uuid.startswith(("GPU-", "MIG-")) else "GPU-" + uuid)
        return out or None
    except Exception:
        return None


def _nvml_library():
    for name in ("libnvidia-ml.so.1", "nvml.dll"):
        try:
            return ctypes.CDLL(name)
        except OSError:
            continue
    return None


def _nvlink_active(lib = None, visible = None):
    """True if two visible GPUs share an active NVLink (direct or NVSwitch), False if none do, None if NVML can't tell.
    A lone visible GPU (one GPU per rank) counts any active link: its peers are the other ranks' GPUs."""
    lib = _nvml_library() if lib is None else lib
    if lib is None:
        return None
    try:
        if lib.nvmlInit_v2() != 0:
            return None
    except Exception:
        return None
    try:
        visible = _visible_cuda_uuids() if visible is None else visible
        if not visible:
            return None
        handles, buses = [], set()
        for uuid in visible:
            handle = ctypes.c_void_p()
            if lib.nvmlDeviceGetHandleByUUID(uuid.encode(), ctypes.byref(handle)) != 0:
                return None
            pci = _NvmlPciInfo()
            if lib.nvmlDeviceGetPciInfo_v3(handle, ctypes.byref(pci)) != 0:
                return None
            handles.append(handle)
            buses.add((pci.domain, pci.bus, pci.device))
        switched = 0
        for handle in handles:
            on_switch = False
            for link in range(18):  # NVML_NVLINK_MAX_LINKS
                state = ctypes.c_int()
                # NVML_SUCCESS with NVML_FEATURE_ENABLED; a missing link answers NOT_SUPPORTED / INVALID_ARGUMENT.
                if (
                    lib.nvmlDeviceGetNvLinkState(handle, link, ctypes.byref(state)) != 0
                    or state.value != 1
                ):
                    continue
                if len(handles) == 1:
                    return True
                remote = _NvmlPciInfo()
                if lib.nvmlDeviceGetNvLinkRemotePciInfo_v2(handle, link, ctypes.byref(remote)) != 0:
                    return None
                if (remote.domain, remote.bus, remote.device) in buses:
                    return True
                kind = ctypes.c_int()
                try:
                    if (
                        lib.nvmlDeviceGetNvLinkRemoteDeviceType(handle, link, ctypes.byref(kind))
                        != 0
                    ):
                        return None
                except AttributeError:  # drivers before NVML 11.4: no remote device type
                    return None
                on_switch |= kind.value == _NVLINK_REMOTE_SWITCH
            switched += on_switch
        return switched >= 2
    except Exception:
        return None
    finally:
        try:
            lib.nvmlShutdown()
        except Exception:
            pass


# Link type 11 is CRAT_IOLINK_TYPE_XGMI (drivers/gpu/drm/amd/amdkfd/kfd_crat.h).
_KFD_TOPOLOGY = "/sys/class/kfd/kfd/topology/nodes"
_KFD_LINK_XGMI = 11


def _kfd_properties(path):
    props = {}
    try:
        with open(path, encoding = "ascii", errors = "replace") as f:
            lines = f.read().splitlines()
    except PermissionError:
        # kfd_topology.c answers EPERM for nodes the device cgroup hides.
        return props
    for line in lines:
        parts = line.split()
        if len(parts) == 2:
            try:
                props[parts[0]] = int(parts[1])
            except ValueError:
                pass
    return props


def _xgmi_active(root = None):
    """True if two AMD GPUs here share an XGMI link, False if none do, None when KFD's topology cannot tell."""
    root = root or _KFD_TOPOLOGY
    try:
        nodes = {int(name): os.path.join(root, name) for name in os.listdir(root) if name.isdigit()}
        gpus = {
            node
            for node, path in nodes.items()
            if _kfd_properties(os.path.join(path, "properties")).get("simd_count", 0) > 0
        }
        if not gpus:
            return None
        for node in gpus:
            for kind in ("io_links", "p2p_links"):
                links = os.path.join(nodes[node], kind)
                if not os.path.isdir(links):
                    continue
                for link in os.listdir(links):
                    props = _kfd_properties(os.path.join(links, link, "properties"))
                    if props.get("type") == _KFD_LINK_XGMI and props.get("node_to") in gpus:
                        return True
        return False
    except (OSError, ValueError):
        return None


def _gpu_link():
    from .rocm_build import is_rocm_torch
    if is_rocm_torch():
        return _xgmi_active(), "XGMI link", "KFD's topology"
    return _nvlink_active(), "NVLink", "NVML"


def _local_world():
    try:
        return max(int(os.environ.get("LOCAL_WORLD_SIZE", "1") or "1"), 1)
    except ValueError:
        return 1


def _host_memory():
    """(total, available) host RAM bytes; cgroup-capped when unsloth_zoo provides host_memory_bytes."""
    try:
        from unsloth_zoo.memory_budget import host_memory_bytes
        total, available = host_memory_bytes()
    except Exception:
        import psutil
        vm = psutil.virtual_memory()
        total, available = vm.total, vm.available
    return total, int(available)


def _host_share():
    """Available host RAM / local ranks (every local rank reads the same number), 0 when unknown."""
    try:
        return int(_host_memory()[1]) // _local_world()
    except Exception:
        return 0


def _discrete_cuda_why():
    import torch

    if not torch.cuda.is_available():
        return "block swap here needs a CUDA or ROCm GPU"
    try:
        from .models._uma_safetensors import is_integrated_unified_memory_gpu
        if is_integrated_unified_memory_gpu():
            return "unified memory has no separate host RAM to stream from"
    except Exception:
        pass
    return None


def _block_swap_refusal(call):
    """Why from_pretrained(offload_layers = "auto") would not stream this load (the loaders' refusals), else None."""
    requested = call.get("offload_layers", call.get("block_swap_layers"))
    if requested is not None and requested != "auto" and not requested:
        return "offload_layers = 0 was passed"
    for key, why in (
        ("full_finetuning", "full finetuning trains every weight"),
        ("fast_inference", "vLLM (fast_inference) is on"),
        ("load_in_8bit", "block swap supports 16-bit and 4-bit loads, not load_in_8bit"),
    ):
        if call.get(key):
            return why
    for key, why in (
        ("num_labels", "a classification head (num_labels) is loaded"),
        (
            "config",
            "a caller-supplied config may not describe the repo the block swap planner rebuilds",
        ),
        ("auto_model", "an explicit auto_model may not be the class the block swap planner sizes"),
        ("qat_scheme", "QAT (qat_scheme) is on"),
        ("resize_model_vocab", "resize_model_vocab changes the embedding the planner sizes"),
    ):
        if call.get(key) is not None:
            return why
    if call.get("text_only"):
        return "text_only loads a decoder the repo config does not describe"
    gc = call.get("use_gradient_checkpointing")
    if gc is not None and not gc:
        return "use_gradient_checkpointing = False (block swap needs gradient checkpointing)"
    if call.get("state_dict") is not None:
        return "a state_dict load cannot stream from host RAM"
    if call.get("use_safetensors") is False:
        return "block swap needs a safetensors checkpoint"
    # The loaders' signatures default to DEFAULT_DEVICE_MAP, so any other value, None included, was passed: the
    # loaders neither move device_map = None to this rank's GPU nor stream it (zero offloaded layers).
    if "device_map" in call and type(call["device_map"]).__name__ != "_DefaultDeviceMap":
        return f"device_map = {call['device_map']!r} was passed"
    try:
        # Without importing unsloth_zoo (find_spec of a submodule would).
        zoo = importlib.util.find_spec("unsloth_zoo")
        origin = zoo.origin if zoo is not None else None
    except (ImportError, ValueError):
        origin = None
    if not origin:
        return "this unsloth_zoo has no block swap"
    # The loaders fall back to zero offloaded layers when either is missing, so read for both, by source.
    for file, fn in (
        ("block_swap.py", "load_layers_to_host"),
        ("device_map_planner.py", "plan_block_swap"),
    ):
        path = os.path.join(os.path.dirname(origin), file)
        try:
            with open(path, encoding = "utf-8") as f:
                found = f"def {fn}(" in f.read()
        except OSError:
            found = False
        if not found:
            return f"this unsloth_zoo has no {fn} (load-time block swap streaming)"
    return _discrete_cuda_why()


def _checkpoint_quant_method(name, call, revision):
    """config.json's quantization_config.quant_method (None when unquantized); raises when unreadable."""
    quant = getattr(_config(name, call, revision), "quantization_config", None)
    if quant is None:
        return None
    method = (
        quant.get("quant_method")
        if isinstance(quant, dict)
        else getattr(quant, "quant_method", None)
    )
    return str(getattr(method, "value", method) or "unknown").lower()


def _checkpoint_block_swap_refusal(name, call, revision, tensors, model_types):
    """The checkpoint side of _block_swap_refusal: block swap rebuilds the host layers as dense or bnb 4-bit."""
    if any(dt.startswith("F8") or dt == "I32" for _, dt, _ in tensors):
        return "block swap does not rebuild FP8 or int32-packed (GPTQ / AWQ) layers"
    try:
        method = _checkpoint_quant_method(name, call, revision)
    except Exception as exc:
        return f"the checkpoint's quantization could not be read ({type(exc).__name__})"
    if method not in (None, "bitsandbytes"):
        return f"block swap does not rebuild {method} checkpoints"
    if method == "bitsandbytes" and any("falcon_h1" in t for t in model_types):
        return "a prequantized Falcon-H1 checkpoint is not planned for block swap"
    return None


def _host_want(streamed):
    return int(_OFFLOAD_HOST_FACTOR * streamed) + _OFFLOAD_HOST_RESERVE


def _offload_plan(weights, need, capacity, refusal):
    """(True, why) when DDP + offload_layers = "auto" should replace sharded FSDP2 on this rank, else (False, why)."""
    if refusal:
        return False, refusal
    if str(os.environ.get(OFFLOAD, "")).strip().lower() in _FALSY:
        return False, f"{OFFLOAD}=0"
    over = int(need) - int(capacity)
    if over > _OFFLOAD_MAX_SHARE * int(weights):
        return (
            False,
            f"{_gib(over)} of the {_gib(weights)} of weights would stream from host RAM, over half",
        )
    if _world(os.environ) != _local_world():
        return False, "the launch spans more than one node"
    host = _host_share()
    want = _host_want(over)
    if host < want:
        return (
            False,
            f"host RAM per local rank is {_gib(host)}, streaming {_gib(over)} needs {_gib(want)}",
        )
    linked, link, source = _gpu_link()
    if linked is None:
        return False, f"{source} could not tell whether the GPUs share an {link}"
    if linked:
        return False, f"the GPUs share an {link}, so FSDP2's all-gathers are cheap"
    return True, f"{_gib(over)} streams from host RAM over PCIe"


def _ep_offload_plan(ep, need, capacity):
    """The swap starts after the experts are cut, so the rank's whole part must fit while it loads."""
    if ep.get("refusal"):
        return None, ep["refusal"], 0
    if ep["weights"] + ep["state"] > capacity:
        return None, "one rank's part does not fit while it loads", 0
    count = -(-(int(need) - int(capacity)) // max(int(ep["layer"]), 1))
    count += ep.get("slots", _EP_SWAP_SLOTS)
    if count >= ep["layers"]:
        return None, f"it would take {count} of the {ep['layers']} layers", 0
    streamed = count * ep["layer"]
    fits, why = _offload_plan(ep["weights"], capacity + streamed, capacity, None)
    return (count if fits else None), why, max(0, _host_want(streamed) - _host_share())


def _offload_reserve(entry, offload):
    """Streamed-DDP reserve: need - weights, plus the fresh adapter the planner's meta model lacks."""
    try:
        reserve = (
            int(entry["need"]) - int(entry["weights"]) + int((offload or {}).get("adapter", 0))
        )
    except (KeyError, TypeError, ValueError):
        return 0
    return max(reserve, 0)


def _reserve_streamed_load(loader, args, kwargs):
    try:
        reserve = int(str(os.environ.get(OFFLOAD_RESERVE, "") or "0").strip())
    except ValueError:
        return
    if reserve <= 0:
        return
    key = "device_map_planner_kwargs"
    try:
        import inspect
        signature = inspect.signature(loader)
        positional = key in signature.bind_partial(*args).arguments
    except (TypeError, ValueError):
        return
    takes = key in signature.parameters or any(
        p.kind == p.VAR_KEYWORD for p in signature.parameters.values()
    )
    planner = kwargs.get(key)
    if positional or not takes or not (planner is None or isinstance(planner, dict)):
        return
    planner = planner or {}
    if planner.get("reserve_bytes") is not None:
        return
    kwargs["device_map_planner_kwargs"] = {**planner, "reserve_bytes": reserve}


def _gib(n):
    return f"{n / _GiB:.2f} GiB" if n >= _GiB / 10 else f"{n / 1024**2:.1f} MiB"


def _resolve(
    estimate,
    install_trainer_init,
    offload = None,
):
    """Run once: `estimate()` -> (weights, state, held); agree over ranks; write UNSLOTH_FSDP2. `offload`, a dict
    the estimate fills with "refusal" (None when block swap can stream the load), lets a load that does not
    fit take DDP + offload_layers = "auto" (_offload_plan on every rank) instead of FSDP2."""
    if _STATE["choice"] is not None or not auto_requested():
        return _STATE["choice"]
    world = _world(os.environ)
    if world <= 1:
        _STATE.update(
            choice = "single",
            reason = "one process: nothing to choose",
            offload = False,
            offload_pending = False,
        )
        return _STATE["choice"]
    try:
        weights, state, held, *rest = estimate()
        capacity, total = _budget(held, *rest)
        fits, need = decide(weights, state, capacity, total)
        entry = dict(
            fits = bool(fits),
            need = need,
            capacity = capacity,
            weights = weights,
            state = state,
            margin = need - weights - state,
        )
        if (offload or {}).get("credit"):
            entry["credit"] = offload["credit"]
        ep = (offload or {}).get("ep")
        if ep is not None:
            ep_fits, ep_need = decide(
                ep["weights"], ep["state"], capacity, total,
                share = ep.get("share", _EP_ACTIVATION_SHARE),
            )  # fmt: skip
            entry.update(
                ep_size = ep["size"] if ep_fits else None,
                ep_experts = ep["experts"],
                ep_need = ep_need,
                ep_weights = ep["weights"],
                ep_state = ep["state"],
            )
            if ep.get("credit"):
                entry["ep_credit"] = ep["credit"]
            if not ep_fits:
                entry["ep_why"] = (
                    f"expert parallel ep={ep['size']} would still need {_gib(ep_need)} of {_gib(capacity)}"
                )
                layers, why, host_short = _ep_offload_plan(ep, ep_need, capacity)
                entry.update(ep_short = ep_need - capacity, host_short = 0 if layers else host_short)
                if layers:
                    entry.update(ep_offload = layers, ep_offload_size = ep["size"])
                else:
                    entry["ep_why"] += f", and offload_layers does not help: {why}"
        elif (offload or {}).get("ep_why"):
            entry["ep_why"] = offload["ep_why"]
        if offload is not None and not fits:
            entry["offload"], entry["offload_why"] = _offload_plan(
                weights,
                need,
                capacity,
                offload.get("refusal", "the load was not sized for block swap"),
            )
    except _Route as route:
        entry = dict(fits = route.choice == DDP, why = route.why, route = route.choice)
    except Exception as exc:
        entry = dict(fits = False, why = f"could not size the model ({type(exc).__name__}: {exc})")
    entries = _gather(entry)
    choice = DDP if all(e.get("fits") for e in entries) else FSDP2
    ep_sizes = {e.get("ep_size") for e in entries}
    if choice == FSDP2 and len(ep_sizes) == 1 and None not in ep_sizes:
        return _resolve_ep(entries, ep_sizes.pop(), entry)
    streamed = (
        choice == FSDP2
        and all(e.get("fits") or e.get("offload") for e in entries)
        and any(e.get("offload") for e in entries)
    )
    ep_sizes = {e.get("ep_size") or e.get("ep_offload_size") for e in entries}
    if choice == FSDP2 and not streamed and len(ep_sizes) == 1 and None not in ep_sizes:
        layers = max(e.get("ep_offload", 0) for e in entries)
        return _resolve_ep(entries, ep_sizes.pop(), entry, layers)
    if streamed:
        choice = DDP
    reason = _describe(choice, entries, streamed)
    os.environ["UNSLOTH_FSDP2"] = "1" if choice == FSDP2 else "0"
    os.environ[RESOLVED] = choice
    _STATE.update(choice = choice, reason = reason, offload = streamed, offload_pending = False)
    headroom = 0 if streamed else min(e.get("capacity", 0) - e.get("need", 0) for e in entries)
    _set_offload_credit(entry.get("credit") if choice == DDP else None, headroom)
    reserve = _offload_reserve(entry, offload) if streamed else 0
    if streamed:
        os.environ[OFFLOAD_RESOLVED] = "1"
    else:
        os.environ.pop(OFFLOAD_RESOLVED, None)
    if reserve:
        os.environ[OFFLOAD_RESERVE] = str(reserve)
    else:
        os.environ.pop(OFFLOAD_RESERVE, None)
    from .fsdp2_launch import apply_unsloth_fsdp2_launch_env

    apply_unsloth_fsdp2_launch_env()
    if install_trainer_init:
        from .fsdp2_launch import install_native_fsdp2_trainer_init
        install_native_fsdp2_trainer_init()
    if str(os.environ.get("RANK", "0")).strip() in ("", "0"):
        print(reason)
        advice = _ep_advice(entries) if choice == FSDP2 else None
        if advice:
            print(advice)
    return choice


def _set_offload_credit(credit, headroom):
    """Record (and export for check_auto_env in child processes) a load charged with offload credit: its moments
    `charged` for `trainable` parameters (the `largest` one staged whole), and the tightest rank's `headroom`."""
    if not credit:
        _STATE["offload_credit"] = None
        os.environ.pop(OFFLOAD_CREDIT, None)
        return
    credit = dict(credit, headroom = max(int(headroom), 0))
    _STATE["offload_credit"] = credit
    os.environ[OFFLOAD_CREDIT] = ",".join(
        str(int(credit[k])) for k in ("trainable", "largest", "charged", "headroom")
    )


def _parse_offload_credit(environ):
    try:
        values = [int(v) for v in str(environ.get(OFFLOAD_CREDIT, "")).split(",")]
    except ValueError:
        return None
    if len(values) != 4:
        return None
    return dict(zip(("trainable", "largest", "charged", "headroom"), values))


def _resolve_ep(
    entries,
    ep,
    local = None,
    layers = 0,
):
    tight = min(entries, key = lambda e: e["capacity"] - e["ep_need"])
    over = max(entries, key = lambda e: e.get("need", 0) - e.get("capacity", 0))
    reason = (
        f"Unsloth: {FLAG}=auto picked expert parallel ep={ep} ({EP_SIZE}={ep}, UNSLOTH_FSDP2=0): each rank holds "
        f"{tight['ep_experts'] // ep} of the {tight['ep_experts']} routed experts and their LoRA, so weights "
        f"{_gib(tight['ep_weights'])} + training state {_gib(tight['ep_state'])} + activation margin "
        f"{_gib(tight['ep_need'] - tight['ep_weights'] - tight['ep_state'])} "
        + (f"with offload_layers = {layers} " if layers else "")
        + f"fits in {_gib(tight['capacity'])}"
        + (f", while DDP needs {_gib(over['need'])}" if "need" in over else "")
        + f'. Set {EP_AUTO}=0 for the DDP / FSDP2 choice without expert parallel, or {FLAG}="fsdp=1" to '
        f"force FSDP2."
    )
    os.environ["UNSLOTH_FSDP2"] = "0"
    os.environ[EP_SIZE] = str(ep)
    os.environ[RESOLVED] = EP
    if layers:
        os.environ[OFFLOAD_RESOLVED] = str(layers)
    else:
        os.environ.pop(OFFLOAD_RESOLVED, None)
    _STATE.update(choice = EP, reason = reason, offload = layers, offload_pending = False)
    _set_offload_credit(
        (local or {}).get("ep_credit"),
        0 if layers else min(e["capacity"] - e["ep_need"] for e in entries),
    )
    if str(os.environ.get("RANK", "0")).strip() in ("", "0"):
        print(reason)
    return EP


def _ep_advice(entries):
    if not all("ep_need" in e for e in entries):
        return None
    short = max(e.get("ep_short", 0) for e in entries)
    if short <= 0:
        return None
    ram = max(e.get("host_short", 0) for e in entries) * _local_world()
    return (
        f"Unsloth: expert parallel would train this model faster than FSDP2. For that, free {_gib(short)} more on each "
        "GPU (close other programs that use it)"
        + (f", or {_gib(ram)} of system RAM (it then offloads some layers)" if ram else "")
        + "."
    )


def _describe(
    choice,
    entries,
    streamed = False,
):
    head = f"Unsloth: {FLAG}=auto picked {'DDP (UNSLOTH_FSDP2=0)' if choice == DDP else 'native FSDP2 (UNSLOTH_FSDP2=1)'}"
    first = entries[0]
    if streamed:
        tight = max(
            (e for e in entries if e.get("offload")), key = lambda e: e["need"] - e["capacity"]
        )
        return (
            f"{head} with offload_layers = 'auto': weights {_gib(tight['weights'])} + training state "
            f"{_gib(tight['state'])} + activation margin {_gib(tight['margin'])} does not fit in "
            f"{_gib(tight['capacity'])}, and {tight['offload_why']} (block swap copies it once per step with "
            f"layer-major GA; sharded FSDP2 would all-gather half the weights twice per micro-batch"
            + (f"; no expert parallel: {tight['ep_why']}" if tight.get("ep_why") else "")
            + "). Set "
            f'{OFFLOAD}=0 or {FLAG}="fsdp=1" to force FSDP2.'
        )
    routed = next((e for e in entries if e.get("route")), None)
    if choice == DDP and routed is not None:
        return f"{head}: {routed['why']}."
    if choice == DDP:
        tight = min(entries, key = lambda e: e["capacity"] - e["need"])
        return (
            f"{head}: weights {_gib(first['weights'])} + training state {_gib(first['state'])} + activation "
            f"margin {_gib(first['margin'])} fits on every rank ({len(entries)} ranks, tightest has "
            f"{_gib(tight['capacity'])}). Set {FLAG}=\"fsdp=1\" to force FSDP2."
        )
    if routed is not None and all(e.get("why") == routed["why"] for e in entries):
        return f"{head}: {routed['why']}. Set {FLAG}=\"fsdp=0\" to force DDP."  # one reason, not one per rank
    reasons = []
    for rank, e in enumerate(entries):
        if e.get("fits"):
            continue
        if e.get("why"):
            reasons.append(f"rank {rank}: {e['why']}")
        else:
            reasons.append(
                f"rank {rank} needs {_gib(e['need'])} (weights {_gib(e['weights'])} + training state "
                f"{_gib(e['state'])} + activation margin {_gib(e['margin'])}) but has {_gib(e['capacity'])}"
                + (f" (no offload_layers: {e['offload_why']})" if e.get("offload_why") else "")
                + (f" (no expert parallel: {e['ep_why']})" if e.get("ep_why") else "")
            )
    split = (
        " (the ranks disagree, so all take FSDP2)" if any(e.get("fits") for e in entries) else ""
    )
    return f"{head}{split}: {'; '.join(reasons)}. Set {FLAG}=\"fsdp=0\" to force DDP."


_DTYPE_BYTES = {
    "F64": 8, "I64": 8, "U64": 8, "C64": 8, "F32": 4, "I32": 4, "U32": 4, "F16": 2, "BF16": 2, "I16": 2, "U16": 2,
    "F8_E4M3": 1, "F8_E5M2": 1, "F8_E4M3FNUZ": 1, "F8_E5M2FNUZ": 1, "F8_E8M0": 1, "I8": 1, "U8": 1, "BOOL": 1,
    "F6_E2M3": 0.75, "F6_E3M2": 0.75, "F4": 0.5,
}  # fmt: skip
_PACKED = ("U8", "I8")


def _with_variant(filename, variant):
    # transformers' _add_variant (loader_utils._with_variant; tests stub that module).
    if not variant:
        return filename
    head, ext = filename.rsplit(".", 1)
    return f"{head}.{variant}.{ext}"


def _safetensors_files(get, variant = None):
    """model.safetensors, else the shards the index maps to (transformers' order); None when neither is complete
    or config.json names other weights (transformers_weights)."""
    config = get("config.json")
    if config is not None:
        import json
        with open(config, "r", encoding = "utf-8") as f:
            if json.load(f).get("transformers_weights"):
                return None
    single = get(_with_variant("model.safetensors", variant))
    if single is not None:
        return [single]
    index = get(_with_variant("model.safetensors.index.json", variant))
    if index is None:
        return None
    paths = [get(shard) for shard in _index_shards(index)]
    if not paths or any(path is None for path in paths):
        return None
    return paths


def _index_shards(index):
    import json
    with open(index, "r", encoding = "utf-8") as f:
        return sorted(set((json.load(f).get("weight_map") or {}).values()))


def _safetensors_headers(files):
    from safetensors import safe_open

    out = []
    for path in files:
        with safe_open(path, framework = "pt", device = "cpu") as f:
            for key in f.keys():
                piece = f.get_slice(key)
                out.append((key, str(piece.get_dtype()).upper(), tuple(piece.get_shape())))
    return out


def _hub_offline(local_files_only):
    if local_files_only:
        return True
    try:
        from huggingface_hub import constants
        return bool(constants.HF_HUB_OFFLINE)
    except Exception:
        return False


def _checkpoint_tensors(
    name,
    token = None,
    revision = None,
    subfolder = "",
    cache_dir = None,
    local_files_only = False,
    variant = None,
):
    if os.path.isdir(name):
        import glob

        root = os.path.join(name, subfolder or "")

        def local(filename):
            path = os.path.join(root, filename)
            return path if os.path.isfile(path) else None

        # Without model.safetensors or a complete index (an adapter dir, other names): every file, as before.
        files = _safetensors_files(local, variant) or sorted(
            glob.glob(os.path.join(root, "*.safetensors"))
        )
        if not files:
            raise FileNotFoundError(f"no safetensors checkpoint in {root}")
        return _safetensors_headers(files)
    if _hub_offline(local_files_only):
        from huggingface_hub import hf_hub_download

        def cached(filename):
            try:
                return hf_hub_download(
                    name,
                    filename,
                    subfolder = subfolder or None,
                    revision = revision,
                    token = token,
                    cache_dir = cache_dir,
                    local_files_only = True,
                )
            except Exception:
                return None

        files = _safetensors_files(cached, variant)
        if files is None:
            raise FileNotFoundError(
                f"no cached safetensors checkpoint for {name} (local_files_only)"
            )
        return _safetensors_headers(files)
    if subfolder or variant:
        # get_safetensors_metadata reads the repo root's default names only: headers by range, single file first.
        from huggingface_hub import hf_hub_download, parse_safetensors_file_metadata
        from huggingface_hub.utils import EntryNotFoundError

        prefix = f"{subfolder.strip('/')}/" if subfolder else ""

        def header(file):
            return parse_safetensors_file_metadata(
                name, prefix + file, revision = revision, token = token
            ).tensors

        try:
            metas = [header(_with_variant("model.safetensors", variant))]
        except EntryNotFoundError:
            index = hf_hub_download(
                name, _with_variant("model.safetensors.index.json", variant), subfolder = subfolder or None,
                revision = revision, token = token, cache_dir = cache_dir,
            )  # fmt: skip
            metas = [header(file) for file in _index_shards(index)]
        return [
            (key, str(info.dtype).upper(), tuple(info.shape))
            for tensors in metas
            for key, info in tensors.items()
        ]
    from huggingface_hub import get_safetensors_metadata

    meta = get_safetensors_metadata(name, revision = revision, token = token)
    return [
        (key, str(info.dtype).upper(), tuple(info.shape))
        for file_meta in meta.files_metadata.values()
        for key, info in file_meta.tensors.items()
    ]


def _is_quantizable(key, shape):
    """A linear weight bitsandbytes quantizes on load: 2-D, not an embedding / output head / norm."""
    low = key.lower()
    return (
        len(shape) == 2
        and low.endswith(".weight")
        and not any(part in low for part in _EMBEDDING_NAMES)
        and "norm" not in low
    )


_NGRAM_TABLE_KEY = re.compile(
    r"^(?P<table>(?:.*\.)?ple_embedding\.ngram_embedding)\.(?:shard_\d+\.)?(?:weight|weight_scale)$"
)
_ENGRAM_TABLE_KEY = re.compile(
    r"^(?P<table>(?:.*\.)?(?:engram_tables\.\d+|layers\.\d+\.engram\.embed))\.(?:weight|weight_scale_inv|scale)$"
)
# Auto's on-GPU size threshold; mirrors unsloth_zoo's frozen_table_store._SMALL_TABLE_BYTES.
_SMALL_TABLE_BYTES = 256 << 20


def _off_gpu_table_keys(tensors, full_finetuning = False):
    mode = os.environ.get("UNSLOTH_FROZEN_TABLE", "auto").strip().lower()
    if mode == "gpu":
        return set()
    engram_off = os.environ.get("UNSLOTH_DSV41_FROZEN_ENGRAM", "1") != "0"
    ngram_off = not (full_finetuning and mode not in ("disk", "ram"))
    tables = {}
    for key, dt, shape in tensors:
        m = (_NGRAM_TABLE_KEY.match(key) if ngram_off else None) or (
            _ENGRAM_TABLE_KEY.match(key) if engram_off else None
        )
        if m:
            keys, nbytes = tables.get(m["table"], ([], 0))
            keys.append(key)
            tables[m["table"]] = (
                keys,
                nbytes + (math.prod(shape) if shape else 1) * _DTYPE_BYTES.get(dt, 2),
            )
    return {
        k
        for keys, nbytes in tables.values()
        if mode != "auto" or nbytes > _SMALL_TABLE_BYTES
        for k in keys
    }


def checkpoint_estimate(tensors, load_in_4bit = False, load_in_8bit = False, full_finetuning = False,
                        dtype_bytes = 2, lora_rank = _LORA_RANK, skip_modules = None,
                        hidden_size = None, fp8 = "kept"):  # fmt: skip
    """(weights bytes once loaded, trainable parameter count) for safetensors header entries. Quantizing on
    load needs `skip_modules`, the loader's llm_int8_skip_modules: a linear whose name contains one stays
    dense (a substring match keeps at least what the loader keeps). `fp8`, how F8_* weights load: "kept"
    (1 byte), "dequantized" (model dtype: a 16bit / full finetuning load, or a device without FP8 compute),
    either way with bitsandbytes off; "nf4" (fp8 -> NF4 while loading, the other linears stay dense) or
    "nf4_all" (UNSLOTH_FP8_TO_NF4_QUANTIZE_16BIT=1: those quantize too)."""
    packed = any(dt in _PACKED for _, dt, _ in tensors)
    # An FP8 checkpoint keeps its own quantization unless armed for NF4: the loader turns bitsandbytes off.
    fp8_checkpoint = any(dt.startswith("F8") for _, dt, _ in tensors)
    fp8_nf4 = fp8_checkpoint and fp8 in ("nf4", "nf4_all")
    quantize = (
        not packed
        and (fp8_nf4 or not fp8_checkpoint)
        and not full_finetuning
        and (load_in_4bit or load_in_8bit)
    )
    if quantize and skip_modules is None:
        raise ValueError("quantizing on load is not sized without the loader's skip modules")
    per_quant = 0.53 if load_in_4bit else 1.03  # packed codes + absmax / scales
    weights, numel_total, lora = 0, 0, 0
    off_gpu = _off_gpu_table_keys(tensors, full_finetuning)
    for key, dt, shape in tensors:
        if key in off_gpu:
            continue
        numel = math.prod(shape) if shape else 1
        stored = _DTYPE_BYTES.get(dt, 2)
        if dt in _PACKED:
            weights += numel * stored
            codes = (
                2 if dt == "U8" else 1
            )  # bnb 4-bit packs two codes per U8 byte, 8-bit one per I8
            numel_total += codes * numel
            if key.lower().endswith((".weight", ".weight_packed")) and len(shape) >= 1:
                # Two codes per U8 byte; one side is hidden_size (a square undercounts MLP / GQA).
                params = codes * numel
                if hidden_size and params % hidden_size == 0:
                    lora += lora_rank * (hidden_size + params // hidden_size)
                else:
                    lora += lora_rank * 2 * int(math.sqrt(params))
            continue
        # Float weights load in the model dtype; bnb quant state beside packed weights keeps its stored dtype.
        # So do the block scales of a kept FP8 checkpoint (weight_scale_inv, float32).
        quant_state = (
            packed
            and any(t in key for t in ("absmax", "quant_map", "quant_state", "nested_", ".SCB"))
        ) or (fp8_checkpoint and fp8 == "kept" and "scale" in key.rsplit(".", 1)[-1].lower())
        # Kept FP8 weights stay 1 byte (never re-quantized), as the fsdp2 / pp load estimators count them.
        is_fp8 = dt.startswith("F8")
        kept_fp8 = is_fp8 and fp8 == "kept"
        loaded = (
            dtype_bytes
            if dt.startswith(("F", "BF")) and not quant_state and not kept_fp8
            else stored
        )
        numel_total += numel
        # A 3-D expert stack [E, in, out] is one tensor: E linears that quantize on a 4-bit load (bnb 8-bit only
        # replaces nn.Linear, so it stays dense there), and get_peft_model's target_parameters LoRA is r * E * (in + out).
        leaf = key.rsplit(".", 1)[-1].lower()  # a stack's quant scales / biases are not linears
        stacked = (
            len(shape) == 3
            and "expert" in key.lower()
            and not any(t in leaf for t in ("scale", "bias", "zero", "absmax"))
        )
        if _is_quantizable(key, shape) or stacked:
            lora += lora_rank * (
                shape[0] * (shape[1] + shape[2]) if stacked else shape[0] + shape[1]
            )
            module = key[: -len(".weight")] if key.endswith(".weight") else key
            # fp8 -> NF4 keeps the checkpoint's 16-bit linears dense (fp8_to_nf4._high_precision_linears).
            dense = (
                kept_fp8
                or (stacked and not load_in_4bit)
                or (fp8_nf4 and fp8 == "nf4" and not is_fp8)
            )
            if quantize and not dense and not any(m in module for m in skip_modules):
                weights += int(numel * per_quant)
                continue
        weights += numel * loaded
    trainable = numel_total if full_finetuning else lora
    return int(weights), int(trainable)


def _peft_base(name, call, revision):
    """peft_config.base_model_name_or_path when `name` is a PEFT adapter, found the way the loaders find it
    (PeftConfig.from_pretrained; a failure means not an adapter), else None."""
    if os.path.isdir(name) and not os.path.isfile(os.path.join(name, "adapter_config.json")):
        return None
    try:
        from peft import PeftConfig
        config = PeftConfig.from_pretrained(
            name,
            token = call.get("token"),
            revision = revision,
            local_files_only = call.get("local_files_only", False),
        )
    except Exception:
        return None
    return getattr(config, "base_model_name_or_path", None) or None


def _loader_precision():
    """(bfloat16 supported, FORCE_FLOAT32 model types): the loader's own values."""
    from .models._utils import is_bfloat16_supported
    from .models.loader import FORCE_FLOAT32

    return bool(is_bfloat16_supported()), [str(x).lower() for x in FORCE_FLOAT32]


def _config(name, call, revision):
    from transformers import AutoConfig

    from .models.modelopt_fp8 import attach_hf_quant_config

    hub_kwargs = {
        "local_files_only": call.get("local_files_only", False),
        "cache_dir": call.get("cache_dir", None),
    }
    config = AutoConfig.from_pretrained(
        name,
        token = call.get("token"),
        revision = revision,
        trust_remote_code = bool(call.get("trust_remote_code")),
        **hub_kwargs,
    )
    # Mirrors the loader: ModelOpt checkpoints may declare their format only in hf_quant_config.json.
    attach_hf_quant_config(
        config,
        token = call.get("token"),
        model_name = name,
        revision = revision,
        hub_kwargs = hub_kwargs,
    )
    return config


def _model_types(name, call, revision):
    """The loader's model types for `name` (config.json only, read as the loader reads it)."""
    from unsloth_zoo.hf_utils import get_transformers_model_type

    trust = bool(call.get("trust_remote_code"))
    config = _config(name, call, revision)
    return [str(t).lower() for t in get_transformers_model_type(config, trust_remote_code = trust)]


def _hidden_size(name, call, revision):
    try:
        config = _config(name, call, revision)
        config = config.get_text_config() if hasattr(config, "get_text_config") else config
        value = getattr(config, "hidden_size", None)
        return int(value) if value else None
    except Exception:
        return None


def _quant_skip_modules(model_types):
    from unsloth_zoo.peft_utils import SKIP_QUANTIZATION_MODULES

    from .models.vision import _architecture_skip_modules
    return list(SKIP_QUANTIZATION_MODULES) + list(_architecture_skip_modules(model_types))


def _loaded_dtype(dtype, supports_bf16):
    """None/auto: bfloat16 if supported else float16; unsupported bfloat16 becomes float16."""
    text = "" if dtype is None else str(dtype).lower()
    if dtype is None or text == "auto":
        return "bfloat16" if supports_bf16 else "float16"
    for name in ("float32", "bfloat16", "float16"):
        if name in text:
            return "float16" if name == "bfloat16" and not supports_bf16 else name
    raise ValueError(f"dtype {dtype!r} is not sized")


def _ep_auto_enabled():
    return str(os.environ.get(EP_AUTO, "")).strip().lower() not in _FALSY


def _fused_experts_transformers():
    try:
        import transformers
        return int(str(transformers.__version__).split(".")[0]) >= 5
    except Exception:
        return False


def _routed_experts(name, call, revision):
    config = _config(name, call, revision)
    config = config.get_text_config() if hasattr(config, "get_text_config") else config
    for key in _EXPERT_COUNT_KEYS:
        value = getattr(config, key, None)
        if isinstance(value, int) and not isinstance(value, bool) and value > 1:
            return value
    return None


_EP_PACKED_METHOD = {
    "nvfp4": "compressed-tensors",
    "mxfp8": "compressed-tensors",
    "nvfp4_modelopt": "modelopt",
}
_DOWN_PROJS = ("down_proj", "w2")
_DEFAULT_DEQUANT_CHUNK = 1 << 31  # unsloth_zoo.mxfp4_stacked_experts._DEFAULT_CHUNK_BYTES


def _routed_stacks(routed, dtype_bytes):
    """{(experts module, projection): (E, dense bytes of one expert in the model dtype)} for per-expert
    (`experts.<e>.<proj>.weight*`) and fused 3-D (`experts.<stack>`) routed weight codes."""
    from .models.packed_expert_loader import _EXPERT_KEY

    out = {}
    for key, dt, shape in routed:
        m = _EXPERT_KEY.match(key)
        if m is not None and m["suffix"] in ("weight", "weight_packed") and len(shape) == 2:
            cols = shape[1] * (2 if m["suffix"] == "weight_packed" or dt == "U8" else 1)
            group, E, dense = (m["prefix"], m["proj"]), {int(m["idx"])}, shape[0] * cols
        elif (
            m is None
            and len(shape) == 3
            and not any(t in key.rsplit(".", 1)[-1] for t in ("bias", "scale"))
        ):
            group, E, dense = tuple(key.rsplit(".", 1)), set(range(shape[0])), shape[1] * shape[2]
        else:
            continue
        seen, _ = out.get(group, (set(), 0))
        out[group] = (seen | E, dense * dtype_bytes)
    return {k: (len(v[0]), v[1]) for k, v in out.items()}


def _ep_dequant_workspace(
    routed,
    dtype_bytes,
    ep,
    cap = None,
):
    """The model-dtype buffer one frozen packed experts call decodes this rank's experts into (the dequantize +
    grouped GEMM path; the fused kernels never allocate it, so this is an upper bound): its widest stack, the fused
    gate_up or the down projection, capped by the chunked decode's budget."""
    stacks = {}
    for (module, proj), (E, dense) in _routed_stacks(routed, dtype_bytes).items():
        side = "down" if proj in _DOWN_PROJS else "gate_up"
        stacks[(module, side)] = stacks.get((module, side), 0) + (E // ep) * dense
    widest = max(stacks.values(), default = 0)
    return widest if cap is None else min(widest, cap)


def _dequant_chunk_cap():
    try:
        from unsloth_zoo.mxfp4_stacked_experts import _chunk_bytes
        return int(_chunk_bytes())
    except Exception:
        return _DEFAULT_DEQUANT_CHUNK


def _packed_expert_loading_missing():
    """Why install_packed_expert_loading could not install here (None when it can): it needs zoo's packed
    expert stacks and compressed-tensors' transformers 5 weight conversions."""
    from .models import packed_expert_loader as pel

    if pel._zoo() is None or not hasattr(pel._zoo(), "Nvfp4ExpertParam"):
        return "this unsloth_zoo has no packed expert stacks"
    try:
        import transformers.core_model_loading  # noqa: F401  (5.x only)
        from transformers.quantizers.quantizer_compressed_tensors import (
            CompressedTensorsHfQuantizer,
        )
    except Exception:
        return "packed experts need transformers 5 with compressed-tensors"
    if not hasattr(CompressedTensorsHfQuantizer, "update_weight_conversions"):
        return "this transformers' compressed-tensors quantizer has no weight conversions"
    return None


def _ep_packed_format(method, routed):
    """(format, why): the per-expert packed checkpoint format packed_expert_loader reads for this rank's experts
    only (its own header check, _format_of), or a refusal. Every experts module must be one complete format."""
    from .models import packed_expert_loader as pel

    why = _packed_expert_loading_missing()
    if why is not None:
        return None, why
    found, fused = {}, []
    for key, dt, shape in routed:
        m = pel._EXPERT_KEY.match(key)
        if m is not None:
            entry = (None, tuple(shape), pel._ST_DTYPES.get(dt), key)
            found.setdefault(m["prefix"], {})[(int(m["idx"]), m["proj"], m["suffix"])] = entry
        elif len(shape) == 3 and not any(t in key.rsplit(".", 1)[-1] for t in ("bias", "scale")):
            fused.append(key)
    if found and fused:
        # packed_expert_loader._plan is all-or-nothing: one fused stack turns packed loading off everywhere.
        return (
            None,
            f"{method} routed experts mix per-expert packed experts with fused expert stacks "
            f"({sorted(fused)[0]}), which packed expert loading does not read",
        )
    formats = {pel._format_of(entries) for entries in found.values()}
    fmt = formats.pop() if len(formats) == 1 else None
    if fmt is None or _EP_PACKED_METHOD.get(fmt) != method:
        return (
            None,
            f"{method} routed experts are not one per-expert NVFP4 / MXFP8 format expert parallel reads",
        )
    return fmt, None


def _ep_packed_expert_bytes(fmt, routed, ep, dtype_bytes):
    """Bytes one rank holds for packed per-expert routed experts after expert_parallel_loading: the codes, block
    scales and per-expert global scales as stored (packed_expert_loader._fill copies their bytes; input_scale is
    never loaded) for E / ep experts, plus the dequant workspace; dequantized 16-bit stacks under
    UNSLOTH_PACKED_EXPERTS=0."""
    from .models.packed_expert_loader import _EXPERT_KEY, packed_experts_enabled

    if not packed_experts_enabled():
        return sum((E // ep) * dense for E, dense in _routed_stacks(routed, dtype_bytes).values())
    code = "weight_packed" if fmt == "nvfp4" else "weight"
    glob = {"nvfp4": "weight_global_scale", "nvfp4_modelopt": "weight_scale_2"}.get(fmt)
    kept = (code, "weight_scale") + ((glob,) if glob else ())
    stored, experts = {}, {}
    for key, dt, shape in routed:
        m = _EXPERT_KEY.match(key)
        if m is not None and m["suffix"] in kept:
            numel = math.prod(shape) if shape else 1
            stored[m["prefix"]] = stored.get(m["prefix"], 0) + numel * _DTYPE_BYTES.get(dt, 1)
            experts.setdefault(m["prefix"], set()).add(int(m["idx"]))
    local = sum(stored[p] * (len(experts[p]) // ep) // len(experts[p]) for p in stored)
    return local + _ep_dequant_workspace(routed, dtype_bytes, ep, _dequant_chunk_cap())


def _ep_checkpoint_refusal(method, name, call, revision, tensors, routed, sizing):
    """(why, kind) for this checkpoint's routed experts under expert_parallel_loading (tp_native's
    _from_pretrained_sharded with experts_only): None / bitsandbytes and transformers' block FP8 keep only this
    rank's expert stacks; compressed-tensors / ModelOpt per-expert NVFP4 and MXFP8 read only this rank's packed
    experts. kind: None (16-bit / bitsandbytes), "fp8" or the packed format."""
    if method in (None, "bitsandbytes"):
        # A bitsandbytes repo may keep another tensor in FP8 (Qwen4's n-gram table), which its own config covers.
        checked = routed if method == "bitsandbytes" else tensors
        if any(dt.startswith("F8") or dt == "I32" for _, dt, _ in checked):
            return (
                "FP8 / int32-packed weights without a quantization_config are not sized for expert parallel",
                None,
            )
        return None, None
    if method == "fp8":
        from .models.tp_native import _block_fp8_quantization

        if not _block_fp8_quantization(_config(name, call, revision)):
            return (
                "an FP8 checkpoint whose experts are not block FP8 is not sized for expert parallel",
                None,
            )
        if sizing.get("fp8") not in ("kept", "dequantized"):
            return "fp8 -> NF4 on load is not sized for expert parallel", None
        return None, "fp8"
    if method == "modelopt":
        from .models.modelopt_nvfp4 import modelopt_nvfp4_plan
        if modelopt_nvfp4_plan(_config(name, call, revision)) is None:
            return "a ModelOpt checkpoint other than NVFP4 is not sized for expert parallel", None
    if method in ("compressed-tensors", "modelopt"):
        fmt, why = _ep_packed_format(method, routed)
        return why, fmt
    if method == "mxfp4":
        # _ep_packed_load cuts a converter-built stack only when it lands in _parameters (zoo's packed MXFP4 or
        # dequantized 16-bit); transformers' own MXFP4 kernels keep it outside, whole on every rank. Which path
        # a load takes is decided while it loads (keep_mxfp4_experts_packed, the kernels hub), not from headers.
        return (
            "MXFP4 experts may keep transformers' kernel layout, which expert parallel loads whole",
            None,
        )
    return f"{method} checkpoints are not sized for expert parallel", None


def _is_routed_expert(key):
    low = key.lower()
    return ".experts." in low and "shared_expert" not in low


_LAYER = re.compile(r"\.layers\.(\d+)\.")


def _ep_layers(tensors, routed, sizing, ep):
    stack = routed[0][0][: _LAYER.search(routed[0][0]).end(0)].rsplit(".layers.", 1)[0] + ".layers."
    mine = [t for t in tensors if t[0].startswith(stack)]
    layers = len({_LAYER.search(t[0]).group(1) for t in mine})
    whole = checkpoint_estimate(mine, **sizing)[0]
    experts = checkpoint_estimate(routed, **sizing)[0]
    return dict(layers = layers, layer = (whole - experts + experts // ep) // layers)


def _ep_swap_slots(call):
    """_EP_SWAP_SLOTS, or more when the load asks for a deeper prefetch."""
    depth = call.get("prefetch_depth")
    if depth is None:
        depth = (call.get("device_map_planner_kwargs") or {}).get("prefetch_depth")
    return max(_EP_SWAP_SLOTS, depth + 1) if isinstance(depth, int) else _EP_SWAP_SLOTS


def _ep_load_refusal(call, base):
    if call.get("fast_inference"):
        return "vLLM (fast_inference) is on"
    for key in ("offload_layers", "block_swap_layers"):
        if call.get(key) not in (None, 0, False):
            return f"{key} = {call.get(key)!r} asks for block swap"
    for key, why in (
        ("full_finetuning", "full finetuning is not sized for expert parallel"),
        ("load_in_8bit", "expert parallel does not load load_in_8bit"),
        ("float8_training", "expert parallel does not train float8_training"),
        ("text_only", "text_only loads a decoder the repo config does not describe"),
    ):
        if call.get(key):
            return why
    for key in ("qat_scheme", "tp_plan", "tp_size", "device_mesh", "distributed_config", "config"):
        if call.get(key) is not None:
            return f"{key} was passed"
    if base is not None:
        return "a PEFT adapter loads in full on every rank"
    if call.get("use_safetensors") is False or call.get("state_dict") is not None:
        return "expert parallel loading reads safetensors checkpoints"
    if _world(os.environ) != _local_world():
        return "the launch spans more than one node"
    return None


def _ep_probe(probe, call, name, revision, tensors, model_types, base, sizing, weights, trainable):
    experts = _routed_experts(name, call, revision)
    if experts is None:
        return
    why = _ep_load_refusal(call, base)
    family = next((t for t in model_types if t in _EP_AUTO_FAMILIES), None)
    if why is None and family is None:
        why = f"no expert parallel parity run covers {model_types[0] if model_types else 'this model'}"
    if why is None and not _fused_experts_transformers():
        why = "transformers 4.x keeps one module per expert (expert parallel is measured on transformers 5 only)"
    routed = [t for t in tensors if _is_routed_expert(t[0])]
    kind = None
    if why is None:
        method = _checkpoint_quant_method(name, call, revision)
        why, kind = _ep_checkpoint_refusal(method, name, call, revision, tensors, routed, sizing)
    ep = None
    if why is None:
        from .models.ep_native import ep_size_for
        from .parallel_capabilities import _family_ep_blocker

        ep = ep_size_for(experts, _world(os.environ))
        if ep is None:
            why = f"no ep size divides both the world ({_world(os.environ)}) and {experts} experts"
        else:
            why = _family_ep_blocker(family, bool(sizing.get("load_in_4bit")), ep, experts) or None
    if why is None and not routed:
        why = "no routed expert tensors in the checkpoint"
    if why is not None:
        probe["ep_why"] = why
        return
    expert_weights, expert_lora = checkpoint_estimate(routed, **sizing)
    local_weights = expert_weights // ep
    if kind == "fp8" and sizing.get("fp8") == "kept":
        # Codes + scale grids as stored (checkpoint_estimate), plus the bf16 stack the dequant fallback decodes.
        local_weights += _ep_dequant_workspace(routed, sizing.get("dtype_bytes", 2), ep)
    elif kind not in (None, "fp8"):
        local_weights = _ep_packed_expert_bytes(kind, routed, ep, sizing.get("dtype_bytes", 2))
    gone_lora = expert_lora - expert_lora // ep
    ep_trainable = trainable - gone_lora
    # The expert LoRA stays out of DDP, so its gradients have no bucket copy.
    ep_full = training_state_bytes(ep_trainable, grad_itemsize = 4) - 4 * (expert_lora // ep)
    largest = probe.get("largest_trainable", 0)
    ep_state = _state_with_offload(
        ep_full,
        ep_trainable * optimizer_state_bytes(),
        largest = optimizer_state_bytes() * largest,
    )
    probe["ep"] = dict(
        size = ep,
        experts = experts,
        weights = weights - expert_weights + local_weights - 4 * gone_lora,
        state = ep_state,
    )
    probe["ep"].update(_ep_layers(tensors, routed, sizing, ep), slots = _ep_swap_slots(call))
    probe["ep"]["refusal"] = _block_swap_refusal(call) or (
        "it is not measured with packed or FP8 experts" if kind is not None else None
    )
    if ep_state < ep_full:
        moments = ep_trainable * optimizer_state_bytes() - (ep_full - ep_state)
        probe["ep"]["credit"] = dict(trainable = ep_trainable, largest = largest, charged = moments)


def resolve_for_load(loader, args, kwargs):
    """First Unsloth `from_pretrained` under UNSLOTH_PARALLEL=auto: size the checkpoint before it loads."""
    if _STATE["choice"] is not None or not auto_requested():
        if _STATE.get("offload_pending"):
            # A child inheriting a streamed DDP decision: its first load streams like the parent's.
            _STATE["offload_pending"] = False
            if kwargs.get("offload_layers") is None and kwargs.get("block_swap_layers") is None:
                kwargs["offload_layers"] = "auto" if _STATE["choice"] == DDP else _STATE["offload"]
            if _STATE["choice"] == DDP and kwargs.get("offload_layers") == "auto":
                _reserve_streamed_load(loader, args, kwargs)
        return _STATE["choice"]
    probe = {}

    def estimate():
        import inspect

        bound = inspect.signature(loader).bind_partial(*args, **kwargs)
        # load_in_4bit defaults to True: only a passed one is the explicit request fp8 -> NF4 needs.
        explicit_4bit = bool(
            bound.arguments.get(
                "load_in_4bit", (bound.arguments.get("kwargs") or {}).get("load_in_4bit")
            )
        )
        bound.apply_defaults()
        call = dict(bound.arguments)
        call.update(call.pop("kwargs", None) or {})
        name = call.get("model_name") or call.get("pretrained_model_name_or_path")
        if not isinstance(name, str):
            raise ValueError(f"model_name {name!r} is not a checkpoint name or path")
        # Before the gguf_file route, whatever the checkpoint format.
        requested = call.get("offload_layers", call.get("block_swap_layers"))
        if (
            isinstance(requested, int)
            and not isinstance(requested, bool)
            and requested > 0
            and not call.get("full_finetuning")
        ):
            raise _Route(
                DDP,
                f"offload_layers = {requested} streams decoder layers from host RAM (block swap), so "
                "the weights need no sharding and DDP is used",
            )
        if call.get("gguf_file"):
            if requested == "auto" and call.get("gguf_packed") and not call.get("full_finetuning"):
                # The loader sizes the packed layers from the GGUF itself.
                raise _Route(
                    DDP,
                    "offload_layers = 'auto' on a gguf_packed = True load streams decoder layers from host RAM "
                    "(block swap), so the weights need no sharding and DDP is used",
                )
            sized = _gguf_moe_estimate(call, probe)
            if sized is not None:
                return sized
            _gguf_route(call)
        probe["refusal"] = _block_swap_refusal(call)
        if call.get("quantization_config") is not None or call.get("load_in_fp8") not in (
            None,
            False,
        ):
            # The loader's precision then depends on the config / the fp8 route: not sized here.
            raise ValueError("a quantization_config or load_in_fp8 load is not sized")
        if call.get("fast_inference"):
            raise ValueError("vLLM (fast_inference) memory is not sized")
        for env in ("UNSLOTH_FORCE_FLOAT32", "UNSLOTH_FORCE_CUSTOM_DTYPE"):
            if os.environ.get(env, "") not in ("", "0"):
                raise ValueError(f"{env} changes the loaded dtype; not sized")
        supports_bf16, force_float32 = _loader_precision()
        loaded = _loaded_dtype(call.get("dtype") or call.get("torch_dtype"), supports_bf16)
        dtype_bytes = 4 if loaded == "float32" else 2
        full = bool(call.get("full_finetuning"))
        load_in_8bit = bool(call.get("load_in_8bit"))
        load_in_4bit = bool(call.get("load_in_4bit")) and not (
            load_in_8bit or call.get("load_in_16bit") or full
        )
        if not importlib.import_module("unsloth.device_type").ALLOW_BITSANDBYTES:
            # The loaders' own gate: bitsandbytes unusable here, so 4bit / 8bit are off before the name maps.
            load_in_4bit = load_in_8bit = False
        exact = bool(call.get("use_exact_model_name"))
        revision = call.get("revision")

        def mapped(repo, revision):
            if exact:
                return repo
            # The repo the loader loads: get_model_name maps a 4-bit mirror to its float repo and back.
            from .models.loader_utils import get_model_name
            return get_model_name(
                repo,
                load_in_4bit = load_in_4bit,
                load_in_fp8 = False,
                token = call.get("token"),
                trust_remote_code = bool(call.get("trust_remote_code")),
                local_files_only = call.get("local_files_only", False),
                cache_dir = call.get("cache_dir", None),
                revision = revision,
            )

        original, name = name, mapped(name, revision)
        if name.lower() != original.lower():
            revision = None  # a remapped repo does not carry the caller's ref
        adapter = []
        base = _peft_base(name, call, revision)
        if base is not None:
            # Before the base reaches a filesystem probe: a Hub adapter's UNC base, as the loaders refuse it.
            from types import SimpleNamespace

            from .models.loader import _refuse_network_share_adapter_base

            _refuse_network_share_adapter_base(name, SimpleNamespace(base_model_name_or_path = base))
            # A PEFT adapter: the loaders load peft_config.base_model_name_or_path (mapped, no ref) and the adapter.
            adapter = _checkpoint_tensors(
                name, token = call.get("token"), revision = revision,
                cache_dir = call.get("cache_dir"), local_files_only = call.get("local_files_only", False),
            )  # fmt: skip
            name, revision = mapped(base, None), None
        tensors = _checkpoint_tensors(
            name, token = call.get("token"), revision = revision,
            subfolder = "" if base is not None else call.get("subfolder") or "",
            cache_dir = call.get("cache_dir"), local_files_only = call.get("local_files_only", False),
            variant = call.get("variant"),
        )  # fmt: skip
        from .models.mapper import bf16_repo_loads_16bit

        # The loader's own rule, on the mapped name as the loader applies it: a -bf16 Hub repo turns 4bit / 8bit off.
        load_in_16bit = bool(call.get("load_in_16bit")) or bf16_repo_loads_16bit(
            name, call.get("load_in_16bit")
        )
        model_types = _model_types(name, call, revision)
        if probe.get("refusal") is None:
            probe["refusal"] = _checkpoint_block_swap_refusal(
                name, call, revision, tensors, model_types
            )
        joined = ",".join(model_types) + ","
        if loaded == "float16" and any(
            f in joined or any(f == t.replace("-", "").replace("_", "") for t in model_types)
            for f in force_float32
        ):
            raise ValueError(
                f"{model_types[0]} loads in a forced float32 mode on float16; not sized"
            )
        if full:
            # FastBaseModel.post_patch_model: fp32 master weights unless bf16 and float32_mixed_precision is not True.
            fp32_master = loaded != "bfloat16" or call.get("float32_mixed_precision") is True
            dtype_bytes = 4 if fp32_master else 2
        quantize = (load_in_4bit or load_in_8bit) and not load_in_16bit
        if full and any(dt in _PACKED for _, dt, _ in tensors):
            # _dequantize_bitsandbytes_for_full_finetuning turns packed weights dense before training.
            raise ValueError("full finetuning a pre-quantized checkpoint dequantizes it; not sized")
        fp8 = "kept"
        if any(dt.startswith("F8") for _, dt, _ in tensors):
            # fp8 -> NF4 is armed before the device check and needs no FP8 compute.
            if load_in_16bit or full:
                fp8 = "dequantized"
            elif load_in_4bit and _fp8_to_nf4_armed(
                explicit_4bit, lambda: _config(name, call, revision)
            ):
                quantize_all = os.environ.get("UNSLOTH_FP8_TO_NF4_QUANTIZE_16BIT", "")
                fp8 = "nf4_all" if quantize_all.strip().lower() in _TRUTHY else "nf4"
            elif not _fp8_kept_on_load():
                fp8 = "dequantized"
        sizing = dict(
            load_in_4bit = load_in_4bit and not load_in_16bit,
            load_in_8bit = load_in_8bit and not load_in_16bit,
            full_finetuning = full,
            dtype_bytes = dtype_bytes,
            skip_modules = _quant_skip_modules(model_types) if quantize else None,
            hidden_size = _hidden_size(name, call, revision),
            fp8 = fp8,
        )
        weights, trainable = checkpoint_estimate(tensors, **sizing)
        if full:
            largest_trainable = max((math.prod(s) if s else 1 for _, _, s in tensors), default = 0)
        else:  # a LoRA A / B matrix: rank x the widest dimension
            # A fused expert stack [E, in, out] keeps one E x r x max(in, out) factor (staged whole).
            largest_trainable = _LORA_RANK * max(
                (math.prod(s[:-2]) * max(s[-2:]) for _, _, s in tensors if s), default = 0
            )
        if adapter:
            # The adapter's own weights (float32 trainable copies) replace the r = 16 guess.
            numel = sum(math.prod(shape) if shape else 1 for _, _, shape in adapter)
            weights += 4 * numel
            trainable = trainable if full else numel
            probe["adapter"] = 4 * numel
            if not full:
                largest_trainable = max(
                    (math.prod(s) if s else 1 for _, _, s in adapter), default = 0
                )
        elif not full:
            weights += 4 * trainable  # the fresh adapter's float32 parameters
            probe["adapter"] = 4 * trainable
        full_state = training_state_bytes(
            trainable,
            grad_itemsize = dtype_bytes if full else 4,
            bucket_copy = not full or _full_finetune_bucket_copy(),
        )
        probe["largest_trainable"] = largest_trainable
        state = _state_with_offload(
            full_state,
            trainable * optimizer_state_bytes(),
            largest = optimizer_state_bytes() * largest_trainable,
        )
        if state < full_state:
            # The Trainer's optimizer is not known yet: resolve_for_trainer re-charges it (_check_load_offload_credit).
            moments = trainable * optimizer_state_bytes() - (full_state - state)
            probe["credit"] = dict(trainable = trainable, largest = largest_trainable, charged = moments)
        if _ep_auto_enabled():
            try:
                _ep_probe(
                    probe,
                    call,
                    name,
                    revision,
                    tensors,
                    model_types,
                    base,
                    sizing,
                    weights,
                    trainable,
                )
            except Exception as exc:
                probe["ep_why"] = f"could not size expert parallel ({type(exc).__name__}: {exc})"
        return weights, state, 0

    choice = _resolve(estimate, install_trainer_init = True, offload = probe)
    if (
        choice == DDP
        and _STATE.get("offload")
        and kwargs.get("offload_layers", kwargs.get("block_swap_layers")) is None
    ):
        # The streamed DDP layout: this load keeps what does not fit in host RAM (the loader plans how much).
        kwargs["offload_layers"] = "auto"
    if (
        choice == DDP
        and _STATE.get("offload")
        and kwargs.get("offload_layers", kwargs.get("block_swap_layers")) == "auto"
    ):
        _reserve_streamed_load(loader, args, kwargs)
    if choice == EP and _STATE.get("offload"):
        kwargs["offload_layers"] = _STATE["offload"]
    return choice


def _supplied(optimizer):
    """(class, settings) of a Trainer `optimizers[0]` instance or an `optimizer_cls_and_kwargs` (class, kwargs)."""
    if isinstance(optimizer, (tuple, list)):
        cls, kwargs = (tuple(optimizer) + (None, None))[:2]
        return cls, [dict(kwargs or {})]
    if isinstance(optimizer, type):
        return optimizer, [{}]
    groups = [g for g in getattr(optimizer, "param_groups", ()) if isinstance(g, dict)]
    return type(optimizer), groups or [dict(getattr(optimizer, "defaults", None) or {})]


def _custom_state_bytes(optimizer):
    """Persistent state per parameter of a supplied optimizer, by its class (torch.optim / bitsandbytes names) and
    settings; any other class keeps the AdamW charge, as an unknown `optim` name does."""
    cls, groups = _supplied(optimizer)
    name = getattr(cls, "__name__", "").lower()

    def on(key):
        return any(bool(g.get(key)) for g in groups)

    if "ademamix" in name:
        return 3 if "8bit" in name else 12
    if "lion" in name:
        return 1 if "8bit" in name else 4
    if "8bit" in name:
        return 2
    if name == "sgd":
        return 4 if on("momentum") else 0
    if name == "adagrad":
        return 4
    if name == "rmsprop":
        return 4 + 4 * on("momentum") + 4 * on("centered")
    return 8 + 4 * on("amsgrad")


def _custom_optim(optimizer):
    """A supplied optimizer (_supplied): "custom:chunked" when state_offload steps it chunked (_grad_only_step, not
    paged, no Q-GaLore weight_quant), else "custom"."""
    cls, groups = _supplied(optimizer)
    if isinstance(optimizer, (tuple, list)):
        optimizer = cls
    # Paged bitsandbytes state is not offloaded: a Paged* class, is_paged in its kwargs, or a paged instance.
    paged = "paged" in getattr(cls, "__name__", "").lower() or getattr(optimizer, "is_paged", False)
    # Unsloth's bitsandbytes stand-in only claims paging (state_offload._pages_state).
    if getattr(cls, "_unsloth_state_not_paged", False):
        paged = False
    elif any(g.get("is_paged") for g in groups):
        paged = True
    if paged or any(g.get("weight_quant", False) for g in groups):
        return "custom"
    try:
        from .optimizers.state_offload import _CHUNK_SAFE_MODULES
    except Exception:
        return "custom"
    for klass in getattr(cls, "__mro__", ()):
        if "step" in vars(klass):
            return (
                "custom:chunked" if klass.__module__.startswith(_CHUNK_SAFE_MODULES) else "custom"
            )
    return "custom"


def _trainer_optim(training_args, optimizer = None):
    """The Trainer's optim name; adamw_flash (adamw_torch + an optim_args marker, flash_adamw._is_marked) by its own,
    and a supplied optimizer (instance or class) by _custom_optim."""
    if optimizer is not None:
        return _custom_optim(optimizer)
    optim = getattr(training_args, "optim", None)
    optim = str(getattr(optim, "value", optim) or "").strip().lower()
    optim_args = str(getattr(training_args, "optim_args", None) or "").replace(" ", "")
    if optim == "adamw_torch" and any(
        item.partition("=")[0] == "unsloth_adamw_flash" for item in optim_args.split(",")
    ):
        return "adamw_flash"
    if optim == "adamw_torch" and any(
        item.partition("=")[0] == "unsloth_adamw_4bit" for item in optim_args.split(",")
    ):
        return "adamw_4bit_unsloth"
    if optim == "adamw_torch" and any(
        item.partition("=")[0] == "unsloth_muon" for item in optim_args.split(",")
    ):
        return "muon"
    return optim


def _trainer_state_bytes(training_args, optimizer = None):
    if optimizer is not None:
        return _custom_state_bytes(optimizer)
    return optimizer_state_bytes(
        _trainer_optim(training_args), getattr(training_args, "optim_args", None)
    )


def _adamw_4bit_embedding_bytes(
    training_args,
    model,
    optim,
    optimizer = None,
):
    """{element count: state bytes per element} of the embeddings adamw_4bit_unsloth keeps at 8 / 32 bits."""
    if optim != "adamw_4bit_unsloth" or optimizer is not None:
        return {}
    from .optimizers.state_size import _adamw_4bit_options

    _, numels, bits = _adamw_4bit_options(training_args, model, None)
    per = {8: 2 + 8 / 256, 32: 8.0}.get(bits)
    return {n: per for n in numels} if per else {}


def _adamw_4bit_row_bytes(
    training_args,
    model,
    optim,
    optimizer = None,
):
    """{id: state bytes per element} of the PEFT token rows / input embedding LoRA factors adamw_4bit_unsloth keeps at 8 / 32 bits."""
    if optim != "adamw_4bit_unsloth" or optimizer is not None or model is None:
        return {}
    from .optimizers.state_size import (
        _4BIT_BLOCK,
        _adamw_4bit_options,
        _adamw_4bit_token_rows,
        _parsed_optim_args,
        _sibling,
    )

    min_numel, _, bits = _adamw_4bit_options(training_args, model, None)
    per = {8: 2 + 8 / 256, 32: 8.0}.get(bits)
    settings = _parsed_optim_args(_sibling("adamw_4bit"), training_args)
    rows = _adamw_4bit_token_rows(model, settings, False, bits) if per else ()
    return {
        id(p): per
        for p in model.parameters()
        if id(p) in rows and p.numel() >= min_numel and p.numel() % _4BIT_BLOCK == 0
    }


def _check_load_offload_credit(
    training_args,
    optimizer = None,
    model = None,
):
    """A DDP / EP load sized with the offload credit assumed AdamW moments stepped in chunks: re-charge them for the
    Trainer's optimizer (its own state size; full when not chunked) and refuse what no longer fits."""
    credit = _STATE.get("offload_credit")
    if _STATE["choice"] not in (DDP, EP) or not credit:
        return
    optim = _trainer_optim(training_args, optimizer)
    per = _trainer_state_bytes(training_args, optimizer)
    moments, largest = credit["trainable"] * per, credit["largest"] * per
    if model is not None:
        emb = _adamw_4bit_embedding_bytes(training_args, model, optim, optimizer)
        rows = _adamw_4bit_row_bytes(training_args, model, optim, optimizer)
        for p in {
            id(p): p
            for p in model.parameters()
            if p.requires_grad and (p.numel() in emb or id(p) in rows)
        }.values():
            p_per = rows.get(id(p)) or emb[p.numel()]
            moments += p.numel() * (p_per - per)
            largest = max(largest, p.numel() * p_per)
    actual = _offloaded_state_bytes(moments, optim, largest)
    if actual - credit["charged"] <= credit["headroom"]:
        return
    raise ValueError(
        f"Unsloth: UNSLOTH_PARALLEL=auto chose {_STATE['choice']} at load for chunked AdamW optimizer state "
        f"offload ({_gib(credit['charged'])} on the GPU), but optim={optim!r} keeps {_gib(actual)} there, which "
        f"does not fit (headroom {_gib(credit['headroom'])}). Use a chunked optimizer (adamw_torch, adamw_8bit, ...), "
        f'or set UNSLOTH_PARALLEL="fsdp=1".'
    )


def resolve_for_trainer(
    model,
    training_args = None,
    optimizer = None,
):
    """Trainer.__init__ under UNSLOTH_PARALLEL=auto when no Unsloth load decided: size the built model.
    `optimizer`: the Trainer's `optimizers[0]` or `optimizer_cls_and_kwargs[0]`, which `optim` does not describe."""
    _check_load_offload_credit(training_args, optimizer, model)
    if _STATE["choice"] is not None or not auto_requested() or model is None:
        return _STATE["choice"]

    def estimate():
        packed = any(
            not (p.is_floating_point() or p.is_complex()) and type(p).__name__ != "Params4bit"
            for p in model.parameters()
        )
        if packed and not _fsdp2_keeps_packed():
            raise _Route(DDP, _packed_refused_why("its packed (integer-coded) weights"))
        seen, weights, trainable, on_cuda = set(), 0, 0, 0
        full = getattr(model, "peft_config", None) is None
        bucket_copy = not full or _full_finetune_bucket_copy()
        optim = _trainer_optim(training_args, optimizer)
        per_param = _trainer_state_bytes(training_args, optimizer)
        per_embedding = _adamw_4bit_embedding_bytes(training_args, model, optim, optimizer)
        per_row = _adamw_4bit_row_bytes(training_args, model, optim, optimizer)
        moments = largest = 0
        for p in list(model.parameters()) + list(model.buffers()):
            if id(p) in seen:
                continue
            seen.add(id(p))
            weights += p.numel() * p.element_size()
            if getattr(p, "is_cuda", False):
                on_cuda += p.numel() * p.element_size()
            if getattr(p, "requires_grad", False):
                # Per parameter: mixed trainable dtypes each keep their own gradient and bucket width.
                per = per_row.get(id(p)) or per_embedding.get(p.numel(), per_param)
                trainable += (
                    training_state_bytes(
                        p.numel(),
                        p.element_size(),
                        "sgd",  # gradient + bucket only; the moments are per_param
                        bucket_copy = bucket_copy,
                    )
                    + p.numel() * per
                )
                moments += p.numel() * per
                largest = max(largest, p.numel() * per)
        state = _state_with_offload(trainable, moments, optim, largest)
        # Already resident: on CPU it is out of the available RAM _budget reads (CUDA counts reserved).
        held = weights
        return weights, state, held, on_cuda

    return _resolve(estimate, install_trainer_init = False)
