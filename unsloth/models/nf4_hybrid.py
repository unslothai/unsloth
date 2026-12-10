# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026-present the Unsloth AI Inc. team.
"""NF4 on hybrid MoE models quantizes only the routed experts by default.

Qwen4 MoE (Qwen4-35B-A3B) and Qwen4 Exp (Qwen3.8-Flash-Next) mix full attention (with a sparse indexer and PLE
projections), Gated DeltaNet linear attention, a shared expert and routed experts. NF4 on every linear costs
measurable loss on these, while NF4 on the routed experts alone tracks BF16 closely; the experts hold almost all
of the bytes, so the rest costs little to keep in 16 bit. This is also what the official FP8 checkpoints and
Unsloth's MoE-only bnb-4bit uploads of these models keep in 16 bit.

Only Unsloth's own BitsAndBytesConfig gets the list: a caller's quantization_config or llm_int8_skip_modules is
used as given, and UNSLOTH_NF4_HYBRID_EXPERTS_ONLY=0 quantizes every linear again. When the extra 16-bit bytes
would not fit where the old NF4 load did, the load falls back to the old list (UNSLOTH_NF4_HYBRID_EXPERTS_ONLY=1
keeps the 16-bit modules regardless; offload_layers = "auto" sizes them in its plan instead).
"""

import os

__all__ = [
    "NF4_HYBRID_EXPERTS_ONLY_ENV",
    "nf4_hybrid_experts_only_mode",
    "nf4_hybrid_experts_only_applies",
    "nf4_hybrid_skip_modules",
    "nf4_hybrid_load_skip_modules",
    "nf4_hybrid_experts_only_fits",
]

NF4_HYBRID_EXPERTS_ONLY_ENV = "UNSLOTH_NF4_HYBRID_EXPERTS_ONLY"

# Hybrid MoE families whose NF4 load keeps everything but the routed experts in 16 bit.
_MODEL_TYPE_PREFIXES = ("qwen4_moe", "qwen4_exp")

# The text-model names the MoE-only bnb-4bit uploads of these models list (the MTP head is not part of the
# loaded model). Parent names ("self_attn", "linear_attn", "shared_expert") match by component on transformers
# 4.x and in the size estimators; transformers 5 matches a key from the start of a module path or as its suffix,
# which the leaf names cover. None of them names a routed expert stack (`mlp.experts`), so those stay NF4.
NF4_HYBRID_SKIP_MODULES = (
    "self_attn",
    "linear_attn",
    "shared_expert",
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "index_qk_proj",
    "in_proj_qkv",
    "in_proj_z",
    "in_proj_a",
    "in_proj_b",
    "out_proj",
    "shared_expert.gate_proj",
    "shared_expert.up_proj",
    "shared_expert.down_proj",
    "key_proj",
    "value_proj",
)

_OFF = ("0", "off", "false", "no", "none")
_FORCE = ("1", "on", "true", "yes", "force")


def nf4_hybrid_experts_only_mode():
    """ "off" (UNSLOTH_NF4_HYBRID_EXPERTS_ONLY=0: NF4 on every linear, as before), "force" (=1: no fit check) or
    "auto" (unset: on unless the 16-bit modules would not fit where the old load did)."""
    value = os.environ.get(NF4_HYBRID_EXPERTS_ONLY_ENV, "").strip().lower()
    if value in _OFF:
        return "off"
    if value in _FORCE:
        return "force"
    return "auto"


def nf4_hybrid_experts_only_applies(model_types):
    return any(
        isinstance(mt, str) and mt.startswith(_MODEL_TYPE_PREFIXES) for mt in (model_types or ())
    )


def nf4_hybrid_skip_modules(model_types):
    """The extra 16-bit modules of Unsloth's own NF4 config for this model, [] when off or not a hybrid MoE."""
    if nf4_hybrid_experts_only_mode() == "off" or not nf4_hybrid_experts_only_applies(model_types):
        return []
    return list(NF4_HYBRID_SKIP_MODULES)


def nf4_hybrid_load_skip_modules(
    model_types,
    load_in_4bit,
    user_quantization_config = None,
    user_skip_modules = None,
    checkpoint_quantization_config = None,
    gguf_packed = False,
    load_in_16bit = False,
    full_finetuning = False,
):
    """The loader's gate: the hybrid list only joins the BitsAndBytesConfig Unsloth builds itself for an
    on-the-fly NF4 load. A caller's quantization_config or llm_int8_skip_modules, a pre-quantized (or FP8)
    checkpoint, which brings its own list, and a packed GGUF load all keep what they had."""
    if (
        not load_in_4bit
        or user_quantization_config is not None
        or user_skip_modules is not None
        or checkpoint_quantization_config is not None
        or gguf_packed
        or load_in_16bit
        or full_finetuning
    ):
        return []
    return nf4_hybrid_skip_modules(model_types)


_GIB = 1024**3
_STRATEGIES = ("auto", "balanced", "balanced_low_0", "sequential", "unsloth", "unsloth_balanced")


def _placement_devices(device_map, device_count, current):
    """CUDA indices the load may place weights on, primary first; None when it cannot be told."""
    import torch

    def index(value):
        if isinstance(value, bool):
            return None
        if isinstance(value, int):
            return value
        if isinstance(value, torch.device):
            return value.index if value.type == "cuda" else None
        if isinstance(value, str):
            if value == "cuda":
                return current
            if value.startswith("cuda:") and value[5:].isdigit():
                return int(value[5:])
        return None

    if isinstance(device_map, dict):
        found = []
        for value in device_map.values():
            i = index(value)
            if i is None and value not in ("cpu", "disk", "meta"):
                return None
            if i is not None and i not in found:
                found.append(i)
        return found or None
    single = index(device_map)
    if single is not None:
        return [single]
    if device_map is None or isinstance(device_map, str) and device_map in _STRATEGIES:
        return [current] + [i for i in range(device_count) if i != current]
    # The untouched default (a sentinel object) plans like "unsloth".
    if not isinstance(device_map, (str, dict)):
        return [current] + [i for i in range(device_count) if i != current]
    return None


def nf4_hybrid_experts_only_fits(
    model_name,
    base_skip_modules,
    hybrid_skip_modules,
    device_map,
    token = None,
    revision = None,
    subfolder = "",
    cache_dir = None,
    local_files_only = False,
    variant = None,
):
    """(keep, extra_bytes). keep is False only when the old NF4 load fits the primary card (or the cards) and
    the 16-bit modules would not: weights plus max(2 GiB, 20% of free) of headroom, the share the device-map
    planner keeps for activations. Anything it cannot size (no CUDA, no safetensors, a sharded multi-process
    launch whose per-rank share it does not know) keeps the default."""
    if nf4_hybrid_experts_only_mode() == "force":
        return True, None
    try:
        if int(os.environ.get("WORLD_SIZE", "1") or 1) > 1:
            return True, None
        import torch

        if not torch.cuda.is_available() or torch.cuda.device_count() == 0:
            return True, None
        devices = _placement_devices(
            device_map, torch.cuda.device_count(), torch.cuda.current_device()
        )
        if not devices:
            return True, None
        from ..parallel_auto import _checkpoint_tensors, checkpoint_estimate

        tensors = _checkpoint_tensors(
            model_name,
            token = token,
            revision = revision,
            subfolder = subfolder or "",
            cache_dir = cache_dir,
            local_files_only = bool(local_files_only),
            variant = variant,
        )
        base = list(base_skip_modules)
        old, _ = checkpoint_estimate(tensors, load_in_4bit = True, skip_modules = base)
        new, _ = checkpoint_estimate(
            tensors, load_in_4bit = True, skip_modules = base + list(hybrid_skip_modules)
        )
        extra = max(0, new - old)
        free = [int(torch.cuda.mem_get_info(d)[0]) for d in devices]
    except Exception:
        return True, None

    def need(weights, budget):
        return weights + max(2 * _GIB, int(0.2 * budget))

    if need(old, free[0]) <= free[0]:
        # The old load fit one card: keep it on one card.
        return need(new, free[0]) <= free[0], extra
    total = sum(free)
    return need(new, total) <= total or need(old, total) > total, extra
